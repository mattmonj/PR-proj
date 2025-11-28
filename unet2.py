import os, time, glob, random
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ----- seed fix -----
# makes results reproducible by setting all random generators to same start
def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
set_seed(42)

# ----- device setup -----
# making code portable by auto-selecting where the model and tensors live
# uses CUDA for nvidia GPUs, MPS for apple (M1/M2/M3), and CPU otherwise
def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

DEVICE = get_device()

# ----- helper functions for images -----
# converts png to grayscale array and normalizes to [0,1]
def _to_gray_np(path):
    return np.array(Image.open(path).convert('L'), dtype=np.float32)
    #"L" mode = luminance, 8-bit grayscale,
    #converts grayscale image object into NumPy array of type float32

def _norm(x):
    p2, p98 = np.percentile(x, (2, 98))
    return np.clip((x - p2) / (p98 - p2 + 1e-6), 0, 1)
    #reducing noise by clipping 2% darkest and brightest pixels
    
# ----- dataset -----
# reads imgs/ and labels/ folders, returns random patches each time
class FolderPatches(Dataset):
    def __init__(self, data_root, patch=128, samples_per_epoch=400, augment=True):
        self.img_dir = os.path.join(data_root, "imgs")
        self.lab_dir = os.path.join(data_root, "labels")
        if not (os.path.isdir(self.img_dir) and os.path.isdir(self.lab_dir)):
            raise FileNotFoundError(f"Expect {self.img_dir} and {self.lab_dir}")

        # accept jpg / jpeg / png images
        img_files = sorted(
            glob.glob(os.path.join(self.img_dir, "*.jpg")) +
            glob.glob(os.path.join(self.img_dir, "*.jpeg")) +
            glob.glob(os.path.join(self.img_dir, "*.png"))
        )

        pairs = []
        for f in img_files:
            stem = os.path.splitext(os.path.basename(f))[0]

            # 1) ISIC-style mask: ISIC_0000000_Segmentation.png
            cand1 = os.path.join(self.lab_dir, stem + "_Segmentation.png")
            # 2) fallback: same-name mask: ISIC_0000000.png
            cand2 = os.path.join(self.lab_dir, stem + ".png")

            if os.path.exists(cand1):
                lab = cand1
            elif os.path.exists(cand2):
                lab = cand2
            else:
                # no label found for this image, skip it
                continue

            pairs.append((f, lab))

        if not pairs:
            raise RuntimeError("no matching image/label pairs found")

        # store only paths (RAM-friendly)
        self.pairs = pairs
        self.patch = patch
        self.N = samples_per_epoch
        self.augment = augment

    def __len__(self):
        return self.N

    def _load_pair(self):
        ip, lp = random.choice(self.pairs)
        img = _norm(_to_gray_np(ip))                     # [0,1] grayscale
        lab = (_to_gray_np(lp) > 0).astype(np.float32)   # binary mask
        return img, lab

    def _rand_crop(self, img, lab):
        H, W = img.shape
        ph = pw = self.patch
        if H < ph or W < pw:
            pad_h = max(0, ph - H)
            pad_w = max(0, pw - W)
            img = np.pad(img, ((0, pad_h), (0, pad_w)), mode='reflect')
            lab = np.pad(lab, ((0, pad_h), (0, pad_w)), mode='reflect')
            return img[:ph, :pw], lab[:ph, :pw]
        y = random.randint(0, H - ph)
        x = random.randint(0, W - pw)
        return img[y:y+ph, x:x+pw], lab[y:y+ph, x:x+pw]

    def _augment(self, img, lab):
        if random.random() < 0.5:
            img, lab = np.flip(img, 0).copy(), np.flip(lab, 0).copy()
        if random.random() < 0.5:
            img, lab = np.flip(img, 1).copy(), np.flip(lab, 1).copy()
        k = random.randint(0, 3)
        if k:
            img, lab = np.rot90(img, k).copy(), np.rot90(lab, k).copy()
        return img, lab

    def __getitem__(self, idx):
        # try to get a crop that actually contains lesion pixels
        img, lab = None, None
        for _ in range(10):
            img_full, lab_full = self._load_pair()
            img_c, lab_c = self._rand_crop(img_full, lab_full)
            if lab_c.sum() > 0:
                img, lab = img_c, lab_c
                break
            img, lab = img_c, lab_c  # fallback if all attempts are empty

        if self.augment:
            img, lab = self._augment(img, lab)

        img = img[None, ...].astype(np.float32)
        lab = lab[None, ...].astype(np.float32)
        return torch.from_numpy(img), torch.from_numpy(lab)

# ----- metrics and loss -----
# dice and iou show how much the predicted mask overlaps with the true one
def dice_coef(pred, target, eps=1e-6):
    # turn probabilities into binary mask (anything >0.5 becomes 1)
    pred = (pred > 0.5).float()
    inter = (pred * target).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))
    return ((2*inter + eps) / (union + eps)).mean().item()

def iou_coef(pred, target, eps=1e-6):
    # same idea as dice but divides by full union instead of average size
    pred = (pred > 0.5).float()
    inter = (pred * target).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) - inter
    return ((inter + eps) / (union + eps)).mean().item()

# combines BCE and Dice into one loss
# BCE checks pixel accuracy, Dice helps when mask area is small
class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.w = bce_weight
    def forward(self, logits, targets, eps=1e-6):
        bce = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(1,2,3))
        union = probs.sum(dim=(1,2,3)) + targets.sum(dim=(1,2,3))
        dice = 1 - (2 * inter + eps) / (union + eps)
        return self.w * bce + (1 - self.w) * dice.mean()

# ----- model -----
# u-net building blocks (double conv, down, up, and main network)
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.net(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))
    def forward(self, x): return self.net(x)

class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = DoubleConv(out_ch + skip_ch, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        # pad if shapes don't match
        diffY = skip.size(2) - x.size(2)
        diffX = skip.size(3) - x.size(3)
        if diffY or diffX:
            x = F.pad(x, (diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2))
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base=32):
        super().__init__()
        self.inc = DoubleConv(in_channels, base)
        self.d1 = Down(base, base*2)
        self.d2 = Down(base*2, base*4)
        self.d3 = Down(base*4, base*8)
        self.d4 = Down(base*8, base*16)
        self.u4 = Up(base*16, base*8, base*8)
        self.u3 = Up(base*8, base*4, base*4)
        self.u2 = Up(base*4, base*2, base*2)
        self.u1 = Up(base*2, base, base)
        self.out = nn.Conv2d(base, out_channels, 1)
    def forward(self, x):
        x0 = self.inc(x)
        x1 = self.d1(x0)
        x2 = self.d2(x1)
        x3 = self.d3(x2)
        x4 = self.d4(x3)
        x = self.u4(x4, x3)
        x = self.u3(x, x2)
        x = self.u2(x, x1)
        x = self.u1(x, x0)
        return self.out(x)

# ----- validation -----
# checks val loss + metrics without gradient updates
def validate(model, loader):
    model.eval()
    crit = BCEDiceLoss()
    val_loss, dice, iou = 0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = crit(logits, y)
            val_loss += loss.item()
            probs = torch.sigmoid(logits)
            dice += dice_coef(probs, y)
            iou += iou_coef(probs, y)
    n = len(loader)
    return val_loss/n, dice/n, iou/n

# ----- training -----
# handles main training loop
def train_main(args):
    model = UNet(base=args.base).to(DEVICE)
    crit = BCEDiceLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_ds = FolderPatches(args.data, patch=args.patch, samples_per_epoch=args.train_samples, augment=True)
    val_ds = FolderPatches(args.data, patch=args.patch, samples_per_epoch=args.val_samples, augment=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=False)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=False)

    best = 1e9
    for ep in range(1, args.epochs+1):
        model.train()
        t0 = time.time()
        run_loss = 0
        for n, (x, y) in enumerate(train_dl, 1):
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            run_loss += loss.item()
        vloss, vdice, viou = validate(model, val_dl)
        print(f"ep{ep} | train {run_loss/max(1,n):.4f}  val {vloss:.4f}  dice {vdice:.4f}  time {time.time()-t0:.1f}s")
        if vloss < best:
            best = vloss
            torch.save(model.state_dict(), args.ckpt)
            print(f"saved best model ({best:.4f})")

# ----- prediction -----
# runs trained model on test set and saves overlay images
def predict_main(args):
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    model = UNet(base=args.base).to(DEVICE)
    model.load_state_dict(torch.load(args.ckpt, map_location=DEVICE))
    model.eval()

    test_dir = os.path.join(args.data, "imgs")
    for f in sorted(glob.glob(os.path.join(test_dir, "*"))):
        name = os.path.splitext(os.path.basename(f))[0]
        img = _norm(_to_gray_np(f))
        t = torch.from_numpy(img[None, None, ...].astype(np.float32)).to(DEVICE)
        with torch.no_grad():
            p = torch.sigmoid(model(t))[0, 0].cpu().numpy()
        prob = (p * 255).astype(np.uint8)
        Image.fromarray(prob).save(os.path.join(out_dir, f"{name}_prob.png"))
        # overlay prediction mask on original image (red)
        base = Image.fromarray((img*255).astype(np.uint8)).convert('RGB')
        mask = Image.fromarray(prob).convert('RGB').point(lambda i: i * 0.6)
        base.paste((255,0,0), mask=mask.split()[0])
        base.save(os.path.join(out_dir, f"{name}_overlay.png"))

# ----- evaluation -----
# computes avg dice and iou on test data
def eval_main(args):
    model = UNet(base=args.base).to(DEVICE)
    model.load_state_dict(torch.load(args.ckpt, map_location=DEVICE))
    model.eval()
    ds = FolderPatches(args.data, patch=args.patch, samples_per_epoch=args.val_samples, augment=False)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)
    vloss, vdice, viou = validate(model, dl)
    print(f"eval: loss={vloss:.4f} dice={vdice:.4f} iou={viou:.4f}")

# ----- argument parsing -----
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    # train
    pt = sub.add_parser("train")
    pt.add_argument("--data", required=True)
    pt.add_argument("--ckpt", required=True)
    pt.add_argument("--epochs", type=int, default=3)
    pt.add_argument("--batch", type=int, default=1)
    pt.add_argument("--patch", type=int, default=128)
    pt.add_argument("--base", type=int, default=32)
    pt.add_argument("--train_samples", type=int, default=300)
    pt.add_argument("--val_samples", type=int, default=80)
    pt.add_argument("--lr", type=float, default=1e-3)
    pt.add_argument("--workers", type=int, default=0)

    # predict
    pp = sub.add_parser("predict")
    pp.add_argument("--data", required=True)
    pp.add_argument("--ckpt", required=True)
    pp.add_argument("--out", required=True)
    pp.add_argument("--base", type=int, default=32)

    # eval
    pe = sub.add_parser("eval")
    pe.add_argument("--data", required=True)
    pe.add_argument("--ckpt", required=True)
    pe.add_argument("--patch", type=int, default=128)
    pe.add_argument("--base", type=int, default=32)
    pe.add_argument("--batch", type=int, default=1)
    pe.add_argument("--val_samples", type=int, default=80)
    pe.add_argument("--workers", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "train": train_main(args)
    elif args.cmd == "predict": predict_main(args)
    elif args.cmd == "eval": eval_main(args)
