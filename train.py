"""ERANet training (anime 2x SISR).

Recipe: Charbonnier + light edge loss, AdamW, bf16 AMP, no GAN/perceptual.
Validates in train-mode under no_grad (== fused-eval output, proven exact) to
avoid repeated reparam re-fusion during training. Appends CSV to <out>/metrics.csv.

    python train.py --hr data/HR --val data/valHR --out runs/n12 --iters 50000
"""
import argparse
import glob
import math
import os
import random
import time
import traceback

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from eranet import ERANet

cv2.setNumThreads(0)
torch.backends.cudnn.benchmark = True

# ----------------------------- data ----------------------------- #
IMG_EXT = (".png", ".webp", ".jpg", ".jpeg", ".bmp")


def imread(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)              # BGR uint8
    if img is None:
        from PIL import Image
        img = cv2.cvtColor(np.array(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
    return img


def degrade(hr_bgr, scale=2, light=True):
    """HR uint8 BGR -> LR uint8 BGR with light anime-style degradation."""
    h, w = hr_bgr.shape[:2]
    lh, lw = h // scale, w // scale
    kern = random.choice([cv2.INTER_CUBIC, cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_LANCZOS4])
    lr = cv2.resize(hr_bgr, (lw, lh), interpolation=kern)
    if light:
        if random.random() < 0.4:                          # slight blur
            s = random.uniform(0.2, 0.7)
            lr = cv2.GaussianBlur(lr, (0, 0), s)
        if random.random() < 0.5:                          # light compression
            q = random.randint(78, 96)
            ok, buf = cv2.imencode(".jpg", lr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok:
                lr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if random.random() < 0.3:                          # mild noise
            lr = lr.astype(np.float32) + np.random.randn(*lr.shape) * random.uniform(1, 4)
            lr = np.clip(lr, 0, 255).astype(np.uint8)
    return lr


def to_t(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous()


class AnimeSR(torch.utils.data.Dataset):
    def __init__(self, root, patch=256, scale=2, length=200000):
        self.files = []
        for e in IMG_EXT:
            self.files += glob.glob(os.path.join(root, "**", "*" + e), recursive=True)
        self.files = sorted(self.files)
        assert self.files, f"no images in {root}"
        self.patch, self.scale, self.length = patch, scale, length
        print(f"[data] {len(self.files)} HR images in {root}")

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        for _ in range(8):
            f = self.files[random.randrange(len(self.files))]
            hr = imread(f)
            if hr is None:
                continue
            h, w = hr.shape[:2]
            p = self.patch
            if h < p or w < p:
                continue
            y = random.randint(0, h - p); x = random.randint(0, w - p)
            hr = hr[y:y + p, x:x + p]
            if random.random() < 0.5: hr = hr[:, ::-1]
            if random.random() < 0.5: hr = hr[::-1, :]
            if random.random() < 0.5: hr = np.rot90(hr).copy()
            lr = degrade(hr, self.scale)
            return to_t(lr), to_t(hr)
        hr = np.zeros((self.patch, self.patch, 3), np.uint8)   # fallback
        return to_t(degrade(hr, self.scale)), to_t(hr)


# ----------------------------- loss ----------------------------- #
def charbonnier(x, y, eps=1e-3):
    return torch.sqrt((x - y) ** 2 + eps ** 2).mean()


_SOBX = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)


def edge_loss(x, y):
    sx = _SOBX.to(x.device, x.dtype); sy = sx.transpose(2, 3)
    xg = x.mean(1, keepdim=True); yg = y.mean(1, keepdim=True)
    gx = torch.cat([F.conv2d(F.pad(xg, (1, 1, 1, 1)), sx), F.conv2d(F.pad(xg, (1, 1, 1, 1)), sy)], 1)
    gy = torch.cat([F.conv2d(F.pad(yg, (1, 1, 1, 1)), sx), F.conv2d(F.pad(yg, (1, 1, 1, 1)), sy)], 1)
    return (gx - gy).abs().mean()


# --------------------------- validation ------------------------- #
def psnr(a, b):
    mse = (a.clamp(0, 1) - b.clamp(0, 1)).pow(2).mean().item()
    return 10 * math.log10(1.0 / (mse + 1e-12))


@torch.no_grad()
def validate(model, val_files, scale=2, device="cuda"):
    # train-mode multi-branch forward == fused eval output (proven); no .eval() toggle.
    tot, totb, n = 0.0, 0.0, 0
    for f in val_files:
        hr = imread(f)
        if hr is None:
            continue
        h, w = hr.shape[:2]; h -= h % scale; w -= w % scale
        hr = hr[:h, :w]
        lr = cv2.resize(hr, (w // scale, h // scale), interpolation=cv2.INTER_CUBIC)  # clean canonical val
        lt = to_t(lr).unsqueeze(0).to(device)
        ht = to_t(hr).unsqueeze(0).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sr = model(lt).float()
        tot += psnr(sr, ht)
        base = F.interpolate(lt, scale_factor=scale, mode="bilinear", align_corners=False)
        totb += psnr(base, ht); n += 1
    return tot / n, totb / n


# ----------------------------- train ---------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hr", required=True, help="dir of HR training images")
    ap.add_argument("--val", required=True, help="dir of HR validation images")
    ap.add_argument("--out", default="run")
    ap.add_argument("--C", type=int, default=32); ap.add_argument("--N", type=int, default=12)
    ap.add_argument("--gain", type=int, default=2)
    ap.add_argument("--no_edge", action="store_true", help="ablate edge-prior branches")
    ap.add_argument("--patch", type=int, default=256); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--iters", type=int, default=50000)
    ap.add_argument("--edge_w", type=float, default=0.1)
    ap.add_argument("--val_every", type=int, default=1000); ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--resume", default="")
    ap.add_argument("--init_from", default="", help="warm-restart: weights only, fresh opt/sched")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "metrics.csv"), "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    dev = "cuda"
    model = ERANet(C=a.C, N=a.N, gain=a.gain, edge=not a.no_edge).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=a.lr * 0.01)
    start = 0; best = 0.0
    if a.init_from and os.path.exists(a.init_from):
        ck = torch.load(a.init_from, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); log(f"# warm-restart from {a.init_from} (weights only, fresh sched)")
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start = ck["it"]; best = ck.get("best", 0.0); log(f"# resumed @ {start}, best {best:.3f}")

    ds = AnimeSR(a.hr, a.patch, 2, length=a.batch * (a.iters + 10))
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                                     pin_memory=True, drop_last=True, persistent_workers=(a.workers > 0))
    val_files = sorted(sum([glob.glob(os.path.join(a.val, "**", "*" + e), recursive=True) for e in IMG_EXT], []))
    log(f"# val images: {len(val_files)}  device={torch.cuda.get_device_name(0)}")
    log("# it,loss,lr,val_psnr,val_base,best,imgs_per_s")

    it = start; t0 = time.time(); seen = 0; running = 0.0
    try:
        for lr_b, hr_b in dl:
            if it >= a.iters:
                break
            lr_b = lr_b.to(dev, non_blocking=True); hr_b = hr_b.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sr = model(lr_b)
                loss = charbonnier(sr.float(), hr_b) + a.edge_w * edge_loss(sr.float(), hr_b)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            it += 1; seen += lr_b.size(0); running += loss.item()
            if it % a.log_every == 0:
                ips = seen / (time.time() - t0)
                log(f"{it},{running / a.log_every:.5f},{sched.get_last_lr()[0]:.2e},,,{best:.3f},{ips:.1f}")
                running = 0.0
            if it % a.val_every == 0:
                vp, vb = validate(model, val_files, 2, dev)
                best = max(best, vp)
                log(f"{it},,,{vp:.3f},{vb:.3f},{best:.3f},")
                cfg = {"C": a.C, "N": a.N, "gain": a.gain, "edge": not a.no_edge}
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "it": it, "best": best, "cfg": cfg}, os.path.join(a.out, "last.pt"))
                if vp >= best:
                    torch.save({"model": model.state_dict(), "it": it, "best": best, "cfg": cfg},
                               os.path.join(a.out, "best.pt"))
    except Exception as e:
        log("# CRASH: " + repr(e)); log(traceback.format_exc())
        torch.save({"model": model.state_dict(), "it": it, "best": best}, os.path.join(a.out, "crash.pt"))
        raise
    log(f"# done @ {it}, best {best:.3f}")


if __name__ == "__main__":
    main()
