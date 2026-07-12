# ERANet — Edge-Reparameterized Anime Network

Real-time **2× anime/animation super-resolution** (1080p → 4K) designed for
RTX-3090-class GPUs, FP16, and TensorRT deployment. The entire inference graph is
`{Conv ×(N+2), SiLU, Add, DepthToSpace, Clip}` — no attention, no normalization,
no depthwise, no dynamic shapes.

**ERANet N=12 runs a measured 69.8 FPS at 1080p→4K on a TensorRT FP16 engine
(RTX 3090) with ~116 K inference parameters.**

## Design in one paragraph

A flat, norm-free, full-resolution backbone of N residual blocks at width C=32,
each block a single dense 3×3 conv at inference. During training every block is an
over-parameterized multi-branch unit — a SPAN-style Conv3XC expand→spatial→contract
core, a 1×1 skip, and fixed Sobel-x / Sobel-y / Laplacian edge-prior branches —
that fuses **algebraically and exactly** to one 3×3 at `eval()`. A global nearest
residual plus a zero-initialized tail make the network output exactly the
nearest-upsampled input at step 0, so it only ever learns a bounded high-frequency
correction; output is clamped to [0, 1]. Full design rationale (with per-op latency
measurements behind every choice) is in the docstring of [`eranet.py`](eranet.py).

## Results

All numbers measured on a single RTX 3090.

### Speed (1920×1080 → 3840×2160, batch 1)

| Model | eager FP16 | TensorRT FP16 (measured) | infer params |
|---|---|---|---|
| **ERANet N=12** | 24.4 ms / 41 FPS | **14.32 ms / 69.8 FPS** | ~116 K |
| ERANet N=16 | 32.1 ms / 31 FPS | 21.02 ms / 47.6 FPS | ~152 K |
| SPAN fc48 (ModernSpanimation) | 75.4 ms / 13 FPS | — | 2.2 M |
| Compact nf64nc16 | 65.7 ms / 15 FPS | — | 601 K |

TensorRT numbers are real engine runs (TensorRT 10.16, FP16 builder flag, static
1×3×1080×1920, fp32 I/O — see [`trt_bench.py`](trt_bench.py)). Measured eager→TRT
speedup: 1.70× (N=12), 1.53× (N=16). TRT-FP16 vs eager-FP32 max error 6.7e-3
(≈62.7 dB) at N=12 — at the expected FP16 noise floor.

### Memory (peak VRAM, eager FP16, batch 1)

The eval forward path runs its residual adds and output clamp in-place (training
and autograd-enabled paths keep the original out-of-place ops). Output is
bitwise-identical — verified max-abs error 0.0 vs the out-of-place graph in both
FP16 and FP32, N=12 and N=16 — with 35–50 % lower peak VRAM and throughput
unchanged (paired A/B, delta below run-to-run noise at 360p/720p/1080p):

| Input (channels_last) | peak allocated | peak reserved |
|---|---|---|
| 1080p, N=12 | 519 → **393 MiB** | 588 → **412 MiB** |
| 1080p, N=16 | 520 → **393 MiB** | 588 → **412 MiB** |
| 720p, N=12 | 232 → **175 MiB** | 270 → **190 MiB** |
| 360p, N=12 | 59 → **45 MiB** | 72 → **56 MiB** |

### Quality (2× SISR, ModernAnimation1080_v3: 2500 HR train frames, 26 val frames)

All models trained with the identical recipe/budget below (50 k iters), validated
on clean bicubic-downscaled 2× pairs, PSNR/SSIM on RGB in [0, 1].

| Model | PSNR | SSIM | eager FP16 @1080p | params |
|---|---|---|---|---|
| **ERANet N=12** | **36.23 dB** | **0.9564** | **24.5 ms** | **115 K** |
| ERANet N=16 | 36.49 dB | 0.9571 | 32.1 ms | 152 K |
| Compact nf32nc16 | 36.09 dB | 0.9541 | 26.3 ms | 153 K |
| UltraCompact nf24nc8 | 35.83 dB | 0.9511 | 11.2 ms | 45 K |
| SPAN fc28 | 36.80 dB | 0.9581 | 38.1 ms | 760 K |

ERANet N=12 dominates Compact (higher PSNR, lower latency, fewer params) and is
Pareto-optimal for real-time use. SPAN fc28 wins raw PSNR by spending 5–6.6× the
parameters and 1.55× the latency, and misses the 60 FPS TensorRT floor.

### Visual comparison

All five upscalers on the same bicubic-downscaled validation frames (2x zoomed
crops, per-frame PSNR in each label; same trained checkpoints as the table above).

![comparison datealive](assets/repo_cmp_datealive.png)
![comparison gravityfalls](assets/repo_cmp_gravityfalls.png)
![comparison luminouswitches](assets/repo_cmp_luminouswitches.png)

**Honest caveats:** the validation set is 26 frames from a single dataset, runs
are single-seed, and PSNR deltas under ~0.15 dB should be treated as within noise.
Latency and parameter numbers are exact; quality ordering vs Compact is
suggestive, not statistically settled.

## Install

```bash
pip install torch opencv-python numpy pillow
pip install tensorrt onnx        # optional, for trt_bench.py / deployment
```

## Inference

```python
import torch
from eranet import ERANet

model = ERANet(C=32, N=12)
model.load_state_dict(torch.load("weights/eranet_N12.pth", map_location="cpu"))
model.eval()        # fuses every block to a single 3x3 conv (exact, verified)
model = model.half().cuda().to(memory_format=torch.channels_last)

# x: (1, 3, H, W) RGB float in [0, 1]
with torch.no_grad():
    sr = model(x.half().cuda().to(memory_format=torch.channels_last))
# sr: (1, 3, 2H, 2W) in [0, 1]
```

Fuse in fp32 first (call `.eval()` before `.half()`), then convert — exactly as
above. `weights/eranet_N12.pth` is the real-time model and `weights/eranet_N16.pth`
the quality variant (off-line use; it misses 60 FPS on TRT). A large-scale clean-2×
pretrain is published as a release asset rather than in-tree — see
[Large-scale pretrain](#large-scale-pretrain-digitalart_v5).

Self-test (fusion exactness, nearest-init identity, eager latency):

```bash
python eranet.py            # N=12, C=32
python eranet.py 10 32      # custom depth / width
```

## Training

Dataset layout — two directories of HR frames (any of png/webp/jpg/bmp, ≥256 px),
LR is generated on the fly:

```
data/
  HR/      # training frames (e.g. 2500 x 1080p anime frames)
  valHR/   # held-out validation frames (e.g. 26)
```

```bash
python train.py --hr data/HR --val data/valHR --out runs/n12 --N 12 --iters 50000
```

Recipe (defaults in `train.py`, the exact recipe behind the table above):

- **Loss**: Charbonnier + 0.1 × Sobel edge loss. No GAN, no perceptual loss.
- **Optimizer**: AdamW, lr 1e-3 (ERANet's exact-nearest init trains stably at
  1e-3 where comparable plain CNNs needed 5e-4), betas (0.9, 0.99), wd 0,
  cosine decay to 1 %.
- **Data**: 256-px HR crops, batch 16, flips/rotations; light on-the-fly
  degradation (40 % slight Gaussian blur σ 0.2–0.7, 50 % JPEG q 78–96,
  30 % mild noise) over random downsampling kernels.
- **Precision**: bf16 autocast. ~75 min for 50 k iters on an RTX 3090.
- **Validation**: every 1 k iters on clean bicubic 2× pairs; `best.pt` / `last.pt`
  checkpointing; metrics appended to `<out>/metrics.csv`.

Useful flags: `--N/--C/--gain` (capacity), `--no_edge` (ablate edge-prior
branches), `--resume runs/n12/last.pt`, `--init_from <ckpt>` (warm restart).

Training checkpoints contain the multi-branch weights; calling `.eval()` after
loading fuses them (re-fusing on `load_state_dict` into an eval-mode model is
handled automatically).

### Large-scale pretrain (digitalart_v5)

A fidelity pretrain of the N=12 model on a far bigger corpus than the table
above, trained in
[traiNNer-redux](https://github.com/the-database/traiNNer-redux) (the arch is
registered there as `eranet` / `eranet_l` / `eranet_s`). The checkpoint is a
release asset, not tracked in this repo:

```bash
curl -L -O https://github.com/NevermindNilas/eranet/releases/download/v1.1.0/eranet_N12_pretrain_325k.pth
```

```python
model = ERANet(C=32, N=12)
model.load_state_dict(torch.load("eranet_N12_pretrain_325k.pth", map_location="cpu"))
```

- **Data**: digitalart_v5 — 389,488 paired 768-px HR / 384-px LR frames, LR is
  clean bicubic ÷2 with no other degradation. 500 held-out val pairs.
- **Iterations**: 325,000 (EMA 0.999, decay 0.75 warmup), batch 32, 128-px LR
  crops, flips/rotations.
- **Loss**: Charbonnier only. No GAN, no perceptual loss.
- **Optimizer**: AdamW, lr 2e-4, betas (0.9, 0.99), wd 0; MultiStepLR ×0.5 at
  200 k / 320 k.
- **Precision**: fp16 AMP, channels-last, `torch.compile`, TF32 matmul.
  ~9.8 it/s on an RTX 3090 (≈9.5 h to 325 k).
- **Val**: PSNR **36.78 dB**, SSIM **0.9847** (crop border 4, RGB).

Because this pretrain only ever saw clean bicubic downscaling, it is a strong
*initializer*, not a drop-in replacement for the degradation-trained weights: on
the same 500-pair clean val set it scores 36.78 dB against 33.48 dB for
`eranet_N12.pth`, but `eranet_N12.pth` was trained against blur/noise/JPEG and
handles real, degraded input that this pretrain has never seen. Finetune from it
(`--init_from eranet_N12_pretrain_325k.pth`) rather than deploying it on
real-world footage.

## Deployment (TensorRT)

```bash
python trt_bench.py 12 weights/eranet_N12.pth
```

Exports fused ONNX (14 Conv nodes, static shape, opset 17), builds an FP16
engine, verifies output against eager fp32, and reports latency. The ONNX graph
contains no ops that fall off TensorRT's fast path.

## Files

| File | Purpose |
|---|---|
| `eranet.py` | the architecture + design rationale + self-test/benchmark |
| `train.py` | full training pipeline (data, degradation, loss, validation) |
| `trt_bench.py` | ONNX export + TensorRT FP16 engine build + measured latency |
| `weights/eranet_N12.pth` | trained real-time model (36.23 dB / 69.8 FPS TRT) |
| `weights/eranet_N16.pth` | trained quality model (36.49 dB / 47.6 FPS TRT) |
| `eranet_N12_pretrain_325k.pth` ([release asset](https://github.com/NevermindNilas/eranet/releases/tag/v1.1.0)) | 325 k-iter clean-2× pretrain on 389 K frames (36.78 dB on its own val set); finetune from this |

## License

MIT
