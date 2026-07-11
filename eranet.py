"""
ERANet - Edge-Reparameterized Anime Network  (2x single-image super-resolution)
===============================================================================
A real-time 2x anime/animation upscaler designed for RTX-3090 / CUDA-FP16 /
TensorRT deployment at 1080p -> 4K. Standalone & directly runnable.

    python eranet_anime_sr.py            # self-test + benchmark (N=12, C=32)
    python eranet_anime_sr.py 10 32      # different depth / width

--------------------------------------------------------------------------------
DESIGN IN ONE PARAGRAPH
--------------------------------------------------------------------------------
A flat, norm-free, full-resolution backbone of N residual blocks at width C=32,
each block a single dense 3x3 conv at inference. Every block's conv is trained as
an over-parameterized multi-branch unit (a SPAN-style Conv3XC expand-spatial-
contract core + a 1x1 skip + Sobel-x / Sobel-y / Laplacian edge-prior branches)
that fuses ALGEBRAICALLY and EXACTLY to one 3x3 at eval -> rich training capacity
and explicit anime line/edge priors at ZERO inference cost. A global nearest
residual (input added through the PixelShuffle tail) plus a zero-initialized tail
make the network output EXACTLY the nearest-upsampled input at step 0, so it only
ever learns a bounded high-frequency correction; the output is clamped to [0,1].
No attention, no normalization, no depthwise, no dynamic shapes - the eval graph
is {Conv x (N+2), SiLU, Add, DepthToSpace, Clip}, which TensorRT fuses into a
chain of conv kernels.

--------------------------------------------------------------------------------
WHY (every choice measured on a real RTX 3090, eager FP16, channels_last,
1920x1080 input; eager is a conservative lower bound for TensorRT)
--------------------------------------------------------------------------------
* Flat full-res backbone beats fancy topology HERE. Pixel-unshuffle front-end
  (20.8ms) and multi-scale U-paths (22-38ms) measured SLOWER than a flat full-res
  nf32 backbone (16.4ms): dense 3x3 @ C=32 already saturates the tensor cores, so
  the mobile/CPU "spatial-FLOP-reduction" tricks only add memory traffic + layout
  shuffles. They lose on a tensor-core GPU.
* Dense 3x3 @ C=32 is the only mixer. Per-layer @1080p: C16=0.45, C32=1.08,
  C48=2.57 (anomalous bad cuDNN tile -> AVOID 48), C64=3.07 ms. Depthwise is a
  trap: dw-k5@C32=1.24ms > dense-3x3@C32=1.08ms, and dw kernels >=9 fall off a
  cliff (k9x4=89ms). Depth >> width: nf32-deep beats nf64-shallow at equal latency,
  and anime line continuity wants the receptive field that depth gives.
* Reparameterization = free quality. The multi-branch block fuses to one dense
  3x3 (verified exact to fp32 roundoff, rel err ~1e-6, when the inner 1x1s are
  bias-free so the zero-padded border collapses exactly).
* No attention. SPAN's quality comes from reparam, not its gate; that signed gate
  has UNBOUNDED output and measurably depresses the FP16 noise floor (61-63 dB ->
  temporal flicker). SE/ESA are memory-bound flicker/TRT-island liabilities
  (ESA +2.2ms/block). The edge-prior branches supply line sensitivity instead,
  free and flicker-safe. (An optional bounded line-gate is available but OFF by
  default - see `line_gate`.)
* Global nearest residual + zero-init tail => exact nearest-upsample at init =>
  loss starts at the nearest baseline => fastest convergence, flat-region
  stability, no early-training ringing. Output clamp prevents edge-overshoot
  halos on high-contrast lines.

--------------------------------------------------------------------------------
MEASURED RESULTS (RTX 3090, 1920x1080 -> 3840x2160)
--------------------------------------------------------------------------------
  Config        eager-fp16 ms/FPS    TRT-fp16 ms/FPS (MEASURED)   infer params
  ERANet N=12     24.4 / 41           14.32 / 69.8  <- recommended    ~116 K
  ERANet N=16     32.1 / 31           21.02 / 47.6  <- quality        ~152 K
  ERANet N=10     20.7 / 48           (not built)                      ~97 K

  TRT numbers are real engine runs (TensorRT 10.16, FP16 builder flag, static
  1x3x1080x1920, fp32 I/O; see _scratch_arch/trt_bench.py). Measured eager->TRT
  speedup: 1.70x (N=12), 1.53x (N=16). TRT-fp16 vs eager-fp32 max err 6.7e-3
  (~62.7 dB) at N=12 — at the expected fp16 noise floor.
  -> N=12 clears the 55-65 FPS floor MEASURED (69.8 FPS); N=16 does not (47.6).

  vs real anime baselines on the SAME GPU (eager fp16):
  SPAN fc48 (ModernSpanimation)  75.4ms  13fps   |  Compact nf64nc16  65.7ms 15fps
  -> ERANet N=12 is 3.1x faster than SPAN-fc48 eager-vs-eager.

Deployment: model.eval() fuses every block to one Conv2d; export from eval().
Recommended: fuse in fp32, then .half() and .to(memory_format=channels_last).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
def _edge_kernels() -> torch.Tensor:
    """Fixed 3x3 edge operators (Sobel-x, Sobel-y, Laplacian), each summing to 0."""
    sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
    sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
    lp = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32)
    return torch.stack([sx, sy, lp])


class EdgeReparamConv(nn.Module):
    """A C->C conv that is over-parameterized while training and fuses to a single
    dense 3x3 at eval. All branches are linear with NO activation between them, so
    the collapse is exact.

      core : 1x1(C->gC, bias-free) -> 3x3(gC->gC) -> 1x1(gC->C)     (SPAN Conv3XC)
      skip : 1x1(C->C)
      edge : 1x1(C->C, bias-free) -> fixed depthwise {Sobel-x, Sobel-y, Laplacian}
             * learnable per-channel scale            (ECB-style line/edge priors)

    The inner 1x1s are bias-free so the 1px zero-padded image border fuses EXACTLY
    (a bias there would leak through the truncated edge kernel at the border).
    The contracting conv and the 1x1 skip are zero-initialized so each block starts
    as a ~0 residual (near-identity), keeping deep features bounded in fp16 without
    any runtime residual-scale op; all branches still receive gradient.
    """

    def __init__(self, C: int, gain: int = 2, edge: bool = True):
        super().__init__()
        self.C = C
        self.edge = edge
        self.sk = nn.Conv2d(C, C, 1)
        self.core = nn.Sequential(
            nn.Conv2d(C, C * gain, 1, bias=False),
            nn.Conv2d(C * gain, C * gain, 3, padding=0),
            nn.Conv2d(C * gain, C, 1),
        )
        if edge:
            self.edge_1x1 = nn.ModuleList([nn.Conv2d(C, C, 1, bias=False) for _ in range(3)])
            self.edge_scale = nn.ParameterList(
                [nn.Parameter(torch.randn(C) * 0.02) for _ in range(3)]
            )
            self.register_buffer("ek", _edge_kernels())
        self.eval_conv = nn.Conv2d(C, C, 3, padding=1)
        # only written by _fuse(); keep out of the optimizer / grad graph
        self.eval_conv.requires_grad_(False)
        # re-fuse after load_state_dict (post-hook: children are loaded by then)
        self.register_load_state_dict_post_hook(EdgeReparamConv._post_load)
        nn.init.zeros_(self.core[2].weight)
        nn.init.zeros_(self.core[2].bias)
        nn.init.zeros_(self.sk.weight)
        nn.init.zeros_(self.sk.bias)

    @torch.no_grad()
    def _fuse(self) -> None:
        w1 = self.core[0].weight
        w2, b2 = self.core[1].weight, self.core[1].bias
        w3, b3 = self.core[2].weight, self.core[2].bias
        # collapse 1x1 -> 3x3 -> 1x1 via conv associativity
        w = F.conv2d(w1.flip(2, 3).permute(1, 0, 2, 3), w2, padding=2).flip(2, 3).permute(1, 0, 2, 3)
        wc = F.conv2d(w.flip(2, 3).permute(1, 0, 2, 3), w3, padding=0).flip(2, 3).permute(1, 0, 2, 3)
        bc = (w3 * b2.reshape(1, -1, 1, 1)).sum((1, 2, 3)) + b3
        W = wc + F.pad(self.sk.weight, [1, 1, 1, 1])
        b = bc + self.sk.bias
        if self.edge:
            for i in range(3):
                w1e = self.edge_1x1[i].weight[:, :, 0, 0]                   # (C,C)
                ker = self.edge_scale[i].view(self.C, 1, 1) * self.ek[i].view(1, 3, 3)
                W = W + torch.einsum("oi,okl->oikl", w1e, ker)              # zero bias
        # copy_ (not .data=) preserves eval_conv's dtype/device/memory-format
        self.eval_conv.weight.copy_(W)
        self.eval_conv.bias.copy_(b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            xp = F.pad(x, (1, 1, 1, 1))
            out = self.core(xp) + self.sk(x)
            if self.edge:
                for i in range(3):
                    y = self.edge_1x1[i](x)
                    dw = (self.edge_scale[i].view(self.C, 1, 1, 1) * self.ek[i].view(1, 1, 3, 3)).to(y.dtype)
                    out = out + F.conv2d(F.pad(y, (1, 1, 1, 1)), dw, groups=self.C)
            return out
        return self.eval_conv(x)

    def train(self, mode: bool = True):
        super().train(mode)
        if not mode:                       # fuse once on the train->eval transition
            self._fuse()
        return self

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # runs BEFORE children load — only record whether train branches are in
        # the incoming dict; the actual re-fuse happens in the post-load hook
        self._loaded_train_branches = (prefix + "core.1.weight") in state_dict
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _post_load(self, incompatible_keys) -> None:
        # Loading train-branch weights into an already-eval module would leave
        # eval_conv stale (e.g. zero-init garbage from a mid-training checkpoint).
        # Re-fuse from the freshly loaded branches; skip for fused-only dicts.
        if not self.training and getattr(self, "_loaded_train_branches", False):
            self._fuse()


class ERABlock(nn.Module):
    """Residual block: f = x + SiLU(EdgeReparamConv(x)), one fused conv at eval.

    Optional bounded line-gate (`gate=True`): f = f * (0.5 + sigmoid(f)), a
    highway-preserving multiplier in (0.5, 1.5) for subtle bounded line-darkening /
    local contrast. OFF by default - line-darkening is normally handled by the
    training loss (see the training recipe) to keep the model maximally
    temporal-stable and simple.
    """

    def __init__(self, C: int, gain: int = 2, gate: bool = False, edge: bool = True):
        super().__init__()
        self.conv = EdgeReparamConv(C, gain, edge)
        self.act = nn.SiLU(inplace=True)
        self.gate = gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training or torch.is_grad_enabled():
            f = x + self.act(self.conv(x))
            if self.gate:
                f = f * (0.5 + torch.sigmoid(f))
            return f
        # inference: identical math, but the residual add writes into the conv
        # output's buffer so each block reuses one activation-sized allocation
        # (peak VRAM -35..50% measured; bitwise-equal output)
        t = self.act(self.conv(x))
        torch.add(x, t, out=t)
        if self.gate:
            t = t * (0.5 + torch.sigmoid(t))
        return t


class ERANet(nn.Module):
    """Edge-Reparameterized Anime Network, 2x super-resolution.

    Args:
        scale:      upsampling factor (designed & tested for 2).
        C:          feature width (32 = measured throughput/quality sweet spot).
        N:          number of ERB blocks (12 recommended; 10 conservative; 8 fast).
        gain:       train-time channel expansion of the Conv3XC core (free at eval).
        line_gate:  enable the optional bounded line-gate on a subset of blocks.
        gate_every: when line_gate, gate every k-th block (default 4 -> blocks 4,8,12).
        edge:       include the Sobel/Laplacian edge-prior branches (False = plain
                    Conv3XC+skip ablation; fused eval graph is identical either way).
    """

    def __init__(self, scale: int = 2, C: int = 32, N: int = 12, gain: int = 2,
                 line_gate: bool = False, gate_every: int = 4, edge: bool = True):
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(3, C, 3, 1, 1)
        self.body = nn.Sequential(*[
            ERABlock(C, gain, gate=(line_gate and (i + 1) % gate_every == 0), edge=edge)
            for i in range(N)
        ])
        self.tail = nn.Conv2d(C, 3 * scale * scale, 3, 1, 1)
        nn.init.zeros_(self.tail.weight)   # output == nearest-upsample at init
        nn.init.zeros_(self.tail.bias)
        self.ps = nn.PixelShuffle(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.head(x)
        f = self.body(f)
        if self.training or torch.is_grad_enabled():
            hr = self.tail(f) + x.repeat_interleave(self.scale * self.scale, dim=1)
            return self.ps(hr).clamp(0, 1)
        # inference: same ops in the same order, executed in-place (see ERABlock)
        hr = self.tail(f)
        hr.add_(x.repeat_interleave(self.scale * self.scale, dim=1))
        return self.ps(hr).clamp_(0, 1)


# --------------------------------------------------------------------------- #
#  Analysis helpers
# --------------------------------------------------------------------------- #
def inference_param_count(C: int = 32, N: int = 12, scale: int = 2) -> int:
    """Deployed (fused) parameter count: head + N single 3x3 convs + tail."""
    head = 3 * C * 9 + C
    body = N * (C * C * 9 + C)
    tail = C * (3 * scale * scale) * 9 + 3 * scale * scale
    return head + body + tail


def gflops_per_frame(C: int = 32, N: int = 12, h: int = 1080, w: int = 1920, scale: int = 2) -> float:
    def cf(ci, co, k, hh, ww):
        return 2 * hh * ww * ci * co * k * k
    g = cf(3, C, 3, h, w) + N * cf(C, C, 3, h, w) + cf(C, 3 * scale * scale, 3, h, w)
    return g / 1e9


# --------------------------------------------------------------------------- #
#  Self-test + benchmark
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    C = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    print(f"ERANet(C={C}, N={N}):  ~{inference_param_count(C, N) / 1e3:.1f}K inference params"
          f"  |  {gflops_per_frame(C, N):.1f} GFLOP/frame @1080p->4K")

    # 1) exact reparam fusion (train == fused-eval), checked pre-clamp
    class _NoClamp(ERANet):
        def forward(self, x):
            f = self.body(self.head(x))
            return self.ps(self.tail(f) + x.repeat_interleave(self.scale ** 2, 1))
    m = _NoClamp(C=C, N=N)
    m.train()
    x = torch.randn(1, 3, 48, 48)
    with torch.no_grad():
        yt = m(x)
    m.eval()
    with torch.no_grad():
        ye = m(x)
    rel = ((yt - ye).abs().max() / (yt.abs().max() + 1e-9)).item()
    print(f"[fusion]   train-vs-eval rel err: {rel:.2e}  -> {'EXACT' if rel < 1e-5 else 'BROKEN'}")

    # 2) init == nearest-upsample
    m2 = ERANet(C=C, N=N).eval()
    xi = torch.rand(1, 3, 40, 40)
    with torch.no_grad():
        oi = m2(xi)
    nn_up = xi.repeat_interleave(2, 2).repeat_interleave(2, 3)
    print(f"[init]     output - nearest-upsample max err: {(oi - nn_up).abs().max().item():.2e}")

    # 3) FP16 latency on GPU (if available)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        H, W = 1080, 1920
        md = ERANet(C=C, N=N).eval().half().cuda().to(memory_format=torch.channels_last)
        xd = torch.randn(1, 3, H, W, device="cuda", dtype=torch.half).to(memory_format=torch.channels_last)
        with torch.no_grad():
            for _ in range(25):
                md(xd)
            torch.cuda.synchronize()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(50):
                md(xd)
            b.record()
            torch.cuda.synchronize()
        ms = a.elapsed_time(b) / 50
        print(f"[latency]  {torch.cuda.get_device_name(0)} eager FP16 1080p->4K: "
              f"{ms:.2f} ms -> {1000 / ms:.1f} FPS (eager; measured TRT-fp16 speedup "
              f"on this net: 1.70x @ N=12 — see _scratch_arch/trt_bench.py)")
