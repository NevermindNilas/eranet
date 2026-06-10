"""Build a TensorRT FP16 engine for ERANet and measure 1080p->4K latency.

Pipeline: load checkpoint -> eval() (fuses) -> ONNX (fp32, static 1x3x1080x1920)
-> TRT FP16 engine -> CUDA-event timing + correctness check vs eager fp32.

    python trt_bench.py [N] [ckpt]      # default N=12, weights/eranet_N12.pth
"""
import os
import sys
import time

import torch

from eranet import ERANet

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
CKPT = sys.argv[2] if len(sys.argv) > 2 else f"weights/eranet_N{N}.pth"
H, W = 1080, 1920
ONNX = f"eranet_N{N}_fused.onnx"
PLAN = f"eranet_N{N}_fp16.plan"

# ---- 1) load + fuse + export ONNX (fp32, static shape) ----
m = ERANet(C=32, N=N)
m.load_state_dict(torch.load(CKPT, map_location="cpu"))
m.eval()  # fuses
x = torch.randn(1, 3, H, W)
torch.onnx.export(m, x, ONNX, input_names=["lr"], output_names=["hr"],
                  opset_version=17, dynamo=False)
print(f"[onnx] exported {ONNX} ({os.path.getsize(ONNX) / 1e6:.2f} MB)")

# ---- 2) build FP16 engine ----
import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(0)
parser = trt.OnnxParser(network, logger)
with open(ONNX, "rb") as f:
    ok = parser.parse(f.read())
if not ok:
    for i in range(parser.num_errors):
        print("[trt] parse error:", parser.get_error(i))
    sys.exit(1)
config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.FP16)
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
t0 = time.time()
plan = builder.build_serialized_network(network, config)
assert plan is not None, "engine build failed"
with open(PLAN, "wb") as f:
    f.write(plan)
print(f"[trt]  engine built in {time.time() - t0:.1f}s -> {PLAN} "
      f"({plan.nbytes / 1e6:.2f} MB), TRT {trt.__version__}")

runtime = trt.Runtime(logger)
engine = runtime.deserialize_cuda_engine(plan)
ctx = engine.create_execution_context()

# ---- 3) torch-tensor I/O bindings ----
def trt_dtype_to_torch(dt):
    return {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}[dt]

ios = {}
for i in range(engine.num_io_tensors):
    name = engine.get_tensor_name(i)
    shape = tuple(ctx.get_tensor_shape(name))
    dtype = trt_dtype_to_torch(engine.get_tensor_dtype(name))
    mode = engine.get_tensor_mode(name)
    buf = torch.empty(shape, dtype=dtype, device="cuda")
    ctx.set_tensor_address(name, buf.data_ptr())
    ios[name] = (buf, mode)
    print(f"[io]   {name}: {shape} {dtype} {mode}")

inp = ios["lr"][0]
out = ios["hr"][0]
stream = torch.cuda.Stream()

xg = torch.rand(1, 3, H, W, device="cuda")
inp.copy_(xg.to(inp.dtype))

def run():
    with torch.cuda.stream(stream):
        ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

# ---- 4) correctness vs eager fp32 ----
run()
with torch.no_grad():
    ref = m.cuda()(xg).float()
err = (out.float() - ref).abs().max().item()
mse = (out.float() - ref).pow(2).mean().item()
print(f"[check] TRT-fp16 vs eager-fp32: max abs err {err:.4e}, "
      f"~PSNR {10 * torch.log10(torch.tensor(1.0 / (mse + 1e-12))).item():.1f} dB")
m.cpu()
torch.cuda.empty_cache()

# ---- 5) latency ----
for _ in range(25):
    run()
a = torch.cuda.Event(enable_timing=True)
b = torch.cuda.Event(enable_timing=True)
with torch.cuda.stream(stream):
    a.record(stream)
    for _ in range(100):
        ctx.execute_async_v3(stream.cuda_stream)
    b.record(stream)
stream.synchronize()
ms = a.elapsed_time(b) / 100
print(f"[latency] ERANet N={N} TensorRT FP16 {H}x{W} -> {2 * H}x{2 * W}: "
      f"{ms:.2f} ms = {1000 / ms:.1f} FPS  ({torch.cuda.get_device_name(0)})")
