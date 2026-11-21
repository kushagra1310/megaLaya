"""cuBLAS (torch F.linear, f16) at GLiDE's GEMM shapes: µs per call, median of 7 batches of 30,
rotating through 8 weight sets so W comes from DRAM as in the model."""
import sys
import torch
import torch.nn.functional as F

H, I = 1024, 2624
SHAPES = {"qkv": (H, 3 * H), "wo": (H, H), "wi": (H, 2 * I), "wo_mlp": (I, H)}
rows = [int(m) for m in (sys.argv[1] if len(sys.argv) > 1 else "128,256,512,1024").split(",")]
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
dev = "cuda"
for m in rows:
    line, total = [], 0.0
    for name, (k, n) in SHAPES.items():
        x = torch.randn(m, k, device=dev, dtype=torch.float16)
        ws = [torch.randn(n, k, device=dev, dtype=torch.float16) * 0.02 for _ in range(8)]
        for w in ws:
            F.linear(x, w)
        torch.cuda.synchronize()
        times = []
        for _ in range(7):
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            for i in range(30):
                F.linear(x, ws[i % 8])
            b.record()
            torch.cuda.synchronize()
            times.append(a.elapsed_time(b) * 1000 / 30)
        t = sorted(times)[3]
        total += t
        line.append(f"{name} {t:.0f} ({2*m*k*n/t/1e6:.2f} TF/s)")
    print(f"m {m:5}: " + "  ".join(line) + f"  sum {total:.0f} µs", flush=True)
