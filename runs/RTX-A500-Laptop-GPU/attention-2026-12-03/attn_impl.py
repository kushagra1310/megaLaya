"""Attention implementations at Julia-1's shapes: GPU time and error against FP32.

python -I attn_impl.py   (from the repo root; see run.sh)

One request (B = 1), 6 heads of 64, N = 128-1024, BF16 inputs; global attention and Julia's
sliding window (each query sees keys within +-64). Implementations:
- eager:   HF's eager path (Q·Kᵀ, additive mask, FP32 softmax, ·V), separate kernels;
- sdpa:    F.scaled_dot_product_attention with HF's additive mask (what Julia's runtime runs);
- flash:   SDPA's FlashAttention-2 backend, which takes no mask, so global layers only;
- flex:    torch.compile'd FlexAttention with a block mask, which skips blocks outside the window;
- ours:    julia-cuda's attention kernel, timed inside the engine's per-step forward with the torch
           profiler (the encoder's 22 launches per forward, layer i global when i % 3 == 0; the
           decision head's attention launch after them is left out).
Error: max |Δ| of the output against the same inputs in FP32 (SDPA's math backend), over random
inputs with Q·Kᵀ/8 of order 1. julia-cuda's own kernel error is in ../julia-gemm-2026-12-03/cli-check.log
(its --check compares every kernel with julia-rs in FP32). Writes attn_impl.json here.
"""

import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402
from torch.nn.attention.flex_attention import create_block_mask, flex_attention  # noqa: E402

H, HD, HALF = 6, 64, 64
NS = (128, 256, 512, 1024)
dev = "cuda"
flex = torch.compile(flex_attention, dynamic=False)


def gpu_ms(fn, iters=200, warmup=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times) * 1000  # µs


def additive(n, window):
    i = torch.arange(n, device=dev)
    keep = torch.ones(n, n, dtype=torch.bool, device=dev) if not window else (i[None] - i[:, None]).abs() <= HALF
    return torch.zeros(n, n, device=dev, dtype=torch.bfloat16).masked_fill(~keep, torch.finfo(torch.bfloat16).min), keep


def eager(q, k, v, mask):
    s = (q @ k.transpose(-1, -2)) * HD**-0.5 + mask
    return (s.float().softmax(-1).to(q.dtype)) @ v


results = []
torch.manual_seed(0)
for n in NS:
    q, k, v = (torch.randn(1, H, n, HD, device=dev, dtype=torch.bfloat16) for _ in range(3))
    for window in (False, True):
        mask, keep = additive(n, window)
        with sdpa_kernel(SDPBackend.MATH):
            ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=keep)
        impls = {
            "eager": lambda: eager(q, k, v, mask),
            "sdpa": lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=mask),
        }
        if not window:
            def flash():
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    return F.scaled_dot_product_attention(q, k, v)
            impls["flash"] = flash
        bm = create_block_mask((lambda b, h, qi, ki: (qi - ki).abs() <= HALF) if window else (lambda b, h, qi, ki: qi >= 0),
                               1, 1, n, n, device=dev)
        impls["flex"] = lambda: flex(q, k, v, block_mask=bm)
        for name, fn in impls.items():
            err = (fn().float() - ref).abs().max().item()
            us = gpu_ms(fn)
            results.append(dict(impl=name, n=n, window=window, us=us, max_err=err))
            print(f"{name:6s} N={n:5d} {'window' if window else 'global'}  {us:8.1f} µs  max|Δ| {err:.2e}", flush=True)

# ours: the engine's attention kernel inside a per-step forward
from megalaya.core import model  # noqa: E402
from megalaya.core.backends import BACKENDS  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

engine = model.load_engine()
backend = BACKENDS["unfused"](engine, torch.bfloat16)
for n in NS:
    batch = model.fixed_batches(engine, n, 1, 1)[0]
    backend.prepare(batch)
    for _ in range(20):
        backend(batch)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(20):
            backend(batch)
        torch.cuda.synchronize()
    att = [e for e in prof.events() if e.name == "attention" and e.device_type.name == "CUDA"]
    # 22 encoder layers, then the decision head's first layer (full attention) per forward
    per = len(att) // 20
    if per * 20 != len(att) or per < 22:
        raise SystemExit(f"{len(att)} attention launches over 20 forwards")
    for window in (False, True):
        us = [e.device_time for i, e in enumerate(att) if i % per < 22 and ((i % per) % 3 != 0) == window]
        results.append(dict(impl="ours", n=n, window=window, us=statistics.median(us), max_err=None))
        print(f"ours   N={n:5d} {'window' if window else 'global'}  {statistics.median(us):8.1f} µs", flush=True)

Path(__file__).with_name("attn_impl.json").write_text(json.dumps(results, indent=1))
