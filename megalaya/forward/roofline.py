"""Work and traffic of one Julia-1 (or GLiDE-0.4B: MEGALAYA_MODEL=glide) forward, and the hardware floor it implies.

uv run python -m megalaya.forward.roofline [--batch 1] [--tflops X --gbps Y] [--save]

FLOPs and weight bytes come from the checkpoint configs. Peaks are measured on the
local GPU (large BF16 GEMM, FP16 on Turing, large device copy) unless given on the command
line. --save writes runs/<gpu>/roofline.json, which megalaya.forward.compare uses for the floors.
"""

import argparse
import json

import torch

from megalaya.core.model import GLIDE

SEQ_LENS = (128, 512, 1024)


def shapes():
    if GLIDE:  # Ettin-400M (ModernBERT's older config keys) and a 255-way readout on one row
        from megalaya.core.glide import encoder_config

        enc = encoder_config()
        every = enc["global_attn_every_n_layers"]
        return dict(
            d=enc["hidden_size"],
            ff=enc["intermediate_size"],
            vocab=enc["vocab_size"],
            layer_types=["full_attention" if i % every == 0 else "sliding_attention"
                         for i in range(enc["num_hidden_layers"])],
            window=enc["local_attention"],
            head_layers=0,
            head_ff=0,
            readout=255,
        )
    from megalaya.core.julia import encoder_config, head_config

    enc, head = encoder_config(), head_config()
    d, ff = enc["hidden_size"], enc["intermediate_size"]
    return dict(
        d=d,
        ff=ff,
        vocab=enc["vocab_size"],
        layer_types=enc["layer_types"],
        window=enc["local_attention"],  # ModernBERT: |i - j| <= window // 2
        head_layers=head["head_layers"],
        head_ff=4
        * d,  # nn.TransformerEncoderLayer(d, d // 64, 4 * d) in julia/model.py
    )


def work(n, batch=1):
    """(FLOPs, useful FLOPs, weight bytes in BF16, embedding-row bytes) for a [batch, n] forward."""
    s = shapes()
    d, ff, t = s["d"], s["ff"], batch * n
    gemm = lambda k, m: 2 * t * k * m  # noqa: E731
    dense_attn = 4 * batch * n * n * d  # QK^T + PV over all keys
    flops = useful = 0
    weights = 0
    for kind in s["layer_types"]:
        proj = gemm(d, 3 * d) + gemm(d, d) + gemm(d, 2 * ff) + gemm(ff, d)
        keys = n if kind == "full_attention" else min(n, s["window"] + 1)
        flops += proj + dense_attn
        useful += proj + 4 * batch * n * keys * d
        weights += d * 3 * d + d * d + d * 2 * ff + ff * d
    for _ in range(s["head_layers"]):
        proj = gemm(d, 3 * d) + gemm(d, d) + 2 * gemm(d, s["head_ff"])
        flops += proj + dense_attn
        useful += proj + dense_attn
        weights += 4 * d * d + 2 * d * s["head_ff"]
    if s.get("readout"):  # GLiDE: one row per question through the readout
        flops += 2 * batch * d * s["readout"]
        useful += 2 * batch * d * s["readout"]
        weights += d * s["readout"]
    return flops, useful, 2 * weights, 2 * t * d


def measure_peaks(dtype=torch.bfloat16):
    dev = torch.device("cuda")
    a = torch.randn(8192, 8192, device=dev, dtype=dtype)
    x = torch.empty(256 * 2**20, device=dev, dtype=torch.uint8)
    y = torch.empty_like(x)

    def timed(fn, reps):
        fn()
        torch.cuda.synchronize()
        start, stop = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(reps):
            fn()
        stop.record()
        torch.cuda.synchronize()
        return start.elapsed_time(stop) / 1e3 / reps

    tflops = 2 * 8192**3 / timed(lambda: a @ a, 10) / 1e12
    gbps = 2 * x.numel() / timed(lambda: y.copy_(x), 20) / 1e9
    return tflops, gbps


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument(
        "--tflops", type=float, help="BF16 tensor peak; measured if omitted"
    )
    ap.add_argument("--gbps", type=float, help="DRAM bandwidth; measured if omitted")
    ap.add_argument(
        "--save", action="store_true", help="write runs/<gpu>/roofline.json"
    )
    args = ap.parse_args()

    from .bench import dtype_arg

    dname, dtype = dtype_arg("auto")
    tflops, gbps = args.tflops, args.gbps
    if tflops is None or gbps is None:
        measured = measure_peaks(dtype)
        tflops, gbps = tflops or measured[0], gbps or measured[1]
        print(
            f"GPU {torch.cuda.get_device_name()}: measured {dname.upper()} GEMM "
            f"{measured[0]:.1f} TFLOP/s, copy {measured[1]:.0f} GB/s"
        )
    print(f"using {tflops:.1f} TFLOP/s, {gbps:.0f} GB/s, batch {args.batch}\n")
    print(
        f"{'N':>5} {'GFLOP':>7} {'useful':>7} {'weights MB':>10} {'FLOP/B':>7} "
        f"{'t_compute ms':>12} {'t_dram ms':>9}  bound"
    )
    ridge = tflops * 1e12 / (gbps * 1e9)
    rows = []
    for n in SEQ_LENS:
        flops, useful, wbytes, ebytes = work(n, args.batch)
        traffic = wbytes + ebytes
        tc, tm = useful / tflops / 1e9, traffic / gbps / 1e6
        print(
            f"{n:5d} {flops / 1e9:7.1f} {useful / 1e9:7.1f} {wbytes / 1e6:10.1f} "
            f"{useful / traffic:7.0f} {tc:12.3f} {tm:9.3f}  "
            f"{'compute' if useful / traffic > ridge else 'memory'}"
        )
        rows.append(
            dict(
                seq=n,
                batch=args.batch,
                gflop=flops / 1e9,
                useful_gflop=useful / 1e9,
                weight_mb=wbytes / 1e6,
                t_compute_ms=tc,
                t_dram_ms=tm,
                floor_ms=max(tc, tm),
            )
        )
    print(
        f"\nridge point {ridge:.0f} FLOP/B. 'useful' skips masked keys in sliding-window layers; "
        "weight traffic assumes each weight is read from DRAM once (the megakernel ideal)."
    )
    if args.save:
        from megalaya.core.runs import run_dir

        path = run_dir() / "roofline.json"
        path.write_text(
            json.dumps(
                dict(
                    gpu=torch.cuda.get_device_name(),
                    dtype=dname,
                    tflops=tflops,
                    gbps=gbps,
                    ridge=ridge,
                    rows=rows,
                ),
                indent=2,
            )
        )
        print("wrote", path)


if __name__ == "__main__":
    main()
