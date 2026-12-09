"""Time the decoder's GEMMs at the latent-optimisation token count, forward and input-gradient, per dtype.

    python bench_gemm.py --tokens 126 --d-model 1024
    PYTORCH_TUNABLEOP_ENABLED=1 python bench_gemm.py ...     # same, with TunableOp kernel selection

With frozen weights, the backward pass only needs dX = dY @ W, so each Linear contributes two GEMMs:
(T x in) @ (in x out) forward and (T x out) @ (out x in) backward.
"""

from __future__ import annotations

import argparse
import json
import re

import torch

from theta_perf.env import DEVICE, ROOT, device_name, time_steps, variant_suffix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=126)
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--dtypes", nargs="+", default=["float32", "float16", "bfloat16"])
    args = ap.parse_args()
    d, T = args.d_model, args.tokens
    linears = {"c_attn": (d, 3 * d), "attn.c_proj": (d, d), "mlp.c_fc": (d, 4 * d), "mlp.c_proj": (4 * d, d)}
    rows = []
    for dt in args.dtypes:
        dtype = getattr(torch, dt)
        total = 0.0
        for name, (fin, fout) in linears.items():
            W = torch.randn(fout, fin, device=DEVICE, dtype=dtype) * 0.02
            X = torch.randn(T, fin, device=DEVICE, dtype=dtype)
            G = torch.randn(T, fout, device=DEVICE, dtype=dtype)
            for kind, fn in (("fwd  X@W^T", lambda: torch.nn.functional.linear(X, W)), ("bwd  dY@W", lambda: G @ W)):
                s = time_steps(fn, 200, warmup=20)
                flops = 2 * T * fin * fout
                rows.append({"dtype": dt, "linear": name, "gemm": kind, "shape": f"{T}x{fin if 'fwd' in kind else fout}x"
                             f"{fout if 'fwd' in kind else fin}", "us": s * 1e6, "tflops": flops / s / 1e12})
                total += s
                print(f"{dt:9s} {name:12s} {kind}  {rows[-1]['shape']:16s} {s * 1e6:8.1f} us  {rows[-1]['tflops']:5.2f} TFLOPS",
                      flush=True)
        print(f"{dt:9s} per layer (fwd + input-grad): {total * 1e3:.3f} ms\n", flush=True)
    tag = re.sub(r"[^A-Za-z0-9]+", "-", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu").strip("-").lower()
    out = ROOT / "results" / f"gemm_{tag}_T{T}_d{d}{variant_suffix()}.json"
    out.write_text(json.dumps({"device": device_name(), "torch": torch.__version__, "rows": rows}, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
