"""Run Theta's latent-optimisation experiment to the 66% target and report steps *and* wall time.

    python run_lopt.py --backbone theta-200M --seeds 2001 2002 2003 [--only REGEX]

Training time excludes the every-10-steps test evaluation, which is reported separately (the notebook's
reference path decodes the latents once per 2,000-image test chunk; the fast path decodes once per eval).
Setup time covers encoding z0, the base offset, and graph capture where used.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import time

import torch

from theta_perf.env import DEVICE, ROOT, THETA_COMMIT, device_name, variant_suffix, load_pipeline, sync
from theta_perf.lopt import AdamTrainer, LatentTrainer, make_problem, run_to_target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="theta-200M")
    ap.add_argument("--seeds", type=int, nargs="+", default=[2001])
    ap.add_argument("--amp", default="float16" if torch.version.hip else "bfloat16")
    ap.add_argument("--only", help="regex of variant names")
    ap.add_argument("--tag", default="", help="suffix for repeat runs of the same configuration, e.g. 'rerun'")
    args = ap.parse_args()

    pipe = load_pipeline(args.backbone)
    b, amp = args.backbone, args.amp
    variants = [
        ("adam", lambda p: AdamTrainer(p)),
        ("adam-graph", lambda p: AdamTrainer(p, graph=True)),
        ("latent-reference", lambda p: LatentTrainer(p, pipe, b, "reference")),
        ("latent-fast", lambda p: LatentTrainer(p, pipe, b, "fast")),
        ("latent-fast-graph", lambda p: LatentTrainer(p, pipe, b, "fast", graph=True)),
        (f"latent-fast-{amp}-graph", lambda p: LatentTrainer(p, pipe, b, "fast", amp=amp, graph=True)),
        (f"latent-fast-{amp}-compile-graph", lambda p: LatentTrainer(p, pipe, b, "fast", amp=amp, compile=True, graph=True)),
    ]
    if args.only:
        variants = [v for v in variants if re.search(args.only, v[0])]
    tag = re.sub(r"[^A-Za-z0-9]+", "-", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu").strip("-").lower()
    out = ROOT / "results" / f"lopt_{tag}_{b}.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    res.update({"device": device_name(), "torch": torch.__version__, "theta_commit": THETA_COMMIT, "backbone": b})
    res.setdefault("runs", {})
    for seed in args.seeds:
        for name, make in variants:
            prob = make_problem(seed)
            sync()
            t = time.perf_counter()
            tr = make(prob)
            sync()
            r = run_to_target(tr, prob, setup_s=time.perf_counter() - t)
            r.name = name = name + variant_suffix() + (f"#{args.tag}" if args.tag else "")
            res["runs"][f"{name}/{seed}"] = dataclasses.asdict(r)
            print(f"seed {seed} {name:28s} {r.steps:5d} steps{'' if r.reached else ' (not reached)'}  "
                  f"train {r.train_s:7.1f} s ({r.train_s / r.steps * 1e3:6.2f} ms/step)  eval {r.eval_s:6.1f} s  "
                  f"setup {r.setup_s:5.1f} s", flush=True)
            out.write_text(json.dumps(res, indent=1))
            del tr
            torch.cuda.empty_cache() if DEVICE == "cuda" else None
    print(f"-> {out}")


if __name__ == "__main__":
    main()
