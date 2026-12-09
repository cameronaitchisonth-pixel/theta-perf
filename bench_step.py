"""Time one training step of Theta's latent-optimisation experiment, per implementation.

    python bench_step.py --backbone theta-200M [--amp float16] [--profile]

Steps are timed back to back with a synchronise only at the ends (as in a training loop), using the
notebook's data order. Evaluation is not included. Results go to results/step_<device>_<backbone>.json.
"""

from __future__ import annotations

import argparse
import json
import re

import torch

from theta_perf.env import DEVICE, ROOT, THETA_COMMIT, device_name, variant_suffix, load_pipeline, sync, time_steps
from theta_perf.lopt import AdamTrainer, Batches, LatentTrainer, make_problem


def profile(trainer, prob, path, steps=5):
    from torch.profiler import ProfilerActivity, profile as prof

    batches = Batches(prob)
    for i in range(3):
        trainer.step(batches.next())
    sync()
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if DEVICE == "cuda" else [])
    with prof(activities=acts) as p:
        for i in range(steps):
            trainer.step(batches.next())
        sync()
    ka = p.key_averages()
    dev = lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
    is_kernel = lambda e: e.device_type.name in ("CUDA", "PrivateUse1")      # kernel rows, not the ops that launch them
    total_dev = sum(dev(e) for e in ka if is_kernel(e)) / 1e3 / steps
    kernels = sum(e.count for e in ka if is_kernel(e)) // steps
    rows = sorted((e for e in ka if is_kernel(e)), key=dev, reverse=True)[:15]
    table = [{"op": e.key[:60], "calls": e.count // steps, "device_ms": dev(e) / 1e3 / steps} for e in rows]
    path.write_text(p.key_averages().table(sort_by="self_cuda_time_total" if DEVICE == "cuda" else "self_cpu_time_total",
                                           row_limit=40))
    return {"device_ms_per_step": total_dev, "kernels_per_step": kernels, "top": table}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="theta-200M")
    ap.add_argument("--amp", default="float16" if torch.version.hip else "bfloat16")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--ref-steps", type=int, default=20)
    ap.add_argument("--only", help="regex of variant names to run")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="random CIFAR-shaped data (timing only)")
    args = ap.parse_args()

    pipe = load_pipeline(args.backbone)
    variants = [
        ("adam", lambda p: AdamTrainer(p)),
        ("adam-graph", lambda p: AdamTrainer(p, graph=True)),
        ("latent-reference", lambda p: LatentTrainer(p, pipe, args.backbone, "reference")),
        ("latent-fast", lambda p: LatentTrainer(p, pipe, args.backbone, "fast")),
        ("latent-fast-graph", lambda p: LatentTrainer(p, pipe, args.backbone, "fast", graph=True)),
        (f"latent-fast-autocast-{args.amp}", lambda p: LatentTrainer(p, pipe, args.backbone, "fast", amp=args.amp, autocast=True)),
        (f"latent-fast-{args.amp}", lambda p: LatentTrainer(p, pipe, args.backbone, "fast", amp=args.amp)),
        (f"latent-fast-{args.amp}-graph", lambda p: LatentTrainer(p, pipe, args.backbone, "fast", amp=args.amp, graph=True)),
        (f"latent-fast-{args.amp}-compile", lambda p: LatentTrainer(p, pipe, args.backbone, "fast", amp=args.amp, compile=True)),
        (f"latent-fast-{args.amp}-compile-graph", lambda p: LatentTrainer(p, pipe, args.backbone, "fast", amp=args.amp, compile=True, graph=True)),
    ]
    if DEVICE != "cuda":
        variants = [v for v in variants if "graph" not in v[0]]
    if args.only:
        variants = [v for v in variants if re.search(args.only, v[0])]
    tag = re.sub(r"[^A-Za-z0-9]+", "-", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu").strip("-").lower()
    out = ROOT / "results" / f"step_{tag}_{args.backbone}.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    res.update({"device": device_name(), "torch": torch.__version__, "theta_commit": THETA_COMMIT,
                "backbone": args.backbone})
    res.setdefault("variants", {})
    (ROOT / "results" / "traces").mkdir(parents=True, exist_ok=True)
    for name, make in variants:
        prob = make_problem(synthetic=args.synthetic)
        tr = make(prob)
        batches = Batches(prob)
        n = args.ref_steps if "reference" in name else args.steps
        sec = time_steps(lambda: tr.step(batches.next()), n)
        row = {"ms_per_step": sec * 1e3, "steps_timed": n}
        if args.profile:
            row["profile"] = profile(tr, prob, ROOT / "results" / "traces" / f"{tag}_{args.backbone}_{name}.txt")
        name += variant_suffix()
        res["variants"][name] = row
        base = res["variants"].get("adam", {}).get("ms_per_step")
        print(f"{name:32s} {sec * 1e3:9.2f} ms/step" + (f"   {sec * 1e3 / base:6.2f}x adam" if base else ""), flush=True)
        del tr
        torch.cuda.empty_cache() if DEVICE == "cuda" else None
    out.write_text(json.dumps(res, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
