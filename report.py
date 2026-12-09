"""Markdown tables from results/*.json (bench_step.py, run_lopt.py, bench_refine.py)."""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"


def step_tables():
    out = []
    for f in sorted(ROOT.glob("step_*.json")):
        r = json.loads(f.read_text())
        v = r["variants"]
        base = v.get("adam", {}).get("ms_per_step")
        out.append(f"\n**{r['backbone']}** on {r['device']}, torch {r['torch']}\n")
        out.append("| step | ms/step | × Adam step | GPU ms/step | kernels/step |")
        out.append("|---|---:|---:|---:|---:|")
        for name, row in v.items():
            p = row.get("profile", {})
            out.append(f"| {name} | {row['ms_per_step']:.2f} | {row['ms_per_step'] / base:.2f} | "
                       f"{p.get('device_ms_per_step', float('nan')):.2f} | {p.get('kernels_per_step', '')} |")
    return "\n".join(out)


def lopt_tables():
    out = []
    for f in sorted(ROOT.glob("lopt_*.json")):
        r = json.loads(f.read_text())
        by = defaultdict(list)
        for run in r["runs"].values():
            by[run["name"]].append(run)
        out.append(f"\n**{r['backbone']}** on {r['device']}\n")
        out.append("| run | seeds | steps to 66%: median (per seed) | train s: median (per seed) | ms/step | eval s | setup s |")
        out.append("|---|---:|---:|---:|---:|---:|---:|")
        for name, runs in by.items():
            runs = sorted(runs, key=lambda x: x["seed"])
            med = lambda k: statistics.median(x[k] for x in runs)
            ge = lambda x: "" if x["reached"] else "≥"
            steps = ", ".join(f"{ge(x)}{x['steps']}" for x in runs)
            secs = ", ".join(f"{ge(x)}{x['train_s']:.1f}" for x in runs)
            out.append(f"| {name} | {', '.join(str(x['seed']) for x in runs)} | {med('steps'):.0f} ({steps}) | "
                       f"{med('train_s'):.1f} ({secs}) | "
                       f"{statistics.median(x['train_s'] / x['steps'] for x in runs) * 1e3:.2f} | {med('eval_s'):.1f} | "
                       f"{med('setup_s'):.1f} |")
    return "\n".join(out)


def refine_tables():
    out = []
    for f in sorted(ROOT.glob("refine_*.json")):
        r = json.loads(f.read_text())
        out.append(f"\n**{r['backbone']}** on {r['device']}: ViT-S/CIFAR-10, {r['windows']} windows, "
                   f"{r['windows_per_batch']} per batch, {r['steps']} steps"
                   + (f"; original {r['original_acc']:.1f}%, decoded before refinement {r['decoded_baseline_acc']:.1f}%"
                      if "original_acc" in r else "") + "\n")
        out.append("| decoder | ms/step | total s | mean rel. error | top-1 | peak GB |")
        out.append("|---|---:|---:|---:|---:|---:|")
        for name, row in r["variants"].items():
            acc = f"{row['acc']:.1f}%" if "acc" in row else ""
            out.append(f"| {name} | {row['s_per_step_median'] * 1e3:.0f} | {row['total_s']:.1f} | "
                       f"{row['mean_rel_error']:.4f} | {acc} | {row['peak_mem_gb']:.1f} |")
    return "\n".join(out)


if __name__ == "__main__":
    what = sys.argv[1:] or ["step", "lopt", "refine"]
    for w in what:
        print({"step": step_tables, "lopt": lopt_tables, "refine": refine_tables}[w]())
