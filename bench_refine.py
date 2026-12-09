"""Latent refinement (notebooks/refine.ipynb): wall time and quality, reference vs fast decoder vs autocast.

    python bench_refine.py --backbone theta-200M --windows-per-batch 2 [--accuracy]

Refines every window of the notebook's ViT-S/CIFAR-10 for --steps Adam steps (lr 0.05), --windows-per-batch
windows at a time, exactly as the notebook does, and reports seconds per step, total seconds, the final mean
masked relative error, and (with --accuracy) CIFAR-10 test accuracy of the network decoded from the latents.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import time

import torch

from theta_perf.env import DEVICE, ROOT, THETA_COMMIT, device_name, variant_suffix, load_pipeline, sync
from theta_perf.fastdecode import LatentDecoder

LR = 0.05


def load_vit():
    import timm
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    vit = timm.create_model("vit_small_patch16_224", img_size=32, patch_size=4, num_classes=10)
    vit.load_state_dict(load_file(hf_hub_download("weightspacelabs/eval-zoo-vit-cifar10",
                                                  "models/model_00/epoch_100.safetensors", repo_type="dataset")))
    return vit


@torch.inference_mode()
def accuracy(network):
    import torchvision
    from torch.utils.data import DataLoader

    ds = torchvision.datasets.CIFAR10(str(ROOT / "data"), train=False, download=True, transform=torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))]))
    network = network.to(DEVICE).eval()
    correct = 0
    for images, labels in DataLoader(ds, batch_size=256, num_workers=2):
        correct += (network(images.to(DEVICE)).argmax(1) == labels.to(DEVICE)).sum().item()
    return 100 * correct / len(ds)


def refine(pipe, encoded, windows, wpb, steps, impl, amp=None, autocast=False):
    """Returns (refined latents, seconds per step, total seconds, final per-window errors)."""
    model = pipe.model
    refined, errs, step_s = [], [], []
    sync()
    t0 = time.perf_counter()
    for start in range(0, len(windows), wpb):
        batch = windows[start:start + wpb]
        tokens = torch.stack([w.tokens for w in batch]).float()
        mask = torch.stack([w.mask for w in batch])
        z = torch.stack([l.float() for l in encoded.latents[start:start + wpb]]).to(DEVICE).requires_grad_()
        opt = torch.optim.Adam([z], lr=LR)
        if impl == "reference":
            positions = torch.stack([w.pos for w in batch])
            signals = {n: torch.stack([w.signals[n] for w in batch]) for n in batch[0].signals}

            def decode(z):
                return model.decode(z, positions, signals=signals)        # -> CPU, as in the notebook
        else:
            tokens, mask = tokens.to(DEVICE), mask.to(DEVICE)
            dec = LatentDecoder(model, batch, None, pipe.tokenizer, DEVICE,
                                compute_dtype=getattr(torch, amp) if amp and not autocast else None)

            def decode(z):
                if amp and not autocast:
                    return dec.tokens(z).float()
                if amp:
                    with torch.autocast(DEVICE, dtype=getattr(torch, amp)):
                        return dec.tokens(z).float()
                return dec.tokens(z)
        denom = ((tokens ** 2) * mask).sum((1, 2))
        for _ in range(steps):
            sync()
            ts = time.perf_counter()
            errors = ((decode(z) - tokens) ** 2 * mask).sum((1, 2)) / denom
            opt.zero_grad()
            errors.sum().backward()
            opt.step()
            sync()
            step_s.append(time.perf_counter() - ts)
        with torch.no_grad():
            errs.append((((decode(z) - tokens) ** 2 * mask).sum((1, 2)) / denom).float().cpu())
        refined.extend(z.detach().cpu().unbind(0))
    sync()
    total = time.perf_counter() - t0
    step_s = sorted(step_s)
    return refined, step_s[len(step_s) // 2], total, torch.cat(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="theta-200M")
    ap.add_argument("--windows-per-batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--amp", default="float16" if torch.version.hip else "bfloat16")
    ap.add_argument("--only", help="regex of variants")
    ap.add_argument("--accuracy", action="store_true")
    args = ap.parse_args()

    from theta import EncodedModel

    pipe = load_pipeline(args.backbone)
    vit = load_vit()
    encoded = pipe.encode(vit, batch_size=args.windows_per_batch)
    windows = pipe.prepare_state(encoded.state_dict)
    print(f"{len(windows)} windows of {windows[0].tokens.shape[0]} tokens", flush=True)
    tag = re.sub(r"[^A-Za-z0-9]+", "-", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu").strip("-").lower()
    out = ROOT / "results" / f"refine_{tag}_{args.backbone}_w{args.windows_per_batch}.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    res.update({"device": device_name(), "torch": torch.__version__, "theta_commit": THETA_COMMIT,
                "backbone": args.backbone, "windows": len(windows), "windows_per_batch": args.windows_per_batch,
                "steps": args.steps})
    res.setdefault("variants", {})
    if args.accuracy and "decoded_baseline_acc" not in res:
        rec = copy.deepcopy(vit)
        res["original_acc"] = accuracy(vit)
        rec.load_state_dict(pipe.decode(encoded, batch_size=args.windows_per_batch).state_dict)
        res["decoded_baseline_acc"] = accuracy(rec)
        print(f"original {res['original_acc']:.1f}%  decoded {res['decoded_baseline_acc']:.1f}%", flush=True)
    variants = [("reference", "reference", None, False), ("fast", "fast", None, False),
                (f"fast-autocast-{args.amp}", "fast", args.amp, True), (f"fast-{args.amp}", "fast", args.amp, False)]
    if args.only:
        variants = [v for v in variants if re.search(args.only, v[0])]
    for name, impl, amp, ac in variants:
        torch.cuda.reset_peak_memory_stats() if DEVICE == "cuda" else None
        lat, step, total, errs = refine(pipe, encoded, windows, args.windows_per_batch, args.steps, impl, amp, ac)
        row = {"s_per_step_median": step, "total_s": total, "mean_rel_error": errs.mean().item(),
               "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE == "cuda" else None}
        if args.accuracy:
            rec = copy.deepcopy(vit)
            rec.load_state_dict(pipe.decode(EncodedModel(latents=lat, state_dict=encoded.state_dict),
                                            batch_size=args.windows_per_batch).state_dict)
            row["acc"] = accuracy(rec)
        name += variant_suffix()
        res["variants"][name] = row
        print(f"{name:16s} {step * 1e3:8.1f} ms/step  total {total:7.1f} s  err {row['mean_rel_error']:.4f}"
              + (f"  acc {row['acc']:.1f}%" if "acc" in row else "") + f"  peak {row['peak_mem_gb']:.1f} GB", flush=True)
        out.write_text(json.dumps(res, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
