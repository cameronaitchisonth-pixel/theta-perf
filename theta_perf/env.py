"""Paths, device setup and timing helpers shared by the benchmarks."""

from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THETA_SRC = ROOT / "vendor" / "theta" / "src"
THETA_COMMIT = "7953fb4206bb00522661e397c56a4da22c9bd74d"

if Path("/steam/huggingface").is_dir():   # the original machine's model cache; elsewhere the default HF cache
    os.environ.setdefault("HF_HOME", "/steam/huggingface")
if str(THETA_SRC) not in sys.path:
    sys.path.insert(0, str(THETA_SRC))
warnings.filterwarnings("ignore", message=".*(Flash|Memory efficient|Mem Efficient|cuDNN) .*")
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")

import torch  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# cuDNN attention crashes under CUDA graph capture on an H100 (torch 2.9.1+cu130: illegal memory access on replay,
# core dump); with Flash or memory-efficient attention the same step runs. Only half precision can use it (the fp32
# paths, Theta's reference included, never do), so it is off everywhere, to keep every half-precision variant on the
# same attention kernels. Added after the RX 6700 XT and laptop runs; on ROCm this is a no-op.
torch.backends.cuda.enable_cudnn_sdp(False)


def device_name() -> str:
    if DEVICE != "cuda":
        return "cpu"
    name = torch.cuda.get_device_name(0)
    if torch.version.hip:
        arch = torch.cuda.get_device_properties(0).gcnArchName
        return f"{name} ({arch}, ROCm {torch.version.hip.split('-')[0]})"
    return f"{name} (CUDA {torch.version.cuda})"


def variant_suffix() -> str:
    """Tag results produced with PyTorch TunableOp GEMM tuning enabled."""
    return "+tunableop" if os.environ.get("PYTORCH_TUNABLEOP_ENABLED") == "1" else ""


def sync() -> None:
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def time_steps(step, n: int, warmup: int = 3) -> float:
    """Mean seconds per call of step() over n calls, synchronising only at the ends."""
    for _ in range(warmup):
        step()
    sync()
    t = time.perf_counter()
    for _ in range(n):
        step()
    sync()
    return (time.perf_counter() - t) / n


def load_pipeline(backbone: str = "theta-200M"):
    from theta import WeightSpacePipeline

    pipe = WeightSpacePipeline.from_pretrained(f"weightspacelabs/{backbone}").to(DEVICE)
    pipe.model.requires_grad_(False)
    return pipe
