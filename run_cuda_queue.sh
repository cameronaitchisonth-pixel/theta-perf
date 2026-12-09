#!/usr/bin/env bash
# The NVIDIA measurements in README.md (laptop by hand, H100 via cloud/pod_bench.sh): the same scripts as the RX 6700 XT run, in bf16 (the CUDA default),
# without the ROCm variables. Adds graphed Adam to the run-to-target comparison: on CUDA, graph capture makes the Adam
# step itself much cheaper, so comparing against plain Adam alone would flatter latent optimisation.
#
#   CPUS=0-7 ./run_cuda_queue.sh 2>&1 | tee results/log_cuda_queue.txt
#
# CPUS pins every run to those cores (taskset). On a hybrid Intel CPU, pin to the P-cores (0-7 on a Core Ultra 9 285HX):
# Theta's notebook path does real work on the CPU each step, and with PyTorch's default of one thread per core, its
# parallel CPU ops wait on the E-cores. Unpinned, that step measured 51-64 ms here; pinned (or with 8 threads), 17.5 ms.
# The optimised path does not depend on it (3.9 ms either way).
#
# WPB: refinement windows per batch, one run per value. The default 2 is what fits in the laptop's 8 GB (the notebook
# uses 8); cloud/pod_bench.sh sets "8 2" on an H100, so the notebook's setting and the laptop comparison both run.
set -u
cd "$(dirname "$0")"
ulimit -c 0
export PYTHONUNBUFFERED=1
SEEDS="${SEEDS:-2001 2002 2003 2004 2005}"
WPB="${WPB:-2}"
PY="${CPUS:+taskset -c $CPUS }.venv/bin/python"
TUNE="results/tunableop/$(.venv/bin/python -c 'import torch; p = torch.cuda.get_device_properties(0); print(f"sm{p.major}{p.minor}")' 2>/dev/null)_%d.csv"

state() {   # power and clocks matter on a laptop: log them at every phase boundary
  echo "-- $(date -Is) AC=$(cat /sys/class/power_supply/AC/online 2>/dev/null || echo ?)" \
       "profile=$(powerprofilesctl get 2>/dev/null || echo ?) cpus=${CPUS:-all} threads=${OMP_NUM_THREADS:-default}" \
       "gpu[W,limit W,SM MHz,C]=$(nvidia-smi --query-gpu=power.draw,power.limit,clocks.sm,temperature.gpu \
                                   --format=csv,noheader,nounits 2>/dev/null | head -1 || echo ?)"
}

state; echo "== step, theta-200M (with profile)"
${PY} bench_step.py --backbone theta-200M --synthetic --profile
state; echo "== step, theta-1B"
${PY} bench_step.py --backbone theta-1B --synthetic
state; echo "== GEMM throughput at 126 tokens"
${PY} bench_gemm.py --tokens 126 --d-model 1024
${PY} bench_gemm.py --tokens 126 --d-model 1536
state; echo "== TunableOp: tune the decoder's bf16 GEMM shapes, then use only those"
PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_FILENAME="$TUNE" ${PY} bench_gemm.py --tokens 126 --d-model 1024 --dtypes bfloat16
PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME="$TUNE" \
  ${PY} bench_step.py --backbone theta-200M --synthetic --only 'bfloat16-(compile-)?graph$'
state; echo "== run to 66%, theta-200M"
${PY} run_lopt.py --backbone theta-200M --seeds $SEEDS \
  --only '^(adam|adam-graph|latent-reference|latent-fast|latent-fast-bfloat16-compile-graph)$'
for w in $WPB; do
  state; echo "== refinement, $w windows per batch"
  ${PY} bench_refine.py --windows-per-batch "$w" --accuracy
done
state; echo "== done"
