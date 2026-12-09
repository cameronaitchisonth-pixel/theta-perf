#!/usr/bin/env bash
# Cloud run, on the GPU box: set up from scratch, record the machine, check equivalence on this GPU, then run the
# same measurement queue as the laptop (run_cuda_queue.sh). Written for a Runpod H100 SXM pod (PyTorch image, files
# under /workspace); it needs only Linux, an NVIDIA GPU, python3 >= 3.10 with venv, git and curl.
#
# Started detached by `cloud/remote.sh start`, or by hand from the repo root:
#   nohup ./cloud/pod_bench.sh >/dev/null 2>&1 &
#
# Output, all under results/:
#   log_pod_<gpu>.txt    everything this script and the benchmarks print
#   machine_<gpu>.txt    GPU, driver, power limit, CPU, CPU quota, thread count, package versions, source revision
#   gpu_<gpu>.csv        power, SM clock, temperature and utilisation every 5 s, to show whether the GPU throttled
#   .pod_status          running: <phase> | done | failed: <phase>
#   plus the usual step_/gemm_/lopt_/refine_ JSONs, named by device.
#
# Env: WPB (refinement windows per batch, default "8 2": the notebook's 8, then 2 to compare with the laptop and the
# RX 6700 XT), SEEDS (default 2001-2005), OMP_NUM_THREADS (default: the container's CPU quota, see below).
set -Eeuo pipefail
cd "$(dirname "$0")/.."
ulimit -c 0
export PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p results

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
TAG=$(echo "$GPU" | tr -cs 'A-Za-z0-9' '-' | tr 'A-Z' 'a-z' | sed 's/^-//; s/-$//')
LOG=results/log_pod_$TAG.txt
STATUS=results/.pod_status
exec >>"$LOG" 2>&1

phase=start
phase() { phase=$1; echo "running: $phase" >"$STATUS"; printf '\n== %s %s\n' "$(date -Is)" "$phase"; }
trap 'echo "failed: $phase (exit $?)" >"$STATUS"; echo "!! failed in phase: $phase"' ERR

# Runpod's /workspace is the pod's volume disk; keep the model cache there rather than on the container disk.
[ -d /workspace ] && export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"

# Theta's notebook path does real CPU work every step. A container usually sees all of the host's cores (nproc) but
# may only run on a CPU quota's worth of them (cgroup cpu.max); one PyTorch thread per visible core then
# oversubscribes the quota and slows that path, which would inflate the speedup. So use one thread per CPU of quota.
n=$(nproc)
q=$(awk '$1 != "max" { print int(($1 + $2 - 1) / $2) }' /sys/fs/cgroup/cpu.max 2>/dev/null || true)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(( q > 0 && q < n ? q : n ))}"

phase "python environment"
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
CU=cu128; [ "${DRIVER%%.*}" -ge 580 ] && CU=cu130    # torch's CUDA 13.0 build needs driver >= 580
echo "GPU: $GPU, driver $DRIVER -> torch 2.9.1+$CU; nproc=$n, cpu quota=${q:-none}, OMP_NUM_THREADS=$OMP_NUM_THREADS"
if [ ! -x .venv/bin/pip ]; then   # some images ship python3 without ensurepip
  rm -rf .venv
  python3 -m venv .venv || { rm -rf .venv; apt-get update -qq && apt-get install -y -qq python3-venv && python3 -m venv .venv; }
fi
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q torch==2.9.1 torchvision==0.24.1 --index-url "https://download.pytorch.org/whl/$CU"
.venv/bin/pip install -q -r requirements.txt

phase "theta source"
THETA=$(sed -n 's/^THETA_COMMIT = "\(.*\)"$/\1/p' theta_perf/env.py)
[ -d vendor/theta/.git ] || git clone -q https://github.com/weightspacelabs/theta vendor/theta
git -C vendor/theta checkout -q "$THETA"
[ "$(git -C vendor/theta rev-parse HEAD)" = "$THETA" ]

phase "downloads (CIFAR-10, Theta-200M, Theta-1B, ViT-S)"
.venv/bin/python - <<'EOF'
import torchvision
from theta_perf.env import load_pipeline
from bench_refine import load_vit
for train in (True, False):
    torchvision.datasets.CIFAR10("data", train=train, download=True)   # torchvision checks the archive's md5
for backbone in ("theta-200M", "theta-1B"):
    load_pipeline(backbone)   # downloads exactly the files the benchmarks load
load_vit()
print("downloads ok")
EOF

phase "machine record"
{
  echo "date: $(date -Is)"
  echo "source: $(cat SOURCE_REV 2>/dev/null || echo unknown), theta: $THETA"
  env | grep -E '^RUNPOD_(POD_ID|DC_ID|GPU_COUNT|CPU_COUNT|POD_HOSTNAME)=' || true
  nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,power.max_limit,clocks.max.sm,clocks.max.mem,pcie.link.gen.max \
    --format=csv
  lscpu | grep -E '^(Model name|CPU\(s\)|Thread\(s\) per core|Socket\(s\)|NUMA node\(s\))'
  echo "nproc: $n, cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo n/a), OMP_NUM_THREADS: $OMP_NUM_THREADS"
  free -g | sed -n 1,2p
  .venv/bin/python -c 'import sys, torch; print("python", sys.version.split()[0], "| torch", torch.__version__,
    "| cuda", torch.version.cuda, "| cudnn", torch.backends.cudnn.version()); print(torch.cuda.get_device_properties(0))'
  .venv/bin/pip freeze
} >"results/machine_$TAG.txt"
sed -n 1,20p "results/machine_$TAG.txt"

nvidia-smi --query-gpu=timestamp,power.draw,power.limit,clocks.sm,temperature.gpu,utilization.gpu \
  --format=csv -l 5 >"results/gpu_$TAG.csv" &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT

phase "equivalence tests"
.venv/bin/python -m pytest -q tests

phase "measurement queue"
WPB="${WPB:-8 2}" ./run_cuda_queue.sh

echo done >"$STATUS"
printf '\n== %s done\n' "$(date -Is)"
