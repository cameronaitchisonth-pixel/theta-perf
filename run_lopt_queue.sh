#!/usr/bin/env bash
# The run-to-target comparison reported in README.md (RX 6700 XT settings; on NVIDIA drop the HSA/HIP variables).
set -u
cd "$(dirname "$0")"
ulimit -c 0
export HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION-10.3.0} HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES-0} PYTHONUNBUFFERED=1
SEEDS="${SEEDS:-2001 2002 2003 2004 2005}"
B="${BACKBONE:-theta-200M}"
# as shipped: Adam on the weights, the notebook's latent path, and the fp32 fast path (same arithmetic as the notebook)
.venv/bin/python run_lopt.py --backbone "$B" --seeds $SEEDS --only '^(adam|latent-reference|latent-fast)$'
# everything on: half-precision decoder, torch.compile, whole-step graph, TunableOp GEMMs (pre-tuned only)
PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED=0 \
PYTORCH_TUNABLEOP_FILENAME=results/tunableop/gfx1030_%d.csv \
  .venv/bin/python run_lopt.py --backbone "$B" --seeds $SEEDS --only 'compile-graph'
rm -f gpucore.*
