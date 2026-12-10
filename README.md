# theta-perf: Theta's latent-optimisation step on an H100, 4.5× faster in fp32 and 12.5× in bf16

[Theta](https://weightspacelabs.ai/theta/) (Weight Space Labs, 2026-12-08) can train a network by running Adam on
its latents instead of its weights, and on the CIFAR-10 CNN that takes 2.8× fewer steps than Adam on the weights.
The write-up compares steps, not time ("Steps, not time: a latent step costs 4–6× an Adam step with Theta-200M,
10–15× with the 1B, and about 40× with the 3B"). This repo measures the step in wall-clock time, finds where the
time goes, and makes it cheaper: 4.5× at Theta's fp32 numerics, 12.5× with the decoder's matmuls in bf16. Theta's
code is used unmodified; everything here is in `theta_perf/`.

## Summary

On one H100 SXM, Theta-200M, the notebook's experiments (`notebooks/train.ipynb`, `notebooks/refine.ipynb`):

| | Theta's notebook path | this repo | |
|---|---:|---:|---:|
| latent-optimisation step, Theta-200M, fp32 (Theta's numerics) | 17.69 ms | **3.93 ms** | 4.5× |
| latent-optimisation step, Theta-200M, bf16 | 17.69 ms | **1.41 ms** | 12.5× |
| latent-optimisation step, Theta-1B, bf16 | 21.84 ms | **2.74 ms** | 8.0× |
| time to 66% CIFAR-10 accuracy, bf16 (median of 5 seeds) | 43.6 s | **4.2 s** | 10.4× |
| steps to 66%, bf16 (median of 5 seeds) | 2,810 | 2,970 | unchanged |
| refinement step, bf16 (8 windows per batch, as in the notebook) | 280 ms | **52 ms** | 5.4× |
| ViT top-1 after refinement | 58.7% | 58.7% | identical |

- **Most of the notebook's step is host work.** Of its 17.7 ms, 4.3 ms is GPU time. The rest is the round trip
  through the CPU to turn tokens into weights, recomputing conditioning that never changes, and launching
  ~820 kernels one at a time. The optimised step is 1.3 ms of GPU time in 1.41 ms.
- **In wall time, latent optimisation now beats plain Adam on the weights** (4.2 s against 11.4 s) and is within
  1.2× of Adam captured as a CUDA graph (3.5 s). With the notebook path it takes 12× as long as the latter.
- **fp32 keeps Theta's numerics; bf16 gives most of the rest.** The device-side fp32 decoder matches Theta's
  decoder to 1e-4 relative and, with the step captured as a CUDA graph, takes 3.93 ms (4.5×). The bf16 path
  rounds the decoder's matmuls: its weights are cast to bf16 once, while the residual stream, norms and
  modulations stay in fp32. Measured against fp32, its error is below that of running the same decoder under
  `torch.autocast` (on the H100, 0.8% of max|out| at most against 1.8%). Its step counts to 66% are within the
  notebook path's own run-to-run variation, and ViT accuracy after refinement is unchanged. The equivalence
  tests pass on the H100, an RTX PRO 2000 Blackwell laptop GPU and an RX 6700 XT, and the notebook path's
  median of 2,810 steps matches the 2,822 Theta reports for this experiment.

Measured 2026-12-09 on an NVIDIA H100 80GB HBM3 (SXM, 700 W limit, driver 595.112.07) rented on Runpod,
torch 2.9.1+cu130, bf16, 17 vCPUs of a 2× Xeon Platinum 8468 host, Theta at commit `7953fb4`. The GPU held its
1,980 MHz clock throughout (`results/gpu_nvidia-h100-80gb-hbm3.csv`); machine details in
`results/machine_nvidia-h100-80gb-hbm3.txt`, full log in `results/log_pod_nvidia-h100-80gb-hbm3.txt`.
The same scripts also ran on two smaller GPUs: see [Other GPUs](#other-gpus).

## Results on the H100

### One latent-optimisation step

`bench_step.py`: the notebook's SmallCNN, batch 128, one window of 126 weight tokens, steps run back to back
with one synchronise at the end, evaluation excluded. GPU ms and kernels per step from the PyTorch profiler.

| step | Theta-200M ms | × Adam | GPU ms | kernels | Theta-1B ms | × Adam |
|---|---:|---:|---:|---:|---:|---:|
| Adam on the weights | 1.22 | 1.00 | | | 1.22 | 1.00 |
| Adam on the weights, CUDA graph | 0.41 | 0.34 | 0.38 | 90 | 0.41 | 0.33 |
| latent, Theta's notebook path | 17.69 | 14.5 | 4.26 | 819 | 21.84 | 17.8 |
| latent, device-side decode, fp32 | 11.69 | 9.55 | 3.89 | 741 | 15.76 | 12.9 |
| … + whole step as one CUDA graph | 3.93 | 3.21 | 3.71 | 752 | 10.31 | 8.42 |
| latent, device-side, bf16 weights cast once | 13.04 | 10.7 | 2.43 | 777 | 17.47 | 14.3 |
| … + CUDA graph | 2.46 | 2.01 | 2.20 | 788 | 4.86 | 3.97 |
| … + `torch.compile` + CUDA graph | **1.41** | **1.15** | **1.30** | 349 | **2.74** | **2.24** |

Also measured: bf16 under `torch.autocast` instead of weights cast once, 13.38 / 18.37 ms; `torch.compile`
without the graph, 7.27 / 8.39 ms; TunableOp GEMM selection, no change (2.44 and 1.41 ms).
All variants: `results/step_nvidia-h100-80gb-hbm3_*.json`.

Graph capture is the biggest single change here: the H100 finishes the decoder's GEMMs faster than the host can
launch them. Theta's write-up does not say how its 4–6× and 10–15× per-step figures were measured; on this
machine the notebook path costs 14.5× a plain PyTorch Adam step (200M) and 17.8× (1B).

### Run to the 66% target

`run_lopt.py`: the notebook's experiment end to end on CIFAR-10 (latent lr 0.03, shell constraint for the first
1,500 steps, Adam lr 0.003, batch 128, test accuracy every 10 steps, 10,000-step cap), Theta-200M, seeds
2001–2005.

| run | steps to 66%: median (per seed) | training s: median (per seed) | ms/step | eval s |
|---|---:|---:|---:|---:|
| Adam on the weights | 8,330 (8,330, 9,290, 8,570, 7,570, 6,680) | 11.4 (11.4, 12.0, 11.5, 10.0, 8.6) | 1.32 | 3.2 |
| Adam on the weights, CUDA graph | 8,280 (8,280, ≥10,000, ≥10,000, 7,450, 7,010) | 3.5 (3.5, ≥4.2, ≥4.2, 3.1, 2.9) | 0.42 | 3.1 |
| latent, Theta's notebook path | 2,810 (2,790, 2,810, 3,100, 3,170, 2,400) | 43.6 (42.2, 43.6, 48.2, 47.5, 36.5) | 15.2 | 10.4 |
| latent, device-side fp32 | 2,710 (2,710, 2,560, 3,590, 3,510, 2,690) | 27.6 (26.5, 27.0, 37.2, 35.9, 27.6) | 10.3 | 1.9 |
| latent, bf16 + compile + CUDA graph | 2,970 (2,970, 2,560, 3,680, 3,250, 2,400) | **4.2** (4.2, 3.5, 5.2, 4.6, 3.4) | 1.41 | 1.7 |

- **Adam's two misses are near-misses.** With the graph, Adam peaked at 65.98% and 65.91% on seeds 2002 and
  2003. 66% sits on Adam's plateau (8,000–10,000 steps), where rounding differences decide whether the target
  is reached before the cap; the graphed and plain runs track each other within about a point at every
  checkpoint. The fairest fast-Adam figure is plain Adam's steps at the graphed step cost: 8,330 × 0.42 ms ≈ 3.5 s.
- **Step counts.** The notebook path is not bitwise deterministic: on the RX 6700 XT, seed 2001 took 2,860 and
  then 3,240 steps in two identical runs, while Adam repeats exactly. Per-seed differences between the
  implementations are within that.
- **Setup is not in the training column.** Compiling and capturing took 9.8 s on the first seed and 0.0–0.1 s
  after that (the compiled code is reused within the process).
- **Evaluation is not in the training column either.** The notebook decodes the latents once per 2,000-image
  test chunk; the optimised evaluation decodes once per evaluation (10.4 s → 1.7 s per run).

### Latent refinement (`notebooks/refine.ipynb`)

`bench_refine.py`: the notebook's ViT-S/CIFAR-10 (50 windows of 2,048 tokens), 10 Adam steps per window, lr 0.05.

| decoder | 8 windows per batch: ms/step | total s | peak GB | 2 per batch: ms/step | mean masked rel. error | ViT top-1 after |
|---|---:|---:|---:|---:|---:|---:|
| Theta's notebook path | 280 | 18.6 | 11.6 | 73 | 0.2457 | 58.7% |
| device-side, fp32 | 256 | 16.7 | 7.7 | 65 | 0.2457 | 58.7% |
| device-side, bf16 under autocast | 52 | 3.6 | 6.2 | 14 | 0.2456 | 58.7% |
| device-side, bf16 weights cast once | **52** | **3.5** | 6.2 | 14 | 0.2456 | 58.7% |

The ViT is 85.1% before encoding and 39.6% decoded without refinement; Theta's README gives 85.1%, 39.2% and
60.9% after refinement for the same network and backbone. Refinement works on thousands of tokens per step, so
it is compute-bound: the gain is bf16 with flash attention, and casting the weights once barely matters here.

## Other GPUs

The same scripts, before the H100 run:

| GPU | dtype | notebook step | optimised step | | time to 66%: notebook → optimised | plain Adam |
|---|---|---:|---:|---:|---:|---:|
| H100 SXM 80 GB | bf16 | 17.69 ms | 1.41 ms | 12.5× | 43.6 → 4.2 s | 11.4 s |
| RTX PRO 2000 Blackwell (laptop, 8 GB) | bf16 | 16.69 ms | 3.95 ms | 4.2× | 60.4 → 13.3 s | 11.7 s |
| Radeon RX 6700 XT (RDNA2, 12 GB, ROCm) | fp16 | 23.28 ms | 10.98 ms | 2.1× | 73.5 → 34.6 s | 28.0 s |

- **Laptop:** run pinned to the P-cores (`CPUS=0-7`): the notebook path does real CPU work every step and, with
  one PyTorch thread per core, waited on the E-cores (51–64 ms per step unpinned). The charger could not keep up
  with the load, so the GPU may have been power-limited; the refinement variants after the reference ran on
  battery. Refinement used 2 windows per batch (8 does not fit in 8 GB). Log: `results/log_cuda_queue.txt`.
- **RX 6700 XT:** no tensor cores and only the math attention path. rocBLAS's default fp16 kernel for the MLP
  down-projection at 126 tokens ran at 2.0 TFLOPS; PyTorch TunableOp picked one 4.1× faster, which was the
  largest gain on that card (step ladder in `results/step_amd-radeon-graphics_theta-200M.json`). Tune only the
  decoder's shapes (`bench_gemm.py`) and run with `PYTORCH_TUNABLEOP_TUNING=0`: tuning every shape in the step
  crashed the GPU on this card.
- Both ran before cuDNN attention was disabled (below). On ROCm that setting does nothing; on the laptop the
  eager bf16 variants may have used cuDNN attention.

## What changed

All changes are in `theta_perf/fastdecode.py` and `theta_perf/lopt.py`.

1. **Detokenisation on the device.** The notebook's `decode(z)` copies the decoded tokens to the CPU, rebuilds
   the token layout by re-tokenising the reference state dict, runs per-tensor argsorts, deep-copies the state
   dict, and copies every tensor back to the GPU, inside autograd, every step. `build_index` runs Theta's own
   detokeniser once on token *indices*, which yields a gather index; decoding is then one `take` on the device.
   Same layout by construction (`test_index_is_the_detokenizer_bitwise`).
2. **Constant conditioning cached.** The description signal, LAPE vectors and positions do not change between
   steps, so the AdaLN modulations of every block and the position term are computed once, as one row per
   window rather than one per token.
3. **Half-precision weights cast once.** `torch.autocast` re-casts every weight on every call, because its cast
   cache only holds tensors that require grad and Theta's weights are frozen: for the 200M decoder (111M
   parameters) that is about 450 MB read and 220 MB written per step. The half path keeps one bf16/fp16 copy;
   the residual stream, norms and modulations stay in fp32.
4. **`torch.compile`** of the decoder fuses the LayerNorm/modulation/gate/residual chains around the GEMMs
   (819 kernels per step → 349 on the H100).
5. **Whole-step graph capture.** Decode, CNN forward, backward and the Adam update replay as one CUDA graph
   (capturable Adam). Trainable state and optimizer moments are restored after the warm-up, so the run starts
   where the notebook's does.
6. **GEMM selection (ROCm only).** TunableOp for the one slow rocBLAS shape; no effect on NVIDIA.

## Found along the way

- **cuDNN attention under CUDA graph capture crashes on the H100** (torch 2.9.1+cu130): the graphed bf16 step
  dies with an illegal memory access, then a core dump. It runs with flash or memory-efficient attention, so
  `theta_perf/env.py` disables the cuDNN SDPA backend. Theta's fp32 notebook path never uses it.
- **Autocast does not cache casts of frozen weights** (item 3 above). This applies to any frozen-backbone use
  of Theta under `torch.autocast`, including the notebooks.
- **The notebook path is not bitwise deterministic**, so step counts vary between identical runs (above).
- **In a container, PyTorch can oversubscribe the CPU.** The pod showed 160 cores to `nproc` but had a quota of
  17; one thread per visible core would slow the notebook path's CPU work. `cloud/pod_bench.sh` sets
  `OMP_NUM_THREADS` from the quota.

## Correctness

`tests/test_equivalence.py`, run on the GPU against the released Theta-200M (6 tests, passing on all three GPUs):

- decoded tokens and latent gradients of the device-side fp32 decoder match Theta's decoder to 1e-4 relative,
  for the CNN and for a two-window ResNet-18 prefix with padding;
- the gather reproduces Theta's `to_state_dict` bitwise for a full ResNet-18 (22 windows);
- the bf16 and fp16 decoders with weights cast once are no less accurate than `torch.autocast`, both measured
  against fp32, for outputs and latent gradients. In bf16 on the H100: max output error 0.8% of max|out| (mean
  0.10%) against autocast's 1.8% (0.33%);
- the compiled half-precision decoder matches the eager one to rounding.

The run-to-target and refinement tables are the end-to-end checks: same experiments and seeds, step counts and
accuracy compared.

## Reproduce

```bash
python -m venv .venv
.venv/bin/pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130  # or cu128 / rocm6.4
.venv/bin/pip install -r requirements.txt
git clone https://github.com/weightspacelabs/theta vendor/theta && git -C vendor/theta checkout 7953fb4

.venv/bin/python -m pytest -q tests      # equivalence on the GPU
./run_cuda_queue.sh                      # NVIDIA: every table above (CPUS=0-7 pins a hybrid Intel CPU's P-cores)
.venv/bin/python report.py               # markdown tables from results/
```

On a rented GPU box (any Linux machine with an NVIDIA GPU and sshd; `cloud/pod_bench.sh` installs everything,
records the machine, runs the tests and then the queue with refinement at 8 and 2 windows per batch):

```bash
cloud/remote.sh push   root@HOST PORT    # copy this working tree over ssh
cloud/remote.sh start  root@HOST PORT    # run detached
cloud/remote.sh status root@HOST PORT
cloud/remote.sh fetch  root@HOST PORT    # results into pod-results/
```

ROCm on an RX 6700 XT: `export HSA_OVERRIDE_GFX_VERSION=10.3.0 HIP_VISIBLE_DEVICES=0`, then
`BACKBONE=theta-200M ./run_lopt_queue.sh` and the individual scripts (`bench_step.py`, `bench_gemm.py`,
`bench_refine.py`).

Theta's code and weights are MIT-licensed (Weight Space Labs).
