# theta-perf: cheaper latent steps for Theta

[Theta](https://weightspacelabs.ai/theta/) (Weight Space Labs, 2026-12-08) can train a network by running Adam on
its latents instead of its weights. On their CIFAR-10 CNN that takes fewer steps than Adam on the weights, but
the write-up notes that a latent step costs "4–6× an Adam step with Theta-200M, 10–15× with the 1B, and about
40× with the 3B", and that the comparison counts steps, not time. This repo measures the step in wall-clock
time, finds where it goes, and makes it cheaper without changing what is computed.

## Summary

- **Theta's notebook path costs about what they report.** A latent step costs 6.7× an Adam step with
  Theta-200M and 21.5× with the 1B here, against the 4–6× and 10–15× Theta reports on H100. To reach 66% test accuracy, latent
  optimisation takes 2.6× fewer steps than Adam on the weights, but 2.6× *more* wall time (median over 5 seeds).
- **The same computation is 2.1× (200M) and 2.5× (1B) cheaper per step.** The main changes are
  detokenising on the device instead of through the CPU, caching the conditioning, keeping fp16 weights instead
  of autocasting frozen weights every step, `torch.compile`, TunableOp GEMMs and whole-step graph capture.
  Step counts are unchanged: medians of 3,130 steps for Theta's path and 3,130 for the optimised one.
- **Not yet faster than Adam on this card.** The median time to 66% drops from 73.5 s to 34.6 s, against 28.0 s
  for Adam. With 2.6× fewer steps, break-even needs a latent step under 2.6× an Adam step; it is 3.2× here.
  On an H100 the balance should be different, and I have not measured it there.

Measured 2026-12-09 on an AMD Radeon RX 6700 XT (RDNA2, gfx1031 run as gfx1030, 12 GB, ROCm 6.4,
torch 2.9.1), Theta at commit `7953fb4`. **This is not Theta's hardware** (8× H100); see
[What carries over to an H100](#what-carries-over-to-an-h100). Every script runs unchanged on CUDA.

## Results

### One training step of the notebook's latent-optimisation experiment

`bench_step.py`: `notebooks/train.ipynb`'s SmallCNN, batch 128, one window of 126 weight tokens.
Steps run back to back with one synchronise at the end, evaluation excluded.

| step | Theta-200M ms | × Adam | Theta-1B ms | × Adam |
|---|---:|---:|---:|---:|
| Adam on the weights | 3.47 | 1.00 | 3.47 | 1.00 |
| latent, Theta's notebook path | 23.28 | 6.71 | 74.75 | 21.5 |
| + device-side decode (fp32) | 20.02 | 5.77 | 69.54 | 20.0 |
| + fp16 decoder, weights cast once | 20.48 | 5.90 | 59.26 | 17.1 |
| + `torch.compile` | 16.50 | 4.75 | 48.67 | 14.0 |
| + TunableOp GEMMs | 11.30 | 3.25 | 30.53 | 8.80 |
| + whole step as one HIP graph | **10.98** | **3.16** | **29.47** | **8.49** |

Each row adds to the one above. Same order with fp32 kept: device-side decode + TunableOp + graph is
16.45 ms (200M). Full grid, including autocast and the unstacked variants: `results/step_*.json`.

The notebook path measures 6.7× an Adam step here, close to the 4–6× Theta reports for the 200M on H100.
The optimised step is 2.1× (200M) and 2.5× (1B) faster. fp16 on its own does not help on this card:
rocBLAS's default fp16 kernels at 126 tokens are no faster than fp32 until TunableOp picks better ones.

### Run to the 66% target

`run_lopt_queue.sh`: the notebook's experiment end to end on real CIFAR-10 (latent lr 0.03, shell constraint for
the first 1,500 steps, Adam lr 0.003, test accuracy every 10 steps, 10,000-step cap), Theta-200M,
seeds 2001–2005.

| run | steps to 66%: median (per seed) | training s: median (per seed) | ms/step | eval s |
|---|---:|---:|---:|---:|
| Adam on the weights | 8,150 (7,180, ≥10,000, 8,240, 8,150, 6,870) | 28.0 (24.9, ≥34.3, 28.3, 28.0, 23.6) | 3.43 | 9.3 |
| latent, Theta's notebook path | 3,130 (2,860, 3,290, 3,820, 3,130, 2,840) | 73.5 (67.1, 77.0, 89.7, 73.5, 66.7) | 23.5 | 22.8 |
| latent, device-side fp32 | 3,120 (3,300, 3,120, 2,930, 3,170, 2,690) | 62.6 (66.2, 62.6, 58.8, 63.6, 54.0) | 20.1 | 6.5 |
| latent, all optimisations | 3,130 (3,360, 3,120, 3,310, 3,130, 2,670) | **34.6** (37.1, 34.4, 36.5, 34.6, 29.5) | 11.0 | 4.8 |

- Latent optimisation needs 2.6× fewer steps than Adam here. Theta reports 2.8× with the shell constraint
  (median of 10 seeds).
- In wall time the optimised path is 1.24× slower than Adam (median). It wins only on seed 2002, where Adam
  does not reach 66% within the cap.
- **The optimisations do not change convergence.** Per-seed step counts differ by up to ±15% between
  implementations. Theta's own path differs by as much between two identical runs (seed 2001: 2,860 then
  3,240 steps; seed 2003: 3,820 then 3,270), while Adam on the weights repeats exactly. Theta's path is not
  bitwise deterministic on this GPU; I did not isolate which kernel is responsible. A repeat of the
  optimised path on seed 2001 gave 3,300 steps (first run 3,360). Repeats: `results/log_lopt_rerun.txt`.
- Evaluation is not in the training column. The notebook decodes the latents once per 2,000-image test
  chunk, five times per evaluation. Decoding once per evaluation cuts it from 22.8 s to 4.8 s.
- The Adam rows use no TunableOp; enabling it does not change the Adam step (3.47 vs 3.49 ms). Inductor's
  compile cache was warm from the step benchmarks, so setup time (≤2.8 s) excludes a cold compile.

### Latent refinement (`notebooks/refine.ipynb`)

`bench_refine.py`: the notebook's ViT-S/CIFAR-10 (50 windows of 2,048 tokens), 10 Adam steps per window,
2 windows per batch (8 does not fit in 12 GB with math attention).

| decoder | ms/step | total s | mean masked rel. error | ViT top-1 after refinement |
|---|---:|---:|---:|---:|
| Theta's notebook path | 462 | 121.0 | 0.2457 | 58.8% |
| device-side, fp32 | 441 | 115.5 | 0.2457 | |
| device-side, fp16 | 378 | 99.2 | 0.2459 | 59.0% |

The ViT is 85.1% before encoding and 39.6% decoded without refinement. Theta's README gives 85.1%, 39.2%
and 60.9% after refinement for the same network and backbone.

Refinement works on 4,096 tokens per step, so it is compute-bound and the per-step overheads that dominate
latent optimisation barely matter (−5%). fp16 gives −18% at the same error. About 40% of the step here is
attention through PyTorch's math fallback (fp32, materialised 2048×2048 scores): RDNA2 has no flash or
memory-efficient SDPA kernel, so this table says little about an H100.

## Where the time went, and what changed

All changes are in `theta_perf/fastdecode.py` and `theta_perf/lopt.py`; Theta's code is used unmodified.

1. **Detokenisation on the device.** The notebook's `decode(z)` copies the decoded tokens to the CPU, rebuilds
   the token layout by re-tokenising the reference state dict, runs per-tensor argsorts, deep-copies the
   state dict, and copies every tensor back to the GPU, all inside autograd, every step. `build_index` runs
   Theta's own detokeniser once on token *indices*, which yields a gather index; decoding is then one
   `take` on the device. Same layout by construction (`test_index_is_the_detokenizer_bitwise`).
2. **Constant conditioning cached.** The description signal, LAPE vectors and positions do not change
   between steps, so the AdaLN modulations of every block and the position term are computed once. The
   description is the same vector for every token of a window, so the modulations are kept as one row per
   window instead of one per token.
3. **Half-precision weights cast once.** `torch.autocast` re-casts every weight on every call because its cast
   cache only holds tensors that require grad, and Theta's weights are frozen: for the 200M decoder
   (111M parameters) that is about 450 MB read and 220 MB written per step. The fp16 path keeps one half
   copy and mirrors autocast's numerics (residual stream, norms and modulations in fp32).
4. **`torch.compile`** of the decoder fuses the LayerNorm/modulation/gate/residual chains around the GEMMs
   (about 1,210 kernels per step → 640).
5. **GEMM selection (ROCm).** At 126 tokens, rocBLAS's default for the MLP down-projection in fp16
   (`126×4096 @ 4096×1024`) runs at 2.0 TFLOPS against 6–11 for the other shapes (`bench_gemm.py`).
   PyTorch TunableOp picks a 4.1× faster kernel; per decoder layer, fp16 GEMM time drops from 1.30 to 0.69 ms.
6. **Whole-step graph capture.** Decode, CNN forward, backward and the Adam update replay as one graph;
   trainable state and optimizer moments are restored after the warm-up so the run starts where the notebook's
   does. HIP graphs save less than CUDA graphs typically do (3–5% here).

The optimised step is still 3.2× an Adam step on the 200M. What is left is mostly GEMM time: the decoder
forward and its input-gradient are about 50 GFLOP per step for the 200M at 126 tokens, and this card reaches
6–11 TFLOPS on those shapes.

## Correctness

`tests/test_equivalence.py` (run on the GPU against the released Theta-200M):

- decoded tokens and latent gradients of the device-side fp32 decoder match Theta's decoder to 1e-4 relative,
  for the CNN and for a two-window ResNet-18 prefix with padding;
- the gather reproduces Theta's `to_state_dict` bitwise for a full ResNet-18 (22 windows);
- the fp16 path matches `torch.autocast` to a few fp16 ulps (autocast also runs the position mix and AdaLN
  heads in fp16; the cached versions are fp32), and the bf16 path likewise;
- the compiled fp16 decoder matches the eager one to fp16 rounding.

The run-to-target table above is the end-to-end check: same experiment, same seeds, step counts compared.

## What carries over to an H100

This card has no tensor cores, runs bf16 at 5.7 TFLOPS against 19.6 for fp16, has only the math attention
path, and its graph replay keeps per-kernel dispatch overhead. Expected differences on Theta's hardware:

- The decoder GEMMs are 50 GFLOP per 200M step: well under a millisecond in bf16 on an H100. The step there
  should be bound by launches and host work (about 1,100 kernels and a GPU→CPU→GPU round-trip per step), so
  device-side decoding, fusion and graph capture should matter *more* than here, and GEMM tuning less.
- bf16 instead of fp16 (the scripts pick bf16 automatically on CUDA; `test_half_decoder_matches_autocast`
  covers both).
- Refinement would use flash attention.

Not measured yet: I have not run this on NVIDIA hardware. The next step is the same scripts on an H100.

## Reproduce

```bash
python -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.4   # or the CUDA build
.venv/bin/pip install -r requirements.txt
git clone https://github.com/weightspacelabs/theta vendor/theta && git -C vendor/theta checkout 7953fb4

.venv/bin/python -m pytest -q tests                                   # equivalence on the GPU
.venv/bin/python bench_step.py --backbone theta-200M --synthetic      # step table (synthetic data: timing only)
.venv/bin/python bench_gemm.py                                        # per-shape GEMM throughput
BACKBONE=theta-200M ./run_lopt_queue.sh                               # run-to-target table (CIFAR-10)
.venv/bin/python bench_refine.py --windows-per-batch 8 --accuracy     # refinement (8 per batch as in the notebook)
.venv/bin/python report.py                                            # markdown tables from results/
```

ROCm on an RX 6700 XT: `export HSA_OVERRIDE_GFX_VERSION=10.3.0 HIP_VISIBLE_DEVICES=0`. TunableOp:
tune the decoder shapes with `PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED=0
PYTORCH_TUNABLEOP_FILENAME=results/tunableop/gfx1030_%d.csv python bench_gemm.py`, then run with
`PYTORCH_TUNABLEOP_TUNING=0` so only those shapes are used. Letting it tune every shape in the step crashed the
GPU on this card (a rocBLAS candidate faulted), probably because gfx1031 runs on gfx1030 kernels here.

Theta's code and weights are MIT-licensed (Weight Space Labs).
