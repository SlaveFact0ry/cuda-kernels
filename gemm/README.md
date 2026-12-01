# gemm — single-precision GEMM optimization ladder

Chapter of [`cuda-kernels`](../README.md). Step-by-step optimization of fp32 GEMM
on an **RTX 3090 (Ampere GA102, `sm_86`)**, profiled at every stage against the
cuBLAS speed-of-light baseline. The goal is not "a fast matmul" — it is a clean,
measured account of *which* bottleneck dominates at each rung and *why*, up to a
cp.async-fed, tensor-core kernel that mirrors what cuBLAS/CUTLASS do internally.

> Methodology: **profile before optimizing.** Each version is verified against
> cuBLAS, timed, and analyzed with Nsight Compute. The gap to the SoL roofline
> is the optimization target; the limiter is identified before the next change.

## Results (4096³, fp32)

Filled in as each rung lands. `%SoL` = achieved GFLOP/s ÷ cuBLAS GFLOP/s.

| version | GFLOP/s | %SoL | dominant limiter (from NCU) |
|---|--:|--:|---|
| v0 cuBLAS (SoL) | 20548.2 | 100 | reference |
| v1 naive | 1803.0 | 8.8 | L1TEX/LSU pipe saturation (NOT DRAM-bound — DRAM throughput only 1.6%; one uncoalesced global load per thread per iter) |
| v2 smem tiling | 2238.2 | 10.9 | MIO pipe saturation (shared-mem load per iter) + occupancy regression (66.7%, 1024-thread block) |
| v3 register tiling | 7499.6 | 36.5 | Register-limited occupancy (96 reg/thread → 33.3% theoretical, 2 blocks/SM) starves latency-hiding — short+long-scoreboard stalls dominate; NOT compute-bound (FMA pipe ~10%), + 50% shared-load bank conflicts (3.2-way) |
| v3b vectorized loads | 15411.8 | 75.0 | Register-limited occupancy (113 reg/thread, 33.3%); Compute(SM) 60.0%, FMA pipe 56.5%; shared-load conflicts 5.0-way (NCU pre-unroll-unification) |
| v4a manual double-buffer | 16360.5 | 79.6 | A not transposed: scalar `regM` LDS, 335.5M vs v3b 134.2M; mio_throttle is the top stall (NCU pre-unroll-unification) |
| v4 cp.async pipeline | 17446.6 | 84.9 | Same non-transposed `As` layout (LDS 348.1M); cp.async neutral, STS goes to 0 (NCU pre-unroll-unification) |
| v4b double-buffer + A transpose | 17170.5 | 83.6 | LDS back at v3b level; LD conflicts 268.4M (NCU pre-unroll-unification) |
| v4c warptiling | 17417.9 | 84.8 | 0 LD conflicts (NCU pre-unroll-unification) |
| v4d warptiling + double-buffer | 17518.6 | 85.3 | 0 LD conflicts (NCU pre-unroll-unification) |
| v4e warptiling, A not transposed | 12919.2 | 62.9 | LD conflicts 402.7M, barrier stall 22.0% (NCU pre-unroll-unification) |
| v4f B padding | 19448.7 | 94.6 | 0 LD conflicts (NCU pre-unroll-unification) |
| v4g XOR swizzle (FAILED) | 17295.5 | 84.2 | Warp-uniform XOR operand permutes bank labels only: conflicts unchanged (268.4M), integer instructions +45.9% |
| v4g2 column-derived swizzle | 18138.0 | 88.3 | — |
| v4h A transposed + B cp.async | 16356.9 | 79.6 | — |
| v4g3 v4g2 + warptiling | 19463.2 | 94.7 | — |
| v4i v4g2 + B cp.async | 19120.6 | 93.1 | — |
| v4j v4g3 + B cp.async | 18312.3 | 89.1 | — |
| v4k 8x16 register tile (FAILED) | 17739.2 | 86.3 | 209 reg/thread: 2 blocks/SM at 128 threads = 2 warps/scheduler, half of v4g3 |
| **v4g2b v4g2 + unroll** | **19727.2** | **96.0** | — |

Unroll confound: before 54405bc only the warptiling family had `#pragma unroll` on the
BK loop, so technique was confounded with compile condition. After unifying it
(4096³): transpose (v4a→v4b) +20.2pp → +4.0pp; double buffer (v3b→v4a) −18.8pp →
+4.5pp (sign flip); warptiling (v4g2→v4g3) +6.4pp → −1.3pp (sign flip). v4g2 is
left without the pragma as a control; v4g2b is v4g2 plus it. NCU evidence marked
"pre-unroll-unification" was collected before this change.

Measured with SM clock pinned at 1395 MHz; see Measurement conditions.

Roofline plot: [`../docs/roofline.png`](../docs/roofline.png) (regenerate with
`scripts/roofline.py`; x-axis is algorithmic AI = N/6, assuming full reuse —
not NCU-measured DRAM traffic).
Per-stage analysis: [`../docs/gemm-notes.md`](../docs/gemm-notes.md).

## Results (4096³, v5 tensor cores)

`bench_tc`, 1395 MHz, 100 iterations. `%SoL` = GFLOP/s ÷ same-precision cuBLAS
GFLOP/s; `xFP32` = GFLOP/s ÷ cuBLAS FP32 GFLOP/s. TF32 inputs are FP32 storage
pre-rounded to TF32; BF16 accumulates in FP32. Rungs v5n4..v5n6, v5s, v5m are
stubs and print `skip`.

| version | prec | ms | GFLOP/s | %SoL | xFP32 |
|---|---|--:|--:|--:|--:|
| cublas_fp32 (SoL) | fp32 | 6.688 | 20549.0 | 100.0 | 1.00 |
| cublas_tf32 (SoL) | tf32 | 5.364 | 25620.5 | 100.0 | 1.25 |
| cublas_bf16 (SoL) | bf16 | 2.725 | 50433.3 | 100.0 | 2.45 |
| v5n1 | tf32 | 14.446 | 9514.0 | 37.1 | 0.46 |
| v5n2 | tf32 | 12.584 | 10921.8 | 42.6 | 0.53 |
| v5n3 | tf32 | 14.369 | 9564.7 | 37.3 | 0.47 |
| v5n1 | bf16 | 10.272 | 13380.3 | 26.5 | 0.65 |
| v5n2 | bf16 | 9.542 | 14403.2 | 28.6 | 0.70 |
| v5n3 | bf16 | 4.523 | 30383.6 | 60.2 | 1.48 |

## Optimization techniques by version

Terse technique lineage per version; see [`optimizations.md`](optimizations.md) for an earlier copy and `## Results` above for perf numbers.

| version | optimizations |
|---|---|
| v0_cublas | cuBLAS 레퍼런스 |
| v1_naive | naive |
| v2_smem_tiling | shared mem tiling |
| v3_register_tile | + register tiling |
| v3b_vectorize | + float4 vectorize + A transpose |
| v4a_doublebuffer | reg tiling + vectorize + double buffer (A no transpose) |
| v4b_doublebuffer_tp | v4a + A transpose |
| v4c_warptiling | v3b + warptiling |
| v4d_wtdb | v4c + double buffer |
| v4e_wtnt | v4c, A no transpose |
| v4f_db_tp_pad | double buffer + transpose + B padding |
| v4g_db_tp_swizzle | double buffer + transpose + B swizzle |
| v4g2 | double buffer + transpose + B swizzle v2 |
| v4g3 | v4g2 + warptiling |
| v4h_a_tp_b_async | double buffer + transpose + cp.async(B) |
| v4i | v4g2 + cp.async(B) |
| v4j | v4g3 + cp.async(B) |
| v4k | v4g3 + 8x16 register tile (FAILED) |
| v4g2b | v4g2 + #pragma unroll |
| v4_cp_async_pipe | double buffer + cp.async(A&B) |

## Build & run

```bash
# from this directory (gemm/)
make                 # builds ./bench for sm_86 (override: make ARCH=sm_75)
./bench              # default 2048^3
./bench 4096 4096 4096 100
make bench-sizes     # 1024 / 2048 / 4096
make profile KERNEL=naive_sgemm   # NCU on one kernel by name (default: naive_sgemm)
make profile KERNEL=smem_sgemm
make sanitize        # compute-sanitizer memcheck on v1-v3b at 1024^3

make bench_tc                         # v5 tensor-core harness (TF32/BF16 vs cuBLAS)
./bench_tc 4096 4096 4096 100
make profile-tc                       # NCU on the cuBLAS fp32/tf32/bf16 kernels, writes docs/ncu/
make micro-tc && ./micro/tc_ceiling   # tensor-pipe ceiling microbenchmark
make profile-micro-tc                 # NCU on each tc_ceiling variant
```

v1 handles arbitrary shapes. v2+ kernels require tile-multiple shapes; the
launcher rejects other M/N/K explicitly (prints to stderr, row shows `skip`).

Shared timing/verify utilities live in [`../common/common.cuh`](../common/common.cuh);
the Makefile adds `-I../common`. Requires CUDA toolkit (nvcc + cuBLAS) and an
Ampere-or-newer GPU for the v4/v5 features (v1–v3 build anywhere).

## Measurement conditions

Numbers in this repo are taken with clocks pinned. Without pinning,
%-of-cuBLAS drifts by up to 5pp and the drift is not uniform across
kernels — compute-bound kernels draw more power and clock down further
than the cuBLAS reference in the same run, so the ratio does not cancel.

```bash
sudo nvidia-smi -pm 1
sudo nvidia-smi -lgc 1395

cd gemm && make && ./bench 4096 4096 4096 100
```

Clocks stay pinned at 1395 MHz. Check `nvidia-smi --query-gpu=persistence_mode,clocks.sm --format=csv`
before measuring; re-pin after a reboot.

Environment: RTX 3090 (GA102, 82 SM), driver 550.163.01, CUDA 12.4.131,
cuBLAS 12.4.5.8, fp32 row-major, 100 iterations, cuBLAS SGEMM as the
reference. Pinning nvcc/driver/cuBLAS versions here too lets a future
mismatch be told apart from a clock-drift mismatch instead of guessed at.

## The optimization ladder

1. **v1 naive** — one thread per C element, no reuse. Memory-bound baseline.
2. **v2 shared-memory tiling** — stage A/B tiles in smem so each load is reused
   block-wide; cut global traffic, watch bank conflicts and coalescing. Ampere
   lets you opt into ~100 KB smem/block for bigger tiles.
3. **v3 register/thread tiling** — each thread computes an 8×8 micro-tile in
   registers; raises arithmetic intensity. Occupancy-vs-ILP trade-off lives here.
   - **v3b vectorized loads** — float4 loads for the shared-memory reads feeding
     regM/regN (2 vectorized loads/operand instead of 8 scalar loads), and
     float4 loads for the global→shared A/B staging (1 vectorized load/thread
     per tile instead of a strided scalar loop); same TM=TN=8 register
     footprint family as v3 (96 → 113 reg/thread, occupancy unchanged).
4. **v4a manual double-buffer** — restage `As`/`Bs` as `[2][BM][BK]`/`[2][BK][BN]`
   and prefetch tile k+1 into registers while computing on tile k, swapping
   buffers with one `__syncthreads()` per iteration. The `[BM][BK]` layout
   (needed for a contiguous per-thread staging write) breaks the `float4`
   vectorization of the `regM` shared-load that v3b relied on.
5. **v4 cp.async software pipeline** — same double-buffered shape as v4a, but
   the global→shared copy goes through `__pipeline_memcpy_async` (16B async
   copies, `__pipeline_commit`/`__pipeline_wait_prior`) instead of a
   register-staged store. *This is the rung Ampere unlocks — impossible on the
   previous Turing card.* Same structure CUTLASS uses. Hides more latency than
   v4a (lower MIO-throttle stall, zero explicit shared-stores) but inherits the
   same `[BM][BK]` regM-vectorization regression.
   - **v4b** v4a + A transpose, restoring the `float4` `regM` loads.
   - **v4c** v3b + warptiling; **v4d** v4c + double buffer; **v4e** v4c with A not
     transposed (402.7M LD conflicts).
   - **v4f** v4b + B padding, removing the LD conflicts.
   - **v4g** B XOR swizzle with a warp-uniform operand: FAILED, conflicts unchanged.
   - **v4g2** B swizzle keyed on the column (`chunk ^= (chunk >> 3) & 7`); **v4g3** v4g2 + warptiling.
   - **v4h** A transposed + B via cp.async; **v4i** v4g2 + B cp.async; **v4j** v4g3 + B cp.async.
   - **v4k** v4g3 with an 8×16 register tile: FAILED, 209 reg/thread halves warps per scheduler.
   - **v4g2b** v4g2 + `#pragma unroll` on the BK loop: best, 96.0% of cuBLAS.
6. **v5 tensor cores (TF32 / BF16, FP32 accumulate)** — WMMA kernels in `bench_tc`,
   each verified and timed against the same-precision cuBLAS. Track N replays
   the FP32 ladder one rung at a time:
   - **v5n1** one warp per 16×16 C tile, A/B straight from global.
   - **v5n2** 64×64×16 block tile in smem, 16 warps, one fragment each.
   - **v5n3** 128×128 block, 8 warps, warp tile 64×32 (4×2 fragments), 16 B global→smem loads.
   - **v5n4** smem row padding. *(stub)*
   - **v5n5** register double buffer. *(stub)*
   - **v5n6** cp.async. *(stub)*
   - **v5s** v4g2p frame + WMMA; **v5m** `ldmatrix` + `mma.sync` instead of WMMA. *(stubs)*

## Layout

```
include/   gemm.h, gemm_tc.h (launcher tables), tc_traits.cuh (WMMA precision traits),
           helpers.cuh (smem tile loaders)   [common.cuh is shared at ../common]
src/       v0_cublas + v1..v4 FP32 kernels, v5n* / v5s / v5m tensor-core kernels
driver/    bench.cu (FP32 ladder), bench_tc.cu (v5 TF32/BF16) — verify + time vs cuBLAS
micro/     tc_ceiling.cu — tensor-pipe ceiling microbenchmark
scripts/   roofline.py
docs/ncu/  NCU output (.ncu-rep, gitignored); docs/tc/ local notes (gitignored)
ncu-*.md   NCU analyses (issue throughput, metrics table)
results/   generated plots (gitignored)
```

## Hardware / peak figures

RTX 3090, `sm_86`, 82 SM. Theoretical peaks at the pinned 1395 MHz SM clock:
fp32 82 × 128 × 2 × 1.395 GHz ≈ 29.3 TFLOP/s; tensor cores with FP32 accumulate
29.3 TFLOP/s (TF32) and 58.6 TFLOP/s (BF16); 117.1 TFLOP/s with FP16 accumulate
(ceilings measured by `micro/tc_ceiling`, commit c81a498: GA102 issues FP32-accumulate
MMA at half the FP16-accumulate rate, TF32 at a quarter of it). Boost-clock
datasheet figures: ~35.6 TFLOP/s fp32, ~142 TFLOP/s fp16 tensor. Memory bandwidth
~936 GB/s. The fp32
ridge point at boost clock (AI ≈ peak/BW ≈ 38 FLOP/byte) sits higher than on Turing, because
Ampere's fp32 throughput grew more than its bandwidth — so square fp32 GEMM
needs a larger N before it becomes compute-bound. That shift is itself part of
the story.
