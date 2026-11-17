# Handoff: native OCP MX GEMMs on GB200 (Blackwell)

For the agent or person who continues this work on real Blackwell hardware.
Written 2026-11-17 from an A100 development box, where the MX formats can only
be emulated. Everything described here lives on the branch **`mx-formats`**
(commit `c0edf29`); `main` is unchanged upstream `ecrc/hicma-x` plus this file.

```bash
git clone --recursive git@github.com:A-Abdurauf/hicma-x-mx.git
cd hicma-x-mx && git checkout mx-formats && git submodule update --init --recursive
```

## 1. Goal

HiCMA-X runs a mixed-precision tile Cholesky on PaRSEC. Its dense GEMM
(trailing update `C(m,n) -= A(m,k) * B(n,k)^T`) picks one of four tiers per
task: FP64, FP32, FP16 and "FP8". Today the FP8 tier is E4M3 with **one
power-of-two scale per tile**, run through cuBLASLt.

We are turning that lowest tier into real **OCP MX block-scaled formats**
(blocks of 32 elements sharing one E8M0 scale), which Blackwell runs natively:

| `--mx_format` | Element | Unit roundoff `u` | Bits/element incl. scale |
|---|---|---|---|
| `mxfp8` | E4M3 | 1/16 | 8.25 |
| `mxfp6_e2m3` | E2M3 | 1/16 | 6.25 |
| `mxfp6_e3m2` | E3M2 | 1/8 | 6.25 |
| `mxfp4` | E2M1 | 1/4 | 4.25 |

Out of scope: MXFP8 E5M2 and NVFP4.

The formats must work in both decision modes, so the two can be compared with
identical kernels:

- **OFFLINE** (static): precision of every tile decided once before the
  factorization. `--adaptive_decision 1 --adaptive_decision_runtime 0`, kind 8.
- **ONLINE** (runtime-adaptive): precision of each GEMM decided when the task
  runs, from `||A|| * ||B||`. `--adaptive_decision 1 --adaptive_decision_runtime 1`,
  kind 10.

Target claim: faster and less memory at the same accuracy as the existing
mixed-precision results. Work order agreed with the team: **GEMM first**, to
settle accuracy; TRSM and the rest later.

## 2. What exists on `mx-formats`

Only the dense GEMM GPU path was touched. TRSM, SYRK, POTRF, low-rank GEMMs,
the CPU path, `tests/testing_potrf.c` and the JDFs' task bodies are unchanged.

| File | What was added |
|---|---|
| `src/core/hicma_parsec_mx.h` | Format table `hicma_mx_formats[]`, `HICMA_MX_BLOCK` (32), admissibility bound, GPU prototypes |
| `src/core/hicma_parsec_mx.cu` | `hicma_mx_quantize_GPU` (round by value to FP32), `hicma_mx_encode_GPU` / `hicma_mx_decode_GPU` (codes + E8M0 scales), `hicma_mx_scan_GPU` (statistics for the error-controlled admissibility test) |
| `src/core/hicma_parsec.cu`, `hicma_parsec_gpu.h` | `hicma_fp8_scaled_emulate_GPU`: emulation of the existing per-tile-scaled FP8 |
| `src/core/hicma_parsec_core.c` | `hicma_parsec_lp_emulate_operand` (line 3515) and an `if( params_tlr->lp_emulated )` branch in both GEMM routines: `hicma_parsec_core_gemm_denseC_denseA_denseB_gpu` (OFFLINE, branch at 3883) and `hicma_parsec_core_gemm_denseC_denseA_denseB_runtime_decision_gpu` (ONLINE, branch at 4371) |
| `src/core/hicma_parsec_internal.c/.h` | Options `--mx_format`, `--mx_emulate`; fields `mx_format`, `mx_emulate`, `lp_emulated`, `lp_eps` |
| `src/core/hicma_parsec_decision.c`, `src/kernels/decision_make_comp.jdf`, `hicma_parsec_core.c` | Low-tier threshold uses `lp_eps` (the format's `u`) instead of the constant `EPS_FP8` |
| `src/core/hicma_parsec_decision.c`, `src/kernels/decision_make_send.jdf` | Tiles are not sent in FP8 while emulating |
| `src/core/hicma_parsec_gpu.c` | Emulated mode allocates only the scale buffer, no cuBLASLt handle |
| `tests/testing_mx_quant.cu` | Standalone test of rounding, encode/decode, statistics and error bounds against a CPU reference |

### How emulation works

`--mx_emulate 1`: both operands are rounded *by value* to the selected format
into FP32 buffers, then `cublasSgemm` accumulates into FP32 `C`. The task is
still counted as `DENSE_FP8`. This reproduces the values a block-scaled GEMM
multiplies, up to the order of the FP32 accumulation. Its run time says
nothing about native speed.

Without `--mx_format`, `--mx_emulate 1` emulates the existing per-tile-scaled
FP8 (`--fp8_scaling 1`, default) or unscaled FP8 (`--fp8_scaling 0`).

### How a GEMM gets the low tier

`hicma_parsec_get_precision_tile` (ONLINE call at `hicma_parsec_core.c:4090`)
gives a GEMM the low tier when

```
||A|| * ||B|| / ||A_global||  <  fixedacc / lp_eps
```

Larger `u` means a smaller threshold, so fewer GEMMs qualify for MXFP4 than for
MXFP8. Decision codes: `DENSE_DP=1`, `DENSE_SP=2`, `DENSE_HP=5`, `DENSE_FP8=6`.

## 3. What is missing — your job

`--mx_format X` without `--mx_emulate 1` currently exits with
`has no native GEMM yet` (`hicma_parsec_internal.c:1167`). The task is to make
that path run the CUTLASS SM100 block-scaled kernel.

### 3.1 Build on GB200

Not verified on this hardware; check each point.

- GB200 is Grace (aarch64) + Blackwell (compute capability 10.0). All
  dependencies (PaRSEC, DPLASMA, HCORE, STARS-H, BLAS/LAPACKE, MPI) must build
  for aarch64.
- `CMakeLists.txt:97` defaults `CMAKE_CUDA_ARCHITECTURES` to `70 80 90 90a`.
  Blackwell kernels need `100a`; pass `-DCMAKE_CUDA_ARCHITECTURES=100a` (or add it).
- `ENABLE_CUTLASS` / `CUTLASS_ROOT` already exist as CMake options (used by the
  Hamming-distance kernel). CUTLASS is header-only; point `CUTLASS_ROOT` at a
  checkout recent enough to have `cutlass/detail/sm100_blockscaled_layout.hpp`.
  It needs C++17 for CUDA sources and also `${CUTLASS_ROOT}/tools/util/include`.
- The CUDA toolkit must know `sm_100a`. Confirm the installed version with
  `nvcc --version` before anything else.
- The existing native FP8 path (cuBLASLt, `CUDA_R_8F_E4M3` operands, FP32
  accumulate, `hicma_parsec_gpu.c`) should be usable on Blackwell as is. It has
  never been run by us on any hardware with compute capability >= 8.9, so run
  it first as a baseline (section 5).

### 3.2 Reference kernel

A working CUTLASS wrapper for all MX formats exists in the author's other
repository, `A-Abdurauf/merged_cholesky_for_blackwell`, file
`chol_bench/mixed_kernels/gemm_cutlass.cu` (namespace
`mixed_kernels::cublasLtMxGemmNTN`: `create`, `matmul`, `destroy`). Reuse its
structure. Key facts from it:

- `cutlass::arch::Sm100`, `OpClassBlockScaledTensorOp`, `GemmUniversal`.
- Element types `cutlass::mx_float8_t<float_e4m3_t>`,
  `mx_float6_t<float_e2m3_t>`, `mx_float6_t<float_e3m2_t>`,
  `mx_float4_t<float_e2m1_t>`.
- MMA tile `128x128x128` for FP8 and FP6, `128x128x256` for FP4.
  Alignment 16 (FP8) or 128 (FP6, FP4).
- `A` is RowMajor `m x k`, `B` is ColumnMajor `k x n`: **both K-contiguous**.
  `C` is FP32 RowMajor with `alpha`, `beta` in the epilogue.
- Scale factors are `float_ue8m0_t` in the **CUTLASS SM100 interleaved layout**,
  shapes from `Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA/SFB`.

### 3.3 Layout work (the real difficulty)

HiCMA-X tiles are column-major with leading dimension `mb`. The GEMM is
`C(m,n) -= A(m,k) * B(n,k)^T`, so K is the **column** index of both operands.

`hicma_mx_encode_GPU` already writes codes row by row with the blocks of 32
along K (`codes[i*ldk + j]`), which is the K-contiguous order CUTLASS wants.
Three gaps remain:

1. **Packing.** It writes one code per byte. CUTLASS takes FP8 as bytes but
   FP6 and FP4 packed sub-byte. Add packed output for those.
2. **Scale order.** It writes `scales[i*(ldk/32) + b]`. CUTLASS wants its
   interleaved SM100 order. Convert, or write that order directly.
3. **Output orientation.** HiCMA's `C` is column-major `m x n`; the reference
   kernel writes RowMajor. A column-major `m x n` buffer is a row-major
   `n x m` buffer holding `C^T = B * A^T`, so swapping the operands should give
   the right result without a transpose. Verify this on a non-square edge tile,
   and check that leading dimensions (`ldam`, `mb`) equal the logical sizes,
   since packed strides assume so.

MXFP8 needs only gaps 2 and 3. Do MXFP8 first.

### 3.4 Where to plug it in

In both GEMM routines the FP8 tier now reads:

```c
if( params_tlr->lp_emulated ) {
    /* round operands by value, cublasSgemm */
} else {
    /* existing native per-tile-scaled FP8 through cuBLASLt */
} /* !lp_emulated */
```

Add a middle case `else if( HICMA_MX_NONE != params_tlr->mx_format )`: encode
`A` and `B` into the stream workspace, call the block-scaled kernel with
`alpha = -1`, `beta = 1` into FP32 `C`. Follow what the emulated branch does
with `C` when its storage decision is FP64 (compute into `C_s`, then
`sub_float_from_double_GPU`). Then remove the early exit at
`hicma_parsec_internal.c:1167` and allocate the per-stream buffers in
`hicma_parsec_gpu.c` next to the existing FP8 workspace.

Keep `--mx_emulate 1` working: it is the reference the native kernel is
validated against.

## 4. Deliberately not done yet

- **MX send and storage.** Operands are encoded inside each GEMM; tiles still
  travel and rest as FP16/FP32/FP64. The plan is to mirror the existing FP8
  send path: a byte arena per format holding the packed payload plus one scale
  byte per 32 elements (the current FP8 arena appends 4 floats of scale after
  the payload, see `hicma_fp8_tile_scale` in `hicma_parsec_internal.h`), with
  no new PaRSEC datatype. Not designed in detail; do not start it before the
  GEMM numbers are right.
- **Error-controlled storage rule.** `hicma_mx_scan_GPU` and
  `hicma_mx_admissible` implement the admissibility test (rounding plus
  underflow and saturation) but nothing calls them in the decision path yet.
  Decisions still use the norm rule of section 2.
- Kind 9, the CPU path, multi-GPU and distributed runs with MX.
- Emulated runs were all made with `--check`, which disables the shrink step of
  `--adaptive_memory`; emulation with adaptive memory active is untested.

## 5. How to validate

1. `tests/testing_mx_quant` must pass on the new machine (any CUDA GPU).
2. Kernel-level: for random tiles, native block-scaled GEMM versus
   `cublasSgemm` on the output of `hicma_mx_quantize_GPU`. They should agree to
   FP32 accumulation-order differences. Test a square tile and an edge tile.
3. Baseline first, then native versus emulated, same command, add `--check`:

```bash
# Code owner's reference command (ONLINE, 2D sq-exp)
./tests/testing_potrf_tlr --N 40960 --NB 2048 --verbose 10 --band_dense_dp 1000 \
  --adaptive_decision 1 --adaptive_decision_runtime 1 --fixedacc 1.0e-8 \
  --kind_of_problem 2 --gpus 1 --nruns 1 --adaptive_memory 1 --check

# add one of:
#   --fp8 0                               no low tier
#   (nothing)                             native per-tile FP8, needs CC >= 8.9
#   --mx_emulate 1                        emulated per-tile FP8
#   --mx_emulate 1 --fp8_scaling 0        emulated unscaled FP8
#   --mx_emulate 1 --mx_format mxfp8      emulated MX
#   --mx_format mxfp8                     native MX  (to be implemented)
# OFFLINE: --adaptive_decision_runtime 0
```

Native and emulated runs of the same format must report the same GEMM counts
per tier and residuals of the same size. Startup prints
`mx_format= ... mx_emulate= ... lp_emulated= ... lp_eps= ...` and
`DENSE_FP8 GEMMs: format= ... executed= emulated_in_FP32|native`; check them.

Reading `--check`: "CORRECT" means residual <= `fixedacc`; "suspicious" only
means residual > `fixedacc`. A lost positive definiteness shows as
`info != 0` from POTRF.

## 6. Emulated reference results (1x A100 80GB, single runs)

Residual is the relative factorization residual from `--check`. GEMM counts
are per tier. Tflops in emulated rows measure emulation cost only.

**3D sq-exp, N=16384, NB=1024, fixedacc 1e-4** — GEMMs FP32/FP16/low

| Low tier | ONLINE residual | ONLINE GEMMs | OFFLINE residual | OFFLINE GEMMs |
|---|---|---|---|---|
| none | 2.01e-06 | 167/393/0 | 1.26e-06 | 383/177/0 |
| FP8 per-tile scale | 2.55e-06 | 167/250/143 | 3.76e-06 | 383/139/38 |
| FP8 unscaled | 2.98e-05 | 167/250/143 | 3.23e-05 | 383/139/38 |
| MXFP8 | 3.05e-06 | 167/250/143 | 4.78e-06 | 383/139/38 |
| MXFP6 E2M3 | 2.61e-06 | 167/250/143 | 5.48e-06 | 383/139/38 |
| MXFP6 E3M2 | 3.22e-06 | 167/268/125 | 1.95e-06 | 383/156/21 |
| MXFP4 | 2.78e-06 | 167/290/103 | 5.53e-06 | 383/156/21 |

**2D sq-exp, N=40960, NB=2048, fixedacc 1e-8** — GEMMs FP64/FP32/FP16/low

| Low tier | ONLINE residual | ONLINE GEMMs | OFFLINE residual | OFFLINE GEMMs |
|---|---|---|---|---|
| none | 2.87e-08 | 182/551/407/0 | 1.96e-08 | 529/539/72/0 |
| FP8 per-tile scale | 2.75e-08 | 182/551/156/251 | 5.15e-08 | 529/539/43/29 |
| FP8 unscaled | 3.41e-08 | 182/551/156/251 | 8.55e-07 | 529/539/43/29 |
| MXFP8 | 2.75e-08 | 182/551/156/251 | 5.38e-08 | 529/539/43/29 |
| MXFP6 E2M3 | 2.75e-08 | 182/551/156/251 | 7.56e-08 | 529/539/43/29 |
| MXFP6 E3M2 | 2.85e-08 | 182/551/175/232 | 9.28e-08 | 529/539/50/22 |
| MXFP4 | 2.86e-08 | 182/551/189/218 | 2.17e-07 | 529/539/56/16 |

All rows here, the baseline included, are flagged "suspicious" (residual above
1e-8) with `info = 0`.

**2D sq-exp, N=40960, NB=2048, fixedacc 1e-4**

| Low tier | ONLINE residual | OFFLINE residual |
|---|---|---|
| none | 1.23e-06 | 6.74e-07 |
| FP8 per-tile scale | 2.03e-06 | 2.13e-06 |
| FP8 unscaled | **2.32e+02, POTRF info=30845** | 5.91e-05 |
| MXFP4 | 3.16e-06 | 2.92e-06 |

**3D sq-exp, N=143360, NB=2048, OFFLINE, fixedacc 1e-4, no `--check`**: no
low tier, FP8 per-tile scale and FP8 unscaled all finish with `info = 0`
(16159 low-tier GEMMs out of 54740 in the FP8 runs).

### What these say

- Unscaled FP8 is the only variant that clearly hurts, including one loss of
  positive definiteness.
- ONLINE keeps the residual near the no-low-tier baseline with every scaled
  format, down to MXFP4. OFFLINE degrades somewhat in 2D at 1e-8.
- Per-tile-scaled FP8 also held everywhere, so these runs do **not** yet show
  "FP8 fails, MXFP8 fixes it".

### Open question from the application side

An application run (OFFLINE, fixedacc 1e-4, a real covariance matrix sized to
fill one GH200) lost positive definiteness once FP8 tiles appeared. We could
not reproduce it with the synthetic kernels above. Candidates: FP8 without
per-tile scaling (older build or `--fp8_scaling 0`), a worse-conditioned
matrix, or a problem in the native path that emulation cannot show. The matrix
and exact command have been requested. Running native FP8 on Blackwell with
the synthetic cases above is a useful data point for the third candidate.

## 7. Suggested order

1. Build `mx-formats` on GB200 unchanged; run `testing_mx_quant` and the
   reference command with `--fp8 0`, native FP8 and `--mx_emulate 1`.
   Compare native FP8 against emulated FP8 (never done before).
2. Standalone native MXFP8 kernel test against `hicma_mx_quantize_GPU` +
   `cublasSgemm`.
3. Wire native MXFP8 into both GEMM routines; match emulated counts and residuals.
4. Packed FP6 and FP4.
5. Time native runs (first meaningful performance numbers).
6. Only then: MX send/storage arena, error-controlled storage rule, TRSM.

## 8. Conventions

- Do not vendor CUTLASS into this repository; reference it through `CUTLASS_ROOT`.
- Keep ONLINE and OFFLINE on the same kernels and flags.
- Report failed or suspicious runs as they are, with the residual and `info`.
- Line numbers above refer to commit `c0edf29`.
