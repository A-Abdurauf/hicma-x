# Plan: upstreaming the native MX GEMMs (Blackwell) to HiCMA-X

Written 2026-11-17 on `gb200-016`, branch `mx-formats`. It follows
`HANDOFF_MX_GB200.md` (steps 1 to 5 of its section 7 are done or running) and
covers what comes next: turning the native hardware path into pull requests
against `ecrc/hicma-x` `main`.

Status of each item is one of **done**, **running**, **to do**, **decision**
(needs an answer from the team before work starts).

## 1. Where we are

| Item | Status |
|---|---|
| `mx-formats` builds on GB200 (CUDA 13.1, `sm_100a`, gcc 14, OpenBLAS, CUTLASS) | done, `scripts/install_gb200.sh` |
| Native kernels: `mxfp8` through cuBLASLt (E4M3 + `VEC32_UE8M0`), all four formats through CUTLASS SM100 | done, `src/core/hicma_parsec_mx_gemm.cu`, `hicma_parsec_mx_cutlass.cu` |
| Kernel-level identity, native vs `hicma_mx_quantize_GPU` + `cublasSgemm` | done, 40/40 in `tests/testing_mx_native`, worst 7.8e-07 |
| Native path wired into both GEMM routines (OFFLINE kind 8, ONLINE kind 10) | done, uncommitted |
| Factorization-level identity, native vs emulated, N = 143360 (campaign A, 54 runs, and 20 with the other scale rule) | done: `info` equal in 15 of 16 pairs (one column apart in the other), GEMM counts in 15 of 16 |
| The same with residuals, N = 40960 with `--check` (campaigns B1, B2) | running |
| Intermittent segfault in the GPU warmup on aarch64 (PaRSEC lazy class init) | workaround done in `potrf_L_warmup.jdf`: 54 of 54 runs clean since (3 crashes in about 50 runs before); upstream PaRSEC report to do |

Nothing of the native work is committed yet. Figures of campaign A:
https://claude.ai/artifact/4yAXD4YdgnLgdTy9YATKMw (private to the author until shared).

## 2. Gate: what "identical" means

The native path is isolated for upstream only once all of these hold. Gates 1,
3 and 5 are met, gate 2 is met as reworded below, gate 4 is running.

1. **Kernel.** `tests/testing_mx_native` passes: relative difference to the
   emulation at most 1e-5 on full and edge tiles, FP64/FP32/FP16 sources, every
   format and kernel. (Measured: at most 7.8e-07.)
2. **Decisions.** For the same command, native and emulated runs report the
   same number of GEMMs per tier OFFLINE, and within a few GEMMs ONLINE:
   run-time decisions read norms of computed tiles, which differ in the last
   bits between two accumulation orders. (Measured at N = 143360: identical in
   11 of 12 pairs; the twelfth, `mxfp8` ONLINE at 1e-6, moves one GEMM of
   54740 between FP16 and the low tier.)
3. **Breakdown.** They report the same POTRF `info`, including the same index
   when positive definiteness is lost, give or take a column in a run that
   fails. (Measured: 15 of 16 pairs exactly, among them `mxfp8` OFFLINE at
   1e-2 at 33095 both ways; the sixteenth fails at 92155 native and 92156
   emulated.)
4. **Residual.** Where `info = 0` and `--check` is affordable (N = 40960), the
   residuals differ by less than 1 %. (First data point, N = 16384 ONLINE
   `mxfp8`: 3.056e-06 native, 3.054e-06 emulated.)
5. **Robustness.** 20 consecutive runs without a crash (the aarch64 warmup
   fault showed about once in 15 runs before the workaround). (Measured: the
   54 runs of campaign A.)

If 2 to 4 fail for one format, that format stays emulation-only and is left out
of the native pull request until explained.

## 3. Pull requests

`mx-formats` stays the integration branch. Each pull request is a new branch
cut from upstream `main`, so that reviewers see one concern at a time and the
hardware path does not carry the emulation with it.

| # | Branch | Content | Depends on | Who can test it |
|---|---|---|---|---|
| 1 | `mx/aarch64-warmup` | Initialize `parsec_gpu_dsl_task_t` on one thread before the warmup tasks (`potrf_L_warmup.jdf`); `scripts/install_gb200.sh`; GB200 note in `BUILD.md` | none | any aarch64 GPU node |
| 2 | `mx/formats` | `hicma_parsec_mx.h/.cu`: format table, rounding by value, encode/decode, native encode (packed codes, SM100 scale layout), admissibility statistics; `tests/testing_mx_quant.cu` | none | any CUDA GPU |
| 3 | `mx/native-gemm` | The hardware path: `hicma_parsec_mx_gemm.cu`, `hicma_parsec_mx_cutlass.cu`, CMake option `HICMA_PARSEC_MX_CUTLASS`, options `--mx_format` and `--mx_backend`, fields `mx_native`, `mx_backend`, `fp8_send`, `lp_eps`, the native branch of the two GEMM routines, the per-stream state in `hicma_parsec_gpu.c`, `tests/testing_mx_native.cu`, `BUILD.md`, `TESTS.md` | 2 | Blackwell (compute capability 10.0) |
| 4 | `mx/emulation` | `--mx_emulate`: the FP32 emulation branch of the two GEMM routines and `hicma_fp8_scaled_emulate_GPU` | 2, 3 | any CUDA GPU |

Pull request 3 is the one this plan is about. Pull request 4 is a **decision**
(section 6): the emulation is our validation reference and the only way to run
an MX format without Blackwell, but upstream may not want a second code path.
`HANDOFF_MX_GB200.md` and this file are working notes and go in none of them.

### What changes for pull request 3 compared with the branch today

On `mx-formats` the native branch shares an `if( lp_emulated || mx_native )`
block with the emulation in both GEMM routines. For pull request 3 that block
holds the native call only; pull request 4 adds the emulated `else` back. The
low-tier threshold (`lp_eps`) and the send rule (`fp8_send`) belong to pull
request 3, since native runs need both.

## 4. Preparing the code (before opening pull request 3)

In order. Items 1 to 4 can change numbers, so they come before any result that
goes into a pull request description.

1. **Scale rule and saturation** (decision, then to do). The encoder uses the
   rule of the OCP specification, `se = floor(log2(amax)) - emax`. With it the
   largest entries of a block can exceed `fmax * 2^se` and are clamped: up to
   12.5 % too small for E4M3 (448 against 512), 25 % for E2M1 (6 against 8).
   cuBLASLt's own quantizer rounds the exponent up instead and never clamps, at
   the price of one bit for those blocks. Campaign A: at `fixedacc` 1e-4 and
   1e-6 every format keeps positive definiteness in both modes (36 of 36
   runs). At 1e-2 OFFLINE, MXFP8 loses it (`info` 33095) where
   per-tile-scaled FP8, which does not clamp, keeps it on exactly the same
   GEMMs; MXFP6 E2M3 keeps it, MXFP6 E3M2 and MXFP4 lose it. At 1e-2 ONLINE
   every low tier loses it, per-tile FP8 included.
   The non-clamping rule is now an option (`--mx_scale_rule 1`,
   `hicma_mx_set_scale_rule`) and was rerun on the same cases (20 runs, logs
   `~/mx-runs/3d143k_*_nosat*`). At 1e-2 OFFLINE it restores positive
   definiteness for MXFP8 and MXFP6 E3M2; MXFP4 still fails, later (53461
   against 39798). At 1e-2 ONLINE every format still fails, later, MXFP8 now
   at the same place as per-tile FP8 (92155 against 92152). At 1e-4 nothing
   changes: `info = 0`, same counts within one GEMM, same throughput. So
   clamping is the cause for MXFP8 OFFLINE, and the rule costs nothing we can
   see at this size. Still to do before choosing: the residuals of both rules
   at N = 40960 (running, `D_nosat40k.txt` against campaign B1), since the
   non-clamping rule gives up one bit in the blocks it raises.
2. **Encoding cost** (to do). In campaign A no low tier makes the
   factorization faster than leaving those GEMMs in FP16: at 1e-4 ONLINE,
   140 Tflop/s without a low tier, 119 with MXFP4, 97 with MXFP8, 91 with
   per-tile FP8, the GPU 92 to 100 % busy throughout. At 4096^3 the MXFP8 GEMM
   takes 0.07 ms and encoding its two operands 0.5 ms. The kernel does FP64 `frexp`/`ldexp` per
   element; rewrite it on FP32 bit fields and measure with
   `testing_mx_native --time`. Encoding once per tile instead of once per GEMM
   is the storage work of section 7, not this pull request.
3. **Builds that are not ours** (to do). Upstream CI is a CPU-only build on
   ubuntu-22.04: build with `-DHICMA_PARSEC_HAVE_CUDA=OFF` and run
   `scripts/test_run.sh`. Also: CUDA without `HICMA_PARSEC_MX_CUTLASS`
   (`mxfp8` through cuBLASLt, the other formats refused with the message),
   the default `CMAKE_CUDA_ARCHITECTURES` (`70 80 90 90a`, where the CUTLASS
   object is still compiled for `100a`), and a HIP configure if a ROCm machine
   is at hand.
4. **Kinds and options next to the path** (decision for kind 9, then to do).
   Kind 9 calls the same OFFLINE routine, so `--mx_format` reaches it untested:
   validate it or refuse it at startup. Confirm the existing refusals still
   fire with an MX format (`--enable_stochastic_rounding`, a tile size that is
   no multiple of 4 with CUTLASS).
5. **Scale-out** (to do). Four GPUs on one node, then two ranks: the kernel
   choice is agreed across ranks with `MPI_Allreduce`, and tiles of the low
   tier must travel as FP16/FP32/FP64 (`fp8_send = 0`). Neither has run.
6. **Split and clean** (to do). Cut the four branches of section 3 from
   upstream `main`; one commit per logical change, messages in the style of
   the repository; no build directories, no notes. Reread the diff of each
   branch once as a reviewer would.
7. **PaRSEC report** (to do). File the lazy class initialization race
   (`parsec_class_initialize` sets `cls_initialized` without a barrier; on
   aarch64 another thread can read it before `cls_construct_array`) with the
   backtrace we have, and reference it from pull request 1.

## 5. Evidence each pull request carries

| Pull request | In the description |
|---|---|
| 1 | Backtrace and disassembly of the fault, crash rate before, 20 clean runs after |
| 2 | `testing_mx_quant` output (124 checks) on A100 and GB200 |
| 3 | `testing_mx_native` output; the native vs emulated table at N = 40960 (2D sq-exp, 1e-8 and 1e-4, ONLINE and OFFLINE, four formats); the N = 143360 table (GEMMs per tier, `info`, time, Tflop/s, GPU utilization); kernel timings |
| 4 | The A100 tables of `HANDOFF_MX_GB200.md` section 6, rerun on the final code |

Logs stay in `~/mx-runs` on the GB200 node; the tables are produced from them
by `~/mx-runs/summ.sh`. Single runs are reported as single runs.

## 6. Decisions needed

1. **Emulation upstream?** Recommendation: yes, as pull request 4, after the
   native one. Without it nobody can run an MX format off Blackwell.
2. **Scale rule** (section 4, item 1): OCP floor rule, cuBLASLt's ceiling
   rule, or an option. Recommendation: make the non-clamping rule the default
   and keep the OCP rule as the option, unless the N = 40960 residuals show a
   cost. It then is no longer the rule the OCP text suggests for the scale,
   which the documentation should say.
3. **Kind 9**: validate or refuse. Recommendation: refuse in pull request 3.
4. **Default kernel for `mxfp8`**: cuBLASLt today (0.068 ms against 0.091 ms
   for CUTLASS at 4096^3, and no extra dependency). Recommendation: keep.
5. **Target**: `ecrc/hicma-x` `main` directly, or through the code owner's
   fork as the earlier pull requests went.
6. **Default CUDA architectures**: add `100a` to the default list when the
   toolkit knows it, or leave it to the GB200 script.

## 7. After the pull requests (unchanged from the handoff)

MX send and storage arena (encode once per tile), the error-controlled storage
rule on `hicma_mx_scan_GPU`, TRSM and SYRK in MX, the CPU path. None of it
starts before pull request 3 is merged or explicitly parked.

## 8. Risks

- **The formats, not the hardware, may be the limit.** If MX formats lose
  positive definiteness at accuracies where per-tile FP8 holds, the native
  path is correct and still not useful as is; section 4 item 1 is there to
  find out before the pull request claims anything.
- **No speedup to claim yet.** The target of the handoff is "faster and less
  memory at the same accuracy". Today the low tier is slower than FP16 in
  every valid run of campaign A and stores nothing in MX. Pull request 3 can
  claim correctness and identity with the emulation, not performance; that
  needs item 2 of section 4 and the storage work of section 7.
- **No Blackwell in upstream CI.** Pull request 3 can only be tested by us.
  `testing_mx_native` skips itself on other GPUs; `testing_mx_quant` and the
  emulation are what others can run.
- **CUTLASS moves.** The kernels follow CUTLASS `main` at `b2f249a`; record
  the commit in `BUILD.md` and in the pull request.
- **Shared node.** Timings are single runs on a node other jobs can use.
