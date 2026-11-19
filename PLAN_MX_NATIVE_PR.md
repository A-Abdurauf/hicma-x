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
| Native path wired into both GEMM routines (OFFLINE kind 8, ONLINE kind 10) | done |
| Factorization-level identity, native vs emulated, N = 143360 (campaign A, 54 runs, and 20 with the other scale rule) | done: `info` equal in 15 of 16 pairs (one column apart in the other), GEMM counts in 15 of 16 |
| The same with residuals, N = 40960 with `--check` (campaigns B1 in 3D, B2 in 2D, 134 runs) | done: 36 pairs, every format, residuals within 0.12 %, `info` and GEMM counts equal in all 36 |
| Scale rule: residuals under both rules, N = 40960 (campaign D) | done, section 4 item 1 |
| Casts made faster, bit-identical output: MX encode (campaigns E, F, G), plain FP8 (H), FP16 (Q, S) | done; with every cast fixed, FP16 alone is as fast as any scaled low tier or faster (-4.3 % to 0.0 % over 22 valid runs), section 4 item 2 |
| Tier replacement: FP16 tier in MXFP8, FP8 tier in MXFP4 (campaigns I, J; experiment, `--mx_format_hp`) | done: loses positive definiteness at 1e-2 everywhere and at 1e-4 ONLINE; residual above the requested accuracy elsewhere, section 4 item 8 |
| MXFP16 (blocks of 32 FP16 elements with an E8M0 scale, GEMM in TF32; campaigns K, L) | done: same GEMM counts as FP16 and `info = 0` in all 6 cases at N = 143360; at N = 40960 its residual is within 0.4 % of FP16 in all 6 cases, and within 0.4 % with FP8, MXFP8 or MXFP4 below it (the one run that loses positive definiteness does so at the same index, 32108) |
| FP32 tier on tensor cores: TF32 GEMM, with or without the MXFP16 cast (campaigns M, N, P, R; `--tensor_gemm 15`, experiment `--mx_format_sp`) | done: up to 4.7 times the throughput (47.7 to 221.9 Tflop/s at 1e-6 OFFLINE) at FP16-level accuracy, section 4 item 9 |
| Intermittent segfault in the GPU warmup on aarch64 (PaRSEC lazy class init) | workaround done in `potrf_L_warmup.jdf`: 252 of 252 runs clean since (3 crashes in about 50 runs before); upstream PaRSEC report to do |

Everything above is committed on `mx-formats` (through `574cd0a`). Figures of all campaigns:
https://claude.ai/artifact/4yAXD4YdgnLgdTy9YATKMw (private to the author until shared).

## 2. Gate: what "identical" means

The native path is isolated for upstream only once all of these hold. All five
are met (gate 2 as reworded below).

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
   residuals differ by less than 1 %. (Measured at N = 40960: at most 0.12 %
   over 36 pairs. 3D sq-exp at 1e-2, 1e-4, 1e-6 for `mxfp8` and `mxfp4`; 2D
   sq-exp at 1e-4 and 1e-8 for the four formats, per-tile FP8 and unscaled
   FP8; ONLINE and OFFLINE. The three pairs that lose positive definiteness do
   so at the same index. `mxfp8` through CUTLASS gives the residual of
   cuBLASLt to all printed digits in 4 of 4 cases.)
5. **Robustness.** 20 consecutive runs without a crash (the aarch64 warmup
   fault showed about once in 15 runs before the workaround). (Measured: 252
   consecutive runs, no crash and no retry.)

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
   see at this size.
   Residuals of both rules at N = 40960, 3D, 1e-2/1e-4/1e-6, both modes
   (`D_nosat40k.txt` against `B1_3d40k_check.txt`): with the non-clamping rule
   MXFP8 is within 0.5 % of per-tile FP8 in all 6 cases (up to 52 % above it
   with the OCP rule). For MXFP8 and the two MXFP6 formats it does not
   raise the residual in 16 of 18 cases (it lowers it by up to 34 %) and
   raises it by at most 2.7 % in the other two. For MXFP4 it is mixed: it restores positive definiteness
   at 1e-2 ONLINE and lowers the residual by 22 % at 1e-4 ONLINE, but raises
   it by 22 % and 28 % at 1e-4 and 1e-6 OFFLINE, where the 1e-6 run ends at
   1.14e-06, above the requested accuracy. Unscaled FP8 is the worst choice
   throughout: it loses positive definiteness in 2 of 10 cases and is 1.1 to
   27 times less accurate than per-tile FP8 in the others.
2. **Encoding cost** (first step done; cause of the remaining cost to do).
   With the first encode kernel no low tier was faster than leaving those
   GEMMs in FP16 (campaign A at 1e-4 ONLINE: 140 Tflop/s without a low tier,
   119 with MXFP4, 97 with MXFP8, 91 with per-tile FP8). The kernel stored
   one byte per element; it now stores 64-bit words, which is 3 times faster
   and bit-identical (`testing_mx_native` compares the encoders bit for bit).
   Rewriting the FP64 `frexp`/`ldexp` on bit fields gained nothing. At 4096^3
   encode of both operands plus the MXFP8 GEMM went from 0.58 ms to 0.25 ms
   (the GEMM alone is 0.07 ms, FP16 0.12 ms).
   Campaign E reran the table on that kernel: the MX formats are now within
   -1.7 % to +1.5 % of the run without a low tier in the 16 valid runs at
   1e-4 and 1e-6 (1e-4 ONLINE: 140 without, 142 MXFP4, 140 MXFP6, 137 MXFP8).
   NB = 4096 gives the same picture (117 without, 117 MXFP8, 118 MXFP4).
   Per-tile FP8 goes through its own conversion kernel and stays 4 to 35 %
   behind; it should get the same treatment or go through the MX encoder.
   Second step (commit `1f63ee4`): rounding without branches, same bits,
   1.5 times faster (one FP32 tile of 2048^2: 33 to 21 us; 4096^2: 90 to
   59 us; `testing_mx_native --time` now reports the cast alone). Campaign G
   reran the table: every MX format is now ahead of the run without a low
   tier in all 16 valid runs, by 6 to 9 % at 1e-4 ONLINE (148 to 152 against
   139 Tflop/s), 2 to 3 % at 1e-6 ONLINE, 1 to 2 % at 1e-4 OFFLINE and under
   1 % at 1e-6 OFFLINE. The time saved is 13 to 15 us per low-tier GEMM in
   every run, so kernel time is what bounds these runs and the cast is
   worth more work. Measured standalone at 2048^2 from FP32: FP16 GEMM 21 us,
   plain FP8 GEMM 14 us, cast to FP16 16 us, to MXFP8 21 us, to plain FP8
   65 us (unscaled) or 86 us (per-tile scale): the plain FP8 cast stores one
   byte per thread into a transposed layout and is what keeps per-tile FP8
   behind. To do: the same word stores for plain FP8; one launch for both
   operands; the conversions of `cuda_fp8.h`, `cuda_fp6.h`, `cuda_fp4.h`
   (hardware instructions) in place of the arithmetic. Encoding once per tile
   instead of once per GEMM is the storage work of section 7.
   Third step (commit `02b1c8d`, campaign H): the plain FP8 cast stores 8
   codes per word: 65 to 20 us unscaled, 86 to 28 us with the tile scale.
   Per-tile FP8 then joined the MX formats, up to 9 % ahead of the FP16 tier
   as it was then.
   Fourth step, which reverses the conclusion (commit `574cd0a`, campaigns
   O, Q, S). MXFP16 ran faster than FP16 although its GEMM is twice as slow
   (TF32, 41 us against 21 us), which the kernels timed alone could not
   explain. Timed per task inside a run (`PRINT_KERNEL_TIME`), an FP16 GEMM
   held its stream for 220 us, and 38 us when the tiles arrive in FP16
   already (`--datatype_convert 2`): the cast was the cost. The FP16 cast
   launched one thread per entry, 4.2 million for a tile; it is the fastest
   cast alone (16 us) and the slowest when PaRSEC feeds the GPU from several
   streams, because it does not overlap with the kernels of the other
   streams. With one thread per 16 entries (same values) the FP16 tier goes
   from 57 to 37 us per GEMM on 8 streams, and the runs without a low tier
   gain 22 % at 1e-2 (174.2 to 212.8 Tflop/s OFFLINE), 15 % at 1e-4 ONLINE,
   6 % at 1e-6 ONLINE. Rerun on that build (campaign S), the scaled low tiers
   are 4.3 % behind to level with FP16 over 22 valid runs, and FP16 alone is
   the fastest in 5 of 6 cases (unscaled FP8 is 0.7 % ahead at 1e-4 ONLINE).
   The three stages against FP16: -37 % to -1.5 %, then +0.4 % to +8.9 %,
   now -4.3 % to 0.0 %. A low-tier GEMM is faster (14 us against 21 us) but
   its cast costs 20 to 28 us per operand against 8 us for FP16, and the MX
   and FP8 casts also transpose the tile. Lesson for every later timing: time
   a kernel on several streams at once (`~/mx-runs/bench/streams.cu`), not
   alone. What remains is casting once per tile (section 7).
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
   Keep each pull request minimal (asked by the author on 2026-11-17).
   `mx-formats` is 26 files and about 3200 added lines against `main`, of
   which about 1230 are the four test programs and 230 this plan. Go through
   it before the split and leave out what a pull request does not need:
   experiment switches, a second way of doing the same thing (for instance
   the one-code-per-store FP8 kernel if every caller is aligned, the
   reference encoder outside the tests, one of the two scale rules once the
   default is chosen), options nobody will set, and tests that repeat each
   other (`testing_mx_bits` is a demonstration; its checks could move into
   `testing_mx_quant`).
7. **PaRSEC report** (to do). File the lazy class initialization race
   (`parsec_class_initialize` sets `cls_initialized` without a barrier; on
   aarch64 another thread can read it before `cls_construct_array`) with the
   backtrace we have, and reference it from pull request 1.
   A second, unexplained fault: one run in about 500 (N = 143360, 1e-9
   OFFLINE, TF32 with MXFP16) died in `parsec_set_up_reshape_promise` right
   after "Convert D2S", before the factorization; the retry ran clean. Log
   kept as `~/mx-runs/3d143k_1.0e-9_offline_t_sp_tf32_hp16.log.failed.153636`.
8. **Tier replacement** (done, experiment). `--mx_format_hp` runs the FP16
   tier in an MX format on the decisions made for FP16. With MXFP8 for FP16
   and MXFP4 for FP8 (campaigns I at N = 143360, J at N = 40960): positive
   definiteness is lost at 1e-2 in both modes under both scale rules (`info`
   about 4100), at 1e-4 with the OCP rule, and at N = 143360 at 1e-4 ONLINE
   with either rule. Where the run completes the residual is above the requested
   accuracy or far above the baseline (N = 40960, no-saturation rule: 1.8e-04
   at 1e-4 OFFLINE against 1.3e-06; 2.4e-06 to 4.0e-06 at 1e-6 against
   2.8e-07). It is no faster than FP16 with the fixed cast (74.1 against 74.8
   Tflop/s at 1e-4 OFFLINE, 85.5 against 86.4 at 1e-6 ONLINE). So the
   decisions cannot be reused one tier down; an MX-aware decision rule would
   be needed, and the switch stays out of the pull requests.
9. **FP32 tier on tensor cores** (done; decision in section 6). cuBLAS runs
   the FP32 GEMM without tensor cores (485 us at 2048^3 against 41 us in
   TF32), and at 1e-4 and tighter the FP32 tier is where the time goes. Two
   findings. First, `--tensor_gemm` with the TF32 bit had no effect in the
   adaptive modes: the decision code overwrites the per-tile mask with
   `MASK_FP32`. Fixed at the three FP32 GEMM call sites (commit `528e815`);
   `--tensor_gemm 15` now puts the FP32 tier on TF32. Second, the gain at
   N = 143360 (Tflop/s, FP16 cast fixed, FP16 tier kept): 1e-4 OFFLINE 74.8
   to 216.7, ONLINE 161.0 to 210.0; 1e-6 OFFLINE 47.7 to 221.9, ONLINE 86.4
   to 211.5; 1e-8 OFFLINE 32.2 to 47.4, ONLINE 48.3 to 105.8. The price is
   accuracy: TF32 rounds operands to 11 significant bits, so the FP32 tier
   computes at FP16 level. Residuals at N = 40960 with the MXFP16 cast
   (campaign N): 1.6e-05 at both 1e-4 and 1e-6 (baselines 1.3e-06 and
   2.8e-07), 1.0e-06 to 1.3e-06 at 1e-8 (1.8e-08 and 1.3e-08), 1.9e-07 and
   1.5e-07 at 1e-9 (4.8e-09 and 2.7e-09); no run lost positive definiteness.
   It is within the requested accuracy at 1e-4 only. The MXFP16 cast in
   front of TF32 (`--mx_format_sp mxfp16`) adds nothing: plain TF32 gives
   the same residual within 0.2 % in all 8 cases at N = 40960 (campaign R)
   and is 1 to 15 % faster at N = 143360.

## 5. Evidence each pull request carries

| Pull request | In the description |
|---|---|
| 1 | Backtrace and disassembly of the fault, crash rate before, 20 clean runs after |
| 2 | `testing_mx_quant` output (124 checks) on A100 and GB200 |
| 3 | `testing_mx_native` output; the native vs emulated table at N = 40960 (2D sq-exp, 1e-8 and 1e-4, ONLINE and OFFLINE, four formats); the N = 143360 table (GEMMs per tier, `info`, time, Tflop/s, GPU utilization); kernel timings |
| 4 | The A100 tables of `HANDOFF_MX_GB200.md` section 6, rerun on the final code |

Logs stay in `~/mx-runs` on the GB200 node; the tables are produced from them
by `~/mx-runs/summ.sh` and `collect.py`. Single runs are reported as single runs.

## 6. Decisions needed

1. **Emulation upstream?** Recommendation: yes, as pull request 4, after the
   native one. Without it nobody can run an MX format off Blackwell.
2. **Scale rule** (section 4, item 1): OCP floor rule, cuBLASLt's ceiling
   rule, or an option. Recommendation after the N = 40960 residuals: make the
   non-clamping rule the default for MXFP8 and MXFP6 and keep the OCP rule as
   the option; for MXFP4 the data do not favor either rule. The default then
   is no longer the rule the OCP text suggests for the scale, which the
   documentation should say.
3. **Kind 9**: validate or refuse. Recommendation: refuse in pull request 3.
4. **Default kernel for `mxfp8`**: cuBLASLt today (0.068 ms against 0.091 ms
   for CUTLASS at 4096^3, and no extra dependency). Recommendation: keep.
5. **Target**: `ecrc/hicma-x` `main` directly, or through the code owner's
   fork as the earlier pull requests went.
6. **Default CUDA architectures**: add `100a` to the default list when the
   toolkit knows it, or leave it to the GB200 script.
7. **The two fixes that are not about MX**: the FP16 cast (`574cd0a`, up to
   22 % on any FP16-tier run) and the TF32 bit of `--tensor_gemm` in the
   adaptive modes (`528e815`). Recommendation: send them first, as pull
   request 0, on their own; they touch a few lines, need no Blackwell, and
   are the largest measured gains of this work.
8. **TF32 for the FP32 tier**: leave it a switch the user sets
   (`--tensor_gemm 15`), or teach the decision rule that a TF32 GEMM is an
   FP16-accuracy GEMM so that it is chosen only where FP16 would be.
   Recommendation: the switch only, documented with its accuracy.
9. **MXFP16 and the experiment switches** (`--mx_format_hp`,
   `--mx_format_sp`): keep on `mx-formats`, out of the pull requests.
   MXFP16 matches FP16 in decisions and `info` and is slower than FP16 with
   the fixed cast (188.9 to 191.4 against 208.2 to 212.8 Tflop/s at 1e-2).

## 7. After the pull requests (unchanged from the handoff)

MX send and storage arena (encode once per tile), the error-controlled storage
rule on `hicma_mx_scan_GPU`, TRSM and SYRK in MX, the CPU path. None of it
starts before pull request 3 is merged or explicitly parked.

Two measurements order this list. Casting per GEMM is what keeps the low
tiers at or under FP16 (section 4 item 2), so storage in the format comes
first. And in an FP16-only run at N = 143360 the TRSMs hold the streams for
7.5 s against 12.0 s for all GEMMs (2415 TRSMs of about 2.6 ms each, 54740
GEMMs; SYRK 1.6 s, POTRF 0.1 s): once the GEMM casts are gone, TRSM is the
next bottleneck.

## 8. Risks

- **The formats, not the hardware, may be the limit.** If MX formats lose
  positive definiteness at accuracies where per-tile FP8 holds, the native
  path is correct and still not useful as is; section 4 item 1 is there to
  find out before the pull request claims anything.
- **No speedup to claim yet.** The target of the handoff is "faster and less
  memory at the same accuracy". With every cast fixed the MX tiers run at
  the throughput of FP16 or up to 4.3 % under it (campaign S), and store
  nothing in MX. The gains reported earlier (campaign G, up to 9 %) were
  measured against an FP16 tier slowed by its own cast. Pull request 3 can
  claim correctness and identity with the emulation, not speed; speed needs
  the storage work of section 7.
- **No Blackwell in upstream CI.** Pull request 3 can only be tested by us.
  `testing_mx_native` skips itself on other GPUs; `testing_mx_quant` and the
  emulation are what others can run.
- **CUTLASS moves.** The kernels follow CUTLASS `main` at `b2f249a`; record
  the commit in `BUILD.md` and in the pull request.
- **Shared node.** Timings are single runs on a node other jobs can use.

## 9. Update of 18 November 2026

This section supersedes the earlier ones where they differ. Logs and tables are
in `~/mx-runs` (`U_`, `W_`, `X_`, `Z_`, `Z2_`, `LA_`, `LB_`, `Y_`, `RU_`, `SC_`, `SM_`, `NV_`, `NW_`, `NC_` files);
scripts in `~/mx-runs/verify`.

**Reproduction and upstream.** A fresh clone of the branch reproduces 76 of 76
cases at N = 143360 (`info` and GEMM counts identical, Tflop/s within -0.9 %
to +1.6 %). At N = 40960 it reproduces 46 of 46 (40 in 3D, 6 in 2D), with the
residual identical to every printed digit in the 45 that have one recorded.
The build with the second round of casts and the compile-time MX encode gives
the same residual at N = 40960 in the 22 of 22 runs that have an earlier run
of the same options (FP16 only, MXFP8 with both scale rules, TF32; 1e-2, 1e-4,
1e-6; both decision modes). Upstream `main` from a fresh clone, same flags, no MX option: the
residuals at N = 40960 are identical to those of the branch to every printed
digit in 12 of 12 pairs, `info` and GEMM counts in 13 of 13 completed pairs at
N = 143360. Upstream crashed at start-up in 4 of 30 attempts (the warm-up race
of section 4 item 7); the branch in none of 78.

**Against the initial code** (upstream `main`, N = 143360, Tflop/s; relative
error is the residual of the N = 40960 run with the same options, the same for
both codes):

| Accuracy, decisions | Low tier | Upstream | Branch | Gain | Relative error |
|---|---|---|---|---|---|
| 1e-2, before the run | none | 174.2 | 239.3 | +37 % | 1.6e-05 |
| 1e-2, before the run | FP8 per tile | 109.5 | 213.2 | +95 % | 1.4e-04 |
| 1e-4, before the run | none | 71.2 | 76.4 | +7 % | 1.3e-06 |
| 1e-4, before the run | FP8 per tile | 63.7 | 75.1 | +18 % | 3.0e-06 |
| 1e-4, run time | none | 139.4 | 171.7 | +23 % | 1.5e-06 |
| 1e-4, run time | FP8 per tile | 91.0 | 157.8 | +73 % | 2.0e-06 |
| 1e-6, before the run | none | 47.0 | 48.0 | +2 % | 2.8e-07 |
| 1e-6, run time | none | 81.3 | 88.6 | +9 % | 2.8e-07 |
| 1e-6, run time | FP8 per tile | 68.3 | 86.3 | +26 % | 2.8e-07 |

**Casts, second round** (`ec7e774`, `20da68e`). The four casts between FP64,
FP32 and FP16 share one kernel with 16-byte loads (4 rows per thread); the MX
encode has one instance per format with its parameters as template constants
and a constant-count path for full blocks. Two operand casts of a 2048 x 2048
tile, 8 streams at once, measured on the library functions: FP32 to FP16 17 to
7 us, FP64 to FP32 40 to 14 us, FP32 to FP64 42 to 27 us, MX encode 26 to 11-12
us for every format. Same bits (unit tests; residuals identical in 16 of 16
pairs at N = 16384). cuBLASLt takes MXFP8 operands in the layout of the tile
("NT") with the bits of "TN", when their rows are a multiple of 4; that is
used and is worth about 1 us. The cast to FP8 with one scale per tile did not
improve: cuBLASLt takes plain FP8 only transposed (6 write patterns tried).
Rule kept from this: quote a kernel time only when measured on the built
library, with several streams.

**Low tiers on that build** (N = 143360): every MX format is within 1.4 % of
FP16 alone at 1e-4 and 1e-6 (MXFP8 -0.1 % to +0.8 %, MXFP4 +0.2 % to +0.9 %),
FP8 per tile 0.6 % to 8 % behind. So the MX tiers are level with FP16, not
ahead; the "no speedup to claim" risk of section 8 stands, and the remaining
case for MX is memory.

**Critical path** (per-task timing, 22 runs): the longest dependency chain is
5-9 % of the wall time; FP32 and FP64 GEMMs bind at 1e-4 and tighter, then
TRSM (2415 solves of 2.45 ms, three times an FP64 GEMM of the same size). The
low tier is off the critical path. With run-time decisions the GPU is idle 11
to 26 % of the time once the GEMMs are fast.

**Casting once per tile.** `--datatype_convert 2` is no gain any more: 11 %
slower at 1e-2 with decisions before the run (185 against 208 Tflop/s, same
build), level elsewhere. Counted on a diagnostic build: a GEMM has the first
operand of the previous GEMM of its stream 44 to 63 % of the time and the
second 4 to 16 %, so keeping the last cast per stream would skip about 30 % of
the casts (24 % on 4 GPUs), an estimated 5 % of wall time at best. Not done.

**Several formats in the low tier** (`--mx_ladder`, `78e6049`, off by
default). MXFP6 E2M3 has the unit roundoff of MXFP8, so the rungs are mxfp8,
mxfp6_e3m2, mxfp4. At N = 143360, 83 to 90 % of the low-tier GEMMs take MXFP4
(1e-4 run time: 2482 / 2327 / 32928 of 37737). Positive definiteness is kept
at 1e-4, 1e-6 and 1e-8 in both modes; at 1e-2 it is lost once MXFP4 is on the
ladder. Throughput within 1.5 % of FP16 alone, so the ladder buys no speed.

Tflop/s at N = 143360 and relative error at N = 40960 (`LA_`, `LB_` files;
scale rule that never clamps; "lost" is `info` > 0 at N = 143360):

| Accuracy, decisions | FP16 only | MXFP8 | + MXFP6 E3M2 | + MXFP6 E3M2, MXFP4 |
|---|---|---|---|---|
| 1e-2, before the run | 238.6, 1.6e-05 | 240.6, 1.4e-04 | 234.1, 1.6e-04 | lost (53317) |
| 1e-2, run time | 227.1, 1.6e-05 | lost (92155) | lost (35131) | lost (34926) |
| 1e-4, before the run | 76.4, 1.3e-06 | 76.4, 3.0e-06 | 76.5, 3.0e-06 | 76.8, 4.0e-06 |
| 1e-4, run time | 171.4, 1.5e-06 | 172.3, 2.0e-06 | 169.6, 2.4e-06 | 172.7, 2.9e-06 |
| 1e-6, before the run | 48.0, 2.8e-07 | 48.0, 3.1e-07 | 48.1, 3.7e-07 | 48.2, 1.1e-06 |
| 1e-6, run time | 88.9, 2.8e-07 | 88.9, 2.8e-07 | 88.6, 2.8e-07 | 89.2, 2.8e-07 |

At 1e-6 with decisions before the run, MXFP4 on the ladder puts the relative
error above the request (1.1e-06; all 23 low-tier tiles of N = 40960 take
MXFP4). At 1e-2 with run-time decisions the N = 40960 runs keep positive
definiteness (1.7e-04 with MXFP8 alone to 3.1e-04 with all three rungs) while
the N = 143360 runs lose it; with the OCP scale rule it is lost at both sizes.

**Four GPUs and larger sizes** (first multi-GPU runs; residual at N = 40960
on 4 GPUs identical to 1 GPU in 6 of 6 cases; positive definiteness kept in
all 44 runs). Tflop/s:

| Tiers, accuracy | N = 143360, 1 / 2 / 4 GPUs | N = 204800, 2 / 4 | N = 286720, 4 | Relative error |
|---|---|---|---|---|
| FP16 only, 1e-2 | 240 / 436 / 677 | 549 / 871 | 1020 | 1.6e-05 |
| TF32 + FP16, 1e-4 | 233 / 422 / 664 | 535 / 858 | 994 | 1.6e-05 |
| FP32 + FP16, 1e-4 run time | 172 / 311 / 530 | 391 / 666 | 720 | 1.5e-06 |
| MXFP8 below FP16, 1e-4 run time | 172 / 316 / 527 | 414 / 652 | 712 | 2.0e-06 |
| FP32 + FP16, 1e-6 | 48 / 93 / 179 | 108 / 211 | 228 | 2.8e-07 |

**Hardware.** The GPUs run at 1200 MHz under load against a reported maximum
of 1965 MHz, with no throttle reason active; every number above is at that
clock. Changing it needs an administrator.

**Upstream on several GPUs** (`SM_scaling_main.txt`; Tflop/s, upstream `main`
then the branch, same options; relative error from N = 40960, where both codes
give the single-GPU residual on 4 GPUs in 9 of 9 runs):

| Tiers, accuracy | 143360, 2 GPUs | 143360, 4 | 204800, 4 | 286720, 4 | Relative error |
|---|---|---|---|---|---|
| FP16, 1e-2 | 334, 436 (+30 %) | 551, 677 (+23 %) | 680, 871 (+28 %) | 785, 1020 (+30 %) | 1.6e-05 |
| FP16 + FP8, 1e-2 | 214, 393 (+84 %) | 377, 620 (+65 %) | 411, 753 (+83 %) | 443, 869 (+96 %) | 1.4e-04 |
| FP32 + FP16, 1e-4 run time | 267, 311 (+17 %) | 464, 530 (+14 %) | 584, 666 (+14 %) | 675, 720 (+7 %) | 1.5e-06 |
| the same + FP8 | 177, 284 (+60 %) | 325, 481 (+48 %) | 362, 591 (+63 %) | 386, 655 (+69 %) | 2.0e-06 |
| FP32 + FP16, 1e-6 | 91, 93 (+2 %) | 176, 179 (+2 %) | 205, 211 (+3 %) | 220, 228 (+4 %) | 2.8e-07 |

Upstream crashed at start-up in 6 of its 28 attempts in this job (rerun); the
branch in none.

**NVFP4** (`84a51ea`). `nvfp4` is a format of `--mx_format` and `--mx_ladder`:
E2M1 elements in blocks of 16 with an E4M3 scale and one power-of-two scale per
tile, through cuBLASLt (`CUDA_R_4F_E2M1`, `VEC16_UE4M3`, "TN" only, alpha read on
the device). The encode and the emulation by value agree with the same
arithmetic on the host bit for bit; native against emulated GEMM at most
8.2e-07. On 8 streams at 2048^3: the GEMM alone 9.8 us (MXFP8 12.4, MXFP4
through CUTLASS 10.4), encoding both operands 19.5 us (11.2 and 11.4: the
largest magnitude of the tile is one more pass), together 32.6 us (25.3 and
18.8).

Factorizations (`NV_`, `NW_`, `NC_` files; Tflop/s at N = 143360 on one GPU,
relative error at N = 40960; MXFP4 with the scale rule that never clamps):

| Accuracy, decisions | FP16 only | MXFP4 (CUTLASS) | NVFP4 | MXFP8 + NVFP4 |
|---|---|---|---|---|
| 1e-2, before the run | 238.5, 1.6e-05 | lost (53461) | 220.0, 1.5e-04 | 219.7, 2.0e-04 |
| 1e-2, run time | 227.1, 1.6e-05 | lost (64591) | lost (126585) | lost (35037) |
| 1e-4, before the run | 76.4, 1.3e-06 | 76.8, 3.1e-06 | 75.4, 2.0e-06 | 75.4, 3.3e-06 |
| 1e-4, run time | 172.6, 1.5e-06 | 173.2, 2.4e-06 | 161.1, 2.0e-06 | 161.6, 2.3e-06 |
| 1e-6, before the run | 48.0, 2.8e-07 | 48.1, 1.1e-06 | 47.8, 7.2e-07 | 47.8, 7.2e-07 |
| 1e-6, run time | 88.7, 2.8e-07 | 89.2, 2.8e-07 | 86.9, 2.8e-07 | 86.9, 2.8e-07 |

MXFP4 and NVFP4 run the same GEMMs. NVFP4 keeps positive definiteness at 1e-2
with decisions before the run, at both sizes, where MXFP4 loses it at both,
and stays within the request at 1e-6. Native and emulated NVFP4 agree in 6 of
6 pairs at N = 40960 (residuals within 0.02 %). It is 1 to 8 % slower than
FP16 alone because of the second pass of its encode; a one-pass encode (the
codes do not depend on the scale of the tile while the scale of the block is a
normal E4M3 number) is the way to close that.

A build without CUTLASS (`-DHICMA_PARSEC_MX_CUTLASS=OFF`, `build-nocl`) passes
the four unit-test programs, runs `--mx_format mxfp8 --mx_ladder nvfp4` with
the same residuals to every printed digit (3.3e-06 and 2.3e-06 at 1e-4), and
refuses the formats that need CUTLASS with a message.

**Still to do.** A one-pass NVFP4 encode. Two MPI ranks and a CPU-only build
are untested. Constraint from the author: nothing added may change the flow of
the existing runs or tests; each new path sits behind its own option, and the
comparison with upstream `main` is the check.
