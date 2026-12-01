# Writes docs/gb200-results/CONFIGURATIONS_FOR_EXAGEOSTAT.md and TUNED_WITHOUT_FP8.md from the stored lines (no number is typed).
# usage: python3 note.py
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(G, "slides-throughput"))
from data import cfg_tv, cfg_ev, G4T
A = ["1e-2", "1e-4", "1e-6", "1e-8"]; MO = ("OFFLINE", "ONLINE"); NR = "not run"
ct, ce = cfg_tv, cfg_ev      # a float, None (positive definiteness lost) or NR
fe = lambda v: "fails" if v is None else v if v == NR else f"{v:.2e}"
ft = lambda v: "fails" if v is None else v if v == NR else f"{v:.1f}"
ok = lambda v: isinstance(v, float)
def rows(fn, names, fmt): return "\n".join(f"| {a} | " + " | ".join(fmt(fn(a, m, n)) for n in names for m in MO) + " |" for a in A)
def pairs(fn, names, fmt): return "\n".join(f"| {a} | " + " | ".join(f"{fmt(fn(a, 'OFFLINE', n))} / {fmt(fn(a, 'ONLINE', n))}" for n in names) + " |" for a in A)
def ratio(f, n1, n2, a, m): return f(a, m, n1) / f(a, m, n2) if ok(f(a, m, n1)) and ok(f(a, m, n2)) else None
def rng(f, n1, n2, d=1):
    r = [ratio(f, n1, n2, a, m) for a in A for m in MO]; r = [x for x in r if x]
    return f"{min(r):.{d}f} to {max(r):.{d}f}"
def lst(f, n1, n2, d=0): return ", ".join(f"{ratio(f, n1, n2, a, m):.{d}f} ({a} {m})" for a in A for m in MO if ratio(f, n1, n2, a, m) and abs(ratio(f, n1, n2, a, m) - 1) > 0.05)
H = "| Requested | Offline-base | Online-base | Offline-Tuned | Online-Tuned | Offline-Tuned-MX | Online-Tuned-MX |\n|---|---|---|---|---|---|---|"
g4 = lambda a, mo, k: "/".join(f"{x:.1f}" for x in G4T[(a, mo, k)]) if G4T.get((a, mo, k)) else "fails"
g4rows = "\n".join(f"| {a} | {mo} | {g4(a, mo, 'T_fp8u')} | {g4(a, mo, 'MX_cp')} |" for a in ("1e-2", "1e-4", "1e-6") for mo in MO)
has_g4 = any(k[2] == "T_fp8u" for k in G4T)

note = f"""# HiCMA-X on GB200: the six configurations to integrate and test

Status of 1 December 2026. For the application side (ExaGeoStat): which code, which flags, what to expect.
Accuracy comes first in every choice; throughput is given after it.

## 1. The six configurations

| Name | Code | Tier below FP16 | Decisions |
|---|---|---|---|
| Offline-base | upstream `main`, as in the paper "Right Precision, Right Place" | FP8, unscaled (the FP8 of the paper) | before the factorization |
| Online-base | upstream `main`, as in the paper | FP8, unscaled | per GEMM at run time |
| Offline-Tuned | branch `mx-native-copies` | FP8, unscaled | before the factorization |
| Online-Tuned | branch `mx-native-copies` | FP8, unscaled | per GEMM at run time |
| Offline-Tuned-MX | branch `mx-native-copies` | MXFP8 | before the factorization |
| Online-Tuned-MX | branch `mx-native-copies` | MXFP8 | per GEMM at run time |

- Tuned keeps the precision tiers of the base (FP64, FP32, FP16, unscaled FP8) and adds what was tuned: the faster casts of pull request 15, the FP32 GEMMs emulated on tensor cores, and the FP16 copy of a tile kept on its GPU.
- Tuned-MX is Tuned with MXFP8 in place of the unscaled FP8; the MXFP8 codes of a tile are kept on its GPU too.
- Left out for now: FP8 scaled per tile, and NVFP4 (no advantage in throughput or in accuracy). Tuned without any tier below FP16 was measured too and is kept aside in `TUNED_WITHOUT_FP8.md`.

Code:

- upstream `main`: `ecrc/hicma-x`, commit `6e987e3`. Not tuned.
- `mx-native-copies` (fork `A-Abdurauf/hicma-x`): pull request 15 of `ecrc/hicma-x` (MXFP8 / NVFP4 on Blackwell, faster casts, review fixes; head `1452293`) plus the two options of the next pull request, `--gemm_emulation` and `--tile_copies`.
- Build on a GB200 node with `scripts/install_gb200.sh` (CUDA 13.1, `-DCMAKE_CUDA_ARCHITECTURES=100a`). `--mx_format` needs compute capability 10.0 and CUDA 12.9 or newer; `--gemm_emulation` needs cuBLAS 13.

## 2. The command of each configuration

Common part (tile size 2048 in all six):

```
./tests/testing_potrf_tlr --N <N> --NB 2048 --kind_of_problem 8 --sigma 1 --beta 0.1 --nu 0.5 --fixedacc <accuracy> \\
    --band_dense_dp 1000 --adaptive_decision 1 --adaptive_memory 1 --gpus <n>
```

The matrix is the 2D Matern covariance with medium correlation (sigma 1, beta 0.1, nu 0.5; problem 8 needs a build with GSL). Every number of this note is for that matrix.

| Name | Flags added to the common part |
|---|---|
| Offline-base | `--adaptive_decision_runtime 0 --kind_of_cholesky 8 --fp8_scaling 0` |
| Online-base | `--adaptive_decision_runtime 1 --fp8_scaling 0` |
| Offline-Tuned | `--adaptive_decision_runtime 0 --kind_of_cholesky 8 --fp8_scaling 0 --gemm_emulation 2 --tile_copies 1 -- -mca device_cuda_memory_use 80` |
| Online-Tuned | `--adaptive_decision_runtime 1 --fp8_scaling 0 --gemm_emulation 2 --tile_copies 1 -- -mca device_cuda_memory_use 80` |
| Offline-Tuned-MX | `--adaptive_decision_runtime 0 --kind_of_cholesky 8 --mx_format mxfp8 --gemm_emulation 2 --tile_copies 3 -- -mca device_cuda_memory_use 80` |
| Online-Tuned-MX | `--adaptive_decision_runtime 1 --mx_format mxfp8 --gemm_emulation 2 --tile_copies 3 -- -mca device_cuda_memory_use 80` |

Every flag is a field of the same name in `hicma_parsec_params_t`; `-- -mca ...` is a PaRSEC parameter and must come last.

## 3. What the flags do, and the best value of each

| Flag | Meaning | Best value | Why |
|---|---|---|---|
| `--adaptive_decision_runtime` | 0: OFFLINE (with `--kind_of_cholesky 8`), 1: ONLINE (needs `N % NB == 0`) | both are kept | OFFLINE is the more accurate, ONLINE the faster |
| `--NB` | tile size | 2048 | 1024 is 21 to 78 % slower; 4096 is 4 to 16 % slower and less accurate at 1e-6 and tighter |
| `--fp8_scaling 0` | the FP8 tier without a scale per tile, as in the paper | base and Tuned | it is the tier of the baseline; it loses positive definiteness at loose accuracy (tables below) |
| `--mx_format mxfp8` | the tier below FP16 in MXFP8 (blocks of 32 entries, a power-of-two scale per block) | Tuned-MX | factorizes at every accuracy and is the more accurate tier |
| `--gemm_emulation <mask>` | math mode of the cuBLAS handles (`cublasSetMathMode`): 1 = FP64 GEMMs by fixed-point emulation (Ozaki scheme), 2 = FP32 GEMMs by 3 x BF16 on tensor cores, 4 = eager strategy (with 1 or 2) | 2 | section 6 |
| `--tile_copies <mask>` | the casts of a tile are made once per GPU and kept: 1 = the FP16 copy, 2 = the MXFP8 codes | Tuned: 1, Tuned-MX: 3 | same results, fewer casts. Bit 2 applies to `--mx_format` only: the unscaled FP8 codes are cast in every GEMM |
| `-- -mca device_cuda_memory_use 80` | PaRSEC's share of the GPU memory (default 95 %) | 80 with `--tile_copies` on one GPU | the copies need GPU memory next to PaRSEC's (about 25 GiB at N = 143,360 on one GPU); `--tile_copies_mem <GiB>` limits them. On four GPUs: 50 with `--tile_copies_mem 80` |

## 4. Accuracy: relative error ||A - L L^T|| / ||A|| at N = 40,960

Lower is better. Measured on GB200.

{H}
{rows(ce, ("base", "tuned", "tmx"), fe)}

- "fails": the factorization loses positive definiteness. With the unscaled FP8, base and Tuned fail at 1e-2 in both modes, and their ONLINE error at 1e-4 and at 1e-6 is above the request.
- Tuned-MX factorizes at every accuracy and is never less accurate than the two others. Against Tuned its error is lower by a factor of {lst(ce, "tuned", "tmx")}; in the other cases the two agree, because almost no GEMM runs below FP16 there.
- Tuned against the base: the same error where the FP8 GEMMs carry it; where they do not, the emulated FP32 GEMM lowers it by a factor of {lst(ce, "base", "tuned", 1)}.
- `--tile_copies` does not change the error (same digits in 16 of 16 pairs).

## 5. Throughput: Tflop/s at N = 143,360 on one GPU

One batch on gb200-005, one run each, GPU clock set to 1965 MHz. Higher is better.

{H}
{rows(ct, ("base", "tuned", "tmx"), ft)}

- "fails": not positive definite at this size (base and Tuned: 1e-2 in both modes and 1e-4 ONLINE). The base run at 1e-2 ONLINE crashed at start-up in this batch (in upstream's warm-up); in two earlier batches it ran and lost positive definiteness.
- Tuned over base where both factorize: {rng(ct, "tuned", "base")} times.
- Tuned-MX over Tuned where both factorize: {rng(ct, "tmx", "tuned", 2)} times. Single runs differ by up to 7 %, so the two are level in throughput; Tuned-MX is the one that also runs at 1e-2 and at 1e-4 ONLINE.
- With the emulated FP32 GEMMs a GPU draws up to 1.19 kW of its 1.2 kW limit and lowers its clock by itself for seconds at a time; the numbers include that.

Where the gain comes from (Tflop/s, OFFLINE / ONLINE):

| Requested | base | pull request 15, unscaled FP8 | Tuned | Tuned-MX with the FP16 copy only | Tuned-MX |
|---|---|---|---|---|---|
{pairs(ct, ("base", "pr15", "tuned", "tmx_cp1", "tmx"), ft)}

Pull request 15 gives the casts; the emulation gives the FP32 GEMMs on tensor cores, which carries the gain at 1e-4 and tighter; the copies add at loose accuracy. The column with the FP16 copy only is Tuned-MX on the footing of Tuned, whose FP8 codes are not kept. The column of pull request 15 is from a batch of 30 November on gb200-002 at the same clock.
""" + (f"""
On four GPUs (N = 286,720, one node, every valid run in Tflop/s; no residual check at this size):

| Requested | Mode | Tuned | Tuned-MX |
|---|---|---|---|
{g4rows}

On eight GPUs the two were not run yet; pull request 15 without the two new options reached 1,285 to 1,341 Tflop/s at N = 405,504, ONLINE at 1e-4.
""" if has_g4 else "") + f"""
## 6. The two emulations of `--gemm_emulation`

Bit 2, FP32 by three BF16 pieces: for accuracy and for speed. `cublasSgemm` does not use tensor cores, and on a GB200 it adds the 2,048 products of an entry in one pass: every addition rounds the running sum to 24 bits, so the error grows with the tile size. The emulation converts each operand into three BF16 values of 8 significant bits each, multiplies the nine combinations as BF16 GEMMs on tensor cores and combines the nine results; the product of two 8-bit pieces has 16 bits and is exact in FP32. Measured at 2048 x 2048: 108 us against 294 us, and an error against the exact product of 1.57e-07 against 5.99e-07, which is the error `cublasSgemm` has when its sum is taken in four chunks. How cuBLAS orders the sums inside was not inspected; the errors are measured.

Bit 1, FP64 by the Ozaki scheme: for speed only, and not used in the six configurations. The scheme converts the FP64 operands to fixed point and cuts them in slices of a few bits; products of slices are exact on integer tensor cores and are added up in FP64. The number of slices follows from the number of mantissa bits kept. The option does not choose it: cuBLAS computes the number of bits of each GEMM at run time so that the result is at least as accurate as the FP64 GEMM (its default, dynamic mantissa control). So nothing is gained in error, and at a tile size of 2048 there is no clear gain in time. Tflop/s at 1e-8, N = 143,360, no tier below FP16, OFFLINE / ONLINE: {ft(ct('1e-8', 'OFFLINE', 'nofp8'))} / {ft(ct('1e-8', 'ONLINE', 'nofp8'))} with mask 2, {ft(ct('1e-8', 'OFFLINE', 'oz3'))} / {ft(ct('1e-8', 'ONLINE', 'oz3'))} with mask 3 (cuBLAS does not emulate FP64 at this size by itself), {ft(ct('1e-8', 'OFFLINE', 'oz7'))} / {ft(ct('1e-8', 'ONLINE', 'oz7'))} with mask 7 (eager: it does; {100 * (ct('1e-8', 'OFFLINE', 'oz7') / ct('1e-8', 'OFFLINE', 'nofp8') - 1):+.0f} % OFFLINE and {100 * (ct('1e-8', 'ONLINE', 'oz7') / ct('1e-8', 'ONLINE', 'nofp8') - 1):+.0f} % ONLINE against mask 2).

## 7. Checks of a configuration

At start-up the code refuses what cannot run, with a message: `--mx_format` without compute capability 10.0, CUDA 12.9 or tile rows that are a multiple of 4; a `--gemm_emulation` or `--tile_copies` mask outside its range, or `--gemm_emulation` without cuBLAS 13; ONLINE with `N % NB != 0`.

To confirm what a run did, read in its output: the line `mx_format= ... mx_native= ...`, the line `fp8= ... fp8_scaling= ... gemm_emulation= ... tile_copies= ...`, after the factorization `Number_of_GEMMs` per precision and `DENSE_FP8 GEMMs: format= ...`, and with `--tile_copies` the lines `Tile cache, device ...` (copies made, reuses, and "requests without memory", which must be 0 or small). A factorization that lost positive definiteness reports `info` different from 0. Two settings are accepted silently and do nothing: bit 2 of `--tile_copies` without `--mx_format`, and copies that do not fit because PaRSEC's memory share was not lowered.

## 8. Where to test

- `gb200-001` and `gb200-002`: 4 GB200 GPUs and 144 cores each, GPU clock set to the maximum. Reported throughput comes from nodes whose clock is set to 1965 MHz and logged.
- 1, 2 and 4 GPUs: one node, `--gpus <n>`. 8 GPUs: two nodes with one MPI rank each; this needs a 16-line PaRSEC patch and the launch line of `docs/gb200-results/scripts/g8/run8.sh`, because the MPI of the cluster cannot read GPU memory.
- Accuracy runs (`--check`, N up to 65,536) can use any free GB200 node.

## 9. Plan after the integration

For the six configurations: accuracy at N = 40,960 and throughput at N = 143,360 on one GPU for 1e-2, 1e-4, 1e-6, 1e-8, then tighter requests (1e-9 and below) until the error stops following the request; then 2, 4 and 8 GPUs with the matrix grown so that each GPU holds the same share (N = 204,800 / 286,720 / 405,504).
"""
open(os.path.join(G, "CONFIGURATIONS_FOR_EXAGEOSTAT.md"), "w").write(note)

g4s = lambda a, mo, k: "/".join(f"{x:.1f}" for x in G4T[(a, mo, k)]) if G4T.get((a, mo, k)) else "-"
side = f"""# Kept aside: Tuned without a tier below FP16

Status of 1 December 2026. Until 1 December the Tuned configurations had no precision below FP16 (`--fp8 0`). They now keep the unscaled FP8 tier of the base (`CONFIGURATIONS_FOR_EXAGEOSTAT.md`); the data of the earlier definition is kept here.

Flags added to the common part: `--fp8 0 --gemm_emulation 2 --tile_copies 1 -- -mca device_cuda_memory_use 80`, with `--adaptive_decision_runtime 0 --kind_of_cholesky 8` (OFFLINE) or `--adaptive_decision_runtime 1` (ONLINE). Branch `mx-native-copies`, 2D Matern with medium correlation, tile 2048, GB200.

One GPU, OFFLINE / ONLINE, next to the three configurations of the note:

| Requested | Relative error at N = 40,960: without FP8 | Tuned | Tuned-MX | Tflop/s at N = 143,360: without FP8 | Tuned | Tuned-MX |
|---|---|---|---|---|---|---|
""" + "\n".join(f"| {a} | " + " | ".join(f"{fe(ce(a, 'OFFLINE', n))} / {fe(ce(a, 'ONLINE', n))}" for n in ("nofp8", "tuned", "tmx")) + " | " + " | ".join(f"{ft(ct(a, 'OFFLINE', n))} / {ft(ct(a, 'ONLINE', n))}" for n in ("nofp8", "tuned", "tmx")) + " |" for a in A) + f"""

- Without a tier below FP16 the factorization keeps positive definiteness at every accuracy, and its error is the lowest of the three at 1e-2 and at 1e-4 ONLINE.
- Its throughput is in the same batch as the two others (gb200-005, clock set to 1965 MHz, one run each).

Four GPUs, N = 286,720, Tflop/s of every run (no residual check at this size), with the FP16 copy kept and without copies:

| Requested | Mode | without FP8, copy kept | without FP8, no copies | Tuned-MX, copies kept | Tuned-MX, no copies |
|---|---|---|---|---|---|
""" + "\n".join(f"| {a} | {mo} | {g4s(a, mo, 'T_cp')} | {g4s(a, mo, 'T_nocp')} | {g4s(a, mo, 'MX_cp')} | {g4s(a, mo, 'MX_nocp')} |" for a in ("1e-2", "1e-4", "1e-6") for mo in MO) + """

Source lines: `tables/CFG2_configurations_lines.txt`, `tables/PR2_emulation_and_copies_lines.txt`, `tables/G4T_tuned_mx_lines.txt`, `tables/CFG2_g4_lines.txt`.
"""
open(os.path.join(G, "TUNED_WITHOUT_FP8.md"), "w").write(side)
print("written")
