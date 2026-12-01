# Writes docs/gb200-results/PR2_DESCRIPTION.md (title and description of the second pull request) from the stored lines.
# usage: python3 pr.py
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(G, "slides-throughput"))
from data import cfg_tv, cfg_ev, G4T
A = ["1e-2", "1e-4", "1e-6", "1e-8"]; MO = ("OFFLINE", "ONLINE"); NR = "not run"
ct, ce = cfg_tv, cfg_ev      # a float, None (positive definiteness lost) or NR
fe = lambda v: "fails" if v is None else v if v == NR else f"{v:.2e}"
ft = lambda v: "fails" if v is None else v if v == NR else f"{v:.1f}"
def pairs(fn, names, fmt): return "\n".join(f"| {a} | " + " | ".join(f"{fmt(fn(a, 'OFFLINE', n))} / {fmt(fn(a, 'ONLINE', n))}" for n in names) + " |" for a in A)
g4 = lambda a, mo, k: "/".join(f"{x:.0f}" for x in G4T[(a, mo, k)]) if G4T.get((a, mo, k)) else "fails"
has_g4 = any(k[2] == "T_fp8u" for k in G4T)
g4txt = ("\nFour GPUs of one node, N = 286,720, Tflop/s of every valid run (no residual check at this size):\n\n| Requested | Mode | Tuned | Tuned-MX |\n|---|---|---|---|\n"
         + "\n".join(f"| {a} | {mo} | {g4(a, mo, 'T_fp8u')} | {g4(a, mo, 'MX_cp')} |" for a in ("1e-2", "1e-4", "1e-6") for mo in MO)
         + "\n\nPull request 15 alone at 1e-4: 418 OFFLINE, 774 ONLINE.\n") if has_g4 else ""

text = f"""# Title

Add --gemm_emulation and --tile_copies: FP32 GEMMs on tensor cores, and the casts of a tile kept on the GPU

# Description

Two options for the GPU GEMMs of kinds 8, 9 and 10. Both are off by default, and a run without them is unchanged.

**Depends on #15.** This branch is `mx-native-clean`, the head of #15 (`1452293`), plus the commits of this pull request. Until #15 is merged GitHub lists its commits here too. The change of this pull request alone:

- https://github.com/A-Abdurauf/hicma-x/compare/mx-native-clean...mx-native-copies
- or, in "Files changed", choose the commits after `1452293` under "Changes from".

## `--gemm_emulation <mask>`

Sets the math mode of the cuBLAS handles (`cublasSetMathMode`, cuBLAS 13), so that FP32 and FP64 GEMMs run on tensor cores:

- `1`: FP64 GEMMs by fixed-point emulation (the Ozaki scheme).
- `2`: FP32 GEMMs by three BF16 pieces per operand.
- `4`, with `1` or `2`: the eager strategy. By default cuBLAS emulates only where it expects a gain; with this bit it emulates wherever it can.

**Bit 2 is for accuracy and for speed.** With it an FP32 GEMM of a 2048 x 2048 tile takes 108 us against 294 us on a GB200, and its error against the exact product is 1.57e-07 against 5.99e-07.

- `cublasSgemm` does not use tensor cores, and on this GPU it takes the sum of the k products of an entry in one pass (its result equals that sum computed on the host bit for bit). Every addition rounds the running sum to 24 bits, so the error grows with k.
- The emulation (`CUBLAS_FP32_EMULATED_BF16X9_MATH`) converts each operand into three BF16 values of 8 significant bits each and runs the nine combinations as BF16 GEMMs on tensor cores. A product of two pieces has 16 bits and is exact in FP32, and the nine partial sums are combined at the end, so the long sum is no longer one 24-bit running sum.
- Measured against the exact product (positive entries), `cublasSgemm` / `cublasSgemm` in four chunks along k / emulation: 5.99e-07 / 1.58e-07 / 1.57e-07 at 2048, 4.28e-07 / 1.17e-07 / 1.17e-07 at 1024. FP64 rounded to FP32 gives 2.7e-08, so the emulation is more accurate than `cublasSgemm`, not exact.

The splitting is what the cuBLAS header states; the order of the sums inside cuBLAS was not inspected, the errors are measured.

**Bit 1 is for speed only.** The Ozaki scheme converts the FP64 operands to fixed point and cuts them in slices of a few bits; products of slices are exact on integer tensor cores and are added up in FP64. The number of slices follows from the number of mantissa bits kept. The option does not choose it: it leaves cuBLAS's default (dynamic mantissa control), which computes the number of bits at run time so that the result is at least as accurate as the FP64 GEMM. So nothing is gained in error, and at a tile size of 2048 there is no clear gain in time. Tflop/s at 1e-8, N = 143,360, no tier below FP16, OFFLINE / ONLINE: {ft(ct('1e-8', 'OFFLINE', 'nofp8'))} / {ft(ct('1e-8', 'ONLINE', 'nofp8'))} with mask 2, {ft(ct('1e-8', 'OFFLINE', 'oz3'))} / {ft(ct('1e-8', 'ONLINE', 'oz3'))} with mask 3 (cuBLAS does not emulate FP64 at this size by itself), {ft(ct('1e-8', 'OFFLINE', 'oz7'))} / {ft(ct('1e-8', 'ONLINE', 'oz7'))} with mask 7 (eager: it does; {100 * (ct('1e-8', 'OFFLINE', 'oz7') / ct('1e-8', 'OFFLINE', 'nofp8') - 1):+.0f} % OFFLINE and {100 * (ct('1e-8', 'ONLINE', 'oz7') / ct('1e-8', 'ONLINE', 'nofp8') - 1):+.0f} % ONLINE against mask 2). The bit is offered for larger tiles, where a 4096 x 4096 GEMM gained 1.5 to 1.8 times in one kernel test and nothing in another; the value to use at 2048 is `2`.

## `--tile_copies <mask>`

Kinds 8 and 10 store the tiles their GEMMs read in FP32 or FP64, so every FP16 or low-tier GEMM casts both operands. With `--tile_copies` the first GEMM that needs a cast of a tile on a GPU makes it and the others reuse it:

- `1`: the FP16 copy.
- `2`: the MXFP8 or NVFP4 codes and scales of `--mx_format`.

The copies take GPU memory next to PaRSEC's share (lower it with `-- -mca device_cuda_memory_use`), up to `--tile_copies_mem` GiB per GPU; a GEMM that finds no room casts as before. A copy is kept until the end of the factorization. The FP8 codes of the tier without `--mx_format` are not kept.

## Results on GB200

2D Matern (`--kind_of_problem 8 --sigma 1 --beta 0.1 --nu 0.5`), tile 2048, one GPU, GPU clock set to 1965 MHz. Three configurations, each OFFLINE (`--adaptive_decision_runtime 0 --kind_of_cholesky 8`) and ONLINE (`--adaptive_decision_runtime 1`):

- base: `main` with `--fp8_scaling 0` (the unscaled FP8 of the paper);
- Tuned: this branch with `--fp8_scaling 0 --gemm_emulation 2 --tile_copies 1 -- -mca device_cuda_memory_use 80`;
- Tuned-MX: this branch with `--mx_format mxfp8 --gemm_emulation 2 --tile_copies 3 -- -mca device_cuda_memory_use 80`.

Relative error at N = 40,960, OFFLINE / ONLINE ("fails": positive definiteness lost):

| Requested | base | Tuned | Tuned-MX |
|---|---|---|---|
{pairs(ce, ("base", "tuned", "tmx"), fe)}

Tflop/s at N = 143,360, OFFLINE / ONLINE, one run each:

| Requested | base | #15 with `--fp8_scaling 0` | Tuned | Tuned-MX with `--tile_copies 1` | Tuned-MX |
|---|---|---|---|---|---|
{pairs(ct, ("base", "pr15", "tuned", "tmx_cp1", "tmx"), ft)}

The emulation carries the gain at 1e-4 and tighter, the copies at loose accuracy. With the emulated FP32 GEMMs a GPU draws up to 1.19 kW of its 1.2 kW limit and lowers its clock by itself for seconds at a time; the numbers include that.
{g4txt}
## Checks

- `tests/testing_mx_quant`, `testing_mx_native` and `testing_fp8_cast` pass.
- Every mask of `--gemm_emulation` (1, 2, 3, 5, 6, 7) runs at 1e-8; masks outside the range and `--tile_copies 4` are refused at start-up.
- `--tile_copies` gives the relative error of the run without copies to all digits in every pair checked (FP16, MXFP8, NVFP4, with a 1 GiB limit, with and without the emulation).

## Limits

- `--gemm_emulation` needs cuBLAS 13 and was run on compute capability 10.0 only.
- The copies are not freed during the factorization, and PaRSEC's memory share is lowered by hand.
- Eight GPUs (two nodes) were not run with the two options yet.
"""
open(os.path.join(G, "PR2_DESCRIPTION.md"), "w").write(text)
# the description alone, for "Copy raw file" on GitHub: nothing to select or trim before pasting it into the pull request
body = text.split("# Description\n\n", 1)[1].rstrip("\n") + "\n\n🤖 Generated with [Claude Code](https://claude.com/claude-code)\n\nhttps://claude.ai/code/session_01K9KajxKmGhF9txY7epDjnK\n"
open(os.path.join(G, "PR16_BODY.md"), "w").write(body)
print("written")
