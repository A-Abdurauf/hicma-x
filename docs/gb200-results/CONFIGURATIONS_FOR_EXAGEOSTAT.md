# HiCMA-X on GB200: the six configurations to integrate and test

Status of 1 December 2026. For the application side (ExaGeoStat): which code, which flags, what to expect.
Accuracy comes first in every choice; throughput is given after it.

## 1. The six configurations

| Name | Code | Low tier below FP16 | Decisions |
|---|---|---|---|
| Offline-base | upstream `main`, as in the paper "Right Precision, Right Place" | FP8, unscaled (the FP8 of the paper) | before the factorization |
| Online-base | upstream `main`, as in the paper | FP8, unscaled (the FP8 of the paper) | per GEMM at run time |
| Offline-Tuned | branch `mx-native-copies` | none: FP64 / FP32 / FP16 only | before the factorization |
| Online-Tuned | branch `mx-native-copies` | none: FP64 / FP32 / FP16 only | per GEMM at run time |
| Offline-MX | branch `mx-native-copies` | MXFP8 | before the factorization |
| Online-MX | branch `mx-native-copies` | MXFP8 | per GEMM at run time |

The Tuned pair has no precision below FP16 at all: with accuracy first, that is the best setting without MX, and a per-tile FP8 tier would add error without adding speed over the MX pair. The MX pair is the Tuned pair plus an MXFP8 tier. NVFP4 exists in the code but is not part of these configurations: it brought no advantage in throughput or in accuracy.

Code:

- upstream `main`: `ecrc/hicma-x`, commit `6e987e3`. Not tuned.
- `mx-native-copies` (private fork, commit `7e7dfe4`): pull request 15 of `ecrc/hicma-x` (MXFP8 / NVFP4 on Blackwell, faster casts, review fixes; head `1452293`) plus the two options of the next pull request, `--gemm_emulation` and `--tile_copies`.
- Build on a GB200 node with `scripts/install_gb200.sh` (CUDA 13.1, `-DCMAKE_CUDA_ARCHITECTURES=100a`). `--mx_format` needs compute capability 10.0 and CUDA 12.9 or newer; `--gemm_emulation` needs cuBLAS 13.

## 2. The command of each configuration

Common part (tile size 2048 in all six):

```
./tests/testing_potrf_tlr --N <N> --NB 2048 --kind_of_problem 8 --sigma 1 --beta 0.1 --nu 0.5 --fixedacc <accuracy> \
    --band_dense_dp 1000 --adaptive_decision 1 --adaptive_memory 1 --gpus <n>
```

The matrix is the 2D Matern covariance with medium correlation (sigma 1, beta 0.1, nu 0.5; problem 8 needs a build with GSL). Every number of this note is for that matrix.

| Name | Flags added to the common part |
|---|---|
| Offline-base | `--adaptive_decision_runtime 0 --kind_of_cholesky 8 --fp8_scaling 0` |
| Online-base | `--adaptive_decision_runtime 1 --fp8_scaling 0` |
| Offline-Tuned | `--adaptive_decision_runtime 0 --kind_of_cholesky 8 --fp8 0 --gemm_emulation 2 --tile_copies 1 -- -mca device_cuda_memory_use 80` |
| Online-Tuned | `--adaptive_decision_runtime 1 --fp8 0 --gemm_emulation 2 --tile_copies 1 -- -mca device_cuda_memory_use 80` |
| Offline-MX | `--adaptive_decision_runtime 0 --kind_of_cholesky 8 --mx_format mxfp8 --gemm_emulation 2 --tile_copies 3 -- -mca device_cuda_memory_use 80` |
| Online-MX | `--adaptive_decision_runtime 1 --mx_format mxfp8 --gemm_emulation 2 --tile_copies 3 -- -mca device_cuda_memory_use 80` |

Every flag is a field of the same name in `hicma_parsec_params_t`; `-- -mca ...` is a PaRSEC parameter and must come last.

## 3. What the flags do, and the best value of each

| Flag | Meaning | Best value | Why |
|---|---|---|---|
| `--adaptive_decision_runtime` | 0: OFFLINE (with `--kind_of_cholesky 8`), 1: ONLINE (needs `N % NB == 0`) | both are kept | OFFLINE is the more accurate, ONLINE the faster |
| `--NB` | tile size | 2048 | 1024 is 21 to 78 % slower; 4096 is 4 to 16 % slower and less accurate at 1e-6 and tighter |
| `--fp8 0` | no tier below FP16 | Tuned: on | the most accurate setting at every requested accuracy |
| `--fp8_scaling 0` | the FP8 tier of the base code without a scale per tile, as in the paper | base only | it is the baseline; it fails at loose accuracy (tables below) |
| `--mx_format mxfp8` | low tier in MXFP8 (blocks of 32, power-of-two scale) | MX: `mxfp8` | the only MX format used; NVFP4 is slower and no more accurate |
| `--gemm_emulation <mask>` | math mode of the cuBLAS handles (`cublasSetMathMode`): 1 = FP64 GEMMs by fixed-point emulation (Ozaki scheme), 2 = FP32 GEMMs by 3 x BF16 on tensor cores, 4 = eager strategy (with 1 or 2) | 2 | lowers the error at 1e-4 and tighter by up to 7 times and makes the FP32 GEMM 2.7 times faster. Bit 1 changes nothing at tile 2048 (cuBLAS does not use it there); with bit 4 it is used and is no faster. All of 1, 2, 3, 5, 6, 7 run correctly |
| `--tile_copies <mask>` | the casts of a tile are made once per GPU and kept: 1 = the FP16 copy, 2 = the MXFP8 codes | Tuned: 1, MX: 3 | same results, fewer casts: up to 17 % faster at loose accuracy |
| `-- -mca device_cuda_memory_use 80` | PaRSEC's share of the GPU memory (default 95 %) | 80 with `--tile_copies` | the copies need GPU memory next to PaRSEC's (about 25 GiB at N = 143,360 on one GPU); `--tile_copies_mem <GiB>` limits them |

## 4. Accuracy: relative error ||A - L L^T|| / ||A|| at N = 40,960

Lower is better. Measured on GB200.

| Requested | Offline-base | Online-base | Offline-Tuned | Online-Tuned | Offline-MX | Online-MX |
|---|---|---|---|---|---|---|
| 1e-2 | fails | fails | 8.08e-06 | 8.08e-06 | 6.34e-05 | 1.84e-04 |
| 1e-4 | 1.88e-05 | 6.16e-04 | 5.04e-07 | 1.74e-06 | 5.07e-07 | 3.17e-06 |
| 1e-6 | 4.84e-07 | 4.14e-06 | 8.67e-08 | 9.49e-08 | 8.67e-08 | 9.63e-08 |
| 1e-8 | 2.29e-08 | 7.49e-08 | 4.86e-09 | 1.02e-08 | 4.86e-09 | 1.02e-08 |

- "fails": the factorization loses positive definiteness (the unscaled FP8 of the base). Online-base at 1e-4 is above its request.
- Most accurate at every request: Offline-Tuned. Against the base the Tuned pair is 37 and 354 times more accurate at 1e-4 (OFFLINE, ONLINE), 5.6 and 44 times at 1e-6, 4.7 and 7.3 times at 1e-8.
- The MX tier costs accuracy at 1e-2 and at 1e-4 ONLINE (inside the request) and is hardly used below 1e-4 OFFLINE and 1e-6 ONLINE, where the MX configurations give the errors of the Tuned ones.
- The gain of the Tuned and MX configurations at 1e-4 and tighter comes from `--gemm_emulation 2`.
- `--tile_copies` does not change the error (same digits in 16 of 16 pairs).

## 5. Throughput: Tflop/s at N = 143,360 on one GPU

One batch, one run each, GPU clock 1965 MHz (logged). Higher is better.

| Requested | Offline-base | Online-base | Offline-Tuned | Online-Tuned | Offline-MX | Online-MX |
|---|---|---|---|---|---|---|
| 1e-2 | fails | fails | 413.8 | 354.3 | 409.6 | 336.7 |
| 1e-4 | 93.3 | fails | 180.4 | 308.0 | 182.4 | 329.4 |
| 1e-6 | 59.9 | 108.2 | 106.5 | 219.2 | 115.4 | 223.1 |
| 1e-8 | 43.4 | 64.6 | 53.1 | 114.4 | 53.2 | 111.0 |

- "fails": not positive definite at this size (Online-base at 1e-4 is valid at N = 40,960 and fails at N = 143,360).
- Tuned over base where the base is valid: 1.9 times at 1e-4 OFFLINE, 1.8 and 2.0 times at 1e-6 (OFFLINE, ONLINE), 1.2 and 1.8 times at 1e-8.
- The base was run in a second batch on the same node and clock, with Tuned controls that reproduce the table (182.4 / 329.1 at 1e-4, 115.6 / 219.7 at 1e-6); single runs differ by up to 7 %.

Where the gain comes from (same batch, Tflop/s, OFFLINE / ONLINE):

| Requested | Pull request 15, no low tier | + `--gemm_emulation 2` | + `--tile_copies 1` (= Tuned) |
|---|---|---|---|
| 1e-2 | 345.1 / 327.3 | 352.5 / 319.4 | 413.8 / 354.3 |
| 1e-4 | 99.2 / 274.6 | 177.3 / 300.9 | 180.4 / 308.0 |
| 1e-6 | 59.7 / 125.6 | 113.6 / 208.3 | 106.5 / 219.2 |
| 1e-8 | 44.2 / 67.1 | 53.0 / 111.4 | 53.1 / 114.4 |

The emulation carries the gain at 1e-4 and tighter, the copies at 1e-2. MX without the copies: 356.0 / 328.8, 174.1 / 299.9, 109.4 / 213.7, 53.1 / 110.8.

On several GPUs (pull request 15 without the two new options, same matrix): 774 Tflop/s on 4 GPUs at N = 286,720 and 1,285 to 1,341 on 8 GPUs at N = 405,504, ONLINE at 1e-4. The Tuned and MX configurations were not run on several GPUs yet.

## 6. Checks of a configuration

At start-up the code refuses what cannot run, with a message: `--mx_format` without compute capability 10.0, CUDA 12.9 or tile rows that are a multiple of 4; a `--gemm_emulation` or `--tile_copies` mask outside its range, or `--gemm_emulation` without cuBLAS 13; ONLINE with `N % NB != 0`.

To confirm what a run did, read in its output: the line `mx_format= ... mx_native= ...`, the line `fp8= ... fp8_scaling= ... gemm_emulation= ... tile_copies= ...`, after the factorization `Number_of_GEMMs` per precision and `DENSE_FP8 GEMMs: format= ...`, and with `--tile_copies` the lines `Tile cache, device ...` (copies made, reuses, and "requests without memory", which must be 0 or small). Two settings are accepted silently and do nothing: bit 2 of `--tile_copies` without `--mx_format`, and copies that do not fit because PaRSEC's memory share was not lowered.

## 7. Where to test

- `gb200-001` and `gb200-002`: 4 GB200 GPUs and 144 cores each, GPU clock set to the maximum. Reported throughput comes from nodes whose clock is logged at 1965 MHz.
- 1, 2 and 4 GPUs: one node, `--gpus <n>`. 8 GPUs: two nodes with one MPI rank each; this needs a 16-line PaRSEC patch and the launch line of `docs/gb200-results/scripts/g8/run8.sh`, because the MPI of the cluster cannot read GPU memory.
- Accuracy runs (`--check`, N up to 65,536) can use any free GB200 node.

## 8. Plan after the integration

For the six configurations: accuracy at N = 40,960 and throughput at N = 143,360 on one GPU for 1e-2, 1e-4, 1e-6, 1e-8, then tighter requests (1e-9 and below) until the error stops following the request; then 2, 4 and 8 GPUs with the matrix grown so that each GPU holds the same share (N = 204,800 / 286,720 / 405,504).
