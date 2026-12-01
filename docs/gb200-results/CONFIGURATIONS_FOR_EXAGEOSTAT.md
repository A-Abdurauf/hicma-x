# HiCMA-X on GB200: the six configurations to integrate and test

Status of 1 December 2026. For the application side (ExaGeoStat): which code, which flags, what to expect.
Accuracy comes first in every choice below; throughput is given next to it.

## 1. Code

| Name | Where | What it is |
|---|---|---|
| Baseline | `ecrc/hicma-x`, `main` (`6e987e3`) | The code of the paper "Right Precision, Right Place", not tuned |
| PR 15 | `ecrc/hicma-x` pull request 15 (head `1452293`) | MXFP8 / NVFP4 low tier on Blackwell, faster casts, review fixes |
| Tuned | private fork, branch `mx-native-emu` (`76d76ca`) | PR 15 plus `--gemm_emulation` |

Build on a GB200 node: `scripts/install_gb200.sh` (CUDA 13.1, `-DCMAKE_CUDA_ARCHITECTURES=100a`).
Requirements: compute capability 10.0 (Blackwell) and CUDA 12.9 or newer for `--mx_format`; cuBLAS 13 for `--gemm_emulation`.

## 2. The flags

All configurations share

```
./tests/testing_potrf_tlr --N <N> --NB 2048 --kind_of_problem <problem> --fixedacc <accuracy> \
    --band_dense_dp 1000 --adaptive_decision 1 --adaptive_memory 1 --gpus <1|2|4>
```

The matrix of every number in this note is the 2D Matern covariance with medium correlation: sigma 1, beta 0.1, nu 0.5. In the test driver that is
`--kind_of_problem 8 --sigma 1 --beta 0.1 --nu 0.5` (needs a build with GSL). Weak (beta 0.03) and strong (beta 0.3) correlation were not run.

The configurations differ in the following flags. Every flag is a field of the same name in `hicma_parsec_params_t`, set by the option parser.

| # | Configuration | Code | Flags added |
|---|---|---|---|
| B1 | Baseline OFFLINE (paper) | Baseline | `--adaptive_decision_runtime 0 --kind_of_cholesky 8` |
| B2 | Baseline ONLINE (paper) | Baseline | `--adaptive_decision_runtime 1` |
| T1 | Tuned OFFLINE | Tuned | `--adaptive_decision_runtime 0 --kind_of_cholesky 8 --fp8 0 --gemm_emulation 2` |
| T2 | Tuned ONLINE | Tuned | `--adaptive_decision_runtime 1 --fp8 0 --gemm_emulation 2` |
| T3 | Tuned OFFLINE with MX | Tuned | `--adaptive_decision_runtime 0 --kind_of_cholesky 8 --mx_format mxfp8 --gemm_emulation 2` |
| T4 | Tuned ONLINE with MX | Tuned | `--adaptive_decision_runtime 1 --mx_format mxfp8 --gemm_emulation 2` |

What each flag does:

- `--adaptive_decision_runtime 0 --kind_of_cholesky 8`: OFFLINE, the precision of every GEMM is decided before the factorization.
- `--adaptive_decision_runtime 1`: ONLINE, the precision is decided per GEMM at run time. Needs `N % NB == 0`.
- `--fixedacc`: the requested accuracy. Tested from 1e-2 to 1e-9.
- `--fp8 0`: no tier below FP16 (FP64 / FP32 / FP16 only). Without it the low tier is FP8 scaled per tile; `--fp8_scaling 0` gives the unscaled FP8 of the paper.
- `--mx_format mxfp8`: the low tier runs in MXFP8 (blocks of 32 with a power-of-two scale). `nvfp4` also exists; it is slower and no more accurate. Needs tile rows that are a multiple of 4.
- `--gemm_emulation <mask>`: sets the math mode of the cuBLAS handles (`cublasSetMathMode`). 1 = FP64 GEMMs by fixed-point emulation (Ozaki scheme), 2 = FP32 GEMMs by 3 x BF16 on tensor cores, 4 = eager strategy with 1 or 2. 0 = none (default).

## 3. Why these values (the tuning)

- Tile size 2048. Tile 1024 is 21 to 78 % slower; tile 4096 is 4 to 16 % slower and less accurate at 1e-6 and tighter.
- `--gemm_emulation 2`, for accuracy and for throughput. It lowers the relative error at 1e-4 and tighter by up to 7 times (table below) and its FP32 GEMM takes 108 us against 294 us at tile size. Bit 1 (Ozaki FP64) changes nothing at tile 2048: cuBLAS does not use it there, and forcing it with bit 4 gives no gain on one stream. So: 2 for accuracy, 2 for throughput; 3 is safe and equal to 2 at this tile size; 6 and 7 are not recommended.
- MXFP8 as the MX format. NVFP4 is 5 to 13 % slower at loose accuracy; MXFP4 is not in PR 15 and equals MXFP8 in throughput with about twice its error at 1e-2.
- Everything else at its default: `--datatype_convert 0`, PaRSEC's 95 % of the GPU memory, all cores.
- Not included: the tile copies (FP16 copy and MXFP8 codes kept per tile). They are an experiment patch that trades GPU memory for up to 19 % at loose accuracy.

## 4. Accuracy: relative error ||A - L L^T|| / ||A||

2D Matern, medium correlation (sigma 1, beta 0.1, nu 0.5), N = 40,960, tile 2048. Measured; lower is better.

| Requested | B1 no low tier | B2 no low tier | T1 | T2 | T3 (MX) | T4 (MX) |
|---|---|---|---|---|---|---|
| 1e-2 | 8.08e-06 | 8.08e-06 | 8.08e-06 | 8.08e-06 | 6.34e-05 | 1.84e-04 |
| 1e-3 | 6.45e-06 | 7.51e-06 | 6.44e-06 | 7.53e-06 | 7.52e-06 | 2.71e-05 |
| 1e-4 | 6.93e-07 | 1.82e-06 | 5.04e-07 | 1.74e-06 | 5.07e-07 | 3.17e-06 |
| 1e-5 | 4.86e-07 | 5.55e-07 | 1.00e-07 | 2.65e-07 | 1.00e-07 | 3.24e-07 |
| 1e-6 | 4.84e-07 | 4.86e-07 | 8.67e-08 | 9.49e-08 | 8.67e-08 | 9.63e-08 |
| 1e-7 | 3.17e-07 | 4.40e-07 | 5.54e-08 | 7.17e-08 | 5.54e-08 | 7.17e-08 |
| 1e-8 | 2.29e-08 | 7.49e-08 | 4.86e-09 | 1.02e-08 | 4.86e-09 | 1.02e-08 |

- The baseline columns are with `--fp8 0`. With the baseline's own low tier (FP8 scaled per tile) the errors are 6.34e-05 / 1.84e-04 at 1e-2, 3.23e-06 at 1e-4 ONLINE, and the same as above from 1e-5 OFFLINE and 1e-7 ONLINE on.
- With the unscaled FP8 of the paper the factorization loses positive definiteness at 1e-2 and 1e-3 (and at 1e-4 ONLINE) on this matrix; do not use `--fp8_scaling 0` there.
- The MX tier costs accuracy at 1e-2 to 1e-4 (it stays inside the request) and is hardly used below 1e-4 OFFLINE and 1e-6 ONLINE, where T3 and T4 give the errors of T1 and T2.
- Most accurate at every request: T1 (OFFLINE, no low tier, emulation).

## 5. Throughput (Tflop/s), GPU clock at its maximum (1965 MHz)

Measured without `--gemm_emulation` (PR 15 as it is), 2D Matern with medium correlation. "upstream" is the baseline code with `--fp8 0`.

| GPUs, N | Requested | Mode | upstream | PR 15, no low tier | PR 15, MXFP8 |
|---|---|---|---|---|---|
| 1, 143,360 | 1e-4 | OFFLINE / ONLINE | 93.8 / 215.5 | 99.2 / 277.4 | 99.2 / 277.0 |
| 1, 143,360 | 1e-6 | OFFLINE / ONLINE | 59.8 / 113.7 | 60.1 / 125.4 | 60.0 / 124.8 |
| 1, 143,360 | 1e-8 | OFFLINE / ONLINE | 43.4 / 65.1 | 44.1 / 67.0 | 44.2 / 67.0 |
| 4, 286,720 | 1e-4 | OFFLINE / ONLINE | 394.5 / 762.4 | 417.8 / 773.5 | 417.9 / 772.1 |
| 4, 286,720 | 1e-6 | OFFLINE / ONLINE | 242.2 / 544.0 | 243.3 / 584.8 | 243.2 / 586.1 |
| 4, 286,720 | 1e-8 | OFFLINE / ONLINE | 175.6 / 295.1 | 178.9 / 307.7 | 178.4 / 308.6 |
| 8, 286,720 | 1e-4 | OFFLINE / ONLINE | 767.5 / 1149.2 | 810.9 / 1176.2 | 811.9 / 1167.8 |
| 8, 286,720 | 1e-6 | OFFLINE / ONLINE | 471.7 / 1012.5 | 473.6 / 1049.0 | 474.1 / 1051.9 |
| 8, 286,720 | 1e-8 | OFFLINE / ONLINE | 342.5 / 576.7 | 349.7 / 596.4 | 348.5 / 596.4 |
| 8, 405,504 | 1e-4 | ONLINE | 1276.9 | 1285.0 | 1341.1 |

With `--gemm_emulation 2` (the tuned configurations) the throughput is not measured yet on the full-clock nodes. First runs on another node, N = 143,360, one GPU, clock not verified, to be confirmed: 1e-6 OFFLINE 111 (60 without), 1e-6 ONLINE 217 (125 without), 1e-4 ONLINE with MXFP8 314 (277 without), 1e-8 OFFLINE 53 (44 without).

Two GPUs were not run at the full clock yet.

## 6. Where to test

- Nodes `gb200-001` and `gb200-002`: 4 GB200 GPUs and 144 cores each, GPU clock set to the maximum. Throughput is measured only there.
- 1, 2 and 4 GPUs: one node, `--gpus <n>`.
- 8 GPUs: two nodes, one MPI rank with 4 GPUs each. This needs a 16-line PaRSEC patch (`docs/gb200-results/scripts/g8/parsec_send_host_mirror.patch`), because the MPI of the cluster cannot read GPU memory, and the launch line of `docs/gb200-results/scripts/g8/run8.sh` (`mpirun -np 2 --map-by ppr:1:node --mca pml ucx`, `PARSEC_MCA_mpi_gpu_aware=0`).
- Accuracy runs (with `--check`, N up to 65,536) can use any free GB200 node.

## 7. Plan for the tests after the integration

For each of B1, B2, T1 to T4: accuracies 1e-2, 1e-4, 1e-6, 1e-8 on 1, 2, 4 and 8 GPUs, with the matrix growing with the number of GPUs so that each GPU holds the same share of it (N = 143,360 / 204,800 / 286,720 / 405,504; this is unrelated to the correlation, which stays medium), with the relative error at N = 40,960, and the accuracy pushed down (1e-9 and tighter) until the error stops following the request.
