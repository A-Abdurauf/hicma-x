# Kept aside: Tuned without a tier below FP16

Status of 1 December 2026. Until 1 December the Tuned configurations had no precision below FP16 (`--fp8 0`). They now keep the unscaled FP8 tier of the base (`CONFIGURATIONS_FOR_EXAGEOSTAT.md`); the data of the earlier definition is kept here.

Flags added to the common part: `--fp8 0 --gemm_emulation 2 --tile_copies 1 -- -mca device_cuda_memory_use 80`, with `--adaptive_decision_runtime 0 --kind_of_cholesky 8` (OFFLINE) or `--adaptive_decision_runtime 1` (ONLINE). Branch `mx-native-copies`, 2D Matern with medium correlation, tile 2048, GB200.

One GPU, OFFLINE / ONLINE, next to the three configurations of the note:

| Requested | Relative error at N = 40,960: without FP8 | Tuned | Tuned-MX | Tflop/s at N = 143,360: without FP8 | Tuned | Tuned-MX |
|---|---|---|---|---|---|---|
| 1e-2 | 8.08e-06 / 8.08e-06 | fails / fails | 6.34e-05 / 1.84e-04 | 413.7 / 328.8 | fails / fails | 420.2 / 349.8 |
| 1e-4 | 5.04e-07 / 1.74e-06 | 1.88e-05 / 6.16e-04 | 5.07e-07 / 3.17e-06 | 178.2 / 337.1 | 178.8 / fails | 173.3 / 336.5 |
| 1e-6 | 8.67e-08 / 9.49e-08 | 8.67e-08 / 4.05e-06 | 8.67e-08 / 9.63e-08 | 107.0 / 228.9 | 110.4 / 215.0 | 111.1 / 219.5 |
| 1e-8 | 4.86e-09 / 1.02e-08 | 4.86e-09 / 1.02e-08 | 4.86e-09 / 1.02e-08 | 53.1 / 112.8 | 53.2 / 109.7 | 53.1 / 115.8 |

- Without a tier below FP16 the factorization keeps positive definiteness at every accuracy, and its error is the lowest of the three at 1e-2 and at 1e-4 ONLINE.
- Its throughput is in the same batch as the two others (gb200-005, clock set to 1965 MHz, one run each).

Four GPUs, N = 286,720, Tflop/s of every run (no residual check at this size), with the FP16 copy kept and without copies:

| Requested | Mode | without FP8, copy kept | without FP8, no copies | Tuned-MX, copies kept | Tuned-MX, no copies |
|---|---|---|---|---|---|
| 1e-2 | OFFLINE | 1247.0/1180.5 | 1137.2 | 1209.5/1140.3/1204.8 | 1096.2 |
| 1e-2 | ONLINE | 797.2/807.4 | 757.2 | 844.2/793.2/819.0 | 787.4 |
| 1e-4 | OFFLINE | 749.3/748.1 | 725.5 | 751.9/751.5/746.5 | 727.4 |
| 1e-4 | ONLINE | 820.8/780.8 | 772.6 | 839.2/793.2/809.2 | 765.3 |
| 1e-6 | OFFLINE | 437.9/438.0 | 435.3 | 438.0/436.6/436.7 | 435.3 |
| 1e-6 | ONLINE | 756.1/814.8 | 776.2 | 751.7/742.8/762.3 | 748.1 |

Source lines: `tables/CFG2_configurations_lines.txt`, `tables/PR2_emulation_and_copies_lines.txt`, `tables/G4T_tuned_mx_lines.txt`, `tables/CFG2_g4_lines.txt`.
