#!/bin/bash
# The redefined configurations on one GPU of gb200-005 (clock and power logged every second), N = 143,360, 2D Matern medium correlation, 4 runs at once:
#   c2_Bu       base: upstream main, unscaled FP8 (--fp8_scaling 0)
#   c2_T        Tuned: branch mx-native-copies, unscaled FP8, FP32 emulated, FP16 copy kept
#   c2_TMX      Tuned-MX: MXFP8 tier, FP32 emulated, FP16 copy and MXFP8 codes kept     c2_TMX_cp1: the same with the FP16 copy only (like for like with c2_T)
#   c2_T_nofp8  Tuned without a tier below FP16 (kept aside)                             c2_oz3, c2_oz7: --gemm_emulation 3 and 7 at 1e-8 (FP64 by the Ozaki scheme)
source /etc/profile 2>/dev/null
R=$HOME/mx-runs/cfg2
nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu,power.draw --format=csv,noheader,nounits -lms 1000 > $R/clock_thr.csv & smi=$!
CHECK=0 $HOME/mx-runs/pr15/par15.sh $R/thr.list $R/thr.txt
kill $smi
