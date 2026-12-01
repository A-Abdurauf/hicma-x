#!/bin/bash
# Throughput against accuracy, indicative (a free node, clock logged): N = 143,360, 2D Matern medium correlation, one GPU per run, 4 at once.
# ov_B upstream as it is (FP8 per tile), ov_P_no PR 15 without a low tier, ov_T_* the tuned configurations (emulation 2), *_cp with --tile_copies.
R=$HOME/mx-runs/pr2
nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu --format=csv,noheader,nounits -l 5 > $R/clock_thr.csv & smi=$!
CHECK=0 $HOME/mx-runs/pr15/par15.sh $R/thr.list $R/thr.txt
kill $smi
