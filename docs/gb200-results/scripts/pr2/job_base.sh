#!/bin/bash
# The base configurations with the unscaled FP8 of the paper (upstream main, --fp8_scaling 0): throughput at N = 143,360 with a Tuned control, clock logged.
R=$HOME/mx-runs/pr2
nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu --format=csv,noheader,nounits -l 5 > $R/clock_base.csv & smi=$!
CHECK=0 $HOME/mx-runs/pr15/par15.sh $R/base_thr.list $R/base_thr.txt
kill $smi
