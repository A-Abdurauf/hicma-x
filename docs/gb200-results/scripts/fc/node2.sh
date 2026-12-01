#!/bin/bash
# gb200-002, full clock: the PR against upstream with unscaled FP8 (--fp8_scaling 0), one GPU per run, 4 at once.
F=$HOME/mx-runs/fc; nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu --format=csv,noheader,nounits -l 5 > $F/clock_node2.csv & smi=$!
$HOME/mx-runs/pr15/par15.sh $F/B2_unscaled.list $F/B2_unscaled.txt
kill $smi
