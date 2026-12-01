#!/bin/bash
# gb200-001, full clock: MXFP4 as a drop-in for MXFP8 on the branch mx-formats (one GPU per run, 4 at once), with the kernel timings first.
F=$HOME/mx-runs/fc; nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu --format=csv,noheader,nounits -l 5 > $F/clock_node1.csv & smi=$!
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
( cd $HOME/hicma-x-mx/build && CUDA_VISIBLE_DEVICES=0 ./tests/testing_mx_native --time > $F/mx_native_time_mxformats.txt 2>&1 )
$HOME/mx-runs/pr15/par15.sh $F/B1_mxfp4.list $F/B1_mxfp4.txt
$HOME/mx-runs/pr15/par15.sh $F/B1r_mxfp4_residuals.list $F/B1r_mxfp4_residuals.txt
kill $smi
