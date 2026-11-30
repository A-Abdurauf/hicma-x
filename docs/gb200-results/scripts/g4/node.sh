#!/bin/bash
# usage: node.sh <acc> <online|offline>   N = 286,720 (3D squared exponential, tile 2048) on the 4 GPUs of this node, one run at a time, all cores:
# upstream main and PR 15 without FP8 and with per-tile FP8, then MXFP8 and NVFP4 of the PR. First a run that every node does, to compare the nodes.
acc=$1; mode=$2; h=$(hostname -s); G=$HOME/mx-runs/pr15/g4; export LOGDIR=$G/logs; mkdir -p $LOGDIR; cd $HOME/mx-runs/pr15
out=$G/g4_${acc}_${mode}.txt; : > $out
nvidia-smi --query-gpu=clocks.current.graphics --format=csv,noheader,nounits -l 2 > $G/clock_$h.txt 2>/dev/null & smi=$!
M=$HOME/hicma-x-main/build-gsl; P=$HOME/hicma-x-pr15/build-gsl
GPUS=4 BUILD=$P ./run15.sh 3d286k 1.0e-4 offline g4_noderef_$h --fp8 0 >> $G/noderef.txt
GPUS=4 BUILD=$M ./run15.sh 3d286k $acc $mode g4_main_nofp8 --fp8 0 >> $out
GPUS=4 BUILD=$P ./run15.sh 3d286k $acc $mode g4_pr15_nofp8 --fp8 0 >> $out
GPUS=4 BUILD=$M ./run15.sh 3d286k $acc $mode g4_main_fp8 >> $out
GPUS=4 BUILD=$P ./run15.sh 3d286k $acc $mode g4_pr15_fp8 >> $out
GPUS=4 BUILD=$P ./run15.sh 3d286k $acc $mode g4_pr15_mxfp8 --mx_format mxfp8 >> $out
GPUS=4 BUILD=$P ./run15.sh 3d286k $acc $mode g4_pr15_nvfp4 --mx_format nvfp4 >> $out
kill $smi 2>/dev/null
echo "$h $acc $mode: clock under load, MHz (most frequent of the samples above 1000): $(awk '$1>1000' $G/clock_$h.txt | sort -n | uniq -c | sort -rn | head -1 | awk '{print $2}')" >> $G/clocks.txt
