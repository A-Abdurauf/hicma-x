#!/bin/bash
# The initial code (upstream main) on 2 and 4 GPUs, and at larger sizes on 4, next to the branch with FP8 per tile.
# Completes SC_scaling.txt (branch, no low tier). Alone on the node.
cd ~/mx-runs; out=SM_scaling_main.txt
dev() { case $1 in 1) echo 0 ;; 2) echo 0,1 ;; 4) echo 0,1,2,3 ;; esac; }
one() {   # one <build> <problem> <gpus> <acc> <mode> <name> flags...
  local b=$1 prob=$2 g=$3 acc=$4 mode=$5 name=$6; shift 6
  BUILD=$HOME/$b CUDA_VISIBLE_DEVICES=$(dev $g) GPUS=$g ./run.sh $prob $acc $mode g${g}_$name "$@" | tee -a $out
}
M=hicma-x-main/build; B=hicma-x-mx/build-dev
# 1. residual of the initial code on 4 GPUs, N = 40,960
for mode in offline online; do
  one $M 3d40k 4 1.0e-4 $mode nofp8_main --fp8 0
  one $M 3d40k 4 1.0e-4 $mode fp8_main
  one $B 3d40k 4 1.0e-4 $mode fp8
done
one $M 3d40k 4 1.0e-2 offline nofp8_main --fp8 0
one $M 3d40k 4 1.0e-2 offline fp8_main
one $B 3d40k 4 1.0e-2 offline fp8
# 2. scaling
cases() {   # cases <problem> <gpus>
  one $M $1 $2 1.0e-2 offline nofp8_main --fp8 0
  one $M $1 $2 1.0e-2 offline fp8_main
  one $B $1 $2 1.0e-2 offline fp8
  one $M $1 $2 1.0e-4 online  nofp8_main --fp8 0
  one $M $1 $2 1.0e-4 online  fp8_main
  one $B $1 $2 1.0e-4 online  fp8
  one $M $1 $2 1.0e-6 offline nofp8_main --fp8 0
}
for g in 2 4; do cases 3d143k $g; done
cases 3d204k 4
cases 3d286k 4
exit 0
