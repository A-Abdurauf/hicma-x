#!/bin/bash
# Throughput on 1, 2 and 4 GPUs, and at larger sizes on 4. build-dev (every cast fix). Alone on the node.
cd ~/mx-runs; export BUILD=$HOME/hicma-x-mx/build-dev; out=SC_scaling.txt
dev() { case $1 in 1) echo 0 ;; 2) echo 0,1 ;; 4) echo 0,1,2,3 ;; esac; }
one() {   # one <problem> <gpus> <acc> <mode> <name> flags...
  local prob=$1 g=$2 acc=$3 mode=$4 name=$5; shift 5
  CUDA_VISIBLE_DEVICES=$(dev $g) GPUS=$g ./run.sh $prob $acc $mode g${g}_$name "$@" | tee -a $out
}
# 1. the residual does not depend on the number of GPUs: N = 40,960 with --check on 4 GPUs
for mode in offline online; do
  one 3d40k 4 1.0e-4 $mode nofp8 --fp8 0
  one 3d40k 4 1.0e-4 $mode mxfp8_nosat --mx_format mxfp8 --mx_scale_rule 1
  one 3d40k 4 1.0e-4 $mode t_sp_tf32 --fp8 0 --tensor_gemm 15
done
# 2. scaling
cases() {   # cases <problem> <gpus>
  one $1 $2 1.0e-2 offline nofp8 --fp8 0
  one $1 $2 1.0e-4 online  nofp8 --fp8 0
  one $1 $2 1.0e-4 online  mxfp8_nosat --mx_format mxfp8 --mx_scale_rule 1
  one $1 $2 1.0e-4 offline t_sp_tf32 --fp8 0 --tensor_gemm 15
  one $1 $2 1.0e-4 online  t_sp_tf32 --fp8 0 --tensor_gemm 15
  one $1 $2 1.0e-6 offline nofp8 --fp8 0
}
for g in 1 2 4; do cases 3d143k $g; done
for g in 4 2; do cases 3d204k $g; done
cases 3d286k 4
one 3d286k 2 1.0e-2 offline nofp8 --fp8 0
one 3d286k 2 1.0e-4 offline t_sp_tf32 --fp8 0 --tensor_gemm 15
exit 0
