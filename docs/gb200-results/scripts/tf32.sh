#!/bin/bash
# usage: tf32.sh <problem> <outfile>
# The FP32 tier on plain TF32 (cublasGemmEx COMPUTE_32F_FAST_TF32 on the FP32
# tiles, no cast): --tensor_gemm 15, which the adaptive decisions used to drop.
# Compare with t_sp16 (cast to MXFP16, then the same TF32 GEMM). build-dev.
#   t_sp_tf32        FP32 tier on TF32, FP16 kept
#   t_sp_tf32_hp16   the same, FP16 tier in MXFP16
cd ~/mx-runs
export BUILD=$HOME/hicma-x-mx/build-dev
prob=$1; out=$2
for acc in 1.0e-4 1.0e-6 1.0e-8 1.0e-9; do for mode in offline online; do
  ./run.sh $prob $acc $mode t_sp_tf32 --fp8 0 --tensor_gemm 15 | tee -a $out
  ./run.sh $prob $acc $mode t_sp_tf32_hp16 --fp8 0 --tensor_gemm 15 --mx_format_hp mxfp16 | tee -a $out
done; done
