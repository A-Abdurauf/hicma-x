#!/bin/bash
# usage: h16.sh <problem> <outfile>
# After the FP16 cast fix (one thread per 16 entries), build-dev. Suffix _h16.
#   nofp8_h16            FP32 / FP16
#   fp8_h16              FP32 / FP16 / FP8 with one scale per tile
#   t_m16_nolow_h16      FP16 tier in MXFP16 (unchanged kernels, same session)
#   t_sp_tf32_h16        FP32 tier on TF32, FP16
#   t_sp_tf32_fp8_h16    FP32 tier on TF32, FP16, FP8
cd ~/mx-runs
export BUILD=$HOME/hicma-x-mx/build-dev
prob=$1; out=$2; shift 2
for acc in ${ACCS:-1.0e-2 1.0e-4 1.0e-6 1.0e-8}; do for mode in offline online; do
  ./run.sh $prob $acc $mode nofp8_h16 --fp8 0 | tee -a $out
  ./run.sh $prob $acc $mode fp8_h16 | tee -a $out
  ./run.sh $prob $acc $mode t_m16_nolow_h16 --fp8 0 --mx_format_hp mxfp16 | tee -a $out
  ./run.sh $prob $acc $mode t_sp_tf32_h16 --fp8 0 --tensor_gemm 15 | tee -a $out
  ./run.sh $prob $acc $mode t_sp_tf32_fp8_h16 --tensor_gemm 15 | tee -a $out
done; done
