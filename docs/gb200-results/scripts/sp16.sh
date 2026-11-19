#!/bin/bash
# usage: sp16.sh <problem> <outfile>
# The FP32 tier in MXFP16 (cast + TF32 GEMM), commit of --mx_format_sp, build/.
#   nofp8_s          baseline: FP64 / FP32 / FP16
#   t_sp16           FP32 -> MXFP16, FP16 kept
#   t_sp16_hp16      FP32 and FP16 -> MXFP16
#   t_sp16_hp16_fp8  the same with FP8 (one scale per tile) below
#   fp8_s            baseline with FP8 below
cd ~/mx-runs
export BUILD=$HOME/hicma-x-mx/build
prob=$1; out=$2
for acc in 1.0e-4 1.0e-6 1.0e-8 1.0e-9; do for mode in offline online; do
  ./run.sh $prob $acc $mode nofp8_s --fp8 0 | tee -a $out
  ./run.sh $prob $acc $mode t_sp16 --fp8 0 --mx_format_sp mxfp16 | tee -a $out
  ./run.sh $prob $acc $mode t_sp16_hp16 --fp8 0 --mx_format_sp mxfp16 --mx_format_hp mxfp16 | tee -a $out
  ./run.sh $prob $acc $mode fp8_s | tee -a $out
  ./run.sh $prob $acc $mode t_sp16_hp16_fp8 --mx_format_sp mxfp16 --mx_format_hp mxfp16 | tee -a $out
done; done
