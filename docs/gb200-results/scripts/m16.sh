#!/bin/bash
# usage: m16.sh <problem> <outfile> [base]
# MXFP16 (FP16 elements, E8M0 scale per 32, multiplied in TF32) in place of the FP16 tier
# (commit b6af552, build/). With "base" also the two baselines on the same binary.
cd ~/mx-runs
export BUILD=$HOME/hicma-x-mx/build
prob=$1; out=$2
for acc in 1.0e-2 1.0e-4 1.0e-6; do for mode in offline online; do
  if [ "$3" = base ]; then
    ./run.sh $prob $acc $mode nofp8_k --fp8 0 | tee -a $out
    ./run.sh $prob $acc $mode fp8_k | tee -a $out
  fi
  ./run.sh $prob $acc $mode t_m16_nolow       --fp8 0 --mx_format_hp mxfp16 | tee -a $out
  ./run.sh $prob $acc $mode t_m16_fp8         --mx_format_hp mxfp16 | tee -a $out
  ./run.sh $prob $acc $mode t_m16_mxfp8_nosat --mx_format_hp mxfp16 --mx_format mxfp8 --mx_scale_rule 1 | tee -a $out
  ./run.sh $prob $acc $mode t_m16_mxfp4_nosat --mx_format_hp mxfp16 --mx_format mxfp4 --mx_scale_rule 1 | tee -a $out
done; done
