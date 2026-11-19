#!/bin/bash
# usage: batch.sh <case> <set: base|emul|native|all> [modes...]
# Runs the low-tier variants of testing_potrf_tlr through run.sh.
cd ~/mx-runs
case_=$1; set_=$2; shift 2
modes=${@:-online offline}
for mode in $modes; do
  if [ $set_ = base ] || [ $set_ = all ]; then
    ./run.sh $case_ $mode nofp8 --fp8 0
    ./run.sh $case_ $mode fp8native
    ./run.sh $case_ $mode fp8emul --mx_emulate 1
    ./run.sh $case_ $mode fp8native_unscaled --fp8_scaling 0
    ./run.sh $case_ $mode fp8emul_unscaled --mx_emulate 1 --fp8_scaling 0
  fi
  for f in mxfp8 mxfp6_e2m3 mxfp6_e3m2 mxfp4; do
    if [ $set_ = emul ] || [ $set_ = all ]; then ./run.sh $case_ $mode ${f}emul --mx_emulate 1 --mx_format $f; fi
    if [ $set_ = native ] || [ $set_ = all ]; then ./run.sh $case_ $mode ${f}native --mx_format $f; fi
  done
  if [ $set_ = native ] || [ $set_ = all ]; then ./run.sh $case_ $mode mxfp8native_cutlass --mx_format mxfp8 --mx_backend cutlass; fi
done
