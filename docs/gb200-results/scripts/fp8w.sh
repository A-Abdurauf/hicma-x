#!/bin/bash
# 143k with the word-store plain FP8 cast (commit 02b1c8d, build/), tags *_fp8w; compare with A/E (fp8, fp8_unscaled) and G
cd ~/mx-runs
export BUILD=$HOME/hicma-x-mx/build
for acc in 1.0e-4 1.0e-6 1.0e-2; do for mode in online offline; do
  ./run.sh 3d143k $acc $mode nofp8_fp8w --fp8 0 | tee -a H_3d143k_fp8w.txt
  ./run.sh 3d143k $acc $mode fp8_fp8w | tee -a H_3d143k_fp8w.txt
  ./run.sh 3d143k $acc $mode fp8_unscaled_fp8w --fp8_scaling 0 | tee -a H_3d143k_fp8w.txt
  ./run.sh 3d143k $acc $mode mxfp8_fp8w --mx_format mxfp8 | tee -a H_3d143k_fp8w.txt
done; done
