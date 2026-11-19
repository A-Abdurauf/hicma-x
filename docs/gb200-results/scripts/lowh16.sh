#!/bin/bash
# 143k: the low tiers again after the FP16 cast fix (build-dev), tags *_h16; nofp8_h16 and fp8_h16 are in Q
cd ~/mx-runs
export BUILD=$HOME/hicma-x-mx/build-dev
for acc in 1.0e-2 1.0e-4 1.0e-6; do for mode in offline online; do
  ./run.sh 3d143k $acc $mode fp8_unscaled_h16 --fp8_scaling 0 | tee -a S_3d143k_lowh16.txt
  for f in mxfp8 mxfp6_e2m3 mxfp6_e3m2 mxfp4; do ./run.sh 3d143k $acc $mode ${f}_h16 --mx_format $f | tee -a S_3d143k_lowh16.txt; done
done; done
