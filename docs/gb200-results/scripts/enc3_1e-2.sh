#!/bin/bash
# 143k at accuracy 1e-2 with the branch-free rounding (commit 1f63ee4): both scale rules, tags *_enc3
cd ~/mx-runs
export BUILD=$HOME/hicma-x-mx/build-dev
for mode in online offline; do
  ./run.sh 3d143k 1.0e-2 $mode nofp8_enc3 --fp8 0 | tee -a G_3d143k_enc3.txt
  for f in mxfp8 mxfp6_e2m3 mxfp6_e3m2 mxfp4; do
    ./run.sh 3d143k 1.0e-2 $mode ${f}_enc3 --mx_format $f | tee -a G_3d143k_enc3.txt
    ./run.sh 3d143k 1.0e-2 $mode ${f}_nosat_enc3 --mx_format $f --mx_scale_rule 1 | tee -a G_3d143k_enc3.txt
  done
done
