#!/bin/bash
# 143k throughput with the branch-free rounding (commit 1f63ee4), tags *_enc3; compare with E (*_enc2)
cd ~/mx-runs
export BUILD=$HOME/hicma-x-mx/build-dev
for acc in 1.0e-4 1.0e-6; do for mode in online offline; do
  ./run.sh 3d143k $acc $mode nofp8_enc3 --fp8 0 | tee -a G_3d143k_enc3.txt
  for f in mxfp8 mxfp6_e2m3 mxfp6_e3m2 mxfp4; do ./run.sh 3d143k $acc $mode ${f}_enc3 --mx_format $f | tee -a G_3d143k_enc3.txt; done
done; done
