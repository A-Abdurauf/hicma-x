#!/bin/bash
# 143k at accuracy 1e-2 with the faster encode, completing table E (tags *_enc2)
cd ~/mx-runs
export BUILD=$HOME/hicma-x-mx/build-dev
for mode in offline online; do
  ./run.sh 3d143k 1.0e-2 $mode nofp8_enc2 --fp8 0 | tee -a E_3d143k_enc2.txt
  ./run.sh 3d143k 1.0e-2 $mode fp8_enc2 | tee -a E_3d143k_enc2.txt
  for f in mxfp8 mxfp6_e2m3 mxfp6_e3m2 mxfp4; do ./run.sh 3d143k 1.0e-2 $mode ${f}_enc2 --mx_format $f | tee -a E_3d143k_enc2.txt; done
done
