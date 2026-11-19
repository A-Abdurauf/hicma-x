#!/bin/bash
# The other low tiers on the build with the new casts and encode (build-dev), N = 143,360, for a like-for-like table.
cd ~/mx-runs; export BUILD=$HOME/hicma-x-mx/build-dev; out=Z2_cast4_lowtiers.txt
for acc in 1.0e-2 1.0e-4 1.0e-6; do for mode in offline online; do
  ./run.sh 3d143k $acc $mode fp8_unscaled_c4 --fp8_scaling 0 | tee -a $out
  for f in mxfp6_e2m3 mxfp6_e3m2; do ./run.sh 3d143k $acc $mode ${f}_c4 --mx_format $f | tee -a $out; done
  for f in mxfp8 mxfp4; do ./run.sh 3d143k $acc $mode ${f}_nosat_c4 --mx_format $f --mx_scale_rule 1 | tee -a $out; done
done; done
# upstream main: the case it crashed on twice, three more attempts
BUILD=$HOME/hicma-x-main/build ./run.sh 3d143k 1.0e-6 offline nofp8_main --fp8 0 | tee -a X_main_reference.txt
exit 0
