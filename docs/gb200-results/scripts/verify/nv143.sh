#!/bin/bash
# NVFP4 in the low tier, alone and below MXFP8 (both through cuBLASLt), next to MXFP4 (CUTLASS) and no low tier.
# N = 143,360, one GPU, alone on the node: info, GEMMs per format, Tflop/s. build-lad.
cd ~/mx-runs; export BUILD=$HOME/hicma-x-mx/build-lad; out=NV_3d143k_nvfp4.txt
for acc in 1.0e-2 1.0e-4 1.0e-6; do for mode in offline online; do
  ./run.sh 3d143k $acc $mode nv_nofp8 --fp8 0 | tee -a $out
  ./run.sh 3d143k $acc $mode nv_mxfp4 --mx_format mxfp4 --mx_scale_rule 1 | tee -a $out
  ./run.sh 3d143k $acc $mode nv_nvfp4 --mx_format nvfp4 | tee -a $out
  ./run.sh 3d143k $acc $mode nv_8_nvfp4 --mx_format mxfp8 --mx_scale_rule 1 --mx_ladder nvfp4 | tee -a $out
done; done
exit 0
