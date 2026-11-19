#!/bin/bash
# Several MX formats in the low tier (--mx_ladder): GEMMs per format, info, Tflop/s. N = 143,360, build-lad.
cd ~/mx-runs; export BUILD=$HOME/hicma-x-mx/build-lad; out=LA_3d143k_ladder.txt
for acc in 1.0e-2 1.0e-4 1.0e-6 1.0e-8; do for mode in offline online; do
  ./run.sh 3d143k $acc $mode lad_8 --mx_format mxfp8 --mx_scale_rule 1 | tee -a $out
  ./run.sh 3d143k $acc $mode lad_8_6 --mx_format mxfp8 --mx_scale_rule 1 --mx_ladder mxfp6_e3m2 | tee -a $out
  ./run.sh 3d143k $acc $mode lad_8_4 --mx_format mxfp8 --mx_scale_rule 1 --mx_ladder mxfp4 | tee -a $out
  ./run.sh 3d143k $acc $mode lad_8_6_4 --mx_format mxfp8 --mx_scale_rule 1 --mx_ladder mxfp6_e3m2,mxfp4 | tee -a $out
  ./run.sh 3d143k $acc $mode lad_8_6_4_ocp --mx_format mxfp8 --mx_ladder mxfp6_e3m2,mxfp4 | tee -a $out
  ./run.sh 3d143k $acc $mode lad_base_nofp8 --fp8 0 | tee -a $out
done; done
