#!/bin/bash
# Upper bound of "cast once per tile": OFFLINE with --datatype_convert 2 (the send task converts each tile once), timed build.
cd ~/mx-runs; export BUILD=$HOME/hicma-x-verify/build-kt; out=Y_3d143k_dc2.txt
for acc in 1.0e-2 1.0e-4 1.0e-6; do
  ./run.sh 3d143k $acc offline kt2_nofp8_dc2 --fp8 0 --datatype_convert 2 | cut -c1-400 | tee -a $out
  ./run.sh 3d143k $acc offline kt2_fp8_dc2 --datatype_convert 2 | cut -c1-400 | tee -a $out
  [ $acc != 1.0e-2 ] && ./run.sh 3d143k $acc offline kt2_tf32_dc2 --fp8 0 --tensor_gemm 15 --datatype_convert 2 | cut -c1-400 | tee -a $out
done
