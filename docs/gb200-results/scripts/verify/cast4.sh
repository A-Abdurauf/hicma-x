#!/bin/bash
# The casts with 16-byte loads (4 rows per thread), build-dev. Residual identity at N = 16,384 against the
# clean HEAD build, then throughput at N = 143,360.
cd ~/mx-runs; out=Z_cast4.txt
for acc in 1.0e-2 1.0e-4 1.0e-6 1.0e-8; do for mode in offline online; do
  BUILD=$HOME/hicma-x-verify/build ./run.sh 3d16k $acc $mode nofp8_v --fp8 0 | tee -a $out
  BUILD=$HOME/hicma-x-mx/build-dev ./run.sh 3d16k $acc $mode nofp8_c4 --fp8 0 | tee -a $out
  BUILD=$HOME/hicma-x-verify/build ./run.sh 3d16k $acc $mode t_sp_tf32_v --fp8 0 --tensor_gemm 15 | tee -a $out
  BUILD=$HOME/hicma-x-mx/build-dev ./run.sh 3d16k $acc $mode t_sp_tf32_c4 --fp8 0 --tensor_gemm 15 | tee -a $out
done; done
export BUILD=$HOME/hicma-x-mx/build-dev
for acc in 1.0e-2 1.0e-4 1.0e-6 1.0e-8; do for mode in offline online; do
  ./run.sh 3d143k $acc $mode nofp8_c4 --fp8 0 | tee -a $out
  ./run.sh 3d143k $acc $mode fp8_c4 | tee -a $out
  [ $acc != 1.0e-2 ] && ./run.sh 3d143k $acc $mode t_sp_tf32_c4 --fp8 0 --tensor_gemm 15 | tee -a $out
  [ $acc != 1.0e-2 ] && ./run.sh 3d143k $acc $mode t_sp_tf32_fp8_c4 --tensor_gemm 15 | tee -a $out
  [ $acc != 1.0e-8 ] && ./run.sh 3d143k $acc $mode mxfp8_c4 --mx_format mxfp8 | tee -a $out
  [ $acc != 1.0e-8 ] && ./run.sh 3d143k $acc $mode mxfp4_c4 --mx_format mxfp4 | tee -a $out
done; done
