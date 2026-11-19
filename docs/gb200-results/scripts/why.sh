#!/bin/bash
# Why is MXFP16 faster than FP16 in the factorization although its kernels are slower in isolation?
# One change at a time on the FP16 tier, N = 143,360, build/.
#   d_fp16         the FP16 tier as it is (tiles sent in FP32, cast to FP16 in each GEMM)
#   d_fp16_dc2     tiles sent in FP16: no cast in the GEMM
#   d_fp16_c16     C kept in FP16 too (tensor_gemm 0x10)
#   d_m16          MXFP16 in place of FP16
#   d_m16_dc2      the same with tiles sent in FP16
cd ~/mx-runs
export BUILD=$HOME/hicma-x-mx/build
for acc in 1.0e-2 1.0e-4; do
  ./run.sh 3d143k $acc offline d_fp16 --fp8 0 | tee -a O_3d143k_why.txt
  ./run.sh 3d143k $acc offline d_fp16_dc2 --fp8 0 --datatype_convert 2 | tee -a O_3d143k_why.txt
  ./run.sh 3d143k $acc offline d_fp16_c16 --fp8 0 --tensor_gemm 19 | tee -a O_3d143k_why.txt
  ./run.sh 3d143k $acc offline d_m16 --fp8 0 --mx_format_hp mxfp16 | tee -a O_3d143k_why.txt
  ./run.sh 3d143k $acc offline d_m16_dc2 --fp8 0 --mx_format_hp mxfp16 --datatype_convert 2 | tee -a O_3d143k_why.txt
done
