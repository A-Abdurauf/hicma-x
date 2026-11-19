#!/bin/bash
# Reproduction at N = 143,360 on the clean HEAD build: info, GEMM counts, Tflop/s.
cd ~/mx-runs; export BUILD=$HOME/hicma-x-verify/build; out=U_3d143k_verify.txt
for acc in 1.0e-2 1.0e-4 1.0e-6 1.0e-8; do for mode in offline online; do
  ./run.sh 3d143k $acc $mode nofp8_v --fp8 0 | tee -a $out
  ./run.sh 3d143k $acc $mode fp8_v | tee -a $out
  ./run.sh 3d143k $acc $mode t_sp_tf32_v --fp8 0 --tensor_gemm 15 | tee -a $out
  ./run.sh 3d143k $acc $mode t_sp_tf32_fp8_v --tensor_gemm 15 | tee -a $out
  ./run.sh 3d143k $acc $mode t_m16_nolow_v --fp8 0 --mx_format_hp mxfp16 | tee -a $out
  [ $acc = 1.0e-8 ] && continue
  ./run.sh 3d143k $acc $mode fp8_unscaled_v --fp8_scaling 0 | tee -a $out
  for f in mxfp8 mxfp6_e2m3 mxfp6_e3m2 mxfp4; do ./run.sh 3d143k $acc $mode ${f}_v --mx_format $f | tee -a $out; done
  ./run.sh 3d143k $acc $mode mxfp8emul_v --mx_emulate 1 --mx_format mxfp8 | tee -a $out
done; done
