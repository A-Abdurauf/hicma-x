#!/bin/bash
# Reproduction at N = 40,960 with --check on the clean HEAD build: residual, info, GEMM counts.
cd ~/mx-runs; export BUILD=$HOME/hicma-x-verify/build; out=W_40k_verify.txt
for acc in 1.0e-4 1.0e-6 1.0e-2; do for mode in offline online; do
  ./run.sh 3d40k $acc $mode nofp8_v --fp8 0 | tee -a $out
  ./run.sh 3d40k $acc $mode fp8_v | tee -a $out
  ./run.sh 3d40k $acc $mode mxfp8_v --mx_format mxfp8 | tee -a $out
  ./run.sh 3d40k $acc $mode mxfp8emul_v --mx_emulate 1 --mx_format mxfp8 | tee -a $out
  ./run.sh 3d40k $acc $mode mxfp4_nosat_v --mx_format mxfp4 --mx_scale_rule 1 | tee -a $out
  ./run.sh 3d40k $acc $mode t_m16_nolow_v --fp8 0 --mx_format_hp mxfp16 | tee -a $out
  [ $acc != 1.0e-2 ] && ./run.sh 3d40k $acc $mode t_sp_tf32_v --fp8 0 --tensor_gemm 15 | tee -a $out
done; done
for mode in offline online; do
  ./run.sh 2d40k 1.0e-8 $mode nofp8_v --fp8 0 | tee -a $out
  ./run.sh 2d40k 1.0e-8 $mode mxfp8_v --mx_format mxfp8 | tee -a $out
  ./run.sh 2d40k 1.0e-8 $mode mxfp8emul_v --mx_emulate 1 --mx_format mxfp8 | tee -a $out
done
