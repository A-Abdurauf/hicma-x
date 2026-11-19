#!/bin/bash
# Where the time goes: per-task timing of the factorization, N = 143,360, HEAD with PRINT_KERNEL_TIME.
cd ~/mx-runs; export BUILD=$HOME/hicma-x-verify/build-kt; out=T_3d143k_prof.txt
for acc in 1.0e-2 1.0e-4 1.0e-6 1.0e-8; do for mode in offline online; do
  ./run.sh 3d143k $acc $mode kt2_nofp8 --fp8 0 | cut -c1-400 | tee -a $out
  ./run.sh 3d143k $acc $mode kt2_fp8 | cut -c1-400 | tee -a $out
  [ $acc != 1.0e-2 ] && ./run.sh 3d143k $acc $mode kt2_tf32 --fp8 0 --tensor_gemm 15 | cut -c1-400 | tee -a $out
done; done
