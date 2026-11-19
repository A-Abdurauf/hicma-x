#!/bin/bash
# How often a GEMM on a stream has the operand tile of the GEMM before it on that stream (counting build, no change in results).
cd ~/mx-runs; export BUILD=$HOME/hicma-x-mx/build-reuse; out=RU_operand_reuse.txt
for c in "1.0e-2 offline" "1.0e-2 online" "1.0e-4 offline" "1.0e-4 online" "1.0e-6 online"; do set -- $c
  ./run.sh 3d143k $1 $2 ru_nofp8 --fp8 0 | cut -c1-200 | tee -a $out
  sed 's/\x1b\[[0-9;]*m//g' 3d143k_${1}_${2}_ru_nofp8.log | grep OPERAND_REUSE | tee -a $out
done
CUDA_VISIBLE_DEVICES=0,1,2,3 GPUS=4 ./run.sh 3d143k 1.0e-2 offline ru_g4_nofp8 --fp8 0 | cut -c1-200 | tee -a $out
sed 's/\x1b\[[0-9;]*m//g' 3d143k_1.0e-2_offline_ru_g4_nofp8.log | grep OPERAND_REUSE | tee -a $out
exit 0
