#!/bin/bash
# 4 GPUs of gb200-005 (clock and power logged every second): the redefined Tuned (unscaled FP8) against Tuned-MX at N = 286,720, one run at a time.
source /etc/profile 2>/dev/null
G=$HOME/mx-runs/cfg2; out=$G/g4.txt; : > $out; export LOGDIR=$G/logs4 GPUS=4 CHECK=0 BUILD=$HOME/hicma-x-int/build-cp
nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu,power.draw --format=csv,noheader,nounits -lms 1000 > $G/clock_g4.csv & smi=$!
cd $HOME/mx-runs/pr15; P=k8_286720_2048; C="--tile_copies_mem 80 -- -mca device_cuda_memory_use 50"
r() { ./run15.sh $P "$@" >> $out; }
for a in 1.0e-4 1.0e-6 1.0e-2; do for m in online offline; do
  r $a $m g4c_T_r1    --fp8_scaling 0 --gemm_emulation 2 --tile_copies 1 $C
  r $a $m g4c_TMX_r1  --mx_format mxfp8 --gemm_emulation 2 --tile_copies 3 $C
  r $a $m g4c_T_r2    --fp8_scaling 0 --gemm_emulation 2 --tile_copies 1 $C
done; done
kill $smi
