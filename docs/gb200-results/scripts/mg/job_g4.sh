#!/bin/bash
# Four GPUs of gb200-005 (clock and power logged every second): base, Tuned, Tuned-MX and Tuned without a tier below FP16 at N = 286,720, 2D Matern medium correlation, tile 2048.
# One run at a time on the 4 GPUs and 144 cores. Tags g4d_Bu, g4d_T, g4d_TMX, g4d_Tno as in job_g2.sh.
source /etc/profile 2>/dev/null
G=$HOME/mx-runs/mg; out=$G/g4.txt; : > $out; export LOGDIR=$G/logs GPUS=4 CHECK=0
nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu,power.draw --format=csv,noheader,nounits -lms 1000 > $G/clock_g4.csv & smi=$!
cd $HOME/mx-runs/pr15; P=k8_286720_2048; C="--tile_copies_mem 80 -- -mca device_cuda_memory_use 50"
for a in 1.0e-2 1.0e-4 1.0e-6 1.0e-8; do for m in offline online; do
  BUILD=$HOME/hicma-x-main/build-gsl ./run15.sh $P $a $m g4d_Bu  --fp8_scaling 0 >> $out
  BUILD=$HOME/hicma-x-int/build-cp   ./run15.sh $P $a $m g4d_T   --fp8_scaling 0 --gemm_emulation 2 --tile_copies 1 $C >> $out
  BUILD=$HOME/hicma-x-int/build-cp   ./run15.sh $P $a $m g4d_TMX --mx_format mxfp8 --gemm_emulation 2 --tile_copies 3 $C >> $out
  BUILD=$HOME/hicma-x-int/build-cp   ./run15.sh $P $a $m g4d_Tno --fp8 0 --gemm_emulation 2 --tile_copies 1 $C >> $out
done; done
kill $smi
