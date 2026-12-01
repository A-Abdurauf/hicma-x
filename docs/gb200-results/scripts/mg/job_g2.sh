#!/bin/bash
# Two GPUs of gb200-005 (clock and power logged every second): base, Tuned, Tuned-MX and Tuned without a tier below FP16 at N = 204,800, 2D Matern medium correlation, tile 2048.
# Two runs at a time, each on two GPUs with 72 cores (GPUs 0,1 with cores 0-71; GPUs 2,3 with cores 72-143), as the one-GPU batches gave 36 cores to each GPU.
#   g2_Bu   base: upstream main, --fp8_scaling 0                     g2_T    Tuned: --fp8_scaling 0 --gemm_emulation 2 --tile_copies 1
#   g2_TMX  Tuned-MX: --mx_format mxfp8 --gemm_emulation 2 --tile_copies 3     g2_Tno  no tier below FP16: --fp8 0 --gemm_emulation 2 --tile_copies 1
# With copies: --tile_copies_mem 80 -- -mca device_cuda_memory_use 50, as on four GPUs.
source /etc/profile 2>/dev/null
G=$HOME/mx-runs/mg; out=$G/g2.txt; : > $out; export LOGDIR=$G/logs GPUS=2 CHECK=0 CORES=72
nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu,power.draw --format=csv,noheader,nounits -lms 1000 > $G/clock_g2.csv & smi=$!
cd $HOME/mx-runs/pr15; P=k8_204800_2048; C="--tile_copies_mem 80 -- -mca device_cuda_memory_use 50"
: > $G/g2.list
for a in 1.0e-2 1.0e-4 1.0e-6 1.0e-8; do for m in offline online; do
  echo "hicma-x-main/build-gsl $a $m g2_Bu --fp8_scaling 0" >> $G/g2.list
  echo "hicma-x-int/build-cp $a $m g2_T --fp8_scaling 0 --gemm_emulation 2 --tile_copies 1 $C" >> $G/g2.list
  echo "hicma-x-int/build-cp $a $m g2_TMX --mx_format mxfp8 --gemm_emulation 2 --tile_copies 3 $C" >> $G/g2.list
  echo "hicma-x-int/build-cp $a $m g2_Tno --fp8 0 --gemm_emulation 2 --tile_copies 1 $C" >> $G/g2.list
done; done
pids=""
for s in 0 1; do
  ( i=0
    while read -r build a m tag flags; do
      if [ $((i % 2)) -eq $s ]; then
        BUILD=$HOME/$build CUDA_VISIBLE_DEVICES=$((2 * s)),$((2 * s + 1)) taskset -c $((72 * s))-$((72 * s + 71)) ./run15.sh $P $a $m $tag $flags >> $out
      fi
      i=$((i + 1))
    done < $G/g2.list ) &
  pids="$pids $!"
done
wait $pids
kill $smi
