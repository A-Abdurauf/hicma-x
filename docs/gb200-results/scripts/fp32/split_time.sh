#!/bin/bash
# Throughput of the factorization with the FP32 GEMMs summed in 1, 2, 4, 8 chunks: N = 143,360, 4 runs at once (one per GPU, 36 cores each),
# the four variants side by side, GPUs rotated over 2 repetitions.
export LOGDIR=$HOME/mx-runs/fp32test/logs; mkdir -p $LOGDIR; cd $HOME/mx-runs/pr15
nvidia-smi --query-gpu=index,clocks.max.graphics --format=csv,noheader | tr '\n' ' '; echo
S=(1 2 4 8)
for rep in 0 1; do for cfg in "3d143k 1.0e-4" "3d143k 1.0e-6" "k8_143360_2048 1.0e-6" "3d143k 1.0e-8"; do set -- $cfg
  for g in 0 1 2 3; do s=${S[$(( (g + rep * 2) % 4 ))]}
    ( HICMA_SGEMM_SPLIT=$s BUILD=$HOME/hicma-x-fp32exp/build-gsl CUDA_VISIBLE_DEVICES=$g CORES=36 taskset -c $((36 * g))-$((36 * g + 35)) ./run15.sh $1 $2 offline tsplit${s}_r$rep --fp8 0 ) &
  done; wait
  nvidia-smi --query-gpu=clocks.current.graphics --format=csv,noheader | tr '\n' ' ' > /dev/null
done; done
