#!/bin/bash
# usage: emurun.sh <gpu 0-3> <emulation mask 0|1|3|7> <problem> <acc> <online|offline>   one factorization on one GPU, experiment build with HICMA_CUBLAS_EMULATION
g=$1; e=$2; prob=$3; acc=$4; mode=$5; E=$HOME/mx-runs/emu; c=36
export PARSEC_MCA_device_cuda_memory_use=80; [ $e != 0 ] && export HICMA_CUBLAS_EMULATION=$e
cd $HOME/mx-runs/pr15 && BUILD=$HOME/hicma-x-emu/build-gsl LOGDIR=$E/logs CUDA_VISIBLE_DEVICES=$g CORES=$c taskset -c $((c * g))-$((c * g + c - 1)) ./run15.sh $prob $acc $mode emu$e --fp8 0
