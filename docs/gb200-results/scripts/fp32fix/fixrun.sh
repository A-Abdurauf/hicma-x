#!/bin/bash
# usage: fixrun.sh <gpu 0-3> <variant> <problem> <acc> <online|offline>   one factorization on one GPU, no low tier
#   n   cublasSgemm as it is          b   FP32 GEMMs emulated by 3 x BF16      be  the same, eager strategy     (experiment build ~/hicma-x-emu)
#   s2  FP32 GEMM summed in 2 chunks  s4  in 4 chunks, OFFLINE path only                                        (experiment build ~/hicma-x-fp32exp)
g=$1; v=$2; prob=$3; acc=$4; mode=$5; F=$HOME/mx-runs/fp32fix; c=36; B=$HOME/hicma-x-emu/build-gsl
export PARSEC_MCA_device_cuda_memory_use=80
case $v in n) ;; b) export HICMA_CUBLAS_EMULATION=2 ;; be) export HICMA_CUBLAS_EMULATION=6 ;;
  s2) B=$HOME/hicma-x-fp32exp/build-gsl; export HICMA_SGEMM_SPLIT=2 ;; s4) B=$HOME/hicma-x-fp32exp/build-gsl; export HICMA_SGEMM_SPLIT=4 ;; esac
cd $HOME/mx-runs/pr15 && BUILD=$B LOGDIR=$F/logs CUDA_VISIBLE_DEVICES=$g CORES=$c taskset -c $((c * g))-$((c * g + c - 1)) ./run15.sh $prob $acc $mode fix_$v --fp8 0
