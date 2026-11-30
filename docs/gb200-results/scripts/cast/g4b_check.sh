#!/bin/bash
# 4 GPUs: the FP16 copy and the NVFP4 cache give the residuals of the runs without them (N = 32,768 3D exponential, N = 40,960 2D Matern)
G=$HOME/mx-runs/castexp/g4b; export LOGDIR=$G/logs; mkdir -p $LOGDIR; cd $HOME/mx-runs/pr15; B=$HOME/hicma-x-castexp/build-gsl
r() { tag=$1; mxc=$2; hpc=$3; prob=$4; acc=$5; mode=$6; shift 6; PARSEC_MCA_device_cuda_memory_use=50 HICMA_MX_CACHE=$mxc HICMA_HP_CACHE=$hpc HICMA_MX_CACHE_GB=80 GPUS=4 BUILD=$B ./run15.sh $prob $acc $mode $tag "$@" >> $G/check.txt; }
for cfg in "k4_32768_1024 1.0e-4 offline" "k4_32768_1024 1.0e-4 online" "k8_40960_2048 1.0e-2 online"; do set -- $cfg
  r g4bchk_no_c00 0 0 $1 $2 $3 --fp8 0; r g4bchk_no_c01 0 1 $1 $2 $3 --fp8 0
  r g4bchk_nv_c00 0 0 $1 $2 $3 --mx_format nvfp4; r g4bchk_nv_c11 1 1 $1 $2 $3 --mx_format nvfp4
  r g4bchk_mx_c11 1 1 $1 $2 $3 --mx_format mxfp8
done
