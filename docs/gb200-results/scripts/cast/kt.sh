#!/bin/bash
# Instrumented build of the cache experiment: one run at a time on GPU 0, all cores; cache off and on; and FP16 only as the reference.
export LOGDIR=$HOME/mx-runs/castexp/ktlogs; mkdir -p $LOGDIR; cd $HOME/mx-runs/pr15; export PARSEC_MCA_device_cuda_memory_use=85 CUDA_VISIBLE_DEVICES=0
B=$HOME/hicma-x-castexp/build-kt
for cfg in "k8_143360_2048 1.0e-2 offline" "k8_143360_2048 1.0e-2 online" "3d143k 1.0e-2 offline"; do set -- $cfg
  HICMA_MX_CACHE=0 BUILD=$B ./run15.sh $1 $2 $3 kt_cache0 --mx_format mxfp8 | cut -c1-180
  HICMA_MX_CACHE=1 BUILD=$B ./run15.sh $1 $2 $3 kt_cache1 --mx_format mxfp8 | cut -c1-180
  HICMA_MX_CACHE=0 BUILD=$B ./run15.sh $1 $2 $3 kt_nofp8 --fp8 0 | cut -c1-180
done
