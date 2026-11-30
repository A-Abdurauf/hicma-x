#!/bin/bash
# the cache on 4 GPUs gives the residuals of the runs without it (3D exponential, N = 32,768, tile 1024, 1e-4; N = 40,960 2D Matern 1e-2)
G=$HOME/mx-runs/castexp/g4; export LOGDIR=$G/logs; mkdir -p $LOGDIR; cd $HOME/mx-runs/pr15; B=$HOME/hicma-x-castexp/build-gsl
for cfg in "k4_32768_1024 1.0e-4 offline" "k4_32768_1024 1.0e-4 online" "k8_40960_2048 1.0e-2 online" "k4_32768_1024 1.0e-2 offline"; do set -- $cfg
  for c in 0 1; do PARSEC_MCA_device_cuda_memory_use=70 HICMA_MX_CACHE=$c HICMA_MX_CACHE_GB=44 GPUS=4 BUILD=$B ./run15.sh $1 $2 $3 g4chk_cache$c --mx_format mxfp8 >> $G/check.txt; done
done
