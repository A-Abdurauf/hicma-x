#!/bin/bash
# usage: node.sh <acc> <online|offline>   N = 286,720 (3D squared exponential, tile 2048) on the 4 GPUs of this node, one run at a time, all cores,
# experiment build: MXFP8 as in the PR (PaRSEC at 95 % of the GPU memory), the same at 70 %, and with every tile encoded once per device (HICMA_MX_CACHE=1, 70 %,
# up to 44 GiB of encoded tiles per device); no low tier as the reference. The cache runs and the PR runs twice.
acc=$1; mode=$2; G=$HOME/mx-runs/castexp/g4; export LOGDIR=$G/logs; mkdir -p $LOGDIR; cd $HOME/mx-runs/pr15; B=$HOME/hicma-x-castexp/build-gsl
out=$G/g4c_${acc}_${mode}.txt; : > $out
r() { tag=$1; cache=$2; mem=$3; shift 3; PARSEC_MCA_device_cuda_memory_use=$mem HICMA_MX_CACHE=$cache HICMA_MX_CACHE_GB=44 GPUS=4 BUILD=$B ./run15.sh 3d286k $acc $mode $tag "$@" >> $out; }
r g4c_nofp8 0 95 --fp8 0
r g4c_mx95_r1 0 95 --mx_format mxfp8
r g4c_once70_r1 1 70 --mx_format mxfp8
r g4c_mx70 0 70 --mx_format mxfp8
r g4c_once70_r2 1 70 --mx_format mxfp8
r g4c_mx95_r2 0 95 --mx_format mxfp8
