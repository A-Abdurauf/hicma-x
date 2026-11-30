#!/bin/bash
# usage: node.sh <acc> <online|offline>   N = 286,720 (2D Matern sigma 1, beta 0.1, nu 0.5, tile 2048) on the 4 GPUs of this node, one run at a time, all cores, experiment build.
# The copies kept per tile need GPU memory: PaRSEC gets 50 % of it in the cache runs (95 % by default) and the copies up to 80 GiB per device.
acc=$1; mode=$2; G=$HOME/mx-runs/castexp/g4m; export LOGDIR=$G/logs; mkdir -p $LOGDIR; cd $HOME/mx-runs/pr15; B=$HOME/hicma-x-castexp/build-gsl
out=$G/g4m_${acc}_${mode}.txt; : > $out
r() { tag=$1; mxc=$2; hpc=$3; mem=$4; shift 4; PARSEC_MCA_device_cuda_memory_use=$mem HICMA_MX_CACHE=$mxc HICMA_HP_CACHE=$hpc HICMA_MX_CACHE_GB=80 GPUS=4 BUILD=$B ./run15.sh k8_286720_2048 $acc $mode $tag "$@" >> $out; }
r g4m_no95_r1 0 0 95 --fp8 0
r g4m_nohp50_r1 0 1 50 --fp8 0
r g4m_mxboth50_r1 1 1 50 --mx_format mxfp8
r g4m_no50 0 0 50 --fp8 0
r g4m_nvboth50 1 1 50 --mx_format nvfp4
r g4m_mx95 0 0 95 --mx_format mxfp8
r g4m_nohp50_r2 0 1 50 --fp8 0
r g4m_no95_r2 0 0 95 --fp8 0
r g4m_mxboth50_r2 1 1 50 --mx_format mxfp8
