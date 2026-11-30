#!/bin/bash
# 8 GPUs (two nodes) with the copies kept per tile (experiment build ~/hicma-x-castexp + the PaRSEC patch): residual check first, then N = 405,504 and 286,720 at 1e-4.
# Copies: PaRSEC gets 50 % of the GPU memory, the copies at most 80 GiB per GPU (as in the 4-GPU runs).
cd $HOME/mx-runs/g8; out=$HOME/mx-runs/g8/stage6.txt; : > $out; export GPUS=4 NET=ucx TMO=2400 BUILD=$HOME/hicma-x-castexp/build-gsl
echo "nodes: $SLURM_JOB_NODELIST" >> $out
r() { tag=$1; mxc=$2; hpc=$3; mem=$4; prob=$5; mode=$6; shift 6; PARSEC_MCA_device_cuda_memory_use=$mem HICMA_MX_CACHE=$mxc HICMA_HP_CACHE=$hpc HICMA_MX_CACHE_GB=80 ./run8c.sh $prob 1.0e-4 $mode $tag "$@" >> $out; }
CHECK=1 r g8c_mx_c11 1 1 50 k8_57344_2048 online --mx_format mxfp8
if ! tail -1 $out | grep -q "residual=3.701560e-06"; then echo "stop: the residual with the copies on two nodes is not that of the PR (3.701560e-06)" >> $out; exit 0; fi
P=k8_405504_2048
r g8c_mx_c11_r1 1 1 50 $P online --mx_format mxfp8
r g8c_no_c01_r1 0 1 50 $P online --fp8 0
r g8c_no_c00_50 0 0 50 $P online --fp8 0
r g8c_mx_c11_r2 1 1 50 $P online --mx_format mxfp8
r g8c_no_c01_r2 0 1 50 $P online --fp8 0
r g8c_mx_c11    1 1 50 k8_286720_2048 online --mx_format mxfp8
r g8c_no_c01    0 1 50 k8_286720_2048 online --fp8 0
r g8c_mx_c11    1 1 50 $P offline --mx_format mxfp8
CHECK=1 r g8c_no_c01 0 1 50 k8_57344_2048 online --fp8 0
