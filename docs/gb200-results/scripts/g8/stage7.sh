#!/bin/bash
# Controls for the copies on 8 GPUs at N = 405,504 (ONLINE, 1e-4), all in one job: is the gain the copies, the 50 % memory share, or drift between jobs?
cd $HOME/mx-runs/g8; out=$HOME/mx-runs/g8/stage7.txt; : > $out; export GPUS=4 NET=ucx TMO=2400
echo "nodes: $SLURM_JOB_NODELIST" >> $out
C=$HOME/hicma-x-castexp/build-gsl; N=$HOME/hicma-x-np/build-gsl; P=k8_405504_2048
r() { build=$1; tag=$2; mxc=$3; hpc=$4; mem=$5; shift 5; BUILD=$build PARSEC_MCA_device_cuda_memory_use=$mem HICMA_MX_CACHE=$mxc HICMA_HP_CACHE=$hpc HICMA_MX_CACHE_GB=80 ./run8c.sh $P 1.0e-4 online $tag "$@" >> $out; }
r $N g8d_pr_no_95    0 0 95 --fp8 0
r $C g8d_no_c00_95   0 0 95 --fp8 0
r $C g8d_no_c00_50   0 0 50 --fp8 0
r $C g8d_no_c01_50   0 1 50 --fp8 0
r $N g8d_pr_mx_95    0 0 95 --mx_format mxfp8
r $C g8d_mx_c00_50   0 0 50 --mx_format mxfp8
r $C g8d_mx_c11_50   1 1 50 --mx_format mxfp8
r $N g8d_pr_no_50    0 0 50 --fp8 0
