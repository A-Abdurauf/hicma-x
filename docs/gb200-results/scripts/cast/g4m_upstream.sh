#!/bin/bash
# usage: upstream.sh <acc> <online|offline>   upstream main (6e987e3) for the 4-GPU table of 2D Matern at N = 286,720: no low tier and FP8 per tile, default memory share
acc=$1; mode=$2; G=$HOME/mx-runs/castexp/g4m; export LOGDIR=$G/logs; mkdir -p $LOGDIR; cd $HOME/mx-runs/pr15; M=$HOME/hicma-x-main/build-gsl
out=$G/g4m_${acc}_${mode}.txt
GPUS=4 BUILD=$M ./run15.sh k8_286720_2048 $acc $mode g4m_mainno95 --fp8 0 >> $out
GPUS=4 BUILD=$M ./run15.sh k8_286720_2048 $acc $mode g4m_mainfp895 >> $out
