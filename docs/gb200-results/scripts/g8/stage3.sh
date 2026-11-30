#!/bin/bash
# Upstream main (6e987e3) with the same PaRSEC patch, N = 286,720 2D Matern at 1e-4: 8 GPUs on two nodes and the one-node 4-GPU control.
cd $HOME/mx-runs/g8; out=$HOME/mx-runs/g8/stage3.txt; : > $out; export GPUS=4 NET=ucx TMO=1800 BUILD=$HOME/hicma-x-main-np/build-gsl
echo "nodes: $SLURM_JOB_NODELIST" >> $out
P=k8_286720_2048; A=1.0e-4
NP=1 ./run8.sh $P $A online  g4_n1_mainno      --fp8 0 >> $out
     ./run8.sh $P $A online  g8_n2_mainno_r1   --fp8 0 >> $out
     ./run8.sh $P $A online  g8_n2_mainfp8     >> $out
     ./run8.sh $P $A online  g8_n2_mainno_r2   --fp8 0 >> $out
NP=1 ./run8.sh $P $A offline g4_n1_mainno      --fp8 0 >> $out
     ./run8.sh $P $A offline g8_n2_mainno_r1   --fp8 0 >> $out
     ./run8.sh $P $A offline g8_n2_mainfp8     >> $out
     ./run8.sh $P $A offline g8_n2_mainno_r2   --fp8 0 >> $out
# and the PR build once more next to it
BUILD=$HOME/hicma-x-np/build-gsl ./run8.sh $P $A online  g8_n2_no_r3 --fp8 0 >> $out
BUILD=$HOME/hicma-x-np/build-gsl ./run8.sh $P $A offline g8_n2_no_r3 --fp8 0 >> $out
