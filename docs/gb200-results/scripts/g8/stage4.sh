#!/bin/bash
# Residuals of the 8-GPU path at the largest size with a stored one-node reference: N = 57,344 (2D Matern, tile 2048), 1e-4, PR build.
cd $HOME/mx-runs/g8; out=$HOME/mx-runs/g8/stage4.txt; : > $out; export GPUS=4 NET=ucx TMO=1800 CHECK=1
echo "nodes: $SLURM_JOB_NODELIST" >> $out
P=k8_57344_2048; A=1.0e-4
./run8.sh $P $A online  g8_n2_mxfp8 --mx_format mxfp8 >> $out
./run8.sh $P $A offline g8_n2_mxfp8 --mx_format mxfp8 >> $out
./run8.sh $P $A online  g8_n2_no    --fp8 0 >> $out
./run8.sh $P $A offline g8_n2_no    --fp8 0 >> $out
./run8.sh $P $A online  g8_n2_nvfp4 --mx_format nvfp4 >> $out
