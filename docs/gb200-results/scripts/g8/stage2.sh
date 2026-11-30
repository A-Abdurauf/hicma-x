#!/bin/bash
# N = 286,720 (2D Matern sigma 1, beta 0.1, nu 0.5, tile 2048) at 1e-4: two nodes with one rank and 4 GPUs each (8 GPUs, UCX over RoCE),
# with one-node 4-GPU controls of the same build in the same job. One run at a time.
cd $HOME/mx-runs/g8; out=$HOME/mx-runs/g8/stage2.txt; : > $out; export GPUS=4 NET=ucx TMO=1800
echo "nodes: $SLURM_JOB_NODELIST" >> $out
nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu,memory.used --format=csv,noheader,nounits -l 2 > $HOME/mx-runs/g8/stage2_gpu_$(hostname -s).csv 2>/dev/null &
smi=$!
P=k8_286720_2048; A=1.0e-4
NP=1 ./run8.sh $P $A online  g4_n1_no_r1    --fp8 0 >> $out
     ./run8.sh $P $A online  g8_n2_no_r1    --fp8 0 >> $out
     ./run8.sh $P $A online  g8_n2_mxfp8_r1 --mx_format mxfp8 >> $out
     ./run8.sh $P $A online  g8_n2_nvfp4    --mx_format nvfp4 >> $out
     ./run8.sh $P $A online  g8_n2_fp8tile  >> $out
     ./run8.sh $P $A online  g8_n2_no_r2    --fp8 0 >> $out
     ./run8.sh $P $A online  g8_n2_mxfp8_r2 --mx_format mxfp8 >> $out
NP=1 ./run8.sh $P $A online  g4_n1_mxfp8    --mx_format mxfp8 >> $out
NP=1 ./run8.sh $P $A offline g4_n1_no_r1    --fp8 0 >> $out
     ./run8.sh $P $A offline g8_n2_no_r1    --fp8 0 >> $out
     ./run8.sh $P $A offline g8_n2_mxfp8    --mx_format mxfp8 >> $out
     ./run8.sh $P $A offline g8_n2_no_r2    --fp8 0 >> $out
GPUS=2 ./run8.sh $P $A online g4_n2x2_no    --fp8 0 >> $out
NP=1 ./run8.sh $P $A online  g4_n1_no_r2    --fp8 0 >> $out
kill $smi 2>/dev/null
