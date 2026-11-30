#!/bin/bash
# Two nodes, one rank and 4 GPUs each: (1) residuals at N = 40,960, (2) TCP against UCX (RoCE) at N = 143,360 without the check.
cd $HOME/mx-runs/g8; out=$HOME/mx-runs/g8/stage1.txt; : > $out; export GPUS=4
echo "nodes: $SLURM_JOB_NODELIST" >> $out
CHECK=1 NET=tcp TMO=1500 ./run8.sh k8_40960_2048 1.0e-4 online n2tcp_no --fp8 0 >> $out
CHECK=1 NET=ucx TMO=1500 ./run8.sh k8_40960_2048 1.0e-4 online n2ucx_no --fp8 0 >> $out
CHECK=1 NET=ucx TMO=1500 ./run8.sh k8_40960_2048 1.0e-4 online n2ucx_mxfp8 --mx_format mxfp8 >> $out
CHECK=1 NET=ucx TMO=1500 ./run8.sh k8_40960_2048 1.0e-4 offline n2ucx_mxfp8 --mx_format mxfp8 >> $out
NET=tcp TMO=1500 ./run8.sh k8_143360_2048 1.0e-4 online n2tcp_no --fp8 0 >> $out
NET=ucx TMO=1500 ./run8.sh k8_143360_2048 1.0e-4 online n2ucx_no --fp8 0 >> $out
NP=1 NET=tcp TMO=1500 ./run8.sh k8_143360_2048 1.0e-4 online n1_no --fp8 0 >> $out
