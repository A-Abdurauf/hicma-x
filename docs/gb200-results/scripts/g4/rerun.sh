#!/bin/bash
# repeat of the MXFP8 run at 1e-8 OFFLINE (218 Tflop/s next to 246-247 for the other PR variants), with the no-low-tier run of the same node around it
G=$HOME/mx-runs/pr15/g4; export LOGDIR=$G/logs; cd $HOME/mx-runs/pr15; P=$HOME/hicma-x-pr15/build-gsl
GPUS=4 BUILD=$P ./run15.sh 3d286k 1.0e-8 offline g4r1_pr15_mxfp8 --mx_format mxfp8 >> $G/rerun.txt
GPUS=4 BUILD=$P ./run15.sh 3d286k 1.0e-8 offline g4r1_pr15_nofp8 --fp8 0 >> $G/rerun.txt
GPUS=4 BUILD=$P ./run15.sh 3d286k 1.0e-8 offline g4r2_pr15_mxfp8 --mx_format mxfp8 >> $G/rerun.txt
GPUS=4 BUILD=$P ./run15.sh 3d286k 1.0e-8 offline g4r1_pr15_fp8 >> $G/rerun.txt
