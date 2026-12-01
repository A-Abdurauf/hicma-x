#!/bin/bash
# gb200-001: FP64 peak of one GPU, the accuracy that puts every GEMM in FP64, the one-GPU panel (4 runs at once), and half of the 4-GPU panel.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh; source $HOME/mx-runs/ws/common.sh
nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu --format=csv,noheader,nounits -l 5 > $W/clock_f1.csv & smi=$!
cd $W && nvcc -O2 -o dgemm_peak dgemm_peak.cu -lcublas > $W/dgemm_build.log 2>&1 && CUDA_VISIBLE_DEVICES=0 ./dgemm_peak > $W/dgemm_peak.txt 2>&1
# which requested accuracy gives FP64 GEMMs only (OFFLINE, no low tier)? checked at N = 40,960 with the residual
: > $W/fp64_check.list; for a in 1.0e-12 1.0e-14 1.0e-16; do echo "hicma-x-np/build-gsl q3_40960_2048 $a offline ws_fp64check --fp8 0" >> $W/fp64_check.list; done
CHECK=1 $HOME/mx-runs/pr15/par15.sh $W/fp64_check.list $W/fp64_check.txt
awk '{for(i=1;i<=NF;i++) if($i ~ /^DP\/SP\/HP\/low=/){split($i,a,"="); split(a[2],c,"/"); if(c[1]>0 && c[2]==0 && c[3]==0 && c[4]==0){split($1,q,"_"); print q[4]; exit}}}' <(sort -t_ -k4,4 $W/fp64_check.txt) > $W/fp64acc.txt
[ -s $W/fp64acc.txt ] || echo 1.0e-16 > $W/fp64acc.txt
F=$(fp64acc); : > $W/g1.list
for n in $S1; do for c in $CFG; do echo "hicma-x-np/build-gsl q3_${n}_2048 ${c%:*} ${c#*:} ws_g1 --mx_format mxfp8" >> $W/g1.list; done; echo "hicma-x-np/build-gsl q3_${n}_2048 $F offline ws_g1_fp64 --fp8 0" >> $W/g1.list; done
$HOME/mx-runs/pr15/par15.sh $W/g1.list $W/g1.txt
for n in 32768 98304 163840 229376; do for c in $CFG; do g4 $n ${c%:*} ${c#*:} ws_g4 --mx_format mxfp8; done; g4 $n $F offline ws_g4_fp64 --fp8 0; done
kill $smi
