#!/bin/bash
# gb200-001 + gb200-002: the 8-GPU panel, one MPI rank and 4 GPUs per node.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh; source $HOME/mx-runs/ws/common.sh
export GPUS=4 NET=ucx TMO=3000 SLURM_EXPORT_ENV=ALL BUILD=$B; out=$W/g8.txt; : > $out
nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu --format=csv,noheader,nounits -l 5 > $W/clock_f3.csv & smi=$!
F=$(fp64acc); cd $W
r() { ./run8q.sh "$@" >> $out; tail -1 $out | grep -q "Tflops=[0-9]" || { p=$1; a=$2; m=$3; t=$4; shift 4; ./run8q.sh $p $a $m ${t}_retry "$@" >> $out; }; }
for n in $S8; do for c in $CFG; do r q3_${n}_2048 ${c%:*} ${c#*:} ws_g8 --mx_format mxfp8; done; r q3_${n}_2048 $F offline ws_g8_fp64 --fp8 0; done
kill $smi
