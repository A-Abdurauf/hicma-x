#!/bin/bash
# gb200-002: the other half of the 4-GPU panel (the FP64 runs last, once gb200-001 has found the FP64 accuracy).
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh; source $HOME/mx-runs/ws/common.sh
nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu --format=csv,noheader,nounits -l 5 > $W/clock_f2.csv & smi=$!
for n in 65536 131072 196608 262144; do for c in $CFG; do g4 $n ${c%:*} ${c#*:} ws_g4 --mx_format mxfp8; done; done
F=$(fp64acc); for n in 65536 131072 196608 262144; do g4 $n $F offline ws_g4_fp64 --fp8 0; done
kill $smi
