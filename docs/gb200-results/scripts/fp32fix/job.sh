#!/bin/bash
# FP32 accumulation error on GB200: which FP32 GEMM keeps the error of a chunked sum without its cost? Kernels first, then factorizations.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
F=$HOME/mx-runs/fp32fix
nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu --format=csv,noheader,nounits -l 5 > $F/clock.csv & smi=$!
cd $F && nvcc -O2 -std=c++17 -o fp32_fix_a fp32_fix_a.cu -lcublas -lcublasLt > build.log 2>&1; nvcc -O2 -std=c++17 -o fp32_fix_lt fp32_fix_lt.cu -lcublas -lcublasLt >> build.log 2>&1
[ -s $F/kernels.txt ] || { CUDA_VISIBLE_DEVICES=0 timeout 1500 ./fp32_fix_a > $F/kernels.txt 2>&1 & p1=$!; CUDA_VISIBLE_DEVICES=1 timeout 1500 ./fp32_fix_lt > $F/kernels_lt.txt 2>&1 & p2=$!; wait $p1 $p2; }
par() { i=0; pids=""; for a in "$@"; do $F/fixrun.sh $((i % 4)) $a >> $F/results.txt & pids="$pids $!"; i=$((i + 1)); [ $((i % 4)) = 0 ] && { wait $pids; pids=""; }; done; [ -n "$pids" ] && wait $pids; }
: > $F/results.txt
# residuals: the last point of the paper's Fig. 3 (3D squared exponential, tile 1024, N = 65,536) and 2D Matern at N = 40,960, tile 2048
par "n q3_65536_1024 1.0e-6 offline" "b q3_65536_1024 1.0e-6 offline" "be q3_65536_1024 1.0e-6 offline" "s4 q3_65536_1024 1.0e-6 offline"
for c in "1.0e-6 offline" "1.0e-8 offline" "1.0e-6 online"; do par "n k8_40960_2048 $c" "b k8_40960_2048 $c" "be k8_40960_2048 $c" "s4 k8_40960_2048 $c"; done
par "s2 q3_65536_1024 1.0e-6 offline" "s2 k8_40960_2048 1.0e-6 offline" "s2 k8_40960_2048 1.0e-8 offline" "be k8_40960_2048 1.0e-8 online"
# throughput at N = 143,360 (the check is off above 65,536)
for c in "k8_143360_2048 1.0e-6 offline" "k8_143360_2048 1.0e-8 offline" "k8_143360_2048 1.0e-6 online" "q3_143360_2048 1.0e-6 offline"; do par "n $c" "b $c" "be $c" "s4 $c"; done
par "s2 k8_143360_2048 1.0e-6 offline" "s2 k8_143360_2048 1.0e-8 offline" "s2 q3_143360_2048 1.0e-6 offline" "n k8_143360_2048 1.0e-8 online"
kill $smi
