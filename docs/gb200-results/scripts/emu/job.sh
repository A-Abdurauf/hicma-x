#!/bin/bash
# cuBLAS's built-in emulated GEMMs (FP64 fixed-point = Ozaki scheme, FP32 by 3 x BF16) on one GB200 node at the full clock:
# kernel timings and errors, then factorizations at 1e-8 and 1e-6 with residuals at N = 40,960 and throughput at N = 143,360 (2D Matern, no low tier).
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
E=$HOME/mx-runs/emu
nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu --format=csv,noheader,nounits -l 5 > $E/clock.csv & smi=$!
[ -s $E/emu_bench.txt ] || { cd $E && nvcc -O2 -std=c++17 -o emu_bench emu_bench.cu -lcublas > $E/bench_build.log 2>&1 && CUDA_VISIBLE_DEVICES=0 ./emu_bench > $E/emu_bench.txt 2>&1; }
[ -x $HOME/hicma-x-emu/build-gsl/tests/testing_potrf_tlr ] || { echo "no experiment build" > $E/results.txt; kill $smi; exit 0; }
par() { i=0; pids=""; for a in "$@"; do $E/emurun.sh $((i % 4)) $a >> $E/results.txt & pids="$pids $!"; i=$((i + 1)); [ $((i % 4)) = 0 ] && { wait $pids; pids=""; }; done; [ -n "$pids" ] && wait $pids; }
: > $E/results.txt
for c in "1.0e-8 offline" "1.0e-8 online" "1.0e-6 offline"; do par "0 k8_40960_2048 $c" "1 k8_40960_2048 $c" "3 k8_40960_2048 $c" "7 k8_40960_2048 $c" "2 k8_40960_2048 $c"; done
for c in "1.0e-8 offline" "1.0e-8 online" "1.0e-6 offline" "1.0e-6 online" "1.0e-14 offline"; do par "0 k8_143360_2048 $c" "1 k8_143360_2048 $c" "3 k8_143360_2048 $c" "7 k8_143360_2048 $c" "2 k8_143360_2048 $c"; done
kill $smi
