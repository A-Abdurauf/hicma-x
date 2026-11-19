#!/bin/bash
# usage: par.sh <list> <out>   Runs the lines of <list> ("BUILD prob acc mode tag flags...") on the GPUs of this node at once,
# one stream per GPU with an equal share of the 144 cores. For runs where the residual, info and GEMM counts matter, not the timing.
# GPUs: 0 1 2 3, or the ones listed in ~/mx-runs/matern/gpus.<hostname> when a node has an unusable device.
list=$1; out=$2; cd ~/mx-runs
GP=($(cat $HOME/mx-runs/matern/gpus.$(hostname -s) 2>/dev/null || echo "0 1 2 3")); n=${#GP[@]}; c=$((144 / n))
for s in $(seq 0 $((n - 1))); do
  ( i=0
    while read -r build prob acc mode tag flags; do
      [ -z "$build" ] && continue
      if [ $((i % n)) -eq $s ]; then
        BUILD=$HOME/$build CUDA_VISIBLE_DEVICES=${GP[$s]} CORES=$c taskset -c $((c * s))-$((c * s + c - 1)) ./run.sh $prob $acc $mode $tag $flags >> $out
      fi
      i=$((i + 1))
    done < $list ) &
done
wait
