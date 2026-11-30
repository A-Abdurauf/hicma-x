#!/bin/bash
# usage: par15.sh <list> <out>   As verify/par.sh (one run per GPU, 36 cores each), with the logs in ~/mx-runs/pr15/logs.
list=$1; out=$2; export LOGDIR=$HOME/mx-runs/pr15/g4/logs; mkdir -p $LOGDIR; cd ~/mx-runs/pr15
GP=(0 1 2 3); n=${#GP[@]}; c=$((144 / n))
for s in $(seq 0 $((n - 1))); do
  ( i=0
    while read -r build prob acc mode tag flags; do
      [ -z "$build" ] && continue
      if [ $((i % n)) -eq $s ]; then
        BUILD=$HOME/$build CUDA_VISIBLE_DEVICES=${GP[$s]} CORES=$c taskset -c $((c * s))-$((c * s + c - 1)) ./run15.sh $prob $acc $mode $tag $flags >> $out
      fi
      i=$((i + 1))
    done < $list ) &
done
wait
