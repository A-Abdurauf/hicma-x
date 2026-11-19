#!/bin/bash
# usage: par2.sh <list> <out>   As verify/par.sh but 2 runs at once on GPUs 0 and 1 with 72 cores each, for sizes whose check holds several N x N matrices.
list=$1; out=$2; cd ~/mx-runs
for g in 0 1; do
  ( i=0
    while read -r build prob acc mode tag flags; do
      [ -z "$build" ] && continue
      if [ $((i % 2)) -eq $g ]; then
        BUILD=$HOME/$build CUDA_VISIBLE_DEVICES=$g CORES=72 taskset -c $((72 * g))-$((72 * g + 71)) ./run.sh $prob $acc $mode $tag $flags >> $out
      fi
      i=$((i + 1))
    done < $list ) &
done
wait
