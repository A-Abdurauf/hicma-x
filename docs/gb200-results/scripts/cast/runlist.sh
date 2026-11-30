#!/bin/bash
# usage: runlist.sh <list> <out>   lines "<problem> <acc> <mode> <tag> <cache 0|1> [flags]": the experiment build ~/hicma-x-castexp, 4 at once (one per GPU, 36 cores each),
# PaRSEC keeps 85 % of the GPU memory in both cases (95 % by default) so that the cache of encoded tiles has room.
list=$1; out=$2; export LOGDIR=$HOME/mx-runs/castexp/logs; mkdir -p $LOGDIR; cd $HOME/mx-runs/pr15; export PARSEC_MCA_device_cuda_memory_use=85
for g in 0 1 2 3; do
  ( i=0; while read -r prob acc mode tag cache flags; do [ -z "$prob" ] && continue
      if [ $((i % 4)) -eq $g ]; then
        HICMA_MX_CACHE=$cache BUILD=$HOME/hicma-x-castexp/build-gsl CUDA_VISIBLE_DEVICES=$g CORES=36 taskset -c $((36 * g))-$((36 * g + 35)) ./run15.sh $prob $acc $mode $tag $flags >> $out
      fi; i=$((i + 1))
    done < $list ) &
done
wait
