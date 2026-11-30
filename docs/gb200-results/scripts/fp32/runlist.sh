#!/bin/bash
# usage: runlist.sh <list>   lines "<problem> <acc> <mode> <split|cpu>": the experiment build with HICMA_SGEMM_SPLIT=<split>, or CPU only. 4 at once, one per GPU.
list=$1; export LOGDIR=$HOME/mx-runs/fp32test/logs; mkdir -p $LOGDIR; cd $HOME/mx-runs/pr15
for g in 0 1 2 3; do
  ( i=0; while read -r prob acc mode s; do [ -z "$prob" ] && continue
      if [ $((i % 4)) -eq $g ]; then
        if [ "$s" = cpu ]; then BUILD=$HOME/hicma-x-fp32exp/build-gsl CUDA_VISIBLE_DEVICES=$g CORES=36 taskset -c $((36 * g))-$((36 * g + 35)) ./run15.sh $prob $acc $mode cpu --fp8 0 --gpus 0
        else HICMA_SGEMM_SPLIT=$s BUILD=$HOME/hicma-x-fp32exp/build-gsl CUDA_VISIBLE_DEVICES=$g CORES=36 taskset -c $((36 * g))-$((36 * g + 35)) ./run15.sh $prob $acc $mode split$s --fp8 0; fi
      fi; i=$((i + 1))
    done < $list ) &
done
wait
