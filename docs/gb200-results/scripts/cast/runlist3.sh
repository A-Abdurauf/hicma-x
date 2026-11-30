#!/bin/bash
# usage: runlist3.sh <list> <out>   lines "<problem> <acc> <mode> <tag> <low cache 0|1> <FP16 cache 0|1> <percent of the GPU memory for PaRSEC> [flags]", 4 at once (one per GPU, 36 cores each)
list=$1; out=$2; export LOGDIR=$HOME/mx-runs/castexp/logs; mkdir -p $LOGDIR; cd $HOME/mx-runs/pr15
for g in 0 1 2 3; do
  ( i=0; while read -r prob acc mode tag mxc hpc mem flags; do [ -z "$prob" ] && continue
      if [ $((i % 4)) -eq $g ]; then
        PARSEC_MCA_device_cuda_memory_use=$mem HICMA_MX_CACHE=$mxc HICMA_HP_CACHE=$hpc BUILD=$HOME/hicma-x-castexp/build-gsl CUDA_VISIBLE_DEVICES=$g CORES=36 taskset -c $((36 * g))-$((36 * g + 35)) ./run15.sh $prob $acc $mode $tag $flags >> $out
      fi; i=$((i + 1))
    done < $list ) &
done
wait
