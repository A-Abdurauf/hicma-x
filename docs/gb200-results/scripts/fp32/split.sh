#!/bin/bash
# The FP32 GEMMs of the factorization summed in s chunks (HICMA_SGEMM_SPLIT=s, experiment build ~/hicma-x-fp32exp): same decisions, same kernels, another order of the sum.
# usage: split.sh <problem> <accs...>    4 runs at once, one per GPU
prob=$1; shift; export LOGDIR=$HOME/mx-runs/fp32test/logs; mkdir -p $LOGDIR; cd $HOME/mx-runs/pr15
i=0
for acc in "$@"; do for s in 1 2 4 8 16 64; do
  g=$((i % 4)); i=$((i + 1))
  echo "$g $acc $s"
done; done > $LOGDIR/split.$$.plan
for g in 0 1 2 3; do
  ( while read -r gg acc s; do [ "$gg" = "$g" ] || continue
      HICMA_SGEMM_SPLIT=$s BUILD=$HOME/hicma-x-fp32exp/build-gsl CUDA_VISIBLE_DEVICES=$g CORES=36 taskset -c $((36 * g))-$((36 * g + 35)) ./run15.sh $prob $acc offline split${s} --fp8 0
    done < $LOGDIR/split.$$.plan ) &
done
wait
