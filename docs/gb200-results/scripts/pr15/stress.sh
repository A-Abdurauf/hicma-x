#!/bin/bash
# usage: stress.sh <build dir under ~> <name> <problem> <acc> <runs per GPU> [flags]   The same start-up many times, 4 at once (one per GPU, 36 cores each).
# A failed attempt leaves <log>.failed.<time> (run15.sh retries once): crashes = number of those files.
build=$1; name=$2; prob=$3; acc=$4; n=$5; shift 5
export LOGDIR=$HOME/mx-runs/pr15/stress/$name; mkdir -p $LOGDIR; cd $HOME/mx-runs/pr15
for g in 0 1 2 3; do
  ( for i in $(seq 1 $n); do
      BUILD=$HOME/$build CHECK=0 CUDA_VISIBLE_DEVICES=$g CORES=36 taskset -c $((36 * g))-$((36 * g + 35)) ./run15.sh $prob $acc offline s${g}_$i "$@" > /dev/null 2>&1
    done ) &
done
wait
runs=$(ls $LOGDIR/*.log | wc -l); fails=$(ls $LOGDIR/*.failed.* 2>/dev/null | wc -l)
echo "$name on $(hostname -s): $runs runs, $fails failed attempts of $((runs + fails))"
for f in $LOGDIR/*.failed.*; do [ -f "$f" ] || continue; grep -m1 -E "Signal: " $f | cut -c1-60; grep -E "^\[gb200.*\] \[ *[1-3]\]" $f | sed 's/.*\] \[ *\([0-9]*\)\] //' | awk -F/ '{print "   "$NF}' | cut -c1-110; done | sort | uniq -c | sort -rn | head -12
