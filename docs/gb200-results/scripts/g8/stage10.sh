#!/bin/bash
# 8 GPUs (gb200-001 + gb200-002, full clock): accuracies 1e-6 and 1e-8 at N = 286,720, and the upstream run at N = 405,504 that failed in stage 9.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
cd $HOME/mx-runs/g8; out=$HOME/mx-runs/g8/stage10.txt; : > $out; export GPUS=4 NET=ucx TMO=3000 SLURM_EXPORT_ENV=ALL
echo "nodes: $SLURM_JOB_NODELIST" >> $out
Q="--query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu,power.draw --format=csv,noheader,nounits -l 3"
nvidia-smi $Q > $HOME/mx-runs/g8/stage10_clock_$(hostname -s).csv 2>/dev/null & smi=$!
for nd in $(scontrol show hostnames $SLURM_JOB_NODELIST); do [ $nd != $(hostname -s) ] && srun --overlap -N1 -n1 -w $nd --output=$HOME/mx-runs/g8/stage10_clock_$nd.csv nvidia-smi $Q & done
N=$HOME/hicma-x-np/build-gsl; M=$HOME/hicma-x-main-np/build-gsl; P=k8_286720_2048
r() { build=$1; prob=$2; acc=$3; mode=$4; tag=$5; shift 5; BUILD=$build ./run8.sh $prob $acc $mode $tag "$@" >> $out; if ! tail -1 $out | grep -q "Tflops=[0-9]"; then BUILD=$build ./run8.sh $prob $acc $mode ${tag}_retry "$@" >> $out; fi; }
r $M k8_405504_2048 1.0e-4 online g8f_main_no_b --fp8 0
for a in 1.0e-6 1.0e-8; do for m in online offline; do
  r $N $P $a $m g8g_pr_no   --fp8 0
  r $N $P $a $m g8g_pr_mx   --mx_format mxfp8
  r $M $P $a $m g8g_main_no --fp8 0
  NP=1 r $N $P $a $m g4g_pr_no --fp8 0
done; done
kill $smi 2>/dev/null
for f in $HOME/mx-runs/g8/stage10_clock_*.csv; do awk -F', *' -v h=$(basename $f .csv | sed 's/stage10_clock_//') '$4>50{c[$3]++} END{for(k in c) print "# clock under load on " h ": " k " MHz, " c[k] " samples"}' $f >> $out; done
scancel $SLURM_JOB_ID
