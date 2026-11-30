#!/bin/bash
# 8 GPUs (gb200-001 + gb200-002) after the clock was set back to 1965 MHz: reference at N = 286,720, then N = 405,504 at 1e-4 (PR, upstream), then the copies kept per tile.
cd $HOME/mx-runs/g8; out=$HOME/mx-runs/g8/stage9.txt; : > $out; export GPUS=4 NET=ucx TMO=2400 SLURM_EXPORT_ENV=ALL
echo "nodes: $SLURM_JOB_NODELIST" >> $out
Q="--query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu,power.draw --format=csv,noheader,nounits -l 3"
nvidia-smi $Q > $HOME/mx-runs/g8/stage9_clock_$(hostname -s).csv 2>/dev/null &
smi=$!
for nd in $(scontrol show hostnames $SLURM_JOB_NODELIST); do [ $nd != $(hostname -s) ] && srun --overlap -N1 -n1 -w $nd --output=$HOME/mx-runs/g8/stage9_clock_$nd.csv nvidia-smi $Q & done
N=$HOME/hicma-x-np/build-gsl; M=$HOME/hicma-x-main-np/build-gsl; C=$HOME/hicma-x-castexp/build-gsl; A=1.0e-4
r() { build=$1; prob=$2; mode=$3; tag=$4; mxc=$5; hpc=$6; mem=$7; shift 7; BUILD=$build PARSEC_MCA_device_cuda_memory_use=$mem HICMA_MX_CACHE=$mxc HICMA_HP_CACHE=$hpc HICMA_MX_CACHE_GB=80 ./run8c.sh $prob $A $mode $tag "$@" >> $out; }
P=k8_286720_2048; B=k8_405504_2048
r $N $P offline g8f_pr_no        0 0 95 --fp8 0
r $N $B online  g8f_pr_no_r1     0 0 95 --fp8 0
r $N $B online  g8f_pr_mx_r1     0 0 95 --mx_format mxfp8
r $M $B online  g8f_main_no      0 0 95 --fp8 0
r $M $B online  g8f_main_fp8     0 0 95
r $N $B online  g8f_pr_no_r2     0 0 95 --fp8 0
r $N $B online  g8f_pr_mx_r2     0 0 95 --mx_format mxfp8
r $C $B online  g8f_no_c01_r1    0 1 50 --fp8 0
r $C $B online  g8f_mx_c11_r1    1 1 50 --mx_format mxfp8
r $C $B online  g8f_no_c00_50    0 0 50 --fp8 0
r $C $B online  g8f_mx_c00_50    0 0 50 --mx_format mxfp8
r $C $B online  g8f_no_c01_r2    0 1 50 --fp8 0
r $C $B online  g8f_mx_c11_r2    1 1 50 --mx_format mxfp8
r $N $B offline g8f_pr_no        0 0 95 --fp8 0
r $N $B offline g8f_pr_mx        0 0 95 --mx_format mxfp8
r $M $B offline g8f_main_no      0 0 95 --fp8 0
r $C $B offline g8f_mx_c11       1 1 50 --mx_format mxfp8
r $C $P online  g8f_no_c01       0 1 50 --fp8 0
r $C $P online  g8f_mx_c11       1 1 50 --mx_format mxfp8
r $N $P online  g8f_pr_no        0 0 95 --fp8 0
kill $smi 2>/dev/null
for f in $HOME/mx-runs/g8/stage9_clock_*.csv; do awk -F', *' -v h=$(basename $f .csv | sed 's/stage9_clock_//') '$4>50{c[$3]++} END{for(k in c) print "# clock under load on " h ": " k " MHz, " c[k] " samples"}' $f >> $out; done
scancel $SLURM_JOB_ID
