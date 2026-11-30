#!/bin/bash
# 8 GPUs (two nodes) at N = 405,504, the size of the paper's 1 Pflop/s run: 2D Matern, tile 2048, 1e-4. First N = 344,064 to measure the host memory.
cd $HOME/mx-runs/g8; out=$HOME/mx-runs/g8/stage5.txt; : > $out; export GPUS=4 NET=ucx TMO=2400
echo "nodes: $SLURM_JOB_NODELIST" >> $out
memf=$HOME/mx-runs/g8/stage5_mem_$(hostname -s).txt
( while :; do echo "$(date +%s) $(free -g | awk '/^Mem:/{print $3, $7}')"; sleep 2; done ) > $memf &
mem=$!
A=1.0e-4
./run8.sh k8_344064_2048 $A online g8_n2_no --fp8 0 >> $out
if ! tail -1 $out | grep -q "Tflops=[0-9]"; then echo "stop: the run at N = 344,064 failed" >> $out; kill $mem; exit 0; fi
peak=$(awk '{if($2>m)m=$2} END{print m+0}' $memf); need=$(( peak * 139 / 100 ))
echo "# peak used host memory on $(hostname -s) at N = 344,064: $peak GiB; predicted at N = 405,504: $need GiB" >> $out
if [ $need -gt 1450 ]; then echo "stop: not enough host memory for N = 405,504" >> $out; kill $mem; exit 0; fi
P=k8_405504_2048
./run8.sh $P $A online  g8_n2_no_r1    --fp8 0 >> $out
./run8.sh $P $A online  g8_n2_mxfp8_r1 --mx_format mxfp8 >> $out
BUILD=$HOME/hicma-x-main-np/build-gsl ./run8.sh $P $A online g8_n2_mainno --fp8 0 >> $out
./run8.sh $P $A online  g8_n2_no_r2    --fp8 0 >> $out
./run8.sh $P $A online  g8_n2_mxfp8_r2 --mx_format mxfp8 >> $out
./run8.sh $P $A offline g8_n2_no       --fp8 0 >> $out
./run8.sh $P $A offline g8_n2_mxfp8    --mx_format mxfp8 >> $out
BUILD=$HOME/hicma-x-main-np/build-gsl ./run8.sh $P $A online g8_n2_mainfp8 >> $out
echo "# peak used host memory on $(hostname -s) over the job: $(awk '{if($2>m)m=$2} END{print m+0}' $memf) GiB" >> $out
kill $mem
