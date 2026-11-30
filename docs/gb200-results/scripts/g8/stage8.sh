#!/bin/bash
# Clock calibration: the reference cases of stage 2 (measured at 1965 MHz) again, with the GPU clock logged on both nodes.
cd $HOME/mx-runs/g8; out=$HOME/mx-runs/g8/stage8.txt; : > $out; export GPUS=4 NET=ucx TMO=2400 SLURM_EXPORT_ENV=ALL
echo "nodes: $SLURM_JOB_NODELIST" >> $out
srun --overlap -N2 -n2 bash -c 'nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,utilization.gpu,power.draw --format=csv,noheader,nounits -l 3 > $HOME/mx-runs/g8/stage8_clock_$(hostname -s).csv' &
smi=$!
P=k8_286720_2048; A=1.0e-4
     ./run8.sh $P $A offline g8e_n2_no --fp8 0 >> $out
     ./run8.sh $P $A online  g8e_n2_no --fp8 0 >> $out
NP=1 ./run8.sh $P $A offline g4e_n1_no --fp8 0 >> $out
NP=1 ./run8.sh $P $A online  g4e_n1_no --fp8 0 >> $out
     ./run8.sh $P $A online  g8e_n2_mxfp8 --mx_format mxfp8 >> $out
kill $smi 2>/dev/null; scancel --signal=TERM ${SLURM_JOB_ID}.0 2>/dev/null
for h in gb200-001 gb200-002; do awk -F', *' -v h=$h '$4>50{c[$3]++} END{for(k in c) print "# clock under load on " h ": " k " MHz, " c[k] " samples"}' $HOME/mx-runs/g8/stage8_clock_$h.csv >> $out; done
