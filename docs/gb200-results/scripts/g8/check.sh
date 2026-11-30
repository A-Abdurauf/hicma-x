#!/bin/bash
# Reads the GPU clock of this node. active=1: attach a short compute process to every GPU first (idle nodes only); active=0: only look.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
h=$(hostname -s); out=$HOME/mx-runs/clock/$h.txt
if [ "${1:-0}" = 1 ]; then
  cd $HOME/hicma-x-pr15/build
  for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g timeout 40 ./tests/testing_mx_native --time > /dev/null 2>&1 & done
  sleep 6
fi
mx=$(for i in 1 2 3 4 5 6; do nvidia-smi --query-gpu=clocks.current.graphics --format=csv,noheader,nounits; sleep 1; done | sort -n | tail -1)
app=$(nvidia-smi -q -i 0 | grep -A1 "^    Applications Clocks" | grep Graphics | awk '{print $3}')
procs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
echo "$h boot=$(uptime -s | tr ' ' T) active_probe=${1:-0} compute_processes=$procs highest_clock_seen=${mx}MHz applications_clock=${app}MHz temp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | tr '\n' '/')" > $out
wait
