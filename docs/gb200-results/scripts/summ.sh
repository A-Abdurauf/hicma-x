#!/bin/bash
# usage: summ.sh <log>...   one summary line per run log of run.sh
# GPU columns come from <log>.gpu (nvidia-smi every 250 ms): util is the mean
# over the samples between the first and the last one above 5 %, i.e. while
# the GPU works (factorization, not the CPU-side generation or check).
for log in "$@"; do
  c() { sed 's/\x1b\[[0-9;]*m//g' "$log"; }
  res=$(c | grep -o "result_accuracy= [0-9.e+-]*" | tail -1 | awk '{print $2}')
  gemms=$(c | grep "Number_of_GEMMs" | tail -1 | awk '{print $3"/"$5"/"$7"/"$9}')
  tf=$(c | grep "hicma_parsec_cholesky" | grep -o "[0-9.]* Tflops" | tail -1 | awk '{print $1}')
  tm=$(c | grep "TIME(s)" | grep "hicma_parsec_cholesky" | tail -1 | awk '{print $3}')
  verdict=$(c | grep -o -E "Factorization is [A-Za-z]+" | tail -1 | awk '{print $3}')
  info=$(c | grep -o -E "\(info = -?[0-9]+\)" | tail -1 | tr -d '() ' | sed 's/info=//')
  crash=$(c | grep -i -E "Segmentation|abort|MPI_ERRORS_ARE_FATAL|failed|cannot" | head -1 | cut -c1-70)
  kern=$(c | grep "DENSE_FP8 GEMMs:" | tail -1 | sed 's/.*executed= //; s/ kernel= /:/')
  wall=$(c | grep -o "wall_seconds= [0-9.]*" | tail -1 | awk '{print $2}')
  gpu="-"
  if [ -s "$log.gpu" ]; then
    gpu=$(awk -F', *' '{u[NR]=$1; if($2>m)m=$2; if($3>p)p=$3; if($1>5){ if(!f)f=NR; l=NR }}
        END{ if(f){ for(i=f;i<=l;i++){s+=u[i]; if(u[i]>mx)mx=u[i]}; printf "util_mean=%.0f%% util_max=%d%% mem_peak=%.1fGB power_peak=%.0fW", s/(l-f+1), mx, m/1024, p }
             else printf "util_mean=0%% mem_peak=%.1fGB", m/1024 }' "$log.gpu")
  fi
  printf "%-44s residual=%-12s info=%-6s DP/SP/HP/low=%-22s potrf_s=%-9s Tflops=%-10s %-8s %-28s wall_s=%-7s %s %s\n" \
    "$(basename $log .log)" "${res:--}" "${info:-0}" "${gemms:--}" "${tm:--}" "${tf:--}" "${verdict:--}" "${kern:--}" "${wall:--}" "$gpu" "$crash"
done
