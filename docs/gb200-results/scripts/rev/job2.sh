#!/bin/bash
# Review fixes of PR 15, correctness only (no timings; any GB200 node): the three tests, the residual comparison, then the send-decision statistics.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
R=$HOME/mx-runs/rev; B=$HOME/hicma-x-pr15/build-rev; D=$HOME/hicma-x-pr15/build-revdbg
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
cd $B && { ./tests/testing_mx_quant > $R/test_mx_quant.txt 2>&1; echo "exit $?" >> $R/test_mx_quant.txt; ./tests/testing_mx_native > $R/test_mx_native.txt 2>&1; echo "exit $?" >> $R/test_mx_native.txt; ./tests/testing_fp8_cast > $R/test_fp8_cast.txt 2>&1; echo "exit $?" >> $R/test_fp8_cast.txt; }
# send-decision statistics first (short): the diagnostic binary, OFFLINE and ONLINE, both matrices, without the residual check
: > $R/stats.list
for p in q3_40960_2048 k8_40960_2048 q3_143360_2048; do for a in 1.0e-2 1.0e-4 1.0e-6; do echo "hicma-x-pr15/build-revdbg $p $a offline rev_stats_dc2_mxfp8 --datatype_convert 2 --mx_format mxfp8" >> $R/stats.list; done; done
for a in 1.0e-2 1.0e-4; do echo "hicma-x-pr15/build-revdbg q3_40960_2048 $a online rev_stats_dc2_mxfp8 --datatype_convert 2 --mx_format mxfp8" >> $R/stats.list; done
echo "hicma-x-pr15/build-revdbg q3_40960_2048 1.0e-4 offline rev_stats_dc0_mxfp8 --mx_format mxfp8" >> $R/stats.list
HICMA_SEND_STATS=1 CHECK=0 $HOME/mx-runs/pr15/par15.sh $R/stats.list $R/stats.txt
grep -a -h "SEND_STATS" $HOME/mx-runs/pr15/logs/*rev_stats_*.log > $R/send_stats.txt 2>/dev/null
for f in $HOME/mx-runs/pr15/logs/*rev_stats_*.log; do echo "$(basename $f .log) $(grep -a -o 'SEND_STATS.*' $f | head -1)"; done > $R/send_stats_named.txt
CHECK=1 $HOME/mx-runs/pr15/par15.sh $R/rev.list $R/rev.txt
