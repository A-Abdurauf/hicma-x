#!/bin/bash
# Can the reviewer's case be produced at all? Very loose accuracies on the 3D squared exponential, where even tiles next to the diagonal may fall in the FP8 tier.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
R=$HOME/mx-runs/rev
HICMA_SEND_STATS=1 CHECK=1 $HOME/mx-runs/pr15/par15.sh $R/loose.list $R/loose.txt
for f in $HOME/mx-runs/pr15/logs/*rev_loose_new_*.log; do echo "$(basename $f .log) $(grep -a -o 'SEND_STATS.*' $f | head -1)"; done > $R/loose_stats.txt
