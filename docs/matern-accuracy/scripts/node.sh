#!/bin/bash
# usage: node.sh <index>   Runs this node's share of every part of the campaign, in priority order. 4 runs at once, one per GPU.
i=$1; M=$HOME/mx-runs/matern
for j in pfig3 ptab1 s143 h24 h40 h49 h57 h65 r65 px; do
  l=$M/split/$j.n$i.list; [ -s $l ] || continue
  echo "$(date +%H:%M:%S) $(hostname -s) starts $j: $(wc -l < $l) runs"
  if [ $j = ptab1 ]; then bash $M/par2.sh $l $M/M_${j}_n$i.txt; else bash $HOME/mx-runs/verify/par.sh $l $M/M_${j}_n$i.txt; fi
done
echo "$(date +%H:%M:%S) $(hostname -s) done"
exit 0
