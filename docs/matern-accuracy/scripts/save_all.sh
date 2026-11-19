#!/bin/bash
# Save the state of the Matern / paper campaign: consolidated table, plots, a copy inside the repository, and one archive in the home directory.
# Safe to run at any time, also while runs are in progress; run it again when they end.   usage: save_all.sh [push]
PY=$HOME/mx-runs/pyenv/bin/python; M=$HOME/mx-runs/matern; REPO=$HOME/hicma-x-mx; OUT=$REPO/docs/matern-accuracy
cd $M || exit 1
$PY consolidate.py | head -4
$PY plots4.py $M/plots $OUT > /dev/null 2>&1; echo "plots4 exit $?"
$PY plots_paper.py $M/plots $OUT > /dev/null 2>&1; echo "plots_paper exit $?"
mkdir -p $OUT/data $OUT/scripts
cp results_all.csv remaining.list MANIFEST.txt paper_fig3_values.json $OUT/data/
cat M_*.txt > $OUT/data/summary_lines_all.txt
cp consolidate.py plots2.py plots3.py plots4.py plots_paper.py node.sh node2.sh par2.sh save_all.sh $HOME/mx-runs/run.sh $HOME/mx-runs/summ.sh $HOME/mx-runs/verify/par.sh $OUT/scripts/ 2>/dev/null
tar czf $OUT/data/run_lists.tar.gz -C $M $(cd $M && ls *.list) split
A=$HOME/mx-results-$(date +%Y%m%d).tar.gz
tar czf $A.tmp -C $HOME --exclude=mx-runs/pyenv mx-runs && mv $A.tmp $A && echo "archive: $A $(du -h $A | cut -f1), $(tar tzf $A | wc -l) files" && sha256sum $A > $A.sha256
if [ "$1" = push ]; then
  cd $REPO && git add docs/matern-accuracy/*.png docs/matern-accuracy/*.pdf docs/matern-accuracy/data docs/matern-accuracy/scripts &&
  git -c user.name=Abdurauf -c user.email="$(git log -1 --format=%ae)" commit -q -m "Save the Matern and paper-reproduction accuracy results

State of $(date '+%Y-%m-%d %H:%M'): $(sed -n 2p $M/MANIFEST.txt)
$(sed -n 3p $M/MANIFEST.txt)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01K9KajuDzB3AkHW75EnfFft" && git push -q origin mx-formats && echo "pushed $(git log --oneline -1)"
fi
