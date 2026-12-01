#!/bin/bash
# The job of upstream's .github/workflows/ci.yml (CPU-only build, scripts/test_CI.sh) on the head of pull request 16 (mx-native-copies, b6c2145).
# A copy of the tree ~/hicma-x-int without its build directories; the PaRSEC patch for two-node runs, which is not part of the pull request, is reversed in the copy.
source /etc/profile 2>/dev/null
R=$HOME/mx-runs/cfg2; C=$HOME/hicma-x-ci16
rm -rf $C && rsync -a --exclude '/build*' $HOME/hicma-x-int/ $C/ && rm -f $C/.git
( cd $C/dplasma/parsec && patch -R -p1 < $HOME/mx-runs/g8/parsec_send_host_mirror.patch ) > $R/ci16.patch.log 2>&1; echo "patch -R exit $?" >> $R/ci16.patch.log
$HOME/mx-runs/pr15/ci_cpu.sh $C $R/ci16 > $R/ci16.summary 2>&1
