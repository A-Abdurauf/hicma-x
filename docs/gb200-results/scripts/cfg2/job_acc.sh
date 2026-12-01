#!/bin/bash
# Accuracy of the redefined Tuned configuration (unscaled FP8, FP32 emulated, FP16 copy kept) and of pull request 15 with unscaled FP8, N = 40,960 with --check. Any node.
source /etc/profile 2>/dev/null
R=$HOME/mx-runs/cfg2
CHECK=1 $HOME/mx-runs/pr15/par15.sh $R/acc.list $R/acc.txt
