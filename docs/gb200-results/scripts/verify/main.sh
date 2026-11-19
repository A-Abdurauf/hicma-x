#!/bin/bash
# Reference: upstream main, same flags, the paths the branch must not change (no MX option).
cd ~/mx-runs; export BUILD=$HOME/hicma-x-main/build; out=X_main_reference.txt
for prob in 3d143k 3d40k; do for acc in 1.0e-2 1.0e-4 1.0e-6; do for mode in offline online; do
  ./run.sh $prob $acc $mode nofp8_main --fp8 0 | tee -a $out
  ./run.sh $prob $acc $mode fp8_main | tee -a $out
done; done; done
for mode in offline online; do ./run.sh 3d143k 1.0e-8 $mode nofp8_main --fp8 0 | tee -a $out; done
