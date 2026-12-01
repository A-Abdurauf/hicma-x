#!/bin/bash
# Second PR branch (mx-native-copies): tests, every --gemm_emulation mask, --tile_copies against no copies, and the accuracy of the tuned configurations with copies. Accuracy only.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
R=$HOME/mx-runs/pr2; B=$HOME/hicma-x-int/build-cp
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
cd $B && for t in testing_mx_quant testing_mx_native testing_fp8_cast; do ./tests/$t > $R/$t.txt 2>&1; echo "exit $?" >> $R/$t.txt; done
CUDA_VISIBLE_DEVICES=0 timeout 120 ./tests/testing_potrf_tlr --N 8192 --NB 1024 --kind_of_problem 2 --fixedacc 1.0e-4 --adaptive_decision 1 --adaptive_decision_runtime 0 --kind_of_cholesky 8 --band_dense_dp 1000 --gpus 1 --tile_copies 4 > $R/badcopies.txt 2>&1; echo "exit $?" >> $R/badcopies.txt
CHECK=1 $HOME/mx-runs/pr15/par15.sh $R/flags.list $R/flags.txt
CHECK=1 $HOME/mx-runs/pr15/par15.sh $R/copies.list $R/copies.txt
CHECK=1 $HOME/mx-runs/pr15/par15.sh $R/acc.list $R/acc.txt
