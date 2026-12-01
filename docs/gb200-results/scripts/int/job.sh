#!/bin/bash
# Checks of --gemm_emulation (branch mx-native-emu), accuracy only: wrong masks are refused, the option reproduces the residuals of the experiment
# switch, the four tuned configurations at N = 40,960 (2D Matern), and whether the emulation fits next to PaRSEC's default 95 % of the GPU memory.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
I=$HOME/mx-runs/int; B=$HOME/hicma-x-int/build-gsl
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
cd $B && for m in 4 8 -1; do CUDA_VISIBLE_DEVICES=0 timeout 120 ./tests/testing_potrf_tlr --N 8192 --NB 1024 --kind_of_problem 2 --fixedacc 1.0e-4 --adaptive_decision 1 --adaptive_decision_runtime 0 --kind_of_cholesky 8 --band_dense_dp 1000 --gpus 1 --gemm_emulation $m > $I/badmask_$m.txt 2>&1; echo "mask $m: exit $? : $(grep -a -m1 'gemm_emulation' $I/badmask_$m.txt | cut -c1-110)"; done > $I/badmask.txt
CHECK=0 $HOME/mx-runs/pr15/par15.sh $I/mem.list $I/mem.txt
PARSEC_MCA_device_cuda_memory_use=80 CHECK=1 $HOME/mx-runs/pr15/par15.sh $I/opt.list $I/opt.txt
PARSEC_MCA_device_cuda_memory_use=80 CHECK=1 $HOME/mx-runs/pr15/par15.sh $I/acc.list $I/acc.txt
