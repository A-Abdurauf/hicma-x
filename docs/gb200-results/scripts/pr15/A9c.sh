#!/bin/bash
# --nruns 2 on upstream and on the PR build (is the second factorization of one process meaningful upstream?), and kind 5 with --mx_format.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
P=$HOME/mx-runs/pr15; cd $P; export LOGDIR=$P/logs
( NRUNS=2 CUDA_VISIBLE_DEVICES=0 CORES=36 BUILD=$HOME/hicma-x-main/build-gsl taskset -c 0-35 ./run15.sh k4_32768_1024 1.0e-4 offline main_nruns2_fp8 | cut -c1-200 ) &
( NRUNS=2 CUDA_VISIBLE_DEVICES=1 CORES=36 BUILD=$HOME/hicma-x-pr15/build taskset -c 36-71 ./run15.sh k4_32768_1024 1.0e-4 offline pr15_nruns2_fp8 | cut -c1-200 ) &
( NRUNS=2 CUDA_VISIBLE_DEVICES=2 CORES=36 BUILD=$HOME/hicma-x-main/build-gsl taskset -c 72-107 ./run15.sh k4_32768_1024 1.0e-4 offline main_nruns2_nofp8 --fp8 0 | cut -c1-200 ) &
( NRUNS=2 CUDA_VISIBLE_DEVICES=3 CORES=36 BUILD=$HOME/hicma-x-main/build-gsl taskset -c 108-143 ./run15.sh k4_32768_1024 1.0e-4 online main_nruns2_fp8 | cut -c1-200 ) &
wait
cd $HOME/hicma-x-pr15/build
CUDA_VISIBLE_DEVICES=0 ./tests/testing_potrf_tlr --N 8192 --NB 1024 --kind_of_problem 4 --sigma 1 --beta 0.1 --nu 0.5 --fixedacc 1.0e-4 --band_dense_dp 1000 --adaptive_decision 1 --kind_of_cholesky 5 --gpus 1 --adaptive_memory 1 --mx_format nvfp4 --check --verbose 10 > $LOGDIR/k5_8192_nvfp4.log 2>&1; echo "kind 5 + nvfp4 exit=$?"
CUDA_VISIBLE_DEVICES=0 ./tests/testing_potrf_tlr --N 8192 --NB 1024 --kind_of_problem 4 --sigma 1 --beta 0.1 --nu 0.5 --fixedacc 1.0e-4 --band_dense_dp 1000 --adaptive_decision 1 --kind_of_cholesky 5 --gpus 1 --adaptive_memory 1 --check --verbose 10 > $LOGDIR/k5_8192_none.log 2>&1; echo "kind 5 exit=$?"
for f in k5_8192_nvfp4 k5_8192_none; do sed 's/\x1b\[[0-9;]*m//g' $LOGDIR/$f.log | grep -a -E "mx_format=|result_accuracy|Number_of_GEMMs|kind_of_cholesky=" | cut -c1-170; done
