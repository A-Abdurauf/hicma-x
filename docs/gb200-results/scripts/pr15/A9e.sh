#!/bin/bash
# Two MPI ranks on one node (2 GPUs each): upstream main against the PR build, with and without --adaptive_memory.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
P=$HOME/mx-runs/pr15; LOGDIR=$P/logs; export PARSEC_MCA_mpi_gpu_aware=0   # the system Open MPI is not built with CUDA support
np2() {  # np2 <build> <tag> <mode> <adaptive_memory> [flags]
  local build=$1 tag=$2 mode=$3 am=$4; shift 4
  local R="0 --kind_of_cholesky 8"; [ $mode = online ] && R="1"
  local log=$LOGDIR/k4_32768_1024_1.0e-4_${mode}_np2g0_am${am}_$tag.log
  cd $HOME/$build
  timeout 900 mpirun -x PARSEC_MCA_mpi_gpu_aware -np 2 --bind-to none --oversubscribe $P/rank2.sh ./tests/testing_potrf_tlr --N 32768 --NB 1024 --kind_of_problem 4 --sigma 1 --beta 0.1 --nu 0.5 --fixedacc 1.0e-4 --verbose 10 \
     --band_dense_dp 1000 --adaptive_decision 1 --adaptive_decision_runtime $R --cores 36 --gpus 2 --adaptive_memory $am --check "$@" > $log 2>&1
  echo "exit code $?" >> $log; $HOME/mx-runs/summ.sh $log | cut -c1-200
}
np2 hicma-x-main/build-gsl main_fp8 offline 1
np2 hicma-x-main/build-gsl main_nofp8 offline 1 --fp8 0
np2 hicma-x-main/build-gsl main_fp8 offline 0
np2 hicma-x-main/build-gsl main_nofp8 offline 0 --fp8 0
np2 hicma-x-pr15/build pr15_fp8 offline 0
np2 hicma-x-pr15/build pr15_nofp8 offline 0 --fp8 0
np2 hicma-x-pr15/build pr15_mxfp8 offline 0 --mx_format mxfp8
np2 hicma-x-pr15/build pr15_nvfp4 offline 0 --mx_format nvfp4
np2 hicma-x-main/build-gsl main_fp8 online 0
np2 hicma-x-pr15/build pr15_fp8 online 0
np2 hicma-x-pr15/build pr15_mxfp8 online 0 --mx_format mxfp8
np2 hicma-x-pr15/build pr15_nvfp4 online 0 --mx_format nvfp4
