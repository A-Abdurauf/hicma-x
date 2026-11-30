#!/bin/bash
# Does a two-rank run work at all on this machine? Upstream main, CPU only, then with the TCP BTL, then GPUs with the TCP BTL.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
P=$HOME/mx-runs/pr15; LOGDIR=$P/logs; export PARSEC_MCA_mpi_gpu_aware=0
T="--N 16384 --NB 1024 --kind_of_problem 4 --sigma 1 --beta 0.1 --nu 0.5 --fixedacc 1.0e-4 --verbose 10 --band_dense_dp 1000 --adaptive_decision 1 --adaptive_decision_runtime 0 --kind_of_cholesky 8 --cores 36 --adaptive_memory 0 --check"
run() { local tag=$1 build=$2; shift 2; local log=$LOGDIR/np2probe_$tag.log; cd $HOME/$build
  timeout 600 mpirun -x PARSEC_MCA_mpi_gpu_aware "$@" > $log 2>&1; echo "exit code $?" >> $log
  echo "$tag: $(sed 's/\x1b\[[0-9;]*m//g' $log | grep -a -o -E "result_accuracy= [0-9.e+-]*|Signal: [A-Za-z ]*|exit code [0-9]*|mca_btl_[a-z]*|Factorization is [A-Za-z]*" | sort -u | tr '\n' ' ')"; }
run main_cpu_vader hicma-x-main/build-gsl -np 2 --bind-to none --oversubscribe ./tests/testing_potrf_tlr $T --gpus 0
run main_cpu_tcp hicma-x-main/build-gsl --mca btl tcp,self -np 2 --bind-to none --oversubscribe ./tests/testing_potrf_tlr $T --gpus 0
run main_gpu_tcp hicma-x-main/build-gsl --mca btl tcp,self -np 2 --bind-to none --oversubscribe $P/rank2.sh ./tests/testing_potrf_tlr $T --gpus 2
run pr15_gpu_tcp_mxfp8 hicma-x-pr15/build --mca btl tcp,self -np 2 --bind-to none --oversubscribe $P/rank2.sh ./tests/testing_potrf_tlr $T --gpus 2 --mx_format mxfp8
run main_np1_gpu hicma-x-main/build-gsl -np 1 --bind-to none $P/rank2.sh ./tests/testing_potrf_tlr $T --gpus 2
