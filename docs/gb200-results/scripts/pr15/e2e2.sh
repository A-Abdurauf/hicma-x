#!/bin/bash -l
# As e2e.sh, with the install script of the working tree of ~/hicma-x-pr15 (the guard against the job's Slurm variables),
# and the tests started in the two ways a batch job can: under mpirun, and with the job's variables dropped.
E=$HOME/mx-runs/pr15/e2e; SRC=$HOME/hicma-x-e2e; export DEPS=$HOME/hicma-deps-e2e
rm -rf $SRC $DEPS
echo "== node $(hostname -s), $(date +%H:%M:%S), Slurm variables in the job: $(env | grep -c '^SLURM_')"
git clone -q https://github.com/ecrc/hicma-x.git $SRC && cd $SRC && git fetch -q origin refs/pull/15/merge && git checkout -q FETCH_HEAD && git log --oneline -1
cp $HOME/hicma-x-pr15/scripts/install_gb200.sh scripts/install_gb200.sh; git diff --stat | tail -1
echo "== install $(date +%H:%M:%S)"
bash scripts/install_gb200.sh > $E/install2.log 2>&1; echo "install exit=$?"; tail -2 $E/install2.log
echo "== tests $(date +%H:%M:%S)"
export LD_LIBRARY_PATH=$DEPS/openblas/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH
cd $SRC/build
for t in testing_fp8_cast testing_mx_quant testing_mx_native; do CUDA_VISIBLE_DEVICES=0 ./tests/$t > $E/$t.log 2>&1; echo "$t exit=$? $(tail -1 $E/$t.log)"; done
A="--N 40960 --NB 2048 --band_dense_dp 1000 --adaptive_decision 1 --fixedacc 1.0e-4 --kind_of_problem 4 --sigma 1 --beta 0.1 --nu 0.5 --gpus 1 --adaptive_memory 1 --check --verbose 10"
res() { sed 's/\x1b\[[0-9;]*m//g' $1 | grep -a -o -E "result_accuracy= [0-9.e+-]*|Factorization is [A-Za-z]*|DENSE_FP8= [0-9]*|format= [a-z0-9_]*|direct launched using .srun." | sort -u | tr '\n' ' '; }
echo "== factorization started directly in the batch job $(date +%H:%M:%S)"
./tests/testing_potrf_tlr $A --adaptive_decision_runtime 1 --mx_format mxfp8 > $E/potrf2_direct.log 2>&1; echo "direct exit=$? $(res $E/potrf2_direct.log)"
echo "== under mpirun -np 1 $(date +%H:%M:%S)"
run() { tag=$1; shift; mpirun -np 1 --bind-to none ./tests/testing_potrf_tlr $A "$@" > $E/potrf2_$tag.log 2>&1; echo "$tag exit=$? $(res $E/potrf2_$tag.log)"; }
run online_mxfp8 --adaptive_decision_runtime 1 --mx_format mxfp8
run online_nvfp4 --adaptive_decision_runtime 1 --mx_format nvfp4
run online_fp8 --adaptive_decision_runtime 1
run offline_mxfp8 --adaptive_decision_runtime 0 --kind_of_cholesky 8 --mx_format mxfp8
echo "== with the job's variables dropped $(date +%H:%M:%S)"
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
./tests/testing_potrf_tlr $A --adaptive_decision_runtime 1 --mx_format mxfp8 > $E/potrf2_unset.log 2>&1; echo "unset exit=$? $(res $E/potrf2_unset.log)"
echo "== done $(date +%H:%M:%S)"
