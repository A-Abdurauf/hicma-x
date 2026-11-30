#!/bin/bash -l
# What a new user gets once PR 15 is merged: anonymous clone of ecrc/hicma-x at the PR's merge commit, an empty
# dependency directory, scripts/install_gb200.sh as written (default CUDA path), then the tests of TESTS.md.
E=$HOME/mx-runs/pr15/e2e; SRC=$HOME/hicma-x-e2e; export DEPS=$HOME/hicma-deps-e2e
rm -rf $SRC $DEPS
echo "== node $(hostname -s), $(date +%H:%M:%S)"; nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
git clone -q https://github.com/ecrc/hicma-x.git $SRC && cd $SRC && git fetch -q origin refs/pull/15/merge && git checkout -q FETCH_HEAD && git log --oneline -1
echo "== install $(date +%H:%M:%S)"
bash scripts/install_gb200.sh > $E/install.log 2>&1; echo "install exit=$?"; tail -3 $E/install.log
echo "== tests $(date +%H:%M:%S)"
export LD_LIBRARY_PATH=$DEPS/openblas/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH
cd $SRC/build
for t in testing_fp8_cast testing_mx_quant testing_mx_native; do CUDA_VISIBLE_DEVICES=0 ./tests/$t > $E/$t.log 2>&1; echo "$t exit=$? $(tail -1 $E/$t.log)"; done
echo "== factorizations, the command of TESTS.md (kind 10) and its kind 8 variant, 3D exponential, $(date +%H:%M:%S)"
run() { tag=$1; shift; ./tests/testing_potrf_tlr --N 40960 --NB 2048 --band_dense_dp 1000 --adaptive_decision 1 --fixedacc 1.0e-4 --kind_of_problem 4 --sigma 1 --beta 0.1 --nu 0.5 \
          --gpus 1 --adaptive_memory 1 --check --verbose 10 "$@" > $E/potrf_$tag.log 2>&1; rc=$?
  echo "$tag exit=$rc $(sed 's/\x1b\[[0-9;]*m//g' $E/potrf_$tag.log | grep -a -o -E "result_accuracy= [0-9.e+-]*|Factorization is [A-Za-z]*|DENSE_FP8= [0-9]*|format= [a-z0-9_]*" | tr '\n' ' ')"; }
run online_mxfp8 --adaptive_decision_runtime 1 --mx_format mxfp8
run online_nvfp4 --adaptive_decision_runtime 1 --mx_format nvfp4
run online_fp8 --adaptive_decision_runtime 1
run offline_mxfp8 --adaptive_decision_runtime 0 --kind_of_cholesky 8 --mx_format mxfp8
echo "== done $(date +%H:%M:%S)"
