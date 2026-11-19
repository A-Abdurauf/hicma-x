#!/bin/bash
# Clean builds from fresh clones of the fork, then the unit tests of the HEAD build.
#   ~/hicma-x-verify/build      mx-formats HEAD, as scripts/install_gb200.sh builds it
#   ~/hicma-x-verify/build-kt   the same with -DPRINT_KERNEL_TIME=1 (per-task timing on stderr)
#   ~/hicma-x-main/build        main, same compiler flags (reference for the unchanged paths)
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
# CMake runs an MPI test program: detach from the Slurm step, as run.sh does, or it cannot start
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
V=$HOME/mx-runs/verify; export CUDA_HOME=/usr/local/cuda-13.1
cd ~/hicma-x-verify && git log --oneline -1 > $V/build_head.log
BUILD_DIR=build bash scripts/install_gb200.sh >> $V/build_head.log 2>&1; echo "head build exit $?"
sed 's/-DLAPACKE_UTILS/-DPRINT_KERNEL_TIME=1 -DLAPACKE_UTILS/' scripts/install_gb200.sh > $V/install_kt.sh
BUILD_DIR=build-kt bash $V/install_kt.sh > $V/build_kt.log 2>&1; echo "kt build exit $?"
cd ~/hicma-x-main && git log --oneline -1 > $V/build_main.log
BUILD_DIR=build bash ~/hicma-x-verify/scripts/install_gb200.sh >> $V/build_main.log 2>&1; echo "main build exit $?"
cd ~/hicma-x-verify/build
for t in testing_mx_quant testing_mx_native testing_fp8_cast testing_mx_bits; do
  ./tests/$t > $V/$t.out 2>&1; echo "$t exit $? : $(tail -1 $V/$t.out)"
done
./tests/testing_mx_native --time > $V/testing_mx_native_time.out 2>&1
./tests/testing_fp8_cast --time > $V/testing_fp8_cast_time.out 2>&1
ls -la ~/hicma-x-verify/build/tests/testing_potrf_tlr ~/hicma-x-verify/build-kt/tests/testing_potrf_tlr ~/hicma-x-main/build/tests/testing_potrf_tlr
