#!/bin/bash
# usage: ci_cpu.sh <source tree> <log prefix>   The job of .github/workflows/ci.yml on this machine: CPU-only build, then scripts/test_CI.sh.
# No CUDA in the environment (the CI runner has none); OpenBLAS and GSL from ~/hicma-deps; the gcc 14 flags of scripts/install_gb200.sh.
src=$1; pre=$2
source /etc/profile 2>/dev/null; module load gcc 2>/dev/null
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
DEPS=$HOME/hicma-deps; OB=$DEPS/openblas
export LD_LIBRARY_PATH=$OB/lib:$LD_LIBRARY_PATH
export BLAS_DIR=$OB LAPACK_DIR=$OB LAPACKE_DIR=$OB CBLAS_DIR=$OB OPENBLAS_DIR=$OB
cd $src && rm -rf build-cpu && mkdir build-cpu && cd build-cpu
cmake .. -G Ninja -DBUILD_TESTING=ON -DHICMA_PARSEC_HAVE_CUDA=OFF -DHICMA_PARSEC_HAVE_HIP=OFF \
    -DPARSEC_GPU_WITH_CUDA=OFF -DPARSEC_GPU_WITH_HIP=OFF -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF \
    -DMPIEXEC_PREFLAGS='--bind-to;none;--oversubscribe' -DMPI_CXX_SKIP_MPICXX=ON \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DCMAKE_Fortran_COMPILER=gfortran \
    -DCMAKE_PREFIX_PATH="$OB;$DEPS/gsl" -DGSL_ROOT_DIR=$DEPS/gsl -DGSL_CBLAS_LIBRARY=$OB/lib/libopenblas.so \
    -DCMAKE_C_FLAGS="-DLAPACKE_UTILS -I$OB/include -Wno-error=incompatible-pointer-types -Wno-error=implicit-function-declaration -Wno-error=int-conversion" \
    -DCMAKE_CXX_FLAGS="-I$OB/include" > $pre.configure.log 2>&1; echo "configure exit=$?"
ninja > $pre.build.log 2>&1; echo "build exit=$?"
bash ../scripts/test_CI.sh > $pre.test.log 2>&1; echo "test_CI exit=$?"
cd $src && git status --short | grep -v "^??" | head -5
