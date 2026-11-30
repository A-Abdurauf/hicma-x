#!/bin/bash
# B14: per-GEMM stream time by tier, upstream main against the PR branch, both built with PRINT_KERNEL_TIME.
# One run at a time on GPU 0 with all the cores (timing). Decisions before the factorization (kind 8): the log has the tier of every tile.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
P=$HOME/mx-runs/pr15
for t in hicma-x-main hicma-x-pr15; do
  if [ ! -x $HOME/$t/build-kt/tests/testing_potrf_tlr ]; then
    ( cd $HOME/$t && CUDA_HOME=/usr/local/cuda-13.1 BUILD_DIR=build-kt bash $P/install_kt_gsl.sh > $P/kt/build_kt_$t.log 2>&1; echo "build-kt $t exit=$?" )
  fi
done
export LOGDIR=$P/kt/logs CUDA_VISIBLE_DEVICES=0; mkdir -p $LOGDIR; cd $P
nvidia-smi --query-gpu=index,clocks.current.graphics,clocks.max.graphics --format=csv,noheader
for rep in 1 2; do
for prob in 3d143k k8_143360_2048; do for acc in 1.0e-2 1.0e-4; do
  BUILD=$HOME/hicma-x-main/build-kt ./run15.sh $prob $acc offline kt${rep}_main_nofp8 --fp8 0 | cut -c1-230
  BUILD=$HOME/hicma-x-pr15/build-kt ./run15.sh $prob $acc offline kt${rep}_pr15_nofp8 --fp8 0 | cut -c1-230
  BUILD=$HOME/hicma-x-main/build-kt ./run15.sh $prob $acc offline kt${rep}_main_fp8 | cut -c1-230
  BUILD=$HOME/hicma-x-pr15/build-kt ./run15.sh $prob $acc offline kt${rep}_pr15_fp8 | cut -c1-230
  BUILD=$HOME/hicma-x-pr15/build-kt ./run15.sh $prob $acc offline kt${rep}_pr15_mxfp8 --mx_format mxfp8 | cut -c1-230
  BUILD=$HOME/hicma-x-pr15/build-kt ./run15.sh $prob $acc offline kt${rep}_pr15_nvfp4 --mx_format nvfp4 | cut -c1-230
done; done
done
nvidia-smi --query-gpu=index,clocks.current.graphics --format=csv,noheader
python3 $P/kt/kt_tiers.py $LOGDIR/*_kt1_*.log $LOGDIR/*_kt2_*.log > $P/kt/B14_tiers.txt 2>&1
