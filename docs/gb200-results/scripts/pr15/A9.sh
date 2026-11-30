#!/bin/bash
# Extra checks of PR 15 after the planned ones: kind 9, --mx_format with --fp8 0, upstream residuals of the same options,
# two factorizations in one process, 4 GPUs, two MPI ranks, and the start-up refusals.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
P=$HOME/mx-runs/pr15; cd $P; export LOGDIR=$P/logs
echo "== lists (4 GPUs at once)"; rm -f A9.txt; bash par15.sh A9.list A9.txt; cut -c1-200 A9.txt
echo "== two factorizations in one process"
for m in offline online; do NRUNS=2 CUDA_VISIBLE_DEVICES=0 BUILD=$HOME/hicma-x-pr15/build ./run15.sh k4_32768_1024 1.0e-4 $m pr15_nruns2_mxfp8 --mx_format mxfp8 | cut -c1-200; done
echo "== 4 GPUs"
for v in "pr15_g4_fp8" "pr15_g4_mxfp8 --mx_format mxfp8" "pr15_g4_nvfp4 --mx_format nvfp4"; do for m in offline online; do
  GPUS=4 BUILD=$HOME/hicma-x-pr15/build ./run15.sh k4_32768_1024 1.0e-4 $m $v | cut -c1-200; done; done
echo "== start-up refusals"
cd $HOME/hicma-x-pr15/build
T="./tests/testing_potrf_tlr --N 8192 --NB 1024 --kind_of_problem 4 --sigma 1 --beta 0.1 --nu 0.5 --fixedacc 1.0e-4 --band_dense_dp 1000 --adaptive_decision 1 --adaptive_decision_runtime 0 --kind_of_cholesky 8 --gpus 1 --adaptive_memory 1"
CUDA_VISIBLE_DEVICES=0 $T --mx_format mxfp6 2>&1 | grep -a -E "mx_format|multiple|not" | head -3; echo "exit=${PIPESTATUS[0]}"
CUDA_VISIBLE_DEVICES=0 $T --mx_format mxfp8 --enable_stochastic_rounding 1 2>&1 | grep -a -E "stochastic|mx_format" | head -3; echo "exit=${PIPESTATUS[0]}"
CUDA_VISIBLE_DEVICES=0 $T --mx_format none 2>&1 | grep -a -E "mx_format=|result_accuracy|DENSE_FP8 GEMMs" | cut -c1-160 | head -3
CUDA_VISIBLE_DEVICES=0 ./tests/testing_potrf_tlr --N 8192 --NB 1024 --kind_of_problem 4 --sigma 1 --beta 0.1 --nu 0.5 --fixedacc 1.0e-4 --band_dense_dp 1000 --adaptive_decision 1 --kind_of_cholesky 5 --gpus 1 --adaptive_memory 1 --mx_format nvfp4 --check 2>&1 | grep -a -E "mx_format=|result_accuracy|Number_of_GEMMs" | cut -c1-200 | head -3
echo "== two MPI ranks, 2 GPUs each"
cat > $P/rank2.sh <<'EOS'
#!/bin/bash
r=${OMPI_COMM_WORLD_RANK:-0}; export CUDA_VISIBLE_DEVICES=$((2 * r)),$((2 * r + 1)); exec "$@"
EOS
chmod +x $P/rank2.sh
for v in "fp8" "mxfp8 --mx_format mxfp8" "nvfp4 --mx_format nvfp4" "nofp8 --fp8 0"; do set -- $v; tag=$1; shift
 for m in "offline 0 --kind_of_cholesky 8" "online 1"; do set2=($m); mode=${set2[0]}; R="${set2[@]:1}"
  log=$LOGDIR/k4_32768_1024_1.0e-4_${mode}_pr15_np2_$tag.log
  timeout 1200 mpirun -np 2 --bind-to none --oversubscribe $P/rank2.sh ./tests/testing_potrf_tlr --N 32768 --NB 1024 --kind_of_problem 4 --sigma 1 --beta 0.1 --nu 0.5 --fixedacc 1.0e-4 --verbose 10 \
     --band_dense_dp 1000 --adaptive_decision 1 --adaptive_decision_runtime $R --cores 36 --gpus 2 --adaptive_memory 1 --check "$@" > $log 2>&1
  echo "exit code $?" >> $log; $HOME/mx-runs/summ.sh $log | cut -c1-200
 done; done
