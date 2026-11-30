#!/bin/bash
# usage: run.sh <problem> <fixedacc> <online|offline> <tag> [extra testing_potrf_tlr flags...]
#   problem: 3d16k | 2d40k | 3d40k | 3d82k | 3d143k | 2d143k  | 3d143k4k (NB=4096)
# Writes ~/mx-runs/<problem>_<acc>_<mode>_<tag>.log (+ .gpu: nvidia-smi samples)
# and prints one summary line (summ.sh).
#   CHECK=1|0   --check (default 1 up to 40k, 0 above: the check is O(N^3) on the CPU)
#   CORES=n     --cores n
#   CUDA_VISIBLE_DEVICES=g   GPU to use and to sample (default 0)
#   GPUS=n      --gpus n (default 1); with n > 1 leave CUDA_VISIBLE_DEVICES unset or list n devices
source ~/hicma-deps/env.sh
# The test is an MPI singleton. A shell inside "srun --pty" (and an sbatch job
# submitted from it) carries the PMIx server of that step in its environment:
# detach from it, or the run dies with that step.
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
BUILD=${BUILD:-$HOME/hicma-x-mx/build}
prob=$1; acc=$2; mode=$3; tag=$4; shift 4
# Variants switched off for now (one regular expression per line in matern/skip_tags): leave without running and without a summary line.
[ -s $HOME/mx-runs/matern/skip_tags ] && echo "$tag" | grep -qE -f $HOME/mx-runs/matern/skip_tags && exit 0
# Runs of this node handed to another one (exact names, one per line, in matern/skip_names.<this host>): leave them to that node.
[ -s $HOME/mx-runs/matern/skip_names.$(hostname -s) ] && grep -qxF "${prob}_${acc}_${mode}_${tag}" $HOME/mx-runs/matern/skip_names.$(hostname -s) && exit 0
case $prob in
  3d16k)  P="--N 16384 --NB 1024 --kind_of_problem 3";  defcheck=1 ;;
  2d40k)  P="--N 40960 --NB 2048 --kind_of_problem 2";  defcheck=1 ;;
  3d40k)  P="--N 40960 --NB 2048 --kind_of_problem 3";  defcheck=1 ;;
  3d82k)  P="--N 81920 --NB 2048 --kind_of_problem 3";  defcheck=0 ;;
  3d143k) P="--N 143360 --NB 2048 --kind_of_problem 3"; defcheck=0 ;;
  2d143k) P="--N 143360 --NB 2048 --kind_of_problem 2"; defcheck=0 ;;
  3d143k4k) P="--N 143360 --NB 4096 --kind_of_problem 3"; defcheck=0 ;;
  3d204k) P="--N 204800 --NB 2048 --kind_of_problem 3"; defcheck=0 ;;
  3d286k) P="--N 286720 --NB 2048 --kind_of_problem 3"; defcheck=0 ;;
  # Matern covariance, medium correlation (sigma 1, beta 0.1, nu 0.5). 2D: STARS-H Matern kernel (needs GSL).
  # 3D: the exponential kernel, which is the Matern kernel at nu = 0.5 (HiCMA-X has no 3D Matern problem).
  m2d40k)  P="--N 40960 --NB 2048 --kind_of_problem 8 --sigma 1 --beta 0.1 --nu 0.5";  defcheck=1 ;;
  m3d40k)  P="--N 40960 --NB 2048 --kind_of_problem 4 --sigma 1 --beta 0.1 --nu 0.5";  defcheck=1 ;;
  m2d143k) P="--N 143360 --NB 2048 --kind_of_problem 8 --sigma 1 --beta 0.1 --nu 0.5"; defcheck=0 ;;
  m3d143k) P="--N 143360 --NB 2048 --kind_of_problem 4 --sigma 1 --beta 0.1 --nu 0.5"; defcheck=0 ;;
  # k<kind>_<N>_<NB>: Matern (sigma 1, beta 0.1, nu 0.5) on problem 8 (2D Matern, needs GSL) or 4 (3D exponential = Matern at nu 0.5)
  k[48]_*_*) IFS=_ read -r kk nn bb <<< "$prob"
           P="--N $nn --NB $bb --kind_of_problem ${kk#k} --sigma 1 --beta 0.1 --nu 0.5"; [ "$nn" -le 65536 ] && defcheck=1 || defcheck=0 ;;
  # q3_<N>_<NB>: the 3D squared exponential problem of the paper "Right Precision, Right Place", with the code's default kernel parameters
  q3_*_*)  IFS=_ read -r kk nn bb <<< "$prob"
           P="--N $nn --NB $bb --kind_of_problem 3"; [ "$nn" -le 102400 ] && defcheck=1 || defcheck=0 ;;
  *) echo "unknown problem $prob"; exit 1 ;;
esac
case $mode in online) R="1" ;; offline) R="0 --kind_of_cholesky 8" ;; *) echo "unknown mode $mode"; exit 1 ;; esac
[ "${CHECK:-$defcheck}" = 1 ] && CK="--check" || CK=""
gpu=${CUDA_VISIBLE_DEVICES:-0}
log=${LOGDIR:-$HOME/mx-runs}/${prob}_${acc}_${mode}_${tag}.log
cd $BUILD
for attempt in 1 2; do
  nvidia-smi -i $gpu --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -lms 250 > $log.gpu 2>/dev/null &
  smi=$!
  t0=$SECONDS
  ./tests/testing_potrf_tlr $P --fixedacc $acc --verbose 10 --band_dense_dp 1000 --adaptive_decision 1 \
    --adaptive_decision_runtime $R ${CORES:+--cores $CORES} --gpus ${GPUS:-1} --nruns ${NRUNS:-1} --adaptive_memory 1 $CK "$@" > $log 2>&1
  rc=$?
  echo "wall_seconds= $((SECONDS - t0))" >> $log
  kill $smi 2>/dev/null; wait $smi 2>/dev/null
  [ $rc -eq 0 ] && break
  echo "exit code $rc (attempt $attempt)" >> $log; cp $log $log.failed.$(date +%H%M%S)
done
$HOME/mx-runs/summ.sh $log
