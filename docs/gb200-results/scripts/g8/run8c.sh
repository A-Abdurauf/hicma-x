#!/bin/bash
# usage: run8.sh <problem> <acc> <online|offline> <tag> [testing_potrf_tlr flags...]
# Two MPI ranks, one per node of the Slurm allocation (or NP ranks on this node with LOCAL=1 and rank2.sh),
# GPUS GPUs per rank. The system Open MPI has no CUDA support: PaRSEC sends from host memory (mpi_gpu_aware 0).
#   BUILD   build directory (default ~/hicma-x-np/build-gsl: PR head + the PaRSEC patch that sends the host mirror)
#   NET     tcp (ob1 over eth1, default) | ucx (pml ucx, RoCE on mlx5_2) | shm (one node)
#   GPUS    GPUs per rank (default 4), CHECK=1 for the residual, GA value of mpi_gpu_aware (default 0)
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
# sbatch --export=NONE leaves SLURM_EXPORT_ENV=NONE, and the srun that starts the Open MPI daemons then has no PATH
export SLURM_EXPORT_ENV=ALL
G=$HOME/mx-runs/g8; BUILD=${BUILD:-$HOME/hicma-x-np/build-gsl}; LOGDIR=${LOGDIR:-$G/logs}; mkdir -p $LOGDIR
prob=$1; acc=$2; mode=$3; tag=$4; shift 4
IFS=_ read -r kk nn bb <<< "$prob"
P="--N $nn --NB $bb --kind_of_problem ${kk#k} --sigma 1 --beta 0.1 --nu 0.5"
case $mode in online) R="1" ;; offline) R="0 --kind_of_cholesky 8" ;; *) echo "unknown mode $mode"; exit 1 ;; esac
[ "${CHECK:-0}" = 1 ] && CK="--check" || CK=""
export PARSEC_MCA_mpi_gpu_aware=${GA:-0}
case ${NET:-tcp} in
  tcp) M="--mca pml ob1 --mca btl tcp,self,vader --mca btl_tcp_if_include eth1" ;;
  ucx) M="--mca pml ucx -x UCX_NET_DEVICES=${UCXDEV:-mlx5_2:1} ${UCXTLS:+-x UCX_TLS=$UCXTLS}" ;;
  shm) M="--mca pml ob1 --mca btl vader,self" ;;
esac
if [ "${LOCAL:-0}" = 1 ]; then
  # all ranks on this node: detach from the Slurm step, split the GPUs with rank2.sh
  for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
  L="-np ${NP:-2} --oversubscribe"; W="$HOME/mx-runs/pr15/rank2.sh"
else
  L="-np ${NP:-2} --map-by ppr:1:node"; W=""
fi
log=$LOGDIR/${prob}_${acc}_${mode}_${tag}.log
cd $BUILD
t0=$SECONDS
X=""; for v in PARSEC_MCA_device_cuda_memory_use HICMA_MX_CACHE HICMA_HP_CACHE HICMA_MX_CACHE_GB; do [ -n "${!v}" ] && X="$X -x $v"; done
timeout ${TMO:-3600} mpirun $L --bind-to none -x PARSEC_MCA_mpi_gpu_aware -x LD_LIBRARY_PATH -x PATH $X $M \
  $W ./tests/testing_potrf_tlr $P --fixedacc $acc --verbose 10 --band_dense_dp 1000 --adaptive_decision 1 \
  --adaptive_decision_runtime $R ${CORES:+--cores $CORES} --gpus ${GPUS:-4} --nruns 1 --adaptive_memory 1 $CK "$@" > $log 2>&1
rc=$?
echo "wall_seconds= $((SECONDS - t0))" >> $log
[ $rc -ne 0 ] && echo "exit code $rc" >> $log
$HOME/mx-runs/summ.sh $log
