#!/bin/bash
# A build without CUTLASS: MXFP8 and NVFP4 through cuBLASLt only. Unit tests, then the low tier MXFP8 + NVFP4.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
V=$HOME/mx-runs/verify; export CUDA_HOME=/usr/local/cuda-13.1
cd ~/hicma-x-mx
sed 's/-DHICMA_PARSEC_MX_CUTLASS=ON -DCUTLASS_ROOT=$CUTLASS_ROOT/-DHICMA_PARSEC_MX_CUTLASS=OFF/' scripts/install_gb200.sh > $V/install_nocl.sh
grep -c "MX_CUTLASS=OFF" $V/install_nocl.sh
BUILD_DIR=build-nocl bash $V/install_nocl.sh > $V/build_nocl.log 2>&1; echo "build exit $?"
cd build-nocl
for t in testing_mx_quant testing_mx_native testing_fp8_cast testing_mx_bits; do
  ./tests/$t > $V/nocl_$t.out 2>&1; echo "$t exit $? : $(tail -1 $V/nocl_$t.out) ($(grep -c PASS $V/nocl_$t.out) PASS, $(grep -c FAIL $V/nocl_$t.out) FAIL)"
done
grep "native kernels" $V/nocl_testing_mx_native.out
cd ~/mx-runs; export BUILD=$HOME/hicma-x-mx/build-nocl; out=NC_nocutlass.txt
for mode in offline online; do
  ./run.sh 3d143k 1.0e-4 $mode nocl_8_nvfp4 --mx_format mxfp8 --mx_scale_rule 1 --mx_ladder nvfp4 | tee -a $out
  ./run.sh 3d40k 1.0e-4 $mode nocl_8_nvfp4 --mx_format mxfp8 --mx_scale_rule 1 --mx_ladder nvfp4 | tee -a $out
  ./run.sh 3d143k 1.0e-4 $mode nocl_nofp8 --fp8 0 | tee -a $out
done
# what the build says to a format it cannot run
./run.sh 3d16k 1.0e-4 online nocl_mxfp4 --mx_format mxfp4 | tee -a $out; grep -h "has no native GEMM" 3d16k_1.0e-4_online_nocl_mxfp4.log | head -2
exit 0
