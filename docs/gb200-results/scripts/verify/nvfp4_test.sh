#!/bin/bash
# NVFP4 through cuBLASLt: the probe, the unit tests without and with the library build, timings.
source /etc/profile 2>/dev/null; source ~/hicma-deps/env.sh
for v in $(compgen -e | grep -E '^(PMIX_|PMI_|OMPI_|SLURM_|SBATCH_)'); do unset $v; done
V=$HOME/mx-runs/verify; S=/tmp/claude-1074/-home-aabdurakhmanov-hicma-x-mx/8e2846ae-8f46-4101-8863-60d5568b02ee/scratchpad
export CUDA_VISIBLE_DEVICES=0
echo "== probe"; $S/casts/nvprobe 2>&1 | tail -12
echo "== unit test, no CUTLASS"; $S/nvfp4/testing_mx_native > $V/nvfp4_native_nocutlass.out 2>&1; echo "exit $? : $(tail -1 $V/nvfp4_native_nocutlass.out)"
grep -c PASS $V/nvfp4_native_nocutlass.out; grep "FAIL\|nvfp4" $V/nvfp4_native_nocutlass.out | head -60
echo "== timing"; $S/nvfp4/testing_mx_native --time 2048 2>&1 | sed -n '/Timing/,$p' | grep -i "nvfp4\|mxfp4\|mxfp8\|FP16\|FP32 cublas\|Timing"
echo "== library build (build-lad)"; cd ~/hicma-x-mx/build-lad && make -j 48 > $V/build_nvfp4.log 2>&1; echo "make exit $?"; tail -3 $V/build_nvfp4.log
for t in testing_mx_quant testing_mx_native testing_fp8_cast testing_mx_bits; do
  ./tests/$t > $V/nvfp4_$t.out 2>&1; echo "$t exit $? : $(tail -1 $V/nvfp4_$t.out) ($(grep -c PASS $V/nvfp4_$t.out) PASS, $(grep -c FAIL $V/nvfp4_$t.out) FAIL)"
done
exit 0
