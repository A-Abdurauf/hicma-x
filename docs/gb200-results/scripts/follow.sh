#!/bin/bash
# After campaign 4134: (1) the 2D runs it did not reach, (2) the 143k throughput
# table again with the faster encode (tags *_enc2, compare with campaign A),
# (3) the same at NB=4096. All with the build of commit 29947cf (build-dev).
cd ~/mx-runs
export BUILD=$HOME/hicma-x-mx/build-dev
flags() { case $1 in
    nofp8) echo "--fp8 0" ;; fp8) echo "" ;;
    mxfp8_cutlass) echo "--mx_format mxfp8 --mx_backend cutlass" ;;
    *emul) echo "--mx_emulate 1 --mx_format ${1%emul}" ;;
    mx*) echo "--mx_format $1" ;; esac; }
echo "== B2 missing"
for v in mxfp8_cutlass mxfp6_e2m3 mxfp6_e2m3emul mxfp6_e3m2 mxfp6_e3m2emul mxfp4 mxfp4emul; do
  log=2d40k_1.0e-4_offline_$v.log
  grep -q "result_accuracy" $log 2>/dev/null && grep -q wall_seconds $log && continue
  ./run.sh 2d40k 1.0e-4 offline $v $(flags $v) | tee -a B2_2d40k_check.txt
done
echo "== E 143k, faster encode"
for acc in 1.0e-4 1.0e-6; do for mode in offline online; do
  for v in nofp8 fp8 mxfp8 mxfp6_e2m3 mxfp6_e3m2 mxfp4; do
    ./run.sh 3d143k $acc $mode ${v}_enc2 $(flags $v) | tee -a E_3d143k_enc2.txt
  done
done; done
echo "== F 143k, NB=4096"
for mode in offline online; do
  for v in nofp8 fp8 mxfp8 mxfp4; do
    ./run.sh 3d143k4k 1.0e-4 $mode $v $(flags $v) | tee -a F_3d143k_nb4096.txt
  done
done
