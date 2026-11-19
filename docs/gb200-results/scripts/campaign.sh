#!/bin/bash
# usage: campaign.sh <problem> "<acc> ..." "<variant> ..." [modes...]
# variants: nofp8 fp8 fp8_unscaled fp8emul mxfp8 mxfp6_e2m3 mxfp6_e3m2 mxfp4 (native), <fmt>emul, mxfp8_cutlass
cd ~/mx-runs
prob=$1; accs=$2; vars=$3; shift 3
modes=${@:-offline online}
for acc in $accs; do for mode in $modes; do for v in $vars; do
  case $v in
    nofp8)         f="--fp8 0" ;;
    fp8)           f="" ;;
    fp8_unscaled)  f="--fp8_scaling 0" ;;
    fp8emul)       f="--mx_emulate 1" ;;
    fp8emul_unscaled) f="--mx_emulate 1 --fp8_scaling 0" ;;
    mxfp8_cutlass) f="--mx_format mxfp8 --mx_backend cutlass" ;;
    *emul)         f="--mx_emulate 1 --mx_format ${v%emul}" ;;
    mx*)           f="--mx_format $v" ;;
    *) echo "unknown variant $v"; continue ;;
  esac
  ./run.sh $prob $acc $mode $v $f
done; done; done
