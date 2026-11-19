#!/bin/bash
# usage: tiers.sh <problem> <outfile>
# FP16 replaced by MXFP8 and FP8 by MXFP4 (commit d651874, build-dev). Variants:
#   dropin            FP16 -> MXFP8, FP8 -> MXFP4, decisions of FP16 and FP8 unchanged
#   mxaware           the same kernels, MXFP4 only where its unit roundoff (1/4) allows
#   hp8_fp8           FP16 -> MXFP8 only, low tier still FP8 with one scale per tile
#   hp8_nolow         FP16 -> MXFP8 only, no low tier
#   fp4dropin         FP8 -> MXFP4 only on the decisions of FP8, FP16 kept
# _nosat: --mx_scale_rule 1. Baselines nofp8 and fp8 exist from the earlier campaigns.
cd ~/mx-runs
export BUILD=$HOME/hicma-x-mx/build-dev
prob=$1; out=$2
for acc in 1.0e-2 1.0e-4 1.0e-6; do for mode in offline online; do
  ./run.sh $prob $acc $mode t_dropin          --mx_format mxfp4 --mx_lp_eps 0.0625 --mx_format_hp mxfp8 | tee -a $out
  ./run.sh $prob $acc $mode t_dropin_nosat    --mx_format mxfp4 --mx_lp_eps 0.0625 --mx_format_hp mxfp8 --mx_scale_rule 1 | tee -a $out
  ./run.sh $prob $acc $mode t_mxaware         --mx_format mxfp4 --mx_format_hp mxfp8 | tee -a $out
  ./run.sh $prob $acc $mode t_mxaware_nosat   --mx_format mxfp4 --mx_format_hp mxfp8 --mx_scale_rule 1 | tee -a $out
  ./run.sh $prob $acc $mode t_hp8_fp8_nosat   --mx_format_hp mxfp8 --mx_scale_rule 1 | tee -a $out
  ./run.sh $prob $acc $mode t_hp8_nolow_nosat --fp8 0 --mx_format_hp mxfp8 --mx_scale_rule 1 | tee -a $out
  ./run.sh $prob $acc $mode t_fp4dropin_nosat --mx_format mxfp4 --mx_lp_eps 0.0625 --mx_scale_rule 1 | tee -a $out
done; done
