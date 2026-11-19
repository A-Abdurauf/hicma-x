#!/bin/bash
# Scale-rule experiment: the cases of campaign A rerun with --mx_scale_rule 1 (no saturation)
cd ~/mx-runs
for acc in 1.0e-2 1.0e-4; do for mode in offline online; do
  for f in mxfp8 mxfp6_e2m3 mxfp6_e3m2 mxfp4; do ./run.sh 3d143k $acc $mode ${f}_nosat --mx_format $f --mx_scale_rule 1; done
  ./run.sh 3d143k $acc $mode mxfp8_nosatemul --mx_format mxfp8 --mx_scale_rule 1 --mx_emulate 1
done; done
