#!/bin/bash
# Residuals under the two scale rules, N = 40960 with --check (compare with campaign B1)
cd ~/mx-runs
for acc in 1.0e-2 1.0e-4 1.0e-6; do for mode in offline online; do
  for f in mxfp8 mxfp6_e2m3 mxfp6_e3m2 mxfp4; do ./run.sh 3d40k $acc $mode ${f}_nosat --mx_format $f --mx_scale_rule 1; done
done; done
