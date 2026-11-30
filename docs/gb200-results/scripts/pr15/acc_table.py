#!/usr/bin/env python3
"""Relative error ||A - L L^T|| / ||A|| of the accuracy points of PR 15 on GB200 (native block-scaled GEMMs).
usage: acc_table.py <summary file>...   Columns from the 19 Nov campaign (mx-formats) where the same point was run.
'*' marks a run that lost positive definiteness; GEMMs are DP/SP/HP/low of the new run."""
import re, sys, csv, os, collections
H = os.path.expanduser('~')
camp = {}
for r in csv.DictReader(open(H + '/hicma-x-mx/docs/matern-accuracy/data/results_all.csv')):
    camp[(r['kind'], r['N'], r['NB'], r['requested_accuracy'], r['mode'].lower(), r['variant'])] = (r['residual'], r['potrf_info'])
new = collections.OrderedDict()
for fn in sys.argv[1:]:
    for l in open(fn):
        m = re.match(r'k(\d)_(\d+)_(\d+)_(\S+?)_(offline|online)_(\S+)\s+residual=(\S+)\s+info=(\S+)\s+DP/SP/HP/low=(\S+)\s+potrf_s=(\S+)\s+Tflops=(\S+)\s+(\S+)', l)
        if m: new[m.groups()[:6]] = m.groups()[6:]
def f(res, info): 
    try: return f"{float(res):9.2e}" + ('*' if info not in ('0', '') else ' ')
    except ValueError: return f"{'failed':>9s} "
def c(key):
    r = camp.get(key); return f(*r) if r else f"{'-':>9s} "
variants = []
for k in new:
    if k[5] not in variants: variants.append(k[5])
points = []
for k in new:
    p = k[:5]
    if p not in points: points.append(p)
print(__doc__)
print(f"{'problem':10s} {'N':>6s} {'NB':>5s} {'accuracy':8s} {'mode':7s} | " + ' '.join(f"{v:>22s}" for v in variants) + f" | campaign: {'no low':>9s}  {'FP8 tile':>9s}  {'FP8 unsc.':>9s}  {'MXFP8 OCP':>9s} | GEMMs DP/SP/HP/low of {variants[0]}")
names = {'4': '3D exp', '8': '2D Matern'}
for p in points:
    kind, N, NB, acc, mode = p
    cells = ' '.join(f"{f(new[p + (v,)][0], new[p + (v,)][1]):>22s}" if p + (v,) in new else f"{'-':>22s}" for v in variants)
    g = new.get(p + (variants[0],), ('', '', '-'))[2]
    print(f"{names.get(kind, kind):10s} {N:>6s} {NB:>5s} {acc:8s} {mode:7s} | {cells} |           {c(p + ('nofp8',))} {c(p + ('fp8',))} {c(p + ('fp8_unscaled',))} {c(p + ('mxfp8',))} | {g}")
