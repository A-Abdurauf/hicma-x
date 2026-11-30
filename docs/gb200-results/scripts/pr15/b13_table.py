#!/usr/bin/env python3
"""Table of B13: 2D Matern (sigma 1, beta 0.1, nu 0.5), N = 143,360, NB = 2048, one GB200 of gb200-016 at 1965 MHz,
4 runs at once (one per GPU, 36 cores each). Throughput in Tflop/s; 'x' is PR over upstream; a '*' marks a run
that lost positive definiteness (info != 0). Residuals: the N = 40,960 runs of the same options (19 Nov campaign,
mx-formats; the PR build gives the same digits)."""
import re, sys, csv, os, collections
H = os.path.expanduser('~')
rows = {}
for l in open(sys.argv[1] if len(sys.argv) > 1 else H + '/mx-runs/pr15/B13.txt'):
    m = re.match(r'k8_143360_2048_(\S+?)_(offline|online)_(\S+)\s+residual=\S+\s+info=(\S+)\s+DP/SP/HP/low=(\S+)\s+potrf_s=(\S+)\s+Tflops=(\S+)', l)
    if m: rows[(m.group(1), m.group(2), m.group(3))] = dict(info=m.group(4), gemm=m.group(5), t=m.group(6), tf=m.group(7))
res = {}
try:
    for r in csv.DictReader(open(H + '/hicma-x-mx/docs/matern-accuracy/data/results_all.csv')):
        if r['kind'] == '8' and r['N'] == '40960' and r['NB'] == '2048':
            res[(r['requested_accuracy'], r['mode'].lower(), r['variant'])] = (r['residual'], r['potrf_info'])
except FileNotFoundError: pass
def tf(k):
    r = rows.get(k)
    if not r or r['tf'] in ('-', ''): return None, ''
    return float(r['tf']), ('*' if r['info'] not in ('0', '') else '')
def cell(k, w=8):
    v, s = tf(k); return f"{'-':>{w}s}" if v is None else f"{v:{w-1}.1f}{s or ' '}"
def rs(acc, mode, var):
    r = res.get((acc, mode, var))
    if not r: return f"{'-':>9s}"
    return f"{float(r[0]):9.2e}" + ('*' if r[1] not in ('0', '') else ' ')
accs = ['1.0e-2', '1.0e-3', '1.0e-4', '1.0e-5', '1.0e-6', '1.0e-7', '1.0e-8', '1.0e-9']
print(__doc__)
print(f"{'accuracy':8s} {'mode':7s} | {'FP16 tier only (--fp8 0)':^37s} | {'with per-tile FP8':^48s} | {'unscaled FP8':>12s} | {'MXFP8':>19s} | {'NVFP4':>8s} | {'mx-formats':>10s}")
print(f"{'':8s} {'':7s} | {'upstream':>8s} {'PR':>8s} {'x':>5s} {'res 40k':>10s}    | {'upstream':>8s} {'PR':>8s} {'x':>5s} {'res 40k':>10s} {'GEMMs DP/SP/HP/low':>20s} | {'upstream':>12s} | {'PR':>8s} {'res 40k':>10s} | {'PR':>8s} | {'fp8 (ctl)':>10s}")
for acc in accs:
    for mode in ('offline', 'online'):
        a, _ = tf((acc, mode, 'main_nofp8')); b, _ = tf((acc, mode, 'pr15_nofp8')); c, _ = tf((acc, mode, 'main_fp8')); d, _ = tf((acc, mode, 'pr15_fp8'))
        x1 = f"{b / a:5.2f}" if a and b else f"{'-':>5s}"; x2 = f"{d / c:5.2f}" if c and d else f"{'-':>5s}"
        g = rows.get((acc, mode, 'pr15_fp8'), {}).get('gemm', '-')
        print(f"{acc:8s} {mode:7s} | {cell((acc, mode, 'main_nofp8'))} {cell((acc, mode, 'pr15_nofp8'))} {x1} {rs(acc, mode, 'nofp8')}    | "
              f"{cell((acc, mode, 'main_fp8'))} {cell((acc, mode, 'pr15_fp8'))} {x2} {rs(acc, mode, 'fp8')} {g:>20s} | {cell((acc, mode, 'main_fp8_unscaled'), 12)} | "
              f"{cell((acc, mode, 'pr15_mxfp8'))} {rs(acc, mode, 'mxfp8_nosat')} | {cell((acc, mode, 'pr15_nvfp4'))} | {cell((acc, mode, 'ctl_fp8'), 10)}")
