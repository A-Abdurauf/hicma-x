#!/usr/bin/env python3
"""B14: time a GEMM task holds its GPU stream (casts or encodes of A and B, then the GEMM), by precision tier,
upstream main against PR 15. N = 143,360, NB = 2048, decisions before the factorization (kind 8), one GB200 of
gb200-016 at 1965 MHz, both builds with PRINT_KERNEL_TIME, one run at a time. Mean / median in us over the GEMMs
of the tier, averaged over 2 runs. Stream times include the overlap with the kernels of the other streams: they
are what a tier costs inside a run, not the kernel alone. Tflop/s of these instrumented runs are lower bounds."""
import re, sys, os, glob, statistics, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ansi = re.compile(r'\x1b\[[0-9;]*m')
pat = re.compile(r'Matrix \d+ GEMM (-?\d+) (-?\d+) (-?\d+) end_time ([\d.]+) start_time ([\d.]+) task_exe_time ([\d.]+) .*?gpu_exe_time ([\d.]+)')
TIER = {1: 'FP64', 2: 'FP32', 5: 'FP16', 6: 'low'}
def analyse(fn):
    txt = ansi.sub('', open(fn, errors='replace').read()); lines = txt.splitlines(); dec = None
    for i, l in enumerate(lines):
        if l.startswith('decisions: DENSE_DP'):
            dec = []
            for r in lines[i + 1:]:
                t = r.split()
                if not t or not all(x.isdigit() for x in t): break
                dec.append([int(x) for x in t])
    by = collections.defaultdict(list)
    for m in pat.finditer(txt): by[TIER.get(dec[int(m.group(1))][int(m.group(2))], '?')].append(1e6 * float(m.group(7)))
    tf = re.findall(r'hicma_parsec_cholesky.*?([\d.]+) Tflops', txt)
    return {t: (len(v), statistics.fmean(v), statistics.median(v)) for t, v in by.items()}, float(tf[-1]) if tf else 0.0
D = os.path.expanduser('~/mx-runs/pr15/kt/logs'); R = collections.defaultdict(list)
for fn in sorted(glob.glob(D + '/*_kt[12]_*.log')):
    m = re.match(r'(3d143k|k8_143360_2048)_(\S+?)_offline_kt\d_(\S+)\.log', os.path.basename(fn))
    R[m.groups()].append(analyse(fn))
print(__doc__)
names = {'3d143k': '3D sq-exp', 'k8_143360_2048': '2D Matern'}
def cell(key, tier):
    rs = [r[0][tier] for r in R.get(key, []) if tier in r[0]]
    if not rs: return f"{'-':>20s}"
    return f"{rs[0][0]:6d}: {statistics.fmean(x[1] for x in rs):5.0f} / {statistics.fmean(x[2] for x in rs):4.0f}"
def tf(key):
    rs = [r[1] for r in R.get(key, [])]; return f"{statistics.fmean(rs):6.1f}" if rs else f"{'-':>6s}"
print(f"{'problem':10s} {'acc':7s} {'build':9s} {'low tier':22s} {'Tflop/s':>7s} | {'FP32 GEMMs: mean / med':>22s} | {'FP16 GEMMs: mean / med':>22s} | {'low GEMMs: mean / med':>22s}")
for prob in ('3d143k', 'k8_143360_2048'):
    for acc in ('1.0e-2', '1.0e-4'):
        for var, build, low in (('main_nofp8', 'upstream', 'none (--fp8 0)'), ('pr15_nofp8', 'PR 15', 'none (--fp8 0)'), ('main_fp8', 'upstream', 'FP8 scaled per tile'),
                                ('pr15_fp8', 'PR 15', 'FP8 scaled per tile'), ('pr15_mxfp8', 'PR 15', 'MXFP8'), ('pr15_nvfp4', 'PR 15', 'NVFP4')):
            k = (prob, acc, var)
            print(f"{names[prob]:10s} {acc:7s} {build:9s} {low:22s} {tf(k):>7s} | {cell(k, 'FP32'):>22s} | {cell(k, 'FP16'):>22s} | {cell(k, 'low'):>22s}")
        print()
