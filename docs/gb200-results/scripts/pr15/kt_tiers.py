#!/usr/bin/env python3
"""Per-GEMM stream time by precision tier, from a PRINT_KERNEL_TIME run with decisions made before the
factorization (kind 8, --verbose 10 prints the decision of every tile).  usage: kt_tiers.py <log>...
gpu_exe_time of a GEMM task is the time between two CUDA events on its stream: the casts (or encodes) of
A and B and the GEMM, as they run next to the kernels of the other streams."""
import re, sys, statistics, os
ansi = re.compile(r'\x1b\[[0-9;]*m')
pat = re.compile(r'Matrix \d+ GEMM (-?\d+) (-?\d+) (-?\d+) end_time ([\d.]+) start_time ([\d.]+) task_exe_time ([\d.]+) .*?gpu_exe_time ([\d.]+)')
TIER = {1: 'FP64', 2: 'FP32', 5: 'FP16', 6: 'low'}
def analyse(fn):
    txt = ansi.sub('', open(fn, errors='replace').read()); lines = txt.splitlines()
    dec = None
    for i, l in enumerate(lines):
        if l.startswith('decisions: DENSE_DP'):
            dec = []
            for r in lines[i + 1:]:
                t = r.split()
                if not t or not all(x.isdigit() for x in t): break
                dec.append([int(x) for x in t])
    if not dec: return None
    by = {}
    for m in pat.finditer(txt):
        i, j, k = int(m.group(1)), int(m.group(2)), int(m.group(3)); g = float(m.group(7))
        by.setdefault(TIER.get(dec[i][j], str(dec[i][j])), []).append(1e6 * g)
    tf = re.findall(r'hicma_parsec_cholesky.*?([\d.]+) Tflops', txt); fmt = re.findall(r'DENSE_FP8 GEMMs: format= (\S+)', txt)
    return by, (float(tf[-1]) if tf else 0.0), (fmt[-1] if fmt else '-')
print(f"{'run':46s} {'Tflop/s':>8s} {'low tier':>22s} | per GEMM, us on its stream (count: mean / median / p10-p90)")
for fn in sys.argv[1:]:
    r = analyse(fn)
    if not r: print(f"{os.path.basename(fn):46s} no decision map or timing lines"); continue
    by, tf, fmt = r; s = []
    for t in ('FP64', 'FP32', 'FP16', 'low'):
        v = sorted(by.get(t, []))
        if v: s.append(f"{t} {len(v)}: {statistics.fmean(v):.1f} / {statistics.median(v):.0f} / {v[len(v)//10]:.0f}-{v[len(v)*9//10]:.0f}")
    print(f"{os.path.basename(fn).replace('.log',''):46s} {tf:8.1f} {fmt:>22s} | " + '  |  '.join(s))
