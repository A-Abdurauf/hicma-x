#!/usr/bin/env python3
"""Build the results page from the run logs. usage: make_page.py <out.html>"""
import json, os, re, subprocess, sys
R = os.path.expanduser('~/mx-runs')
data = json.loads(subprocess.check_output([sys.executable, f'{R}/collect.py', '3d143k', '3d40k', '2d40k']))
big = [d for d in data if d['problem'] == '3d143k']
def find(v, a, m, p='3d143k'): return next((d for d in data if (d['problem'], d['variant'], d['acc'], d['mode']) == (p, v, a, m)), None)
def get(v, a, m): return find(v, a, m)
def cur(v, a, m):
    # The latest rerun of a case: after the FP8 cast fix, after the branch-free MX rounding, after the word stores
    for s in ('_h16', '_fp8w', '_enc3', '_enc2', ''):
        d = find(v + s, a, m)
        if d: return d
A_SET = ('nofp8', 'fp8', 'fp8_unscaled', 'mxfp8', 'mxfp6_e2m3', 'mxfp6_e3m2', 'mxfp4', 'mxfp8emul', 'mxfp4emul')
base = [d for d in big if d['variant'] in A_SET]   # campaign A proper

# Kernel timings at 4096^3 from testing_mx_native --time
kern = {}
for fn, tot in (('testing_mx_native_v4.out', 'total'), ('testing_mx_native.out', 'total_old')):
    seen4096 = False
    for line in open(f'{R}/{fn}'):
        if line.startswith('Timing'): seen4096 = '4096' in line
        m = re.match(r'\s+(.+?)\s+([0-9.]+) ms', line)
        if not (seen4096 and m): continue
        what, ms = m.group(1), float(m.group(2))
        if what.startswith('FP16') and tot == 'total': kern['FP16 (cublasGemmEx)'] = dict(gemm=ms)
        mm = re.match(r'(mx\S+) (cublaslt|cutlass|tf32), (GEMM alone|encode)', what)
        if mm:
            name = {'mxfp8': 'MXFP8', 'mxfp6_e2m3': 'MXFP6 E2M3', 'mxfp6_e3m2': 'MXFP6 E3M2', 'mxfp4': 'MXFP4', 'mxfp16': 'MXFP16'}[mm.group(1)] + ' (' + {'cublaslt': 'cuBLASLt', 'cutlass': 'CUTLASS', 'tf32': 'TF32'}[mm.group(2)] + ')'
            if mm.group(3) == 'GEMM alone':
                if tot == 'total': kern.setdefault(name, {})['gemm'] = ms
            else: kern.setdefault(name, {})[tot] = ms
KERN = [dict(name=k, **v) for k, v in kern.items()]

pairs = [(n, e) for e in data if 'emul' in e['variant']
         for n in data if (n['problem'], n['acc'], n['mode'], n['variant']) == (e['problem'], e['acc'], e['mode'], e['variant'].replace('emul', ''))]
cnt = lambda d: (d.get('dp'), d.get('sp'), d.get('hp'), d.get('low'))
same_info = sum(n['info'] == e['info'] for n, e in pairs)
same_cnt = sum(cnt(n) == cnt(e) for n, e in pairs)
res = [abs(n['residual'] - e['residual']) / e['residual'] for n, e in pairs if n['residual'] and e['residual']]
utils = [d['util_mean'] for d in base if d.get('util_mean') is not None]
power = [d['power_peak'] for d in base if d.get('power_peak')]
ok = lambda a: (sum(d['info'] == 0 for d in base if d['acc'] == a), sum(1 for d in base if d['acc'] == a))
o4, n4 = get('mxfp8', 1e-4, 'offline'), get('mxfp8', 1e-4, 'online')
T = lambda v, a, m: round(cur(v, a, m)['tflops'])
k8, k16 = kern['MXFP8 (cuBLASLt)'], kern['FP16 (cublasGemmEx)']
ns = [(d, next(o for o in big if (o['variant'] + '_nosat', o['acc'], o['mode']) == (d['variant'], d['acc'], d['mode'])))
      for d in big if d['variant'] in ('mxfp8_nosat', 'mxfp6_e2m3_nosat', 'mxfp6_e3m2_nosat', 'mxfp4_nosat')]
fixed = [f"{o['variant'].upper().replace('_', ' ')} ({o['mode'].upper()})" for d, o in ns if o['info'] and not d['info']]
later = sum(1 for d, o in ns if o['info'] and d['info'] > o['info'])
still = sum(1 for d, o in ns if o['info'] and d['info'])
dinfo = [abs(n['info'] - e['info']) for n, e in pairs if n['info'] != e['info']]
shares = [100 * d['low'] / 54740 for d in base if d['info'] == 0 and d['low']]
lo, hi = min(shares), max(shares)

ACCS = (1e-2, 1e-4, 1e-6); MODES = ('offline', 'online')
# ---- residuals at N = 40,960
MX = ['mxfp8', 'mxfp6_e2m3', 'mxfp6_e3m2', 'mxfp4']
fa = lambda a: f'{a:.0e}'.replace('e-0', 'e-')
NAME = dict(mxfp8='MXFP8', mxfp6_e2m3='MXFP6 E2M3', mxfp6_e3m2='MXFP6 E3M2', mxfp4='MXFP4')
small = [d for d in data if d['problem'] in ('3d40k', '2d40k')]
res_sets = [[p, a, f'{p[:2].upper()} · accuracy ' + f'{a:.0e}'.replace('e-0', 'e−')] for p, accs in (('3d40k', (1e-2, 1e-4, 1e-6)), ('2d40k', (1e-4, 1e-8)))
            for a in accs if any(d['problem'] == p and d['acc'] == a for d in data)]
cells3 = [(a, m) for a in (1e-2, 1e-4, 1e-6) for m in ('offline', 'online')]
r3 = lambda v, a, m: find(v, a, m, '3d40k')
vs_fp8 = max(abs(r3('mxfp8_nosat', a, m)['residual'] / r3('fp8', a, m)['residual'] - 1) for a, m in cells3)
ocp_fp8 = max(r3('mxfp8', a, m)['residual'] / r3('fp8', a, m)['residual'] - 1 for a, m in cells3)
chg = {f: [r3(f + '_nosat', a, m)['residual'] / r3(f, a, m)['residual'] - 1 for a, m in cells3 if not r3(f, a, m)['info'] and not r3(f + '_nosat', a, m)['info']] for f in MX}
c86 = chg['mxfp8'] + chg['mxfp6_e2m3'] + chg['mxfp6_e3m2']
resc = [f"{fa(a)} {m.upper()}" for f in ['mxfp4'] for a, m in cells3 if r3(f, a, m)['info'] and not r3(f + '_nosat', a, m)['info']]
uns = [find('fp8_unscaled', d['acc'], d['mode'], d['problem']) for d in small if d['variant'] == 'fp8']
uns_ratio = [u['residual'] / find('fp8', u['acc'], u['mode'], u['problem'])['residual'] for u in uns if not u['info']]
uns_lost = [f"{u['problem'][:2].upper()} at {fa(u['acc'])} {u['mode'].upper()}" for u in uns if u['info']]
above = [d for d in small if not d['info'] and d['residual'] and d['residual'] > d['acc'] and 'emul' not in d['variant'] and not d['variant'].startswith('t_')]
above3 = [d for d in above if d['problem'] == '3d40k']
above3n = [dict(fp8_unscaled='unscaled FP8', mxfp4_nosat='MXFP4 with the no-saturation rule').get(d['variant'], d['variant']) + f" at {fa(d['acc'])} {d['mode'].upper()}" for d in above3]
n8 = [d for d in small if d['acc'] == 1e-8 and 'emul' not in d['variant'] and not d['variant'].startswith('t_')]
b8 = {m: find('nofp8', 1e-8, m, '2d40k')['residual'] for m in ('offline', 'online')}
on8 = max(d['residual'] / b8['online'] for d in n8 if d['mode'] == 'online' and d['variant'] != 'fp8_unscaled')
off8 = [find(f, 1e-8, 'offline', '2d40k')['residual'] / b8['offline'] for f in MX]
assert all(d in above for d in n8), 'text says every 1e-8 run is above the requested accuracy'

# ---- throughput with the current casts
LOW = ['fp8'] + MX
ahead = [(cur(v, a, m)['tflops'] / cur('nofp8', a, m)['tflops'] - 1, v, a, m) for v in LOW for a in ACCS for m in MODES
         if cur(v, a, m) and cur(v, a, m)['info'] == 0]
behind_first = [(get(v, a, m)['tflops'] / get('nofp8', a, m)['tflops'] - 1, v, a, m) for v in LOW for a in ACCS for m in MODES
                if get(v, a, m) and get(v, a, m)['info'] == 0]
best = max(ahead)
def prev(v, a, m):
    for sfx in ('_fp8w', '_enc3', '_enc2', ''):
        d = find(v + sfx, a, m)
        if d: return d
ahead_prev = [(prev(v, a, m)['tflops'] / prev('nofp8', a, m)['tflops'] - 1, v, a, m) for v in LOW for a in ACCS for m in MODES
              if prev(v, a, m) and prev(v, a, m)['info'] == 0]
CELLS_OK = [(a, m) for a in ACCS for m in MODES if cur('nofp8', a, m)['info'] == 0]
fp16_best = sum(1 for a, m in CELLS_OK if all(cur(v, a, m)['tflops'] <= cur('nofp8', a, m)['tflops'] for v in LOW if cur(v, a, m) and cur(v, a, m)['info'] == 0))
rep = [abs(find(v + s, d['acc'], d['mode'])['tflops'] / d['tflops'] - 1) for v in ('nofp8',) for s in ('_enc2', '_enc3', '_fp8w', '_k') for d in base
       if d['variant'] == v and find(v + s, d['acc'], d['mode'])]
nb4 = {(d['mode'], d['variant']): d['tflops'] for d in data if d['problem'] == '3d143k4k'}
# The cast of a 2048 x 2048 FP32 tile, in microseconds
def cast_us(fn, pat):
    seen = False
    for line in open(f'{R}/{fn}'):
        if 'Timing' in line: seen = '2048' in line
        m = re.search(pat, line)
        if seen and m: return [float(x) for x in m.groups()]
c8 = cast_us('testing_fp8_cast_quiet.out', r'FP32 source, unscaled\s+8 codes per store\s+([0-9.]+) us\s+1 code per store\s+([0-9.]+) us')
c8s = cast_us('testing_fp8_cast_quiet.out', r'FP32 source, scale of the tile\s+8 codes per store\s+([0-9.]+) us\s+1 code per store\s+([0-9.]+) us')
cmx = cast_us('testing_mx_native_v4.out', r'mxfp8, encode one FP32 operand\s+([0-9.]+) ms')[0] * 1000
c16 = cast_us('testing_mx_native_v4.out', r'mxfp16, encode one FP32 operand\s+([0-9.]+) ms')[0] * 1000

# ---- policies: what replaces FP16 and FP8
POL = [
 ('FP16 only', 'baseline with the first FP16 cast', 'nofp8_k', 'nofp8'),
 ('FP16 only', 'FP16 cast fixed (same values)', 'nofp8_h16', ''),
 ('FP16 + FP8, one scale per tile', 'baseline with the first FP16 cast', 'fp8_k', 'fp8'),
 ('FP16 + FP8, one scale per tile', 'FP16 cast fixed (same values)', 'fp8_h16', ''),
 ('MXFP16', 'in place of FP16, no low tier', 't_m16_nolow', 't_m16_nolow'),
 ('MXFP16', 'the same, rerun next to the fixed FP16', 't_m16_nolow_h16', ''),
 ('MXFP16 + FP8, one scale per tile', 'MXFP16 in place of FP16', 't_m16_fp8', 't_m16_fp8'),
 ('MXFP16 + MXFP8', 'no-saturation rule', 't_m16_mxfp8_nosat', 't_m16_mxfp8_nosat'),
 ('MXFP16 + MXFP4', 'no-saturation rule', 't_m16_mxfp4_nosat', 't_m16_mxfp4_nosat'),
 ('MXFP8', 'in place of FP16, no low tier', 't_hp8_nolow_nosat', 't_hp8_nolow_nosat'),
 ('MXFP8 + FP8, one scale per tile', 'MXFP8 in place of FP16', 't_hp8_fp8_nosat', 't_hp8_fp8_nosat'),
 ('FP16 + MXFP4', 'MXFP4 on the decisions of FP8', 't_fp4dropin_nosat', 't_fp4dropin_nosat'),
 ('MXFP8 + MXFP4', 'in place of FP16 and FP8, OCP rule', 't_dropin', 't_dropin'),
 ('MXFP8 + MXFP4', 'the same, no-saturation rule', 't_dropin_nosat', 't_dropin_nosat'),
 ('MXFP8 + MXFP4', 'MXFP4 only where its roundoff allows', 't_mxaware_nosat', 't_mxaware_nosat'),
]
CELLS = [(a, m) for a in ACCS for m in MODES]
def pol(v, prob): return [find(v, a, m, prob) for a, m in CELLS]
def kept(rows): return sum(1 for r in rows if r and r['info'] == 0)
m16b, hp8b, f16b = pol('t_m16_nolow', '3d143k'), pol('t_hp8_nolow_nosat', '3d143k'), pol('nofp8_k', '3d143k')
m16_gain = [r['tflops'] / b['tflops'] - 1 for r, b in zip(m16b, f16b) if r and b and r['info'] == 0 and b['info'] == 0]
drop = pol('t_dropin_nosat', '3d143k')
# Residuals at N = 40,960 against the FP16 baseline, where both keep positive definiteness
def ratio(v, basev='nofp8'):
    out = []
    for a, m in CELLS:
        r, b = find(v, a, m, '3d40k'), find(basev, a, m, '3d40k')
        if r and b and r['info'] == 0 and b['info'] == 0 and r['residual'] and b['residual']: out.append(r['residual'] / b['residual'])
    return out
r_m16, r_hp8, r_drop, r_fp4 = ratio('t_m16_nolow'), ratio('t_hp8_nolow_nosat'), ratio('t_dropin_nosat'), ratio('t_fp4dropin_nosat', 'fp8')
n40 = lambda v: sum(1 for r in pol(v, '3d40k') if r)
def above_acc(v): return sum(1 for r in pol(v, '3d40k') if r and r['info'] == 0 and r['residual'] and r['residual'] > r['acc'])
span = lambda x, f='{:.2f}': (f.format(min(x)) + ' to ' + f.format(max(x))) if x and max(x) / min(x) > 1.02 else f.format(min(x)) if x else 'not measured yet'

# ---- the FP32 tier on TF32 or in MXFP16
SP_ACCS = (1e-4, 1e-6, 1e-8, 1e-9)
SP = [
 ('FP32 + FP16', 'baseline: cuBLAS FP32 and FP16 GEMMs', 'nofp8_s', 'nofp8_s', ''),
 ('TF32 + FP16', 'FP32 tier on TF32, no cast', 't_sp_tf32', 't_sp_tf32', 'nofp8_s'),
 ('MXFP16 + FP16', 'FP32 tier cast to MXFP16, then TF32', 't_sp16', 't_sp16', 'nofp8_s'),
 ('TF32 + MXFP16', 'FP32 tier on TF32, FP16 tier in MXFP16', 't_sp_tf32_hp16', 't_sp_tf32_hp16', 'nofp8_s'),
 ('MXFP16 + MXFP16', 'both tiers cast to MXFP16, then TF32', 't_sp16_hp16', 't_sp16_hp16', 'nofp8_s'),
 ('FP32 + FP16 + FP8', 'baseline with FP8, one scale per tile', 'fp8_s', 'fp8_s', ''),
 ('MXFP16 + MXFP16 + FP8', 'both upper tiers in MXFP16', 't_sp16_hp16_fp8', 't_sp16_hp16_fp8', 'fp8_s'),
 ('FP32 + FP16', 'baseline, FP16 cast fixed', 'nofp8_h16', '', ''),
 ('TF32 + FP16', 'FP32 tier on TF32, FP16 cast fixed', 't_sp_tf32_h16', '', 'nofp8_h16'),
 ('FP32 + FP16 + FP8', 'baseline with FP8, FP16 cast fixed', 'fp8_h16', '', ''),
 ('TF32 + FP16 + FP8', 'FP32 tier on TF32, FP16 cast fixed', 't_sp_tf32_fp8_h16', '', 'fp8_h16'),
]
SPC = [(a, m) for a in SP_ACCS for m in MODES]
def sp_gain(v, prob='3d143k'):
    return [(find(v, a, m, prob)['tflops'] / find('nofp8_s', a, m, prob)['tflops'], a, m) for a, m in SPC
            if find(v, a, m, prob) and find('nofp8_s', a, m, prob) and find(v, a, m, prob)['info'] == 0]
def sp_res(v):
    return [(find(v, a, m, '3d40k')['residual'] / find('nofp8_s', a, m, '3d40k')['residual'], a, m) for a, m in SPC
            if find(v, a, m, '3d40k') and find('nofp8_s', a, m, '3d40k') and find(v, a, m, '3d40k')['info'] == 0 and find(v, a, m, '3d40k')['residual']]
def sp_above(v): return sum(1 for a, m in SPC if find(v, a, m, '3d40k') and find(v, a, m, '3d40k')['info'] == 0 and (find(v, a, m, '3d40k')['residual'] or 0) > a)
def sp_n(v, prob): return sum(1 for a, m in SPC if find(v, a, m, prob))
def sp_kept(v, prob): return sum(1 for a, m in SPC if find(v, a, m, prob) and find(v, a, m, prob)['info'] == 0)
g_tf, g_m16 = sp_gain('t_sp_tf32'), sp_gain('t_sp16')
tf_over_m16 = [find('t_sp_tf32', a, m)['tflops'] / find('t_sp16', a, m)['tflops'] - 1 for a, m in SPC if find('t_sp_tf32', a, m) and find('t_sp16', a, m)]
r_tf, r_sp16 = sp_res('t_sp_tf32'), sp_res('t_sp16')
tf_vs_m16_res = [find('t_sp_tf32', a, m, '3d40k')['residual'] / find('t_sp16', a, m, '3d40k')['residual'] - 1 for a, m in SPC
                 if find('t_sp_tf32', a, m, '3d40k') and find('t_sp16', a, m, '3d40k') and find('t_sp_tf32', a, m, '3d40k')['residual'] and find('t_sp16', a, m, '3d40k')['residual']]
g_tf_h = [(find('t_sp_tf32_h16', a, m)['tflops'] / find('nofp8_h16', a, m)['tflops'], a, m) for a in SP_ACCS for m in MODES
          if find('t_sp_tf32_h16', a, m) and find('nofp8_h16', a, m) and find('t_sp_tf32_h16', a, m)['info'] == 0 and find('nofp8_h16', a, m)['info'] == 0]
BEST_NAME = dict(t_sp_tf32_v='TF32 in the place of FP32 with FP16 below', t_sp_tf32_c4='TF32 in the place of FP32 with FP16 below', t_sp_tf32_fp8_v='TF32 in the place of FP32 with FP16 and FP8 below',
                 t_sp_tf32_fp8_c4='TF32 in the place of FP32 with FP16 and FP8 below', t_sp_tf32_h16='TF32 in the place of FP32 with FP16 below', t_sp_tf32_fp8_h16='TF32 in the place of FP32 with FP16 and FP8 below', nofp8_h16='FP16 only')
fx = lambda x: f'{x:.1f}'
case = lambda g: f'{fa(g[1])} {g[2].upper()}'

# ---- why MXFP16 was faster than FP16: the cast kernel of FP16
strm = {}
for line in open(f'{R}/streams_quiet.out'):
    m = re.match(r'(.+?)\s{2,}([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$', line)
    if m: strm[m.group(1)] = [float(x) for x in m.groups()[1:]]
WHY_ROWS = [
 ('FP16 tier before', '2 casts with one thread per entry, FP16 GEMM', 'FP16 tier of HiCMA: casts per entry + FP16 GEMM'),
 ('FP16 tier now', '2 casts with one thread per 16 entries, FP16 GEMM', 'FP16 tier, casts per 16 entries + FP16 GEMM'),
 ('MXFP16 tier', '2 casts to MXFP16, TF32 GEMM', 'MXFP16 tier: casts to MXFP16 + TF32 GEMM'),
 ('2 casts to FP16, before', 'one thread per entry', '2 casts to FP16, one thread per entry'),
 ('2 casts to FP16, now', 'one thread per 16 entries', '2 casts to FP16, one thread per 16 entries'),
 ('2 casts to MXFP16', 'one thread per 32 entries', '2 casts to MXFP16'),
 ('FP16 GEMM', 'operands ready', 'FP16 GEMM, operands ready'),
 ('TF32 GEMM', 'operands ready', 'TF32 GEMM, operands ready'),
]
import statistics
kt = {}
for tag in ('kt_fp16', 'kt_m16', 'kt_fp16_dc2'):
    t = {}
    for line in open(f'{R}/3d143k_1.0e-2_offline_{tag}.log', errors='replace'):
        m = re.search(r'Matrix \d+ (\w+) .*gpu_exe_time ([\d.]+)', line)
        if m: t.setdefault(m.group(1), []).append(float(m.group(2)))
    kt[tag] = {k: (sum(v), 1e6 * statistics.median(v)) for k, v in t.items()}
h16 = [(find('nofp8_h16', a, m), find('nofp8_k', a, m) or find('nofp8_s', a, m), find('t_m16_nolow_h16', a, m)) for a in (1e-2, 1e-4, 1e-6, 1e-8) for m in MODES]
h16 = [x for x in h16 if x[0] and x[1]]
h16_gain = [n['tflops'] / o['tflops'] - 1 for n, o, _ in h16 if n['info'] == 0 and o['info'] == 0]
h16_vs_m16 = [n['tflops'] / mm['tflops'] - 1 for n, o, mm in h16 if mm and n['info'] == 0 and mm['info'] == 0]
best_all = max((d for d in big if d['info'] == 0 and d['tflops']), key=lambda d: d['tflops'])

# ---- identity
together = sum((n['info'] == 0) == (e['info'] == 0) for n, e in pairs)
assert together == len(pairs), 'heading says all pairs succeed or fail together'
byp = lambda p: [(n, e) for n, e in pairs if n['problem'] == p]
cl = [(d, find('mxfp8', d['acc'], d['mode'], d['problem'])) for d in data if d['variant'] == 'mxfp8_cutlass']
cl = [(c, n) for c, n in cl if c['residual'] and n['residual']]
cl_d = max(abs(c['residual'] / n['residual'] - 1) for c, n in cl)
ncrash = sum(d['crashed'] or d['retries'] > 0 for d in data if not d['variant'].endswith('_main'))
main_runs = [d for d in data if d['variant'].endswith('_main')]
ncrash_main = sum(d['crashed'] or d['retries'] > 0 for d in main_runs)
policy_runs = [d for d in data if d['variant'].startswith('t_')]
pc = lambda x: f'{100 * x:+.1f} %'.replace('-', '−')


# ---- update of 18 November: the tables below are built from the result tables of ~/mx-runs, not from collect.py
def _tab(*fns):
    d = {}
    for fn in fns:
        if os.path.exists(f'{R}/{fn}'):
            for l in open(f'{R}/{fn}'):
                g = lambda pat: (re.search(pat, l) or [None, None])[1]
                if g(r'info=(\S+)') is not None: d[l.split()[0]] = dict(res=g(r'residual=(\S+)'), info=int(g(r'info=(\S+)')), tf=g(r'Tflops=(\S+)'))
    return d
_e = lambda r: ('%.1e' % float(r)).replace('e-0', 'e-')
_lost = lambda k: f'<span class="pill bad"><i>✗</i>lost at {k:,}</span>'
_SC = _tab('SC_scaling.txt'); _SM = _tab('SM_scaling_main.txt'); _LA = _tab('LA_3d143k_ladder.txt'); _LB = _tab('LB_3d40k_ladder.txt')
_B40 = _tab('B1_3d40k_check.txt', 'D_nosat40k.txt', 'R_3d40k_tf32.txt', 'W_40k_verify.txt')
def _tf(d, k): return f"{float(d[k]['tf']):,.0f}" if k in d and d[k]['info'] == 0 and d[k]['tf'] not in (None, '-') else ('–' if k not in d else _lost(d[k]['info']))
_gain_rows = [l.rstrip('\n').split('|') for l in open(f'{R}/slides/gains.txt') if l.strip()]
_SCASES = [('FP16 only', '1.0e-2', 'offline', 'nofp8'), ('TF32 + FP16', '1.0e-4', 'offline', 't_sp_tf32'), ('TF32 + FP16', '1.0e-4', 'online', 't_sp_tf32'),
           ('FP32 + FP16', '1.0e-4', 'online', 'nofp8'), ('FP32 + FP16 + MXFP8', '1.0e-4', 'online', 'mxfp8_nosat'), ('FP32 + FP16', '1.0e-6', 'offline', 'nofp8')]
_SCOLS = [('3d143k', 1), ('3d143k', 2), ('3d143k', 4), ('3d204k', 2), ('3d204k', 4), ('3d286k', 2), ('3d286k', 4)]
_when = lambda m: 'before the run' if m == 'offline' else 'run time'
def _one_gpu(a, m, v):   # the single-GPU run of the scaling job
    return _SC.get(f'3d143k_{a}_{m}_g1_{v}')
_scal_rows = [[f'{n} <span class="sub">{a.replace("1.0", "1")}, {_when(m)}</span>'] + [_tf(_SC, f'{p}_{a}_{m}_g{g}_{v}') for p, g in _SCOLS]
              + [f"{float(_SC[f'3d143k_{a}_{m}_g4_{v}']['tf']) / float(_one_gpu(a, m, v)['tf']):.1f}×", _e(_B40[f'3d40k_{a}_{m}_{v}']['res'])] for n, a, m, v in _SCASES]
_same4 = sum(1 for k, d in _SC.items() if k.startswith('3d40k') and d['res'] == _B40.get(k.replace('_g4', ''), {}).get('res')); _n4 = sum(1 for k in _SC if k.startswith('3d40k'))
_MCASES = [('FP16 only', '1.0e-2', 'offline', 'nofp8'), ('FP16 + FP8 per tile', '1.0e-2', 'offline', 'fp8'), ('FP32 + FP16', '1.0e-4', 'online', 'nofp8'),
           ('FP32 + FP16 + FP8 per tile', '1.0e-4', 'online', 'fp8'), ('FP32 + FP16', '1.0e-6', 'offline', 'nofp8')]
_MCOLS = [('3d143k', 2), ('3d143k', 4), ('3d204k', 4), ('3d286k', 4)]
def _mcell(p, a, m, g, v):
    km = f'{p}_{a}_{m}_g{g}_{v}_main'; kb = f'{p}_{a}_{m}_g{g}_{v}'; b = _SC.get(kb) or _SM.get(kb); mm = _SM.get(km)
    if not mm or not b: return '–'
    if mm['info'] or b['info'] or mm['tf'] in (None, '-') or b['tf'] in (None, '-'): return 'failed'
    return f"{float(mm['tf']):,.0f} → {float(b['tf']):,.0f} <span class=\"sub\">{100 * (float(b['tf']) / float(mm['tf']) - 1):+.0f} %</span>"
_main_rows = [[f'{n} <span class="sub">{a.replace("1.0", "1")}, {_when(m)}</span>'] + [_mcell(p, a, m, g, v) for p, g in _MCOLS] for n, a, m, v in _MCASES] if _SM else []
_LCOLS = [('lad_base_nofp8', 'FP16 only'), ('lad_8', 'MXFP8'), ('lad_8_6', '+ MXFP6 E3M2'), ('lad_8_6_4', '+ MXFP6 E3M2, MXFP4')]
def _lcell(a, m, v):
    b = _LA.get(f'3d143k_{a}_{m}_{v}'); r = _LB.get(f'3d40k_{a}_{m}_{v}')
    if not b: return '–'
    if b['info']: return _lost(b['info'])
    rr = '–' if not r else ('lost at 40,960' if r['info'] else _e(r['res']))
    warn = r and not r['info'] and float(r['res']) > float(a)
    return f"{float(b['tf']):.1f} · " + (f'<span class="pill warn"><i>!</i>{rr}</span>' if warn else rr)
_lad_rows = [[f'{a.replace("1.0", "1")}, {_when(m)}'] + [_lcell(a, m, v) for v, _ in _LCOLS] for a in ('1.0e-2', '1.0e-4', '1.0e-6') for m in ('offline', 'online')]
_NV = _tab('NV_3d143k_nvfp4.txt'); _NW = _tab('NW_3d40k_nvfp4.txt')
_NCOLS = [('nv_nofp8', 'FP16 only'), ('nv_mxfp4', 'MXFP4 (CUTLASS)'), ('nv_nvfp4', 'NVFP4 (cuBLASLt)'), ('nv_8_nvfp4', 'MXFP8 + NVFP4 (cuBLASLt)')]
def _ncell(a, m, v):
    b = _NV.get(f'3d143k_{a}_{m}_{v}'); r = _NW.get(f'3d40k_{a}_{m}_{v}') or _LB.get(f'3d40k_{a}_{m}_' + {'nv_nofp8': 'lad_base_nofp8'}.get(v, 'none'))
    if not b: return '–'
    if b['info']: return _lost(b['info'])
    rr = '–' if not r else ('lost at 40,960' if r['info'] else _e(r['res']))
    warn = r and not r['info'] and float(r['res']) > float(a)
    return f"{float(b['tf']):.1f} · " + (f'<span class="pill warn"><i>!</i>{rr}</span>' if warn else rr)
_nv_rows = [[f'{a.replace("1.0", "1")}, {_when(m)}'] + [_ncell(a, m, v) for v, _ in _NCOLS] for a in ('1.0e-2', '1.0e-4', '1.0e-6') for m in ('offline', 'online')] if _NV else []
_nv_pairs = [(k, d, _NW.get(k + 'emul')) for k, d in _NW.items() if k.endswith('_nv_nvfp4')]
_nv_pairs = [(k, d, e) for k, d, e in _nv_pairs if e]
_nv_same = sum(1 for k, d, e in _nv_pairs if (d['info'] == 0) == (e['info'] == 0))
_nv_dres = [abs(float(d['res']) / float(e['res']) - 1) for k, d, e in _nv_pairs if d['info'] == 0 and e['info'] == 0]
_peak = max((float(d['tf']), k) for k, d in _SC.items() if d['info'] == 0 and d['tf'] not in (None, '-'))
_W = _tab('W_40k_verify.txt'); _c4 = [(k, d) for k, d in _W.items() if k.endswith('_c4')]
_c4 = [(k, d, (_W.get(k[:-3] + '_v') or _B40.get(k[:-3]))) for k, d in _c4]; _c4 = [(k, d, o) for k, d, o in _c4 if o]   # those with an earlier run of the same options
_c4same = sum(1 for k, d, o in _c4 if d['res'] == o['res'])
UPD = dict(
  h=f'Update of 18 November: {_peak[0]:,.0f} Tflop/s on four GPUs at N = 286,720; every recorded result reproduces from a fresh clone; a ladder of MX formats keeps positive definiteness at 1e-4 and tighter but buys no speed',
  l=f'A fresh clone of the branch reproduces POTRF info and GEMM counts in 122 of 122 reruns (76 at N = 143,360, 46 at N = 40,960) and the residual to every printed digit in 45 of 45. '
    f'A second round of cast work (16-byte loads in the precision casts, the MX encode compiled per format) leaves the residual at N = 40,960 unchanged in {_c4same} of {len(_c4)} runs. '
    f'Upstream main, same flags and no MX option, gives the same residuals as the branch in 12 of 12 pairs; at N = 143,360 the branch is 0.5 to 88 % faster. '
    f'On two and four GPUs the residual at N = 40,960 is the single-GPU one in {_same4} of {_n4} cases, and no run of the scaling set lost positive definiteness. '
    'Every throughput below carries the relative error of the same options, which is the residual of the factorization at N = 40,960; no residual exists at the larger sizes.',
  tables=[
    dict(sub='Against the initial code (upstream main) · N = 143,360, one GPU, Tflop/s', head=['Accuracy, decisions', 'Low tier', 'Upstream main', 'Branch', 'Gain', 'Relative error'], rows=_gain_rows,
         cap='Both built from fresh clones with the same flags; no MX option on either side, so the gain is that of the cast kernels. The relative error is identical for both codes.'),
    dict(sub='Scaling · Tflop/s on 1, 2 and 4 GPUs', head=['GEMM tiers', '143,360 × 1', '× 2', '× 4', '204,800 × 2', '× 4', '286,720 × 2', '× 4', '4 GPUs / 1 at 143,360', 'Relative error'], rows=_scal_rows,
         cap='One factorization per cell, the job alone on the node. N = 286,720 is 140 × 140 tiles and 447,580 GEMMs. "–": not run. TF32 + FP16 sends the FP32 tier through TF32 (--tensor_gemm 15), at the accuracy of FP16.'),
  ] + ([dict(sub='Scaling of the initial code · Tflop/s, upstream main → branch', head=['GEMM tiers', '143,360 × 2 GPUs', '143,360 × 4', '204,800 × 4', '286,720 × 4'], rows=_main_rows,
             cap='Same options on both sides, the job alone on the node. Relative errors as in the first table; at N = 40,960 on four GPUs both codes give the single-GPU residual in 9 of 9 runs. '
                 'Upstream crashed at start-up in 6 of its 28 attempts here and was rerun; the branch in none.')] if _main_rows else []) + [
    dict(sub='Several MX formats in the low tier (--mx_ladder) · Tflop/s at N = 143,360 · relative error at N = 40,960', head=['Accuracy, decisions'] + [n for _, n in _LCOLS], rows=_lad_rows,
         cap='Each GEMM of the low tier takes the coarsest format that its norm allows under the existing rule; 83 to 90 % of them take MXFP4 at N = 143,360. Scale rule that never clamps. '
             '"lost at k": POTRF info at N = 143,360. "!": residual above the requested accuracy. Off by default; without the option the low tier is unchanged.'),
  ] + ([dict(sub='NVFP4 in the low tier · Tflop/s at N = 143,360 · relative error at N = 40,960', head=['Accuracy, decisions'] + [n for _, n in _NCOLS], rows=_nv_rows,
             cap='NVFP4: E2M1 elements in blocks of 16 with an FP8 (E4M3) scale per block and one power-of-two scale per tile, multiplied by cuBLASLt. MXFP4: the same elements in blocks of 32 with a power-of-two scale, multiplied by CUTLASS. '
                 'Both run the same GEMMs of the low tier. MXFP8 + NVFP4 is --mx_ladder nvfp4 below MXFP8 and needs no CUTLASS. '
                 + (f'Native and emulated NVFP4 succeed or fail together in {_nv_same} of {len(_nv_pairs)} pairs at N = 40,960' + (f', with residuals within {100 * max(_nv_dres):.2f} %. ' if _nv_dres else '. ') if _nv_pairs else '')
                 + 'NVFP4 is slower than MXFP4 because its encode reads the tile twice: once for the largest magnitude, once for the codes. '
                 + 'A build without CUTLASS passes the unit tests and runs MXFP8 + NVFP4 at 1e-4 with the same residuals to every printed digit (3.3e-06 and 2.3e-06); it refuses MXFP6 and MXFP4 with a message.')] if _nv_rows else []) + [
    dict(sub='Where the wall time goes · N = 143,360, one GPU, per-task timing', head=['Case', 'Tflop/s', 'Wall, s', 'A GEMM running', 'Only TRSM, SYRK, POTRF', 'GPU idle', 'Longest chain'],
         rows=[['1e-2, before the run, FP16', '208.2', '4.72', '62 %', '36 %', '2 %', '9.0 %'], ['1e-4, run time, FP32 + FP16', '156.2', '6.29', '68 %', '26 %', '6 %', '8.9 %'],
               ['1e-6, before the run, FP32 + FP16', '47.7', '20.60', '92 %', '8 %', '0 %', '9.2 %'], ['1e-6, before the run, TF32 + FP16', '211.6', '4.64', '58 %', '38 %', '4 %', '9.0 %'],
               ['1e-8, run time, TF32', '99.6', '9.71', '53 %', '22 %', '26 %', '5.0 %']],
         cap='The longest dependency chain is 5 to 9 % of the wall time, so the run is bound by GPU throughput, not by the DAG. FP32 and FP64 GEMMs bind at 1e-4 and tighter; '
             'once they are fast, the 2,415 TRSMs of 2.45 ms each are next. The low tier is not on the critical path. Timed build: 2 to 13 % slower than the untimed one.'),
  ])

TEXT = dict(
  upd=UPD,
  big='3d143k', res_sets=res_sets, policies=[list(x) for x in POL], accs=list(ACCS), sp_accs=list(SP_ACCS), sp_rows=[list(x) for x in SP],
  why_head=['What runs, per GEMM of the tier (2048 × 2048 tiles, µs)', 'alone', '2 streams at once', '4 streams', '8 streams'],
  why_rows=[[a, b] + [f'{x:.1f}' for x in strm[k]] for a, b, k in WHY_ROWS],
  h1='MX formats on one GB200: the native GEMMs reproduce the emulation, FP16 alone matches every low tier once every cast is fixed, and the large gain is TF32 in the place of FP32',
  intro=f'{len(data)} mixed-precision Cholesky factorizations of covariance matrices of order 143,360 (throughput and positive definiteness) and 40,960 (residuals), each on a single GB200. '
        'The GEMM tiers run in FP64, FP32, FP16, FP8 with one scale per tile, unscaled FP8, the four OCP MX block-scaled formats natively and emulated, '
        'and MXFP16, an extension with FP16 elements multiplied in TF32. The FP32 tier is also run on the tensor cores, in TF32. '
        'Two findings are not about MX: the cast to FP16 was holding the FP16 tier back, and the FP32 GEMM does not use the tensor cores.',
  facts=[['GPU', '1 of the 4 GB200 on gb200-016 (192 GB, compute capability 10.0)'], ['Matrices', '3D squared exponential at N = 143,360; 3D and 2D at N = 40,960 with --check'],
         ['Tiles', 'NB = 2,048: 70 × 70 tiles, 54,740 GEMMs at the large size'],
         ['Runs', f'{len(big)} at 143,360, {len(small)} at 40,960, {len(nb4)} at NB = 4,096; ' + ('none crashed or needed a retry' if not ncrash else f'{ncrash} crashed or needed a retry')
          + (f'; of the {len(main_runs)} runs of upstream main for reference, {ncrash_main} crashed or needed a retry' if main_runs else '')],
         ['GPU busy', f'{min(utils):.0f}–{max(utils):.0f} % during the factorization'], ['Power', f'{min(power):.0f}–{max(power):.0f} W peak, of a 1,200 W limit'],
         ['GPU clock', '1,200 MHz under load, 61 % of the 1,965 MHz maximum the GPU reports (nvidia-smi on 18 November 2026: no thermal, power-cap or application clock reason active; 43–47 °C). Every number on this page was measured at that clock']],
  spd_h='Every format keeps the matrix positive definite at 1e-4 and 1e-6; at 1e-2 most lose it',
  spd_l=f'At accuracy 1e-4 and 1e-6 all {ok(1e-4)[0] + ok(1e-6)[0]} of {ok(1e-4)[1] + ok(1e-6)[1]} runs finish with info = 0, unscaled FP8 and MXFP4 included. '
        f'At 1e-2 only {ok(1e-2)[0]} of {ok(1e-2)[1]} do: the run without a low tier in both modes and, with decisions made before the factorization, '
        'FP8 with one scale per tile and MXFP6 E2M3. MXFP8 fails there although it runs exactly the GEMMs that per-tile FP8 runs. '
        'Where a format is run both natively and emulated, both fail at the same minor.',
  rule_h='Clamping in the OCP scale rule is what breaks MXFP8 at 1e-2 with offline decisions; without it MXFP8 behaves like per-tile FP8',
  rule_l=f'Rerunning the MX formats with a scale rule that never clamps restores positive definiteness in {len(fixed)} of the {still + len(fixed)} failing runs '
         f'({", ".join(fixed)}) and moves the breakdown later in ' + ('all' if later == still else f'{later} of') + f' {still} others. '
         'With run-time decisions at 1e-2 every format still fails, MXFP8 now at the same place as per-tile FP8. '
         'At 1e-4 nothing changes: every run keeps positive definiteness under both rules, with the same GEMM counts within one GEMM. '
         'Transformer Engine, the NVIDIA library that casts to MXFP8, rounds the scale up as well.',
  pol_h='MXFP16 can take the place of FP16 in every case; MXFP8 in that place loses positive definiteness or accuracy',
  pol_l=f'The decisions are those of the FP16 and FP8 tiers; only the kernels of the tiers change. MXFP16 (blocks of 32 FP16 elements with one E8M0 scale, cast by a kernel of ours '
        f'and multiplied by the FP32 GEMM of cuBLAS in TF32, which holds its 11 significant bits) keeps positive definiteness in {kept(m16b)} of {len([r for r in m16b if r])} cases without a low tier, like FP16. '
        f'Its residual at N = 40,960 is {span(r_m16)} times that of FP16 ({n40("t_m16_nolow")} of 6 cases measured). '
        f'It ran {100 * min(m16_gain):.0f} to {100 * max(m16_gain):.0f} % faster than FP16 at first; that came from the cast kernel of FP16, not from the format, and with that cast fixed FP16 is '
        + (f'{100 * min(h16_vs_m16):.0f} to {100 * max(h16_vs_m16):.0f} % faster than MXFP16 (next section but one). ' if h16_vs_m16 else 'being remeasured. ') +
        f'MXFP8 in the place of FP16 keeps positive definiteness in {kept(hp8b)} of {len([r for r in hp8b if r])} cases at N = 143,360; where it does at N = 40,960 its residual is {span(r_hp8, "{:.0f}")} times that of FP16, '
        f'above the requested accuracy in {above_acc("t_hp8_nolow_nosat")} of {n40("t_hp8_nolow_nosat")} cases measured. '
        f'MXFP4 on the decisions of FP8, with FP16 kept, gives {span(r_fp4)} times the residual of FP8 with one scale per tile where both hold. '
        f'Both replacements at once hold in {kept(drop)} of {len([r for r in drop if r])} cases under the no-saturation rule.',
  pol_c='First table: N = 143,360, one factorization per cell, Tflop/s where positive definiteness is kept. Second table: N = 40,960 with --check, the residual; '
        '"!" marks a residual above the requested accuracy. The baselines of the second table are the runs of the residual figure. '
        'The fixed FP16 cast writes the same FP16 values, so its residuals are those of the baseline rows (checked to every digit at N = 16,384).',
  sp_h=(f'TF32 in the place of FP32 multiplies throughput by up to {max(g_tf)[0]:.1f}, and brings the residual down to that of FP16; casting to MXFP16 first adds cost and no accuracy' if g_tf else
        f'The FP32 tier cast to MXFP16 and multiplied in TF32 runs up to {max(g_m16)[0]:.1f} times faster, at the accuracy of FP16'),
  sp_l=f'The FP32 GEMM of cuBLAS does not use the tensor cores: a 2048³ GEMM takes 485 µs in FP32 against 41 µs in TF32. Sending the GEMMs that the decisions give to FP32 through TF32 '
       f'keeps positive definiteness in {sp_kept("t_sp_tf32", "3d143k")} of {sp_n("t_sp_tf32", "3d143k")} cases at N = 143,360 and runs {min(g_tf)[0]:.1f} to {max(g_tf)[0]:.1f} times faster than the baseline '
       f'(largest at {case(max(g_tf))}, smallest at {case(min(g_tf))}; the gain is small where few GEMMs are in FP32, because most are in FP16 or in FP64). '
       f'With the operands cast to MXFP16 first the factor is {min(g_m16)[0]:.1f} to {max(g_m16)[0]:.1f}: TF32 on the FP32 tiles themselves is {100 * min(tf_over_m16):.0f} to {100 * max(tf_over_m16):.0f} % faster, because it needs no cast. '
       + (f'On the build with the FP16 cast fixed the factor is {min(g_tf_h)[0]:.1f} to {max(g_tf_h)[0]:.1f} over {len(g_tf_h)} cases. ' if g_tf_h else '')
       + (f'The price is accuracy. TF32 rounds its operands to 11 significant bits, as FP16 does: at N = 40,960 the residual is {min(r_tf)[0]:.0f} to {max(r_tf)[0]:.0f} times that of the baseline '
          f'and above the requested accuracy in {sp_above("t_sp_tf32")} of {sp_kept("t_sp_tf32", "3d40k")} cases; MXFP16 gives the same residual within {100 * max(abs(x) for x in tf_vs_m16_res):.1f} %. '
          if r_tf and tf_vs_m16_res else
          (f'The price is accuracy: at N = 40,960 the residual with MXFP16 is {min(r_sp16)[0]:.0f} to {max(r_sp16)[0]:.0f} times that of the baseline, above the requested accuracy in {sp_above("t_sp16")} of {sp_kept("t_sp16", "3d40k")} cases. ' if r_sp16 else
           'The price is accuracy: at N = 16,384 the residual is 110 to 240 times that of the baseline, the same with TF32 and with MXFP16; the runs at N = 40,960 are in progress. '))
       + 'A GEMM is given to FP32 because FP16 accuracy was judged not enough for it, so this is a different accuracy target, not a free gain.',
  sp_c='First table: N = 143,360, Tflop/s and the ratio to the baseline of the same column that has the same lower tiers and the same FP16 cast. Second table: N = 40,960 with --check. '
       'TF32 is the --tensor_gemm bit 0x4 of HiCMA, which the adaptive decisions used to drop; MXFP16 for the FP32 tier is --mx_format_sp mxfp16. The rows marked "FP16 cast fixed" ran on the later build, at 1e-4 to 1e-8 and at N = 143,360 only; the other rows ran with the first FP16 cast.',
  why_h=(f'MXFP16 was faster than FP16 because of the cast kernel of FP16; with that cast fixed FP16 gains {100 * min(h16_gain):.0f} to {100 * max(h16_gain):.0f} % and passes MXFP16' if h16_gain else
         'MXFP16 was faster than FP16 because of the cast kernel of FP16, not because of the format'),
  why_l=f'In isolation the FP16 tier is the cheaper one: two casts and the GEMM take {strm["FP16 tier of HiCMA: casts per entry + FP16 GEMM"][0]:.0f} µs against {strm["MXFP16 tier: casts to MXFP16 + TF32 GEMM"][0]:.0f} µs for MXFP16. '
        f'In the factorization PaRSEC feeds the GPU from several streams at once, and there the order reverses: with four streams the FP16 tier still costs {strm["FP16 tier of HiCMA: casts per entry + FP16 GEMM"][2]:.0f} µs per GEMM '
        f'and MXFP16 {strm["MXFP16 tier: casts to MXFP16 + TF32 GEMM"][2]:.0f} µs. The FP16 cast launched one thread per entry, 4.2 million for a tile; it takes the whole GPU while it runs, so the kernels of the other streams wait. '
        f'The MX casts use one thread per 32 entries and overlap with them. Timed per task inside the factorization (1e-2, decisions before the factorization), a GEMM holds its stream for {kt["kt_fp16"]["GEMM"][1]:.0f} µs with FP16, '
        f'{kt["kt_m16"]["GEMM"][1]:.0f} µs with MXFP16 and {kt["kt_fp16_dc2"]["GEMM"][1]:.0f} µs with FP16 tiles that need no cast. '
        f'Giving the FP16 cast the same shape (one thread per 16 entries, the same values) halves it and brings the FP16 tier to {strm["FP16 tier, casts per 16 entries + FP16 GEMM"][2]:.0f} µs with four streams. '
        + (f'In the factorization FP16 then runs {100 * min(h16_gain):.0f} to {100 * max(h16_gain):.0f} % faster than before over {len(h16_gain)} cases, and {100 * min(h16_vs_m16):.0f} to {100 * max(h16_vs_m16):.0f} % faster than MXFP16. ' if h16_gain and h16_vs_m16 else '')
        + f'The fastest valid run so far is {best_all["tflops"]:.0f} Tflop/s ({BEST_NAME.get(best_all["variant"], best_all["variant"])}, {fa(best_all["acc"])} {best_all["mode"].upper()}' + (', at the accuracy of FP16).' if best_all["variant"].startswith("t_sp") else ').'),
  why_c='Standalone benchmark on a quiet GB200: one host thread submits the kernels of one GEMM to each stream in turn; wall time divided by the number of GEMMs. '
        f'In the timed factorization the TRSM tasks hold the streams for {kt["kt_fp16"]["TRSM"][0]:.1f} s in total against {kt["kt_fp16"]["GEMM"][0]:.1f} s for the {54740:,} GEMMs, '
        f'{kt["kt_fp16"]["TRSM"][1] / 1000:.1f} ms each: the 2,415 TRSMs are the next thing to look at.',
  res_h='With the no-saturation rule MXFP8 has the residual of per-tile FP8; unscaled FP8 is the least accurate low tier, where it survives at all',
  res_l=f'In the 3D runs MXFP8 with the no-saturation rule is within {100 * vs_fp8:.1f} % of per-tile FP8 in all {len(cells3)} cases, against up to {100 * ocp_fp8:.0f} % above it with the OCP rule. '
        f'For MXFP8 and both MXFP6 formats the rule does not raise the residual in {sum(c <= 0 for c in c86)} of {len(c86)} cases (it lowers it by up to {100 * -min(c86):.0f} %) and raises it by at most {100 * max(c86):.1f} % in the others. '
        f'For MXFP4 it is mixed: it restores positive definiteness in {len(resc)} case ({", ".join(resc)}), and changes the residual by {pc(min(chg["mxfp4"]))} to {pc(max(chg["mxfp4"]))} elsewhere. '
        f'Unscaled FP8 loses positive definiteness in {len(uns_lost)} of {len(uns)} cases ({", ".join(uns_lost)}) and is {min(uns_ratio):.1f} to {max(uns_ratio):.0f} times less accurate than per-tile FP8 in the rest. '
        f'In 3D, {len(above3)} surviving runs end above the requested accuracy ({", ".join(above3n)}). '
        f'In 2D at 1e-8 every run does, the one without a low tier included ({b8["offline"]:.1e} and {b8["online"]:.1e}); with run-time decisions ' + ('no scaled low tier adds to that, ' if on8 < 1.005 else f'the scaled low tiers add at most {100 * (on8 - 1):.0f} % to that, ') +
        f'with decisions made before the factorization the MX formats multiply it by {min(off8):.1f} to {max(off8):.1f}.',
  gemm_h=f'The low tier takes {lo:.0f} % to {hi:.0f} % of the GEMMs in the valid runs, more when decided at run time',
  gemm_l=f'At accuracy 1e-4, deciding before the factorization sends {o4["low"]:,} of 54,740 GEMMs to the low tier ({100*o4["low"]/54740:.0f} %), '
         f'{o4["hp"]:,} to FP16 and {o4["sp"]:,} to FP32. Deciding per GEMM at run time sends {n4["low"]:,} ({100*n4["low"]/54740:.0f} %). '
         'A format with a larger unit roundoff qualifies for fewer GEMMs, so MXFP4 takes fewer than MXFP8. No GEMM runs in FP64 in a valid run.',
  tput_h=(f'With every cast fixed, FP16 alone is the fastest in {fp16_best} of {len(CELLS_OK)} cases; the low tiers were ahead only while the FP16 cast held FP16 back' if fp16_best * 2 > len(CELLS_OK) else
          f'With every cast fixed the low tiers are {pc(min(ahead)[0])} to {pc(max(ahead)[0])} against FP16'),
  tput_l=f'Three stages over the valid runs with a low tier. First measurements: {pc(min(behind_first)[0])} to {pc(max(behind_first)[0])} against FP16, every low tier behind. '
         f'After the casts to FP8 and to the MX formats were fixed (codes stored 8 at a time, rounding without branches): {pc(min(ahead_prev)[0])} to {pc(max(ahead_prev)[0])}. '
         f'After the FP16 cast was fixed too (one thread per 16 entries instead of one per entry): {pc(min(ahead)[0])} to {pc(max(ahead)[0])} over {len(ahead)} runs. '
         f'At 1e-4 with run-time decisions now: no low tier {T("nofp8", 1e-4, "online")} Tflop/s, FP8 with one scale per tile {T("fp8", 1e-4, "online")}, MXFP8 {T("mxfp8", 1e-4, "online")}, '
         f'MXFP6 {T("mxfp6_e2m3", 1e-4, "online")}, MXFP4 {T("mxfp4", 1e-4, "online")}. Nothing changed in the GEMMs or in the values: only the cast kernels did. '
         f'A low-tier GEMM is faster than the FP16 one (14 µs for FP8 against 21 µs at 2048³), but both operands are cast for every GEMM, and a cast to FP16 now takes 8 µs '
         f'against {c8[0]:.0f} µs to FP8 ({c8s[0]:.0f} with the scale of the tile) and {cmx:.0f} µs to MXFP8. Storing the tiles in the low format, cast once, is what would let the faster GEMM show.',
  id_h=f'Native and emulated runs succeed or fail together in all {len(pairs)} pairs, at the same minor in {same_info}',
  id_l=f'POTRF info matches exactly in {same_info} of {len(pairs)} pairs and the GEMM counts per tier in {same_cnt}. '
       + (f'In the remaining {"pair" if len(dinfo) == 1 else str(len(dinfo)) + " pairs"} both runs fail, at most {max(dinfo)} column apart. ' if dinfo else '')
       + ('Where the counts differ it is by one GEMM out of 54,740, in a run that decides at run time: those decisions read norms of computed tiles, which differ in the last bits between two accumulation orders. ' if same_cnt < len(pairs) else '')
       + f'In the {len(res)} pairs with a residual (N = 40,960: {len(byp("3d40k"))} in 3D, {len(byp("2d40k"))} in 2D, every format) the two differ by at most {100*max(res):.2f} %. '
       + f'MXFP8 through CUTLASS instead of cuBLASLt gives the same residual in {len(cl)} of {len(cl)} cases (largest difference {100 * cl_d:.3f} %).',
  id_c='Emulated: operands rounded by value to the format, then cublasSgemm. Native: cuBLASLt (MXFP8, per-tile FP8) or the CUTLASS SM100 block-scaled kernel on encoded operands. '
       'At the kernel level the two agree to 8e-07 relative on every test GEMM. The casts are checked bit for bit against a reference encoder, against the conversion functions '
       'of the CUDA toolkit (cuda_fp8.h, cuda_fp6.h, cuda_fp4.h, cuda_fp16.h) and against the emulated values (tests/testing_mx_bits, testing_mx_native, testing_fp8_cast).',
  kern_h=f'Casting both operands now costs {(k8["total"] - k8["gemm"]) / k8["gemm"]:.1f} times the MXFP8 GEMM it feeds, down from {(k8["total_old"] - k8["gemm"]) / k8["gemm"]:.1f} times',
  kern_l=f'On a 4096³ tile the MXFP8 GEMM takes {k8["gemm"]:.3f} ms through cuBLASLt against {k16["gemm"]:.3f} ms for FP16, and MXFP4 is faster still. '
         f'Casting A and B first brings MXFP8 to {k8["total"]:.3f} ms ({k8["total_old"]:.3f} ms with the first cast kernel). MXFP16 has no block-scaled kernel: its GEMM is the FP32 one in TF32. '
         'The same GEMM takes 3.8 ms in FP32 and 6.2 ms in FP64 (off this scale). Storing tiles in MX, cast once instead of once per GEMM, would remove the cast from the GEMM altogether.',
)
html = open(f'{R}/page/template.html').read()
html = html.replace('/*DATA*/[]', json.dumps(data)).replace('/*KERN*/[]', json.dumps(KERN)).replace('/*TEXT*/{}', json.dumps(TEXT))
open(sys.argv[1], 'w').write(html)
print(len(html), 'bytes;', len(data), 'runs;', len(pairs), 'pairs; info same', same_info, 'counts same', same_cnt, '; repeat spread', f'{100 * max(rep):.2f} %')
for k in ('h1', 'intro', 'pol_h', 'pol_l', 'tput_h', 'tput_l', 'id_h', 'kern_h', 'kern_l'): print('-', TEXT[k])
print(TEXT['facts'])
