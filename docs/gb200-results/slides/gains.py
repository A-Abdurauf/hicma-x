#!/usr/bin/env python3
"""Rows of the 'gains over the initial code' table: upstream main against the branch, with the residual at N = 40,960.
usage: gains.py <tag of the branch runs at 143k, e.g. _v or _c4> > gains.txt"""
import re, os, sys
R = os.path.expanduser('~/mx-runs'); tag = sys.argv[1]
def tab(fn):
    d = {}
    if os.path.exists(f'{R}/{fn}'):
        for l in open(f'{R}/{fn}'):
            g = lambda p: (re.search(p, l) or [None, None])[1]
            d[l.split()[0]] = dict(res=g(r'residual=(\S+)'), info=g(r'info=(\S+)'), tf=g(r'Tflops=(\S+)'))
    return d
X = tab('X_main_reference.txt'); B = tab('B1_3d40k_check.txt'); N = {}
for fn in ('U_3d143k_verify.txt', 'Z_cast4.txt'): N.update(tab(fn))
e = lambda r: ('%.1e' % float(r)).replace('e-0', 'e-')
for acc, mode in (('1.0e-2', 'offline'), ('1.0e-4', 'offline'), ('1.0e-4', 'online'), ('1.0e-6', 'offline'), ('1.0e-6', 'online')):
    for v, name in (('nofp8', 'none'), ('fp8', 'FP8 per tile')):
        m = X.get(f'3d143k_{acc}_{mode}_{v}_main', {}); b = N.get(f'3d143k_{acc}_{mode}_{v}{tag}', {})
        rm = X.get(f'3d40k_{acc}_{mode}_{v}_main', {}).get('res'); rb = B.get(f'3d40k_{acc}_{mode}_{v}', {}).get('res')
        if m.get('tf') in (None, '-') or b.get('tf') in (None, '-') or m.get('info') != '0' or b.get('info') != '0': continue
        assert rm in (None, '-') or rm == rb, (acc, mode, v, rm, rb)
        print('|'.join([f"{acc.replace('1.0', '1')} {'OFFLINE' if mode == 'offline' else 'ONLINE'}", name, f"{float(m['tf']):.1f}", f"{float(b['tf']):.1f}",
                        f"{100 * (float(b['tf']) / float(m['tf']) - 1):+.0f}%", e(rb)]))
