#!/usr/bin/env python3
"""Compare the reruns on the clean build (_v) and on upstream main (_main) with the recorded runs."""
import json, os, subprocess, sys
R = os.path.expanduser('~/mx-runs')
data = json.loads(subprocess.check_output([sys.executable, f'{R}/collect.py', '3d143k', '3d40k', '2d40k']))
idx = {(d['problem'], d['variant'], d['acc'], d['mode']): d for d in data}
def ref_of(prob, v):
    b = v[:-2]
    if prob == '3d143k': return b if b.endswith('emul') else b + '_h16'
    return b
cnt = lambda d: (d.get('dp'), d.get('sp'), d.get('hp'), d.get('low'))
def row(new, old, what):
    f = []
    if (new['info'] or 0) != (old['info'] or 0): f.append(f"info {old['info']} -> {new['info']}")
    if cnt(new) != cnt(old):
        dd = max(abs((a or 0) - (b or 0)) for a, b in zip(cnt(new), cnt(old)))
        f.append(f'counts differ by up to {dd} GEMMs')
    rd = td = None
    if new.get('residual') and old.get('residual') and not new['info'] and not old['info']:
        rd = new['residual'] / old['residual'] - 1
    if new.get('tflops') and old.get('tflops') and not new['info'] and not old['info']:
        td = new['tflops'] / old['tflops'] - 1
    return dict(what=what, prob=new['problem'], acc=new['acc'], mode=new['mode'], new=new['variant'], old=old['variant'], flags=f, rd=rd, td=td,
                info=new['info'], crashed=new.get('crashed') or new.get('retries'))
rows = []
for d in data:
    v = d['variant']
    if v.endswith('_v'):
        o = idx.get((d['problem'], ref_of(d['problem'], v), d['acc'], d['mode']))
        if o: rows.append(row(d, o, 'clean build vs recorded'))
        else: print('no reference for', d['problem'], v, d['acc'], d['mode'])
    if v.endswith('_main'):
        o = idx.get((d['problem'], v[:-5] + '_v', d['acc'], d['mode']))
        if o: rows.append(row(o, d, 'branch (clean build) vs upstream main'))
for what in sorted({r['what'] for r in rows}):
    rs = [r for r in rows if r['what'] == what]
    print(f'\n== {what}: {len(rs)} pairs')
    for p in sorted({r['prob'] for r in rs}):
        q = [r for r in rs if r['prob'] == p]
        same = sum(1 for r in q if not r['flags'])
        rd = [abs(r['rd']) for r in q if r['rd'] is not None]; td = [r['td'] for r in q if r['td'] is not None]
        print(f'  {p}: info and GEMM counts identical in {same} of {len(q)}'
              + (f'; residual: {len(rd)} pairs, largest difference {100 * max(rd):.3f} %' if rd else '')
              + (f'; Tflop/s: {len(td)} pairs, {100 * min(td):+.1f} % to {100 * max(td):+.1f} %, median {100 * sorted(td)[len(td) // 2]:+.1f} %' if td else ''))
        for r in q:
            big_t = r['td'] is not None and abs(r['td']) > 0.03 and what.startswith('clean')
            big_r = r['rd'] is not None and abs(r['rd']) > 0.01
            if r['flags'] or big_t or big_r or r['crashed'] or '-l' in sys.argv:
                print(f"     {r['acc']:.0e} {r['mode']:7s} {r['new']:20s} vs {r['old']:20s} info={r['info']} "
                      + (f"residual {100 * r['rd']:+.3f} % " if r['rd'] is not None else '') + (f"Tflop/s {100 * r['td']:+.1f} % " if r['td'] is not None else '')
                      + '; '.join(r['flags']) + (' (crashed or retried)' if r['crashed'] else ''))
