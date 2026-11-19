#!/usr/bin/env python3
"""Where the time of a timed factorization goes. usage: critpath.py <log>..."""
import re, sys, statistics, collections, os
sys.setrecursionlimit(1000000)
pat = re.compile(r'Matrix \d+ (\w+) (-?\d+) (-?\d+) (-?\d+) end_time ([\d.]+) start_time ([\d.]+) task_exe_time ([\d.]+) .*?gpu_exe_time ([\d.]+)')
def analyse(fn):
    T = {}; txt = open(fn, errors='replace').read()
    for m in pat.finditer(txt):
        k, a, b, c = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)); e, s, te, ge = map(float, m.groups()[4:])
        T[(k, a, b, c)] = (s, e, te, ge)
    if not T: return None
    g = [tuple(l.split()[i] for i in (2, 4, 6, 8)) for l in re.sub(r'\x1b\[[0-9;]*m', '', txt).splitlines() if 'Number_of_GEMMs' in l and len(l.split()) > 8]
    tf = re.findall(r'hicma_parsec_cholesky.*?([\d.]+) Tflops', txt)
    s0 = min(v[0] for v in T.values()); e1 = max(v[1] for v in T.values()); wall = e1 - s0
    kinds = collections.defaultdict(list)
    for (k, *_), v in T.items(): kinds[k].append(v[3])
    tot = sum(sum(v) for v in kinds.values())
    out = dict(name=os.path.basename(fn).replace('.log', ''), wall=wall, tflops=float(tf[-1]) if tf else None, tasks=len(T),
               share={k: sum(v) / tot for k, v in kinds.items()}, gpu_sum=tot, n={k: len(v) for k, v in kinds.items()},
               med={k: 1e6 * statistics.median(v) for k, v in kinds.items()})
    # GEMM time by tier, by rank: the slowest dp GEMMs are taken as FP64, the next sp as FP32 (an estimate: kernel times stretch when kernels overlap)
    if g:
        dp, sp, hp, low = map(int, g[-1]); gs = sorted(kinds['GEMM'], reverse=True)
        out['tier'] = {'FP64': (dp, sum(gs[:dp])), 'FP32 or TF32': (sp, sum(gs[dp:dp + sp])), 'FP16 and low': (hp + low, sum(gs[dp + sp:]))}
    # GPU timeline: each kernel is taken to run in [end - gpu time, end]
    ev = []
    for (k, *_), (s, e, te, ge) in T.items(): ev.append((e - ge, 1, k)); ev.append((e, -1, k))
    ev.sort(); n = collections.Counter(); last = s0; cov = collections.Counter(); fl = 0.0
    for t, dv, k in ev:
        dt = t - last
        if dt > 0:
            a = sum(n.values()); fl += a * dt
            cov['idle' if a == 0 else 'GEMM in flight' if n['GEMM'] > 0 else 'TRSM, POTRF or SYRK only'] += dt
        n[k] += dv; last = t
    out['cov'] = {k: v / wall for k, v in cov.items()}; out['inflight'] = fl / wall
    # Longest dependency chain of the tile Cholesky, on kernel times
    NT = max(k[1] for k in T if k[0] == 'POTRF') + 1; d = lambda key: T[key][3] if key in T else 0.0; L = {}
    def potrf(k):
        if ('P', k) not in L: L[('P', k)] = d(('POTRF', k, -1, -1)) + (syrk(k, k - 1) if k > 0 else 0)
        return L[('P', k)]
    def trsm(m, k):
        if ('T', m, k) not in L: L[('T', m, k)] = d(('TRSM', m, k, -1)) + max(potrf(k), gemm(m, k, k - 1) if k > 0 else 0)
        return L[('T', m, k)]
    def syrk(m, k):
        if ('S', m, k) not in L: L[('S', m, k)] = d(('SYRK', m, k, -1)) + max(trsm(m, k), syrk(m, k - 1) if k > 0 else 0)
        return L[('S', m, k)]
    def gemm(m, n_, k):
        if ('G', m, n_, k) not in L: L[('G', m, n_, k)] = d(('GEMM', m, n_, k)) + max(trsm(m, k), trsm(n_, k), gemm(m, n_, k - 1) if k > 0 else 0)
        return L[('G', m, n_, k)]
    for k in range(NT): potrf(k)
    out['chain'] = potrf(NT - 1) / wall
    return out
pc = lambda x: f'{100 * x:5.1f}%'
print(f"{'run':38s} {'Tflop/s':>8s} {'wall s':>7s} | GPU kernel time: {'GEMM':>6s} {'TRSM':>6s} {'SYRK':>6s} {'POTRF':>6s} | GEMM time: {'FP64':>6s} {'FP32/TF32':>9s} {'FP16+low':>8s} | wall: {'GEMM':>6s} {'no GEMM':>7s} {'idle':>6s} | {'in flight':>9s} {'chain':>6s} | median us: GEMM TRSM")
for fn in sys.argv[1:]:
    o = analyse(fn)
    if not o: print(fn, 'no timing lines'); continue
    sh = o['share']; t = o.get('tier', {}); gt = sum(v[1] for v in t.values()) or 1
    print(f"{o['name']:38s} {o['tflops'] or 0:8.1f} {o['wall']:7.2f} |                  {pc(sh.get('GEMM', 0))} {pc(sh.get('TRSM', 0))} {pc(sh.get('SYRK', 0))} {pc(sh.get('POTRF', 0))} |"
          f"            {pc(t.get('FP64', (0, 0))[1] / gt)} {pc(t.get('FP32 or TF32', (0, 0))[1] / gt):>9s} {pc(t.get('FP16 and low', (0, 0))[1] / gt):>8s} |"
          f"       {pc(o['cov'].get('GEMM in flight', 0))} {pc(o['cov'].get('TRSM, POTRF or SYRK only', 0)):>7s} {pc(o['cov'].get('idle', 0))} | {o['inflight']:9.2f} {pc(o['chain'])} | {o['med'].get('GEMM', 0):8.0f} {o['med'].get('TRSM', 0):6.0f}")
