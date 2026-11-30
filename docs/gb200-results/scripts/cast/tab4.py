import re,glob,statistics,collections,sys
d=collections.defaultdict(list)
for f in sorted(glob.glob('g4c_*.txt')):
    for l in open(f):
        m=re.match(r'3d286k_(1\.0e-\d)_(offline|online)_g4c_(\w+?)(?:_r\d)?\s+residual=\S+\s+info=(\S+)\s+DP/SP/HP/low=(\S+)\s+potrf_s=(\S+)\s+Tflops=(\S+).*?wall_s=(\S+)',l)
        if m and m.group(7)!='-': d[(m.group(1),m.group(2),m.group(3))].append((float(m.group(7)),m.group(5),m.group(4),float(m.group(8))))
cell=lambda k: '/'.join(f"{x[0]:.1f}"+('*' if x[2]!='0' else '') for x in d.get(k,[])) or '-'
mean=lambda k: statistics.fmean(x[0] for x in d[k]) if d.get(k) else float('nan')
print(f"{'acc':7s} {'mode':8s} {'GEMMs DP/SP/HP/low':28s} | {'no low tier':>11s} | {'MXFP8 (PR)':>13s} | {'MXFP8, 70 %':>11s} | {'encode once':>13s} | once vs PR | wall s PR/once")
for acc in sys.argv[1:]:
    for mode in ('offline','online'):
        k=lambda v:(acc,mode,v)
        if not d.get(k('mx95')): continue
        a,c=mean(k('mx95')),mean(k('once70'))
        print(f"{acc:7s} {mode:8s} {d[k('mx95')][0][1]:28s} | {cell(k('nofp8')):>11s} | {cell(k('mx95')):>13s} | {cell(k('mx70')):>11s} | {cell(k('once70')):>13s} | {100*(c/a-1):+5.1f}% | {statistics.fmean(x[3] for x in d[k('mx95')]):.0f}/{statistics.fmean(x[3] for x in d[k('once70')]):.0f}")
