import re,collections,statistics,sys
# usage: tab5.py <tag prefix> <variant A> <variant B> <files...>   Tflop/s of two variants side by side
pre,va,vb=sys.argv[1:4]; d=collections.defaultdict(list)
for f in sys.argv[4:]:
    for l in open(f):
        m=re.match(r'(\S+?)_(1\.0e-\d)_(offline|online)_'+pre+r'_(\w+?)_r\d\s+residual=\S+\s+info=(\S+)\s+DP/SP/HP/low=(\S+)\s+potrf_s=(\S+)\s+Tflops=(\S+)',l)
        if m and m.group(8)!='-': d[(m.group(1),m.group(2),m.group(3),m.group(4))].append((float(m.group(8)),m.group(6),m.group(5)))
names={'k8_143360_2048':'2D Matern','3d143k':'3D sq-exp'}
print(f"{'problem':10s} {'acc':7s} {'mode':8s} {'GEMMs DP/SP/HP/low':26s} | {va:>14s} | {vb:>14s} | change")
for prob in ('k8_143360_2048','3d143k'):
    for acc in ('1.0e-2','1.0e-3','1.0e-4','1.0e-6','1.0e-8'):
        for mode in ('offline','online'):
            a=d.get((prob,acc,mode,va),[]); b=d.get((prob,acc,mode,vb),[])
            if not a or not b: continue
            ma=statistics.fmean(x[0] for x in a); mb=statistics.fmean(x[0] for x in b)
            st=lambda v: '/'.join(f"{x[0]:.1f}"+('*' if x[2]!='0' else '') for x in v)
            print(f"{names[prob]:10s} {acc:7s} {mode:8s} {a[0][1]:26s} | {st(a):>14s} | {st(b):>14s} | {100*(mb/ma-1):+5.1f}%")
