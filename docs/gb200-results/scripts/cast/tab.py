import re,collections,statistics,sys
f,tag=sys.argv[1],sys.argv[2]
d=collections.defaultdict(list)
for l in open(f):
    m=re.match(r'(\S+?)_(1\.0e-\d)_(offline|online)_'+tag+r'_cache(\d)_r\d\s+residual=\S+\s+info=(\S+)\s+DP/SP/HP/low=(\S+)\s+potrf_s=(\S+)\s+Tflops=(\S+)',l)
    if m and m.group(8)!='-': d[(m.group(1),m.group(2),m.group(3),int(m.group(4)))].append((float(m.group(8)),m.group(6),m.group(5)))
print(f"{'problem':16s} {'acc':7s} {'mode':8s} {'GEMMs DP/SP/HP/low':24s} | {'encode per GEMM':>16s} | {'encode once per tile':>20s} | gain")
for prob in ('k8_143360_2048','3d143k'):
    for acc,mode in (('1.0e-2','offline'),('1.0e-2','online'),('1.0e-3','online'),('1.0e-4','online'),('1.0e-4','offline')):
        a=d.get((prob,acc,mode,0),[]); b=d.get((prob,acc,mode,1),[])
        if not a or not b: continue
        ma=statistics.fmean(x[0] for x in a); mb=statistics.fmean(x[0] for x in b)
        print(f"{prob:16s} {acc:7s} {mode:8s} {a[0][1]:24s} | {'/'.join(f'{x[0]:.1f}' for x in a):>16s} | {'/'.join(f'{x[0]:.1f}' for x in b):>20s} | {100*(mb/ma-1):+.1f}%")
