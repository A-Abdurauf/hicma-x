#!/usr/bin/env python3
"""Stream time of the GPU tasks of a PRINT_KERNEL_TIME run, by kind of task (and by tier for the GEMMs when the log has the decisions). usage: kt_types.py <log>..."""
import re,sys,os,statistics,collections
ansi=re.compile(r'\x1b\[[0-9;]*m')
pat=re.compile(r'Matrix \d+ (\w+) (-?\d+) (-?\d+) (-?\d+) end_time ([\d.]+) start_time ([\d.]+) task_exe_time ([\d.]+) .*?gpu_exe_time ([\d.]+)')
TIER={1:'FP64',2:'FP32',5:'FP16',6:'low'}
for fn in sys.argv[1:]:
    txt=ansi.sub('',open(fn,errors='replace').read()); lines=txt.splitlines(); dec=None
    for i,l in enumerate(lines):
        if l.startswith('decisions: DENSE_DP'):
            dec=[]
            for r in lines[i+1:]:
                t=r.split()
                if not t or not all(x.isdigit() for x in t): break
                dec.append([int(x) for x in t])
    by=collections.defaultdict(list)
    for m in pat.finditer(txt):
        k=m.group(1); g=1e6*float(m.group(8))
        if k=='GEMM' and dec: k='GEMM '+TIER.get(dec[int(m.group(2))][int(m.group(3))],'?')
        by[k].append(g)
    tf=re.findall(r'hicma_parsec_cholesky.*?([\d.]+) Tflops',txt); tm=re.findall(r'TIME\(s\)\s+([\d.]+) : hicma_parsec_cholesky',txt)
    tot=sum(sum(v) for v in by.values())
    print(f"{os.path.basename(fn).replace('.log',''):44s} {float(tf[-1]) if tf else 0:7.1f} Tflop/s, factorization {float(tm[-1]) if tm else 0:.2f} s; stream time by task:")
    for k in sorted(by, key=lambda k:-sum(by[k])):
        v=by[k]; print(f"      {k:10s} {len(v):6d} tasks  mean {statistics.fmean(v):8.1f} us  median {statistics.median(v):8.1f} us  total {sum(v)/1e6:6.2f} s ({100*sum(v)/tot:4.1f} %)")
