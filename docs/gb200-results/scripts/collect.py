#!/usr/bin/env python3
"""Collect the run logs of ~/mx-runs into one JSON list (stdout).
usage: collect.py [prefix ...]   e.g. collect.py 3d143k 3d40k 2d40k"""
import glob, json, os, re, sys
ansi = re.compile(r'\x1b\[[0-9;]*m')
out = []
for prefix in (sys.argv[1:] or ['']):
    for log in sorted(glob.glob(os.path.expanduser(f'~/mx-runs/{prefix}*.log'))):
        name = os.path.basename(log)[:-4]
        m = re.match(r'([0-9a-z]+)_([0-9.e+-]+)_(online|offline)_(.+)$', name)
        if not m: continue
        t = ansi.sub('', open(log, errors='replace').read())
        def last(pat, cast=str):
            f = re.findall(pat, t)
            return cast(f[-1]) if f else None
        g = re.findall(r'Number_of_GEMMs: DENSE_DP= (\d+) DENSE_SP= (\d+) DENSE_HP= (\d+) DENSE_FP8= (\d+)', t)
        r = dict(problem=m.group(1), acc=float(m.group(2)), mode=m.group(3), variant=m.group(4),
                 residual=last(r'result_accuracy= ([0-9.e+-]+)', float),
                 info=last(r'\(info = (-?\d+)\)', int) or 0,
                 potrf_s=last(r'TIME\(s\)\s+([0-9.]+) : hicma_parsec_cholesky', float),
                 tflops=last(r'([0-9.]+) Tflops', float),
                 wall_s=last(r'wall_seconds= (\d+)', int),
                 kernel=last(r'DENSE_FP8 GEMMs: format= \S+ executed= (\S+ kernel= \S+)'),
                 conversions=last(r'Number_of_Datatype_Conversions= (\d+)', int),
                 crashed=bool(re.search(r'Segmentation fault|MPI_ERRORS_ARE_FATAL', t)),
                 retries=len(glob.glob(log + '.failed.*')))
        if g: r.update(dp=int(g[-1][0]), sp=int(g[-1][1]), hp=int(g[-1][2]), low=int(g[-1][3]))
        if r['residual'] == 0.0: r['residual'] = None      # printed as 0 without --check
        try:
            rows = [l.split(', ') for l in open(log + '.gpu').read().split('\n') if l.strip()]
            # The factorization: the longest unbroken stretch of samples above 5 %
            # (the device setup shows as a short blip seconds earlier)
            u = [float(x[0]) for x in rows]; seg = []; cur = []
            for v in u + [0.0]:
                if v > 5: cur.append(v)
                else:
                    if len(cur) > len(seg): seg = cur
                    cur = []
            if seg:
                r.update(util_mean=round(sum(seg) / len(seg), 1), util_max=max(seg),
                         power_peak=max(float(x[2]) for x in rows), mem_peak_gb=round(max(float(x[1]) for x in rows) / 1024, 1))
        except (OSError, ValueError, IndexError):
            pass
        out.append(r)
json.dump(out, sys.stdout, indent=0)
