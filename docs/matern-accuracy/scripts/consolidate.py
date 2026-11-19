# One table of every run of the Matern / paper campaign, and the list of runs that still have no result.
# usage: consolidate.py      Writes results_all.csv, remaining.list and MANIFEST.txt in ~/mx-runs/matern.
import re, glob, os, csv, collections, datetime
M = os.path.expanduser("~/mx-runs/matern"); R = os.path.expanduser("~/mx-runs")
pat = re.compile(r"(?P<name>(?P<prob>[kq]\d)_(?P<N>\d+)_(?P<NB>\d+)_(?P<acc>1\.0e-\d+)_(?P<mode>offline|online)_(?P<variant>\S+))\s+residual=(?P<residual>\S+)\s+info=(?P<info>\S+)\s+"
                 r"DP/SP/HP/low=(?P<gemms>\S+)\s+potrf_s=(?P<potrf_s>\S+)\s+Tflops=(?P<tflops>\S+)\s+(?P<verdict>\S+)\s+(?P<kernel>\S+)\s+wall_s=(?P<wall_s>\S+)")
PROB = {"k8": "matern-2d (1, 0.1, 0.5)", "k4": "st-3d-exp = matern-3d (1, 0.1, 0.5)", "q3": "st-3d-sqexp"}
rows = {}
for f in sorted(glob.glob(M + "/M_*.txt")):
    for l in open(f, errors="replace"):
        m = pat.match(l)
        if not m: continue
        d = m.groupdict()
        if d["gemms"] == "-": continue                       # the run died before the factorization (redone elsewhere)
        dp, sp, hp, low = d["gemms"].split("/")
        lad = ""
        if d["variant"].startswith("lad_"):
            try:
                t = open(f"{R}/{d['name']}.log", errors="replace").read(); x = re.findall(r"MX_LADDER GEMMs: (.*)", t); lad = x[-1].strip() if x else ""
            except OSError: pass
        rows[d["name"]] = dict(problem=PROB[d["prob"]], kind=d["prob"][1], N=d["N"], NB=d["NB"], requested_accuracy=d["acc"], mode=d["mode"].upper(), variant=d["variant"],
            residual="" if d["residual"] == "-" else d["residual"], potrf_info=d["info"], positive_definite="yes" if d["info"] == "0" else "no",
            gemm_fp64=dp, gemm_fp32=sp, gemm_fp16=hp, gemm_low=low, ladder=lad, potrf_s=d["potrf_s"], tflops=d["tflops"], wall_s=d["wall_s"], log=d["name"] + ".log", table=os.path.basename(f))
out = sorted(rows.values(), key=lambda r: (r["kind"], int(r["N"]), int(r["NB"]), r["requested_accuracy"], r["mode"], r["variant"]))
with open(M + "/results_all.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
# runs listed but without a result
lists = [f for f in glob.glob(M + "/*.list") if os.path.basename(f) not in ("smoke.list", "p1.list", "p2.list", "p3.list", "ptab1.list", "remaining.list")]
want = collections.OrderedDict()
for f in sorted(lists):
    for l in open(f):
        p = l.split()
        if len(p) >= 5: want["_".join(p[1:5])] = (os.path.basename(f), l.strip())
skip = [re.compile(x.strip()) for x in open(M + "/skip_tags")] if os.path.exists(M + "/skip_tags") else []
off = [(src, l) for n, (src, l) in want.items() if n not in rows and any(s.search(l.split()[4]) for s in skip)]
open(M + "/switched_off.list", "w").write("".join(l + "\n" for _, l in off))
miss = [(src, l) for n, (src, l) in want.items() if n not in rows and not any(s.search(l.split()[4]) for s in skip)]
open(M + "/remaining.list", "w").write("".join(l + "\n" for _, l in miss))
c = collections.Counter(src for src, _ in miss)
nolog = sum(not os.path.exists(f"{R}/{n}.log") for n in rows)
with open(M + "/MANIFEST.txt", "w") as fh:
    print(f"Matern / paper campaign, state at {datetime.datetime.now():%Y-%m-%d %H:%M}", file=fh)
    print(f"runs with a result: {len(rows)} (results_all.csv); positive definiteness lost in {sum(r['positive_definite'] == 'no' for r in out)}", file=fh)
    print(f"runs listed without a result: {len(miss)} (remaining.list) by list: {dict(c)}", file=fh)
    print(f"results whose log file is missing: {nolog}", file=fh)
    print(f"runs switched off (scale rule that never clamps; switched_off.list): {len(off)}", file=fh)
    for k, v in sorted(collections.Counter((r['problem'], r['N'], r['NB']) for r in out).items(), key=lambda x: (x[0][0], int(x[0][1]), int(x[0][2]))): print(f"  {k[0]:38s} N={k[1]:>6s} NB={k[2]:>4s}: {v} runs", file=fh)
print(open(M + "/MANIFEST.txt").read())
