# Throughput numbers of every campaign, read from the tables of docs/gb200-results (no number is typed here).
import re, os, collections
G = os.path.dirname(os.path.abspath(__file__)) + "/.."
T = G + "/tables/"
ACC = lambda s: s.replace("1.0e-", "1e-")
def fl(x):
    x = x.strip().replace("\\*", "").replace("*", "")
    return float(x) if x else None
def mean(s):
    v = [float(x) for x in s.strip().replace("*", "").split("/")]
    return sum(v) / len(v)

md = open(G + "/RESULTS_2026-11-29.md").read()
def table(section, nth=0):
    body = md.split(section, 1)[1]
    blocks = re.findall(r"((?:^\| 1e-.*\n)+)", body, re.M)
    return [[c.strip() for c in l.strip().strip("|").split("|")] for l in blocks[nth].strip().split("\n")]
# one GPU, 2D Matern, N = 143,360 (1965 MHz): (acc, MODE) -> dict
ONE = {(r[0], r[1]): dict(up_no=fl(r[2]), pr_no=fl(r[3]), up_fp8=fl(r[5]), pr_fp8=fl(r[6]), pr_mx=fl(r[8]), pr_nv=fl(r[9])) for r in table("### 1.2 One GPU")}
ONE_ERR = {(r[0], r[1]): dict(no=r[2], fp8=r[3], mx=r[4]) for r in table("### 1.2 One GPU", 1)}
# four GPUs, 3D squared exponential, N = 286,720
FOUR3D = {(r[0], r[1]): dict(up_no=fl(r[2]), pr_no=fl(r[3]), up_fp8=fl(r[5]), pr_fp8=fl(r[6]), pr_mx=fl(r[8]), pr_nv=fl(r[9])) for r in table("### 1.1 Four GPUs")}

cast = open(T + "CAST_experiments.txt").read()
def sect(n):
    return re.split(r"^## \d+\. ", cast, flags=re.M)[n]
# four GPUs, 2D Matern, N = 286,720 (section 13)
FOUR2D = {}
for l in sect(13).split("\n"):
    m = re.match(r"(1\.0e-\d)\s+(offline|online)\s+\|(.*)", l)
    if m:
        c = [x.strip() for x in m.group(3).split("|")]
        FOUR2D[(ACC(m.group(1)), m.group(2).upper())] = dict(up_no=mean(c[0]), up_fp8=mean(c[1]), pr_no=mean(c[2]), pr_hp=mean(c[4]), pr_mx=mean(c[5]), mx_both=mean(c[6]), nv_both=mean(c[7]))
# one GPU, copies kept per tile (section 10), 2D Matern: variant -> (acc, MODE) -> Tflop/s; a repeated row replaces the first one
CACHE = collections.defaultdict(dict)
cur = None
for l in sect(10).split("\n"):
    if "no low tier, without" in l: cur = ("no_c00", "no_c01")
    elif "MXFP8 encoded once, without" in l: cur = ("mx_c10", "mx_c11")
    elif "NVFP4 encoded once, without" in l: cur = ("nv_c10", "nv_c11")
    m = re.match(r"2D Matern\s+(1\.0e-\d)\s+(offline|online)\s+\S+\s+\|\s*(\S+)\s+\|\s*(\S+)\s+\|", l)
    if m and cur:
        CACHE[cur[0]][(ACC(m.group(1)), m.group(2).upper())] = mean(m.group(3)); CACHE[cur[1]][(ACC(m.group(1)), m.group(2).upper())] = mean(m.group(4))
# one GPU, 2D Matern: the low tier encoded in every GEMM, experiment build of 30 November (sections 2 and 9): "mx"/"nv" -> (acc, MODE) -> Tflop/s
PERGEMM = {"mx": {}, "nv": {}}
for l in sect(2).split("(first attempt")[0].split("\n"):
    m = re.match(r"k8_143360_2048\s+(1\.0e-\d)\s+(offline|online)\s+\S+\s+\|\s*(\S+)\s+\|", l)
    if m: PERGEMM["mx"][(ACC(m.group(1)), m.group(2).upper())] = mean(m.group(3))
for l in sect(9).split("\n"):
    m = re.match(r"2D Matern\s+(1\.0e-\d)\s+(offline|online)\s+\S+\s+\|\s*(\S+)\s+\|", l)
    if m: PERGEMM["nv"][(ACC(m.group(1)), m.group(2).upper())] = mean(m.group(3))
# one GPU, tile size (section 12): variant -> acc -> {1024, 2048, 4096: Tflop/s}; relative errors at N = 40,960 from the residual lines
TILE = collections.defaultdict(dict)
for l in sect(12).split("\n"):
    m = re.match(r"(1\.0e-\d)\s+(.*?)\s+\|\s*([0-9.]+)\s+\|\s*([0-9.]+)\s+\|\s*([0-9.]+)\s+\|", l)
    if m: TILE[m.group(2).strip()][ACC(m.group(1))] = {1024: float(m.group(3)), 2048: float(m.group(4)), 4096: float(m.group(5))}
TILE_ERR = {}
for l in open(T + "CAST_tile_size_residuals_40k_lines.txt"):
    m = re.match(r"k8_40960_(\d+)_(1\.0e-\d)_online_nbr_(no|mx)_\S+\s+residual=(\S+)", l)
    if m: TILE_ERR[(m.group(3), ACC(m.group(2)), int(m.group(1)))] = float(m.group(4))
# 18 November (1200 MHz): one to four GPUs at N = 143,360, 3D squared exponential
SCAL = {}
for f, who in (("SC_scaling.txt", "branch"), ("SM_scaling_main.txt", "upstream")):
    for l in open(T + f):
        m = re.match(r"3d143k_(1\.0e-\d)_(offline|online)_g(\d)_nofp8(_main)?\s.*Tflops=(\S+)", l)
        if m and (who == "upstream") == bool(m.group(4)): SCAL[(who, ACC(m.group(1)), m.group(2).upper(), int(m.group(3)))] = float(m.group(5))
GAINS = [l.strip().split("|") for l in open(G + "/slides/gains.txt") if l.strip()]   # case | low tier | initial | now | gain | relative error (1200 MHz)
for c, low, ini, now, g, e in GAINS:
    if low == "none": a, m_ = c.split(); SCAL.setdefault(("upstream", a, m_, 1), float(ini))
# eight GPUs (30 November): key without the repeat suffix -> list of Tflop/s
G8 = collections.defaultdict(list)
for l in open(T + "G8_lines.txt"):
    m = re.search(r"Tflops=([0-9.]+)", l)                      # a run that crashed has "Tflops=-"
    if l.startswith("k8_") and m: G8[re.sub(r"_r\d$", "", l.split()[0])].append(float(m.group(1)))
def g8(mode, tag, n=286720):
    v = G8["k8_%d_2048_1.0e-4_%s_%s" % (n, mode, tag)]
    return sum(v) / len(v) if v else None
if __name__ == "__main__":
    print(len(ONE), len(ONE_ERR), len(FOUR3D), len(FOUR2D), {k: len(v) for k, v in CACHE.items()}, len(SCAL), len(G8))
    print(ONE[("1e-2", "ONLINE")], FOUR2D[("1e-4", "ONLINE")], CACHE["mx_c11"][("1e-2", "OFFLINE")], CACHE["no_c00"][("1e-2", "OFFLINE")], g8("online", "g8_n2_no"), g8("online", "g4_n1_no"))
    print(sorted(k for k in SCAL if k[1] == "1e-2"))

# ---- runs of the night of 30 November (all at the full clock)
def lines(name):
    return [l for l in open(T + name) if not l.startswith("#") and l.strip()]
# weak scaling in the form of the paper's Fig. 9: (gpus, N, "1e-4:online" | ... | "fp64") -> Tflop/s; FP64 share of the GEMMs of the fp64 runs
WS, WS_DP = {}, {}
for l in lines("WS_weak_scaling_lines.txt"):
    m = re.match(r"q3_(\d+)_2048_(1\.0e-\d+)_(offline|online)_ws_g(\d)(_fp64)?(?:_retry)?\s.*DP/SP/HP/low=(\S+).*Tflops=([0-9.]+)", l)
    if not m: continue
    key = (int(m.group(4)), int(m.group(1)), "fp64" if m.group(5) else ACC(m.group(2)) + ":" + m.group(3))
    WS[key] = float(m.group(7))
    if m.group(5): c = [int(x) for x in m.group(6).split("/")]; WS_DP[key[:2]] = c[0] / sum(c)
PEAK = float(re.search(r"dgemm n=16384 .*Tflops=([0-9.]+)", open(T + "WS_weak_scaling_lines.txt").read()).group(1))
def G8v(name):                       # mean of the runs of one name of G8_lines.txt (without the repeat suffix)
    v = G8[name]; return sum(v) / len(v) if v else None
# MXFP4 as a drop-in (branch mx-formats, one GPU): (N, acc, MODE, variant) -> (Tflop/s, relative error or None, info)
DROP = {}
for l in lines("FC_mxfp4_dropin_lines.txt"):
    m = re.match(r"k8_(\d+)_2048_(1\.0e-\d)_(offline|online)_mxb_(no|mxfp8|mxfp4|nvfp4)\s+residual=(\S+)\s+info=(\S+).*Tflops=([0-9.]+)", l)
    if m: DROP[(int(m.group(1)), ACC(m.group(2)), m.group(3).upper(), m.group(4))] = (float(m.group(7)), float(m.group(5)), m.group(6))
# unscaled FP8, PR against upstream, one GPU: (acc, MODE, "pr" | "up") -> (Tflop/s, info)
UNS = {}
for l in lines("FC_unscaled_fp8_lines.txt"):
    m = re.match(r"k8_143360_2048_(1\.0e-\d)_(offline|online)_(pr15|main)_fp8_unscaled_fc\s+residual=\S+\s+info=(\S+).*Tflops=([0-9.]+)", l)
    if m: UNS[(ACC(m.group(1)), m.group(2).upper(), "pr" if m.group(3) == "pr15" else "up")] = (float(m.group(5)), m.group(4))
# FP32 GEMM kernels at n = 2048, positive data: name -> (microseconds, error against the exact product in the Frobenius norm)
K32 = {}
for l in open(T + "EMU_fp32_fp64_emulation.txt"):
    m = re.match(r"n=2048 positive (.*?)\s+([0-9.]+) us\s+max err \S+\s+fro err (\S+)", l)
    if m: K32[m.group(1).strip()] = (float(m.group(2)), float(m.group(3)))

# ---- 1 December: the six configurations on one GPU (tables/PR2_emulation_and_copies_lines.txt)
# The configurations as redefined on 1 December: base = upstream with unscaled FP8; Tuned = the same tiers with the faster casts, the emulated
# FP32 GEMM and the FP16 copy kept; Tuned-MX = Tuned with MXFP8 in place of the unscaled FP8 (codes kept too). Kept aside: Tuned without a tier below FP16.
# CFG_T: Tflop/s at N = 143,360, CFG_E: relative error at N = 40,960; key (acc, MODE, tag); None = positive definiteness lost
CFG_T, CFG_E = {}, {}
for fn in ("PR2_emulation_and_copies_lines.txt", "FC_unscaled_fp8_lines.txt", "CFG2_configurations_lines.txt"):
    if not os.path.exists(T + fn): continue
    for l in lines(fn):
        m = re.match(r"k8_(\d+)_2048_(1\.0e-\d)_(offline|online)_(\S+)\s+residual=(\S+)\s+info=(\S+)\s+DP/SP/HP/low=\S+.*?Tflops=([0-9.]+)", l)
        if not m: continue
        n, a, mo, tag, rs, info, tf = m.groups(); key = (ACC(a), mo.upper(), tag)
        if n == "143360": CFG_T[key] = float(tf) if info == "0" else None
        elif n == "40960": CFG_E[key] = float(rs) if info == "0" else None
TAG_T = {"base": ("c2_Bu", "ov_Bu", "main_fp8_unscaled_fc"), "pr15": "pr15_fp8_unscaled_fc", "tuned": "c2_T", "tmx": "c2_TMX", "tmx_cp1": "c2_TMX_cp1", "nofp8": "c2_T_nofp8", "oz3": "c2_oz3", "oz7": "c2_oz7"}
TAG_E = {"base": "base_unscaled", "pr15": "c2_P_fp8u", "tuned": "c2_T", "tmx": "pr2_T_mx_cp", "nofp8": "pr2_T_no_cp"}
NR = "not run"
def _first(D, a, m, tags):      # the first tag that has a line: a float, None (positive definiteness lost) or NR
    for t in (tags if isinstance(tags, tuple) else (tags,)):
        if (a, m, t) in D: return D[(a, m, t)]
    return NR
def cfg_tv(a, m, name): return _first(CFG_T, a, m, TAG_T[name])
def cfg_ev(a, m, name): return _first(CFG_E, a, m, TAG_E[name])
def cfg_t(a, m, name): v = cfg_tv(a, m, name); return None if v == NR else v
def cfg_e(a, m, name): v = cfg_ev(a, m, name); return None if v == NR else v
# 4 GPUs at N = 286,720: (acc, MODE, variant) -> list of Tflop/s of the valid runs. T_fp8u: Tuned, MX_cp: Tuned-MX, T_cp: Tuned without a tier below FP16.
G4T = collections.defaultdict(list)
for fn in ("G4T_tuned_mx_lines.txt", "CFG2_g4_lines.txt"):
    if not os.path.exists(T + fn): continue
    for l in lines(fn):
        m = re.match(r"k8_286720_2048_(1\.0e-\d)_(offline|online)_(?:g4t|g4c)_(T_cp|MX_cp|T_nocp|MX_nocp|T|TMX)(?:_r\d)?\s.*info=(\S+)\s.*Tflops=([0-9.]+)", l)
        if m and m.group(4) == "0": G4T[(ACC(m.group(1)), m.group(2).upper(), {"T": "T_fp8u", "TMX": "MX_cp"}.get(m.group(3), m.group(3)))].append(float(m.group(5)))
