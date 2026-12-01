# Throughput figures in the style of the accuracy figures (docs/matern-accuracy/scripts/plots4.py):
# one panel per precision set, ONLINE solid with stars, OFFLINE dashed with triangles. usage: figs.py   (writes fig*.png next to it)
import os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from data import ONE, FOUR3D, FOUR2D, CACHE, PERGEMM, TILE, g8
HERE = os.path.dirname(os.path.abspath(__file__))
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#9cc3ee"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "center", "legend.frameon": False})
MODE = {"ONLINE": dict(ls="-", marker="*", ms=10.5), "OFFLINE": dict(ls=(0, (4, 2.2)), marker="v", ms=8)}

def draw(name, title, panels, xt, xlabel, legend, foot, modes=("ONLINE", "OFFLINE")):
    """panels: [(panel title, [(colour index, mode, [y per x tick or None])])]; legend: [(colour index, label)]"""
    n = len(panels)
    f, axs = plt.subplots(1, n, figsize=(16.7, 5.6), sharey=True, squeeze=False)
    for j, (pt, lines) in enumerate(panels):
        ax = axs[0][j]; ax.set_title(pt)
        for ci, mode, ys in lines:
            st = MODE[mode]
            px = [i for i, y in enumerate(ys) if y is not None]; py = [y for y in ys if y is not None]
            ax.plot(px, py, color=C[ci], lw=2.0, ls=st["ls"] if len(px) > 1 else "none", marker=st["marker"], ms=st["ms"], mec=SURF, mew=0.9, zorder=3 + ci, clip_on=False)
        ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_xticks(range(len(xt))); ax.set_xticklabels(xt); ax.set_xlabel(xlabel); ax.set_xlim(-0.3, len(xt) - 0.7)
        if j == 0: ax.set_ylabel("Tflop/s")
    axs[0][0].set_ylim(bottom=0)
    h = [Line2D([], [], color=C[ci], lw=2.0, ls=MODE[m]["ls"], marker=MODE[m]["marker"], ms=MODE[m]["ms"], mec=SURF, mew=0.9, label=f"{lab}: {m}") for ci, lab, *mm in legend for m in (mm[0] if mm else modes)]
    f.legend(handles=h, loc="upper center", ncol=len(legend), bbox_to_anchor=(0.5, 0.925), fontsize=10, handlelength=3.0, columnspacing=1.8)
    f.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=13.5, fontweight="bold")
    f.text(0.01, 0.012, foot, fontsize=9, color=INK2, ha="left", va="bottom")
    f.tight_layout(rect=(0, 0.075, 1, 0.83))
    f.savefig(os.path.join(HERE, name), dpi=144); plt.close(f)

def both(ci, table, key, accs):
    return [(ci, m, [table.get((a, m), {}).get(key) for a in accs]) for m in ("ONLINE", "OFFLINE")]

A8 = ["1e-%d" % i for i in range(2, 10)]
UP, PR, EX, NV = 0, 1, 2, 3
def builds(table, accs, lowsets=True):
    p = [("FP64/FP32/FP16", both(UP, table, "up_no", accs) + both(PR, table, "pr_no", accs)),
         ("+ FP8 scaled per tile", both(UP, table, "up_fp8", accs) + both(PR, table, "pr_fp8", accs)),
         ("+ MXFP8  ·  upstream: FP8 per tile", both(UP, table, "up_fp8", accs) + both(PR, table, "pr_mx", accs)),
         ("+ NVFP4  ·  upstream: FP8 per tile", both(UP, table, "up_fp8", accs) + both(PR, table, "pr_nv", accs))]
    return p
LEG = [(UP, "upstream main"), (PR, "pull request 15")]

draw("fig1_onegpu.png", "One GB200, N = 143,360, 2D Matérn (1, 0.1, 0.5): Tflop/s against the requested accuracy", builds(ONE, A8), A8, "Requested accuracy", LEG,
     "Tflop/s of the factorization, tile 2,048, one batch of 29 November. Colour: build. Solid with stars: ONLINE; dashed with triangles: OFFLINE. Higher is better.")

A3 = ["1e-4", "1e-6", "1e-8"]
draw("fig4_four3d.png", "Four GB200, N = 286,720, 3D squared exponential: Tflop/s against the requested accuracy", builds(FOUR3D, A3), A3, "Requested accuracy", LEG,
     "One run at a time on the 4 GPUs of a node, tile 2,048, 29-30 November. Colour: build. Solid with stars: ONLINE; dashed with triangles: OFFLINE.")

def bars(name, title, panels, groups, series, foot, gain=None):
    """Grouped bars. panels: [(panel title, {series key: [value per group or None]})]; series: [(key, colour index, legend label)];
    gain=(base key, top key): the top bar is labelled with its value and its gain over the base bar."""
    n = len(panels); k = len(series); w = 0.8 / k
    f, axs = plt.subplots(1, n, figsize=(16.7, 5.6), sharey=True, squeeze=False)
    top = max(y for _, v in panels for ys in v.values() for y in ys if y is not None)
    for j, (pt, vals) in enumerate(panels):
        ax = axs[0][j]; ax.set_title(pt)
        for q, (key, ci, lab) in enumerate(series):
            for g, y in enumerate(vals.get(key, [None] * len(groups))):
                if y is None: continue
                x = g + (q - (k - 1) / 2) * w
                ax.bar(x, y, w * 0.9, color=C[ci], zorder=3)
                t, bold = f"{y:.0f}", False
                if gain and key == gain[1] and vals[gain[0]][g]: t, bold = f"{y:.0f}\n{100 * (y / vals[gain[0]][g] - 1):+.0f}%", True
                ax.text(x, y + 0.012 * top, t, ha="center", va="bottom", fontsize=9.5 if k < 4 else 8, rotation=0 if k < 4 else 90,
                        fontweight="bold" if bold else "normal", color=INK if bold else INK2, linespacing=1.1)
        ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups); ax.set_xlim(-0.55, len(groups) - 0.45)
        if j == 0: ax.set_ylabel("Tflop/s")
    axs[0][0].set_ylim(0, top * 1.2)
    h = [plt.Rectangle((0, 0), 1, 1, color=C[ci], label=lab) for _, ci, lab in series]
    f.legend(handles=h, loc="upper center", ncol=min(len(series), 3), bbox_to_anchor=(0.5, 0.93), fontsize=10.5, columnspacing=2.2, handlelength=1.6)
    f.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=13.5, fontweight="bold")
    f.text(0.01, 0.012, foot, fontsize=9, color=INK2, ha="left", va="bottom")
    f.tight_layout(rect=(0, 0.06, 1, 0.86 if len(series) <= 3 else 0.81))
    f.savefig(os.path.join(HERE, name), dpi=144); plt.close(f)

CASES = [("1e-2", "OFFLINE"), ("1e-2", "ONLINE"), ("1e-3", "ONLINE"), ("1e-4", "ONLINE")]
col = lambda d: [d.get(c) for c in CASES]
bars("fig2_copies.png", "One GB200, N = 143,360, 2D Matérn: casting a tile once instead of in every GEMM",
     [("FP64/FP32/FP16", {"per": col(CACHE["no_c00"]), "copy": col(CACHE["no_c01"])}),
      ("+ MXFP8", {"per": col(PERGEMM["mx"]), "copy": col(CACHE["mx_c11"])}),
      ("+ NVFP4", {"per": col(PERGEMM["nv"]), "copy": col(CACHE["nv_c11"])})],
     [f"{a}\n{m}" for a, m in CASES], [("per", PR, "cast in every GEMM (as in pull request 15)"), ("copy", EX, "copies kept per tile and reused (--tile_copies)")],
     "Copies kept per tile and per GPU: the FP16 copy, and the MXFP8 or NVFP4 codes in the two right panels. Means of two runs, 30 November. Same residuals with and without the copies.",
     gain=("per", "copy"))

def four(mode): return {k: [FOUR2D[(a, mode)][k] for a in A3] for k in ("up_no", "pr_no", "pr_hp", "pr_mx", "mx_both")}
bars("fig5_four2d.png", "Four GB200, N = 286,720, 2D Matérn (1, 0.1, 0.5): upstream, the pull request, and the copies kept per tile",
     [("ONLINE", four("ONLINE")), ("OFFLINE", four("OFFLINE"))], A3,
     [("up_no", UP, "upstream, no low tier"), ("pr_no", PR, "pull request 15, no low tier"),
      ("pr_hp", EX, "no low tier, FP16 copy kept"), ("pr_mx", NV, "pull request 15, MXFP8"), ("mx_both", 4, "MXFP8, codes and FP16 copy kept")],
     "One run at a time on the 4 GPUs of a node, tile 2,048, 30 November; x axis: requested accuracy. The copies are the option --tile_copies of the next pull request.")

def tile(v): return {str(nb): [TILE[v][a][nb] for a in A3] for nb in (1024, 2048, 4096)}
bars("fig7_tile.png", "One GB200, N = 143,360, 2D Matérn, ONLINE: Tflop/s for three tile sizes",
     [("FP64/FP32/FP16", tile("no low tier")), ("+ MXFP8", tile("MXFP8 as in the PR"))], A3,
     [("1024", UP, "tile 1,024 (140 x 140 tiles)"), ("2048", PR, "tile 2,048 (70 x 70 tiles)"), ("4096", EX, "tile 4,096 (35 x 35 tiles)")],
     "Pull request 15, cast in every GEMM, one run each, 30 November; x axis: requested accuracy. The percentage on the green bar is tile 4,096 against tile 2,048.",
     gain=("2048", "4096"))

def pair(ci, m, a, b): return (ci, m, [a, b])
F = lambda k, m: FOUR2D[("1e-4", m)][k]
draw("fig6_eight.png", "Four and eight GB200 at N = 286,720, 2D Matérn (1, 0.1, 0.5), requested accuracy 1e-4",
     [("FP64/FP32/FP16", [pair(UP, "ONLINE", g8("online", "g4_n1_mainno"), g8("online", "g8_n2_mainno")), pair(UP, "OFFLINE", g8("offline", "g4_n1_mainno"), g8("offline", "g8_n2_mainno")),
                          pair(PR, "ONLINE", g8("online", "g4_n1_no"), g8("online", "g8_n2_no")), pair(PR, "OFFLINE", g8("offline", "g4_n1_no"), g8("offline", "g8_n2_no"))]),
      ("+ MXFP8  ·  upstream: FP8 per tile  ·  NVFP4 on eight", [pair(UP, "ONLINE", F("up_fp8", "ONLINE"), g8("online", "g8_n2_mainfp8")), pair(UP, "OFFLINE", F("up_fp8", "OFFLINE"), g8("offline", "g8_n2_mainfp8")),
                          pair(PR, "ONLINE", g8("online", "g4_n1_mxfp8"), g8("online", "g8_n2_mxfp8")), pair(PR, "OFFLINE", F("pr_mx", "OFFLINE"), g8("offline", "g8_n2_mxfp8")),
                          pair(NV, "ONLINE", None, g8("online", "g8_n2_nvfp4"))])],
     ["4 GPUs, one node", "8 GPUs, two nodes"], "", LEG + [(NV, "pull request 15, NVFP4", ("ONLINE",))],
     "Two nodes with one MPI rank and 4 GPUs each, tiles sent host to host over RoCE; both builds with the PaRSEC patch. Means of 1 to 3 runs, 30 November. Low-tier points on 4 GPUs other than MXFP8 ONLINE: batch of 29-30 November.")
print("figures written")

# ---------------------------------------------------------------- figures of the night of 30 November
from data import WS, WS_DP, PEAK, G8v, DROP, UNS, K32

def weak():
    """Weak scaling in the form of Fig. 9 of the paper: Tflop/s against the matrix size on 1, 4 and 8 GPUs."""
    col = {"1e-4": "#2ca02c", "1e-6": "#ff7f0e", "1e-8": "#1f77b4"}; red = "#d62728"
    f, axs = plt.subplots(1, 3, figsize=(16.7, 5.9))
    for ax, (g, lab) in zip(axs, ((1, "(a) 1 GB200 GPU"), (4, "(b) 4 GB200 GPUs, one node"), (8, "(c) 8 GB200 GPUs, two nodes"))):
        Ns = sorted({n for (gg, n, c) in WS if gg == g}); x = list(range(len(Ns))); last = {}
        for acc in ("1e-4", "1e-6", "1e-8"):
            for mode in ("online", "offline"):
                ys = [WS.get((g, n, acc + ":" + mode)) for n in Ns]; st = MODE[mode.upper()]
                px = [i for i, y in zip(x, ys) if y is not None]; py = [y for y in ys if y is not None]
                ax.plot(px, py, color=col[acc], lw=1.9, ls=st["ls"], marker=st["marker"], ms=st["ms"], mec=SURF, mew=0.8, zorder=4)
                last[(acc, mode)] = ys[-1]
        fy = [WS.get((g, n, "fp64")) for n in Ns]
        ax.plot(x, fy, color=red, lw=1.9, marker="*", ms=10.5, mec=SURF, mew=0.8, zorder=5)
        ax.axhline(PEAK * g, color=red, ls=(0, (5, 3)), lw=1.3, zorder=2)
        xe = x[-1] + 0.12
        ax.text(xe, fy[-1], f"{100 * fy[-1] / (PEAK * g):.0f}%", color=red, fontsize=9, va="center", fontweight="bold")
        for acc in ("1e-4", "1e-6", "1e-8"):
            on, off = last[(acc, "online")], last[(acc, "offline")]
            if on and off: ax.text(xe, (on + off) / 2, f"{on / off:.1f}X", color=col[acc], fontsize=9, va="center", fontweight="bold")
        on4 = last[("1e-4", "online")]
        if on4: ax.annotate(f"{on4 / fy[-1]:.1f}X", (x[-1], on4), (x[-1] - 0.1, on4 * 1.045), fontsize=10, fontweight="bold", ha="center", color=INK)
        ax.set_xticks(x); ax.set_xticklabels([str(n) for n in Ns], rotation=35, ha="right"); ax.set_xlim(-0.3, x[-1] + 0.85); ax.set_ylim(bottom=0)
        ax.set_xlabel("Matrix Size"); ax.set_ylabel("Performance (Tflop/s)"); ax.set_title(lab); ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    h = [Line2D([], [], color=col[a], lw=1.9, ls=MODE[m]["ls"], marker=MODE[m]["marker"], ms=MODE[m]["ms"], mec=SURF, label=f"{a.replace('1e-', '1e-0')}: {m}") for a in col for m in ("ONLINE", "OFFLINE")]
    h += [Line2D([], [], color=red, lw=1.9, marker="*", ms=10.5, mec=SURF, label="FP64 (accuracy 1e-16)"), Line2D([], [], color=red, lw=1.3, ls=(0, (5, 3)), label=f"Peak FP64 ({PEAK:.1f} Tflop/s per GPU, measured DGEMM)")]
    f.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.94), fontsize=10, handlelength=3.0, columnspacing=1.8)
    f.suptitle("Weak scaling on GB200 in the form of Fig. 9 of the paper: 3D squared exponential, tile 2,048, low tier MXFP8", x=0.01, y=0.995, ha="left", fontsize=13.5, fontweight="bold")
    lo = min(WS_DP.values())
    f.text(0.01, 0.012, f"Pull request 15 (with the PaRSEC patch for two nodes), one run each, 30 November. Right of each panel: ONLINE over OFFLINE, and FP64 as a share of the peak. FP64 line: {100 * lo:.0f} to 100 % of its GEMMs in FP64.", fontsize=9, color=INK2, ha="left", va="bottom")
    f.tight_layout(rect=(0, 0.05, 1, 0.83)); f.savefig(os.path.join(HERE, "fig9_weak.png"), dpi=144); plt.close(f)
weak()

A3f = [("1e-4", "1.0e-4"), ("1e-6", "1.0e-6"), ("1e-8", "1.0e-8")]
def eight(mode):
    q = "k8_286720_2048_"; d = {"g4": [], "up8": [], "pr8": [], "mx8": []}
    for a, al in A3f:
        t4, tu, tp, tm = ("g4_n1_no", "g8_n2_mainno", "g8_n2_no", "g8_n2_mxfp8") if a == "1e-4" else ("g4g_pr_no", "g8g_main_no", "g8g_pr_no", "g8g_pr_mx")
        for k, t in zip(("g4", "up8", "pr8", "mx8"), (t4, tu, tp, tm)): d[k].append(G8v(f"{q}{al}_{mode}_{t}"))
    return d
bars("fig8_eight_acc.png", "Four and eight GB200 at N = 286,720, 2D Matérn (1, 0.1, 0.5)", [("ONLINE", eight("online")), ("OFFLINE", eight("offline"))], [a for a, _ in A3f],
     [("g4", 5, "4 GPUs, one node: pull request 15, no low tier"), ("up8", UP, "8 GPUs, two nodes: upstream, no low tier"), ("pr8", PR, "8 GPUs: pull request 15, no low tier"), ("mx8", NV, "8 GPUs: pull request 15, MXFP8")],
     "Cast in every GEMM (no copies), one MPI rank and 4 GPUs per node, means of 1 to 3 runs, 30 November; x axis: requested accuracy.")

A4 = ["1e-2", "1e-4", "1e-6", "1e-8"]
def drop(mode): return {v: [DROP.get((143360, a, mode, v), (None,))[0] for a in A4] for v in ("no", "mxfp8", "mxfp4", "nvfp4")}
bars("fig10_mxfp4.png", "One GB200, N = 143,360, 2D Matérn: MXFP4 as a drop-in for MXFP8 (cast and encode in every GEMM)", [("ONLINE", drop("ONLINE")), ("OFFLINE", drop("OFFLINE"))], A4,
     [("no", PR, "no low tier (FP16)"), ("mxfp8", NV, "MXFP8 (cuBLASLt kernel)"), ("mxfp4", EX, "MXFP4 (CUTLASS kernel)"), ("nvfp4", 4, "NVFP4 (cuBLASLt kernel)")],
     "Branch mx-formats, no-saturation scale rule for MXFP8 and MXFP4, no copies kept, PaRSEC at 95 % of the GPU memory, one run each, 30 November; x axis: requested accuracy.")

AU = ["1e-4", "1e-5", "1e-6", "1e-7", "1e-8", "1e-9"]
def uns(mode): return {w: [UNS[(a, mode, w)][0] if (a, mode, w) in UNS and UNS[(a, mode, "pr")][1] == "0" else None for a in AU] for w in ("up", "pr")}
bars("fig11_unscaled.png", "One GB200, N = 143,360, 2D Matérn: unscaled FP8 as the low tier, pull request against upstream", [("ONLINE", uns("ONLINE")), ("OFFLINE", uns("OFFLINE"))], AU,
     [("up", UP, "upstream main, unscaled FP8"), ("pr", PR, "pull request 15, unscaled FP8")],
     "--fp8_scaling 0, one run each, 30 November; x axis: requested accuracy. Cases that lose positive definiteness are left out (1e-2, 1e-3, and 1e-4 ONLINE); one upstream run failed at start-up.", gain=("up", "pr"))

def fp32k():
    names = [("cublasSgemm as it is", "SGEMM\nas it is"), ("cublasSgemm, 2 chunks along k", "SGEMM\n2 chunks"), ("cublasSgemm, 4 chunks along k", "SGEMM\n4 chunks"), ("cublasSgemm, 8 chunks along k", "SGEMM\n8 chunks"),
             ("FP32 emulated by 3 x BF16", "3 x BF16\nemulation"), ("FP32 emulated by 3 x BF16, eager, 2 chunks", "3 x BF16\n2 chunks")]
    f, axs = plt.subplots(1, 2, figsize=(16.7, 5.6))
    for ax, (j, title, fmt, scale) in zip(axs, ((0, "Time of one FP32 GEMM (microseconds)", "{:.0f}", 1.0), (1, "Error against the exact product (Frobenius norm, x 1e-7)", "{:.2f}", 1e7))):
        ys = [K32[k][j] * scale for k, _ in names]
        for i, y in enumerate(ys):
            ax.bar(i, y, 0.62, color=C[EX] if "BF16" in names[i][0] else C[PR], zorder=3)
            ax.text(i, y + 0.012 * max(ys), fmt.format(y), ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=INK)
        ax.set_xticks(range(len(names))); ax.set_xticklabels([n for _, n in names]); ax.set_title(title); ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.set_ylim(0, max(ys) * 1.15)
    f.suptitle("FP32 GEMM at tile size (2,048 x 2,048, k = 2,048) on one GB200: cuBLAS as it is, the chunked sum, and cuBLAS's emulation on tensor cores", x=0.01, y=0.995, ha="left", fontsize=13.5, fontweight="bold")
    f.text(0.01, 0.012, "C = A B^T with positive entries (the worst case for a sum in one pass), one stream, 30 November. Orange: cublasSgemm, not on tensor cores. Green: CUBLAS_FP32_EMULATED_BF16X9_MATH, each operand split in three BF16 pieces.", fontsize=9, color=INK2, ha="left", va="bottom")
    f.tight_layout(rect=(0, 0.06, 1, 0.93)); f.savefig(os.path.join(HERE, "fig12_fp32.png"), dpi=144); plt.close(f)
fp32k()
print("night figures written")

# ---------------------------------------------------------------- 1 December: the six configurations
from data import cfg_t, cfg_e, G4T
A4c = ["1e-2", "1e-4", "1e-6", "1e-8"]
def cfgs(fn, names, mode): return {n: [fn(a, mode, n) for a in A4c] for n in names}
NAMES = [("base", UP, "base: upstream, unscaled FP8"), ("pr15", 5, "pull request 15: faster casts"), ("tuned", PR, "Tuned: + FP32 emulated, FP16 copy kept"), ("tmx", EX, "Tuned-MX: MXFP8 in place of unscaled FP8")]
bars("fig13_configs_thr.png", "One GB200, N = 143,360, 2D Matérn, medium correlation: Tflop/s of the base, Tuned and Tuned-MX configurations",
     [("OFFLINE", cfgs(cfg_t, [n for n, _, _ in NAMES], "OFFLINE")), ("ONLINE", cfgs(cfg_t, [n for n, _, _ in NAMES], "ONLINE"))], A4c, NAMES,
     "One run each, GPU clock set to 1,965 MHz; x axis: requested accuracy. No bar: positive definiteness lost with the unscaled FP8 (1e-2 in both modes, 1e-4 ONLINE).")

def errfig():
    names = [NAMES[0], NAMES[2], NAMES[3]]
    f, axs = plt.subplots(1, 2, figsize=(16.7, 5.6), sharey=True); w = 0.8 / len(names)
    for ax, mode in zip(axs, ("OFFLINE", "ONLINE")):
        for q, (n, ci, lab) in enumerate(names):
            for g, a in enumerate(A4c):
                y = cfg_e(a, mode, n); x = g + (q - (len(names) - 1) / 2) * w
                if y is None: ax.text(x, 2.2e-9, "fails", rotation=90, ha="center", va="bottom", fontsize=10, color=C[ci], fontweight="bold"); continue
                ax.bar(x, y, w * 0.9, color=C[ci], zorder=3)
                ax.text(x, y * 1.12, f"{y:.1e}", rotation=90, ha="center", va="bottom", fontsize=8.5, color=INK2)
        ax.set_yscale("log"); ax.set_ylim(2e-9, 6e-3); ax.set_title(mode); ax.grid(True, axis="y", which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_xticks(range(len(A4c))); ax.set_xticklabels(A4c); ax.minorticks_off(); ax.set_xlim(-0.55, len(A4c) - 0.45)
    axs[0].set_ylabel("Relative error (lower is better)")
    f.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C[ci], label=lab) for _, ci, lab in names], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.93), fontsize=10.5, columnspacing=2.2, handlelength=1.6)
    f.suptitle("One GB200, N = 40,960, 2D Matérn, medium correlation: relative error of the factorization", x=0.01, y=0.995, ha="left", fontsize=13.5, fontweight="bold")
    f.text(0.01, 0.012, "||A - L L^T|| / ||A||; x axis: requested accuracy. fails = positive definiteness lost. The copies kept per tile do not change the error.", fontsize=9, color=INK2, ha="left", va="bottom")
    f.tight_layout(rect=(0, 0.06, 1, 0.86)); f.savefig(os.path.join(HERE, "fig14_configs_err.png"), dpi=144); plt.close(f)
errfig()

if G4T:
    A3t = ["1e-2", "1e-4", "1e-6"]; mean = lambda v: sum(v) / len(v) if v else None
    def g4(mode): return {k: [mean(G4T.get((a, mode, k), [])) for a in A3t] for k in ("T_fp8u", "MX_cp")}
    bars("fig15_g4_tuned_mx.png", "Four GB200, N = 286,720, 2D Matérn, medium correlation: Tuned against Tuned-MX",
         [("OFFLINE", g4("OFFLINE")), ("ONLINE", g4("ONLINE"))], A3t,
         [("T_fp8u", PR, "Tuned (unscaled FP8)"), ("MX_cp", EX, "Tuned-MX (MXFP8)")],
         "One run at a time on the 4 GPUs of a node, GPU clock set to 1,965 MHz, 1 December; means of the valid runs. No bar: positive definiteness lost. x axis: requested accuracy.")
print("configuration figures written")
