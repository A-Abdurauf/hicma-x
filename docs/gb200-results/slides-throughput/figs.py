# Throughput figures in the style of the accuracy figures (docs/matern-accuracy/scripts/plots4.py):
# one panel per precision set, ONLINE solid with stars, OFFLINE dashed with triangles. usage: figs.py   (writes fig*.png next to it)
import os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from data import ONE, FOUR3D, FOUR2D, CACHE, SCAL, g8
HERE = os.path.dirname(os.path.abspath(__file__))
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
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
     "Tflop/s of the factorization, tile 2,048, GPU clock 1,965 MHz, one batch of 29 November. Colour: build. Solid with stars: ONLINE; dashed with triangles: OFFLINE. Higher is better.")

A3 = ["1e-4", "1e-6", "1e-8"]
draw("fig4_four3d.png", "Four GB200, N = 286,720, 3D squared exponential: Tflop/s against the requested accuracy", builds(FOUR3D, A3), A3, "Requested accuracy", LEG,
     "One run at a time on the 4 GPUs of a node, tile 2,048, GPU clock 1,965 MHz, 29-30 November. Colour: build. Solid with stars: ONLINE; dashed with triangles: OFFLINE.")

draw("fig5_four2d.png", "Four GB200, N = 286,720, 2D Matérn (1, 0.1, 0.5): the builds and the copies kept per tile",
     [("FP64/FP32/FP16", both(UP, FOUR2D, "up_no", A3) + both(PR, FOUR2D, "pr_no", A3) + both(EX, FOUR2D, "pr_hp", A3)),
      ("+ MXFP8  ·  upstream: FP8 per tile  ·  NVFP4 with both copies", both(UP, FOUR2D, "up_fp8", A3) + both(PR, FOUR2D, "pr_mx", A3) + both(EX, FOUR2D, "mx_both", A3) + both(NV, FOUR2D, "nv_both", A3))],
     A3, "Requested accuracy", LEG + [(EX, "experiment: FP16 copy (and MXFP8 codes) kept per tile"), (NV, "experiment: NVFP4 codes and FP16 copy kept")],
     "One run at a time on the 4 GPUs of a node, tile 2,048, 1,965 MHz, 30 November. The copies are an experiment patch, not in the pull request; PaRSEC then gets 50 % of the GPU memory.")

AC = ["1e-2", "1e-3", "1e-4", "1e-6", "1e-8"]
def cv(var, accs): return [(i, m, [CACHE[v].get((a, m)) for a in accs]) for i, v in var for m in ("ONLINE", "OFFLINE")]
def one(key, accs, ci): return [(ci, m, [ONE.get((a, m), {}).get(key) for a in accs]) for m in ("ONLINE", "OFFLINE")]
draw("fig2_copies.png", "One GB200, N = 143,360, 2D Matérn: casting a tile once instead of in every GEMM",
     [("FP64/FP32/FP16", cv([(PR, "no_c00"), (EX, "no_c01")], AC)),
      ("+ MXFP8", one("pr_mx", AC, PR) + cv([(NV, "mx_c10"), (EX, "mx_c11")], AC)),
      ("+ NVFP4", one("pr_nv", AC, PR) + cv([(NV, "nv_c10"), (EX, "nv_c11")], AC))],
     AC, "Requested accuracy", [(PR, "cast in every GEMM (pull request 15)"), (NV, "low-tier codes kept per tile"), (EX, "FP16 copy kept too")],
     "Experiment patch on pull request 15, means of two runs, 4 runs at once, 1,965 MHz, 30 November; the per-GEMM lines of the MXFP8 and NVFP4 panels are from the batch of 29 November. Same residuals with and without the copies.")

GP = [1, 2, 4]
def sc(who, a, m, ci): return (ci, m, [SCAL.get((who, a, m, g)) for g in GP])
draw("fig3_gpus.png", "One to four GB200 at N = 143,360, 3D squared exponential (GPU clock 1,200 MHz, 17-18 November)",
     [("FP16 only  ·  1e-2", [sc("upstream", "1e-2", "OFFLINE", UP), sc("branch", "1e-2", "OFFLINE", PR)]),
      ("FP32 + FP16  ·  1e-4", [sc("upstream", "1e-4", "ONLINE", UP), sc("branch", "1e-4", "ONLINE", PR)]),
      ("FP32 + FP16  ·  1e-6", [sc("upstream", "1e-6", "OFFLINE", UP), sc("branch", "1e-6", "OFFLINE", PR)])],
     ["1 GPU", "2 GPUs", "4 GPUs"], "GPUs of one node", [(UP, "upstream main"), (PR, "branch mx-formats (the casts of the pull request)")],
     "No low tier. These runs are at 1,200 MHz and are not comparable with the other figures (1,965 MHz). The relative error at N = 40,960 is the same on one and on four GPUs.")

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
