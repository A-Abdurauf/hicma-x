# Reproduction of Fig. 3 of "Right Precision, Right Place: Runtime Adaptations for Mixed-Precision Cholesky Factorization":
# relative residual against the matrix size, 3D squared exponential, tile 1,024, accuracies 1e-4, 1e-6, 1e-8, OFFLINE and ONLINE.
# Top row: the paper's values, read from the vector graphics of its PDF (paper_fig3_values.json). Bottom row: this machine.
# usage: plots_paper.py <outdir> [<outdir2> ...]      Reads M_pfig3.txt.
import sys, os, re, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = os.environ.get("MXR") or os.path.expanduser("~/mx-runs")
OUTS = sys.argv[1:]
for o in OUTS: os.makedirs(o, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"1e-4": "#1baf7a", "1e-6": "#eb6834", "1e-8": "#2a78d6"}      # the paper's green / orange / blue, in the reference palette
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "center", "legend.frameon": False})
NS = list(range(8192, 65537, 8192))
MODE = {"ONLINE": dict(ls="-", marker="*", ms=10), "OFFLINE": dict(ls=(0, (4, 2.2)), marker="v", ms=7.5)}
paper = {tuple(k.split("|")[:3]) + (int(k.split("|")[3]),): v for k, v in json.load(open(R + "/matern/paper_fig3_values.json")).items()}

D = {}
import glob
for l in (x for f in sorted(glob.glob(R + "/matern/M_pfig3*.txt") + glob.glob(R + "/matern/M_pmx*.txt")) for x in open(f)):
    m = re.match(r"q3_(\d+)_1024_1\.0e-(\d)_(offline|online)_(\S+)\s+residual=(\S+)\s+info=(\S+)\s+DP/SP/HP/low=(\S+)", l)
    if not m or m.group(7) == "-": continue
    n, e, mode, tag, res, info, g = m.groups()
    D[(tag, f"1e-{e}", mode.upper(), int(n))] = (float(res) if res != "-" else None, int(info), [int(x) for x in g.split("/")])
print(len(D), "runs of ours")

def panel(ax, title, get):
    ax.set_title(title)
    for acc in ("1e-4", "1e-6", "1e-8"):
        for mode, st in MODE.items():
            px, py, lost = [], [], []
            for n in NS:
                v = get(acc, mode, n)
                if v is None: continue
                if v == "lost": lost.append(n)
                else: px.append(n); py.append(v)
            ax.plot(px, py, color=COL[acc], lw=1.9, ls=st["ls"], marker=st["marker"], ms=st["ms"], mec=SURF, mew=0.9)
            for n in lost: ax.plot([n], [6e-4], color=COL[acc], marker=st["marker"], ms=st["ms"], mec=INK, mew=1.0, ls="none", clip_on=False, zorder=20)
    ax.set_yscale("log"); ax.set_ylim(1.5e-9, 1e-3); ax.set_xlim(8192 - 3500, 65536 + 3500)
    ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.minorticks_off()
    ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS], rotation=45, ha="right")

def ours(tag):
    def g(acc, mode, n):
        r = D.get((tag, acc, mode, n))
        if r is None: return None
        return r[0] if r[1] == 0 and r[0] is not None else "lost"
    return g

f, axs = plt.subplots(3, 4, figsize=(19.5, 12.6), sharey=True, squeeze=False)
panel(axs[0][0], "Paper: FP64/FP32/FP16", lambda a, m, n: paper.get(("FP16", a, m, n)))
panel(axs[0][1], "Paper: FP64/FP32/FP16/FP8", lambda a, m, n: paper.get(("FP8", a, m, n)))
panel(axs[1][0], "GB200: FP64/FP32/FP16", ours("nofp8"))
panel(axs[1][1], "GB200: FP64/FP32/FP16/FP8, FP8 unscaled", ours("fp8_unscaled"))
panel(axs[1][2], "GB200: FP64/FP32/FP16/FP8, FP8 scaled per tile", ours("fp8"))
panel(axs[1][3], "GB200: FP64/FP32/FP16/MXFP8 (OCP rule)", ours("mxfp8"))
axs[0][3].axis("off")
# the paper's setup extended: one MX format in place of FP8, each with the scale rule of the OCP specification (NVFP4 has its own)
panel(axs[2][0], "GB200: FP64/FP32/FP16/MXFP6 E2M3", ours("mxfp6_e2m3"))
panel(axs[2][1], "GB200: FP64/FP32/FP16/MXFP6 E3M2", ours("mxfp6_e3m2"))
panel(axs[2][2], "GB200: FP64/FP32/FP16/MXFP4", ours("mxfp4"))
panel(axs[2][3], "GB200: FP64/FP32/FP16/NVFP4", ours("nvfp4"))
for ax in axs[2]: ax.set_xlabel("Matrix Size")
for ax in (axs[0][0], axs[1][0], axs[2][0]): ax.set_ylabel("Accuracy (relative residual)")
ax = axs[0][2]; ax.axis("off")
h = [Line2D([], [], color=COL[a], lw=1.9, ls=MODE[m]["ls"], marker=MODE[m]["marker"], ms=MODE[m]["ms"], mec=SURF, mew=0.9, label=f"{a.replace('1e-', '1e-0')}: {m}")
     for m in ("ONLINE", "OFFLINE") for a in ("1e-4", "1e-6", "1e-8")]
ax.legend(handles=h, loc="upper left", ncol=2, fontsize=10, handlelength=3.0, bbox_to_anchor=(0.0, 0.98))
ax.text(0.0, 0.50, "3D squared exponential covariance (st-3D-sqexp), tile 1,024.\n"
        "Top: values read from the vector graphics of the paper's\nFig. 3 (about ±7 % from the axis calibration).\n"
        "Middle: the same options on GB200, branch mx-formats; the last panel\nputs MXFP8 in place of FP8. Bottom: the other MX formats in its place.\n"
        "A marker at the very top of a panel: positive definiteness lost.", transform=ax.transAxes, fontsize=9.5, color=INK2, va="top", ha="left")
f.suptitle("Fig. 3 of “Right Precision, Right Place”, reproduced on GB200", x=0.01, y=0.995, ha="left", fontsize=13, fontweight="bold")
f.subplots_adjust(top=0.945, hspace=0.42, wspace=0.05)
for o in OUTS:
    for ext in ("png", "pdf"): f.savefig(f"{o}/paper_fig3_reproduction.{ext}", dpi=160, bbox_inches="tight")
print("wrote paper_fig3_reproduction")

# a wide one-row version for slides: the paper's FP8 panel next to ours with FP8 unscaled, FP8 scaled and MXFP8
f2, ax2 = plt.subplots(1, 4, figsize=(17.0, 5.6), sharey=True, squeeze=False)
panel(ax2[0][0], "Paper: FP64/FP32/FP16/FP8", lambda a, m, n: paper.get(("FP8", a, m, n)))
panel(ax2[0][1], "GB200: FP8 unscaled", ours("fp8_unscaled"))
panel(ax2[0][2], "GB200: FP8 scaled per tile", ours("fp8"))
panel(ax2[0][3], "GB200: MXFP8 (OCP rule)", ours("mxfp8"))
for ax in ax2[0]: ax.set_xlabel("Matrix Size")
ax2[0][0].set_ylabel("Accuracy (relative residual)")
f2.legend(handles=h, loc="upper center", ncol=6, fontsize=10.5, handlelength=3.0, bbox_to_anchor=(0.5, 1.0))
f2.subplots_adjust(top=0.84, wspace=0.05)
for o in OUTS:
    for ext in ("png", "pdf"): f2.savefig(f"{o}/paper_fig3_slide.{ext}", dpi=160, bbox_inches="tight")
print("wrote paper_fig3_slide")

# ratio of our residual to the paper's, per line
import math
for tag, pan in (("nofp8", "FP16"), ("fp8_unscaled", "FP8"), ("fp8", "FP8"), ("mxfp8", "FP8"), ("mxfp6_e2m3", "FP8"), ("mxfp6_e3m2", "FP8"), ("mxfp4", "FP8"), ("nvfp4", "FP8")):
    print(f"\nours {tag} / paper {pan}")
    for acc in ("1e-4", "1e-6", "1e-8"):
        for mode in ("OFFLINE", "ONLINE"):
            row = []
            for n in NS:
                r = D.get((tag, acc, mode, n)); p = paper.get((pan, acc, mode, n))
                row.append("  -  " if r is None else (" lost" if r[1] != 0 else f"{r[0] / p:5.2f}"))
            print(f"  {acc} {mode:8s}", " ".join(row))
