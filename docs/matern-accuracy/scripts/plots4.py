# Relative error against the matrix size in the style of Fig. 3 of "Right Precision, Right Place":
# one colour per requested accuracy, ONLINE solid, OFFLINE dashed, one panel per precision set.
# Matern (sigma 1, beta 0.1, nu 0.5): problem 8 (2D Matern) and problem 4 (3D exponential = Matern at nu 0.5).
# usage: plots4.py <outdir> [<outdir2> ...]     Reads the summary tables M_g*.txt, M_h*.txt, M_r65.txt, M_px.txt.
import sys, os, re, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = os.environ.get("MXR") or os.path.expanduser("~/mx-runs")
OUTS = sys.argv[1:]
for o in OUTS: os.makedirs(o, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]          # reference palette, slots 1-5 in their fixed order
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "center", "legend.frameon": False})
KINDS = [(8, "2D Matérn"), (4, "3D Matérn")]
ACCS = [f"1.0e-{i}" for i in range(2, 7)]                             # 1e-2 ... 1e-6
al = lambda a: a.replace("1.0e-", "1e-0")
VAR = [("nofp8", "FP64/FP32/FP16"), ("fp8_unscaled", "+ FP8 unscaled"), ("fp8", "+ FP8 scaled per tile"), ("mxfp8", "+ MXFP8 (OCP rule)")]
MODE = {"online": dict(ls="-", marker="*", ms=9.5, name="ONLINE"), "offline": dict(ls=(0, (4, 2.2)), marker="v", ms=7.5, name="OFFLINE")}

D = {}
for f in sorted(sum((glob.glob(f"{R}/matern/M_{p}.txt") for p in ("g*", "h*", "r65*", "px*")), [])):
    for l in open(f):
        m = re.match(r"k(\d)_(\d+)_(\d+)_(1\.0e-\d+)_(offline|online)_(\S+)\s+residual=(\S+)\s+info=(\S+)\s+DP/SP/HP/low=(\S+)", l)
        if not m: continue
        k, n, nb, acc, mode, tag, res, info, g = m.groups()
        if g == "-" or re.search(r"Segmentation|abort|MPI_ERRORS", l): continue
        D[(int(k), int(n), int(nb), acc, mode, tag)] = (float(res) if res != "-" else None, int(info))
NS = sorted({n for (_, n, _, a, _, t) in D if n <= 65536 and a in ACCS and t in dict(VAR)})
NBS = sorted({nb for (_, n, nb, _, _, _) in D if n <= 65536})
SUF = ""
if os.environ.get("TILES"): NBS = [int(x) for x in os.environ["TILES"].split(",")]; SUF = "_tile" + "_".join(map(str, NBS))     # a wide one-row version for slides
print(len(D), "runs; sizes", NS, "tiles", NBS)

def fig(k, kl):
    f, axs = plt.subplots(len(NBS), len(VAR), figsize=(4.0 * len(VAR) + 0.7, 3.1 * len(NBS) + 1.5), sharex=True, sharey=True, squeeze=False)
    top = 3.0                                                         # lost runs are drawn here, above every residual
    for i, nb in enumerate(NBS):
        for j, (tag, lab) in enumerate(VAR):
            ax = axs[i][j]; ax.set_title(f"{lab}  ·  tile {nb:,}")
            nlost = 0
            for e, a in enumerate(ACCS):
                for mode, st in MODE.items():
                    px, py, lost = [], [], []
                    for n in NS:
                        r = D.get((k, n, nb, a, mode, tag))
                        if r is None: continue
                        if r[1] == 0 and r[0] is not None: px.append(n); py.append(r[0])
                        elif r[1] != 0: lost.append(n)
                    ax.plot(px, py, color=C[e], lw=1.9, ls=st["ls"], marker=st["marker"], ms=st["ms"], mec=SURF, mew=0.9, zorder=3 + e)
                    for n in lost:      # positive definiteness lost: same colour and marker, black edge, on the top band; spread so they do not hide each other
                        dx = (e - 2) * 0.028 * (NS[-1] - NS[0] + 1); nlost += 1
                        ax.plot([n + dx], [top * (1.0 if mode == "online" else 0.42)], color=C[e], marker=st["marker"], ms=st["ms"], mec=INK, mew=1.0, ls="none", zorder=30, clip_on=False)
            ax.set_yscale("log"); ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
            ax.axhspan(0.6, 6.0, color="#f1f0ec", lw=0, zorder=0)
            if j == 0: ax.text(NS[0], 0.52, "positive definiteness lost ↑", fontsize=8, color=INK2, va="top", ha="left")
            ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS], rotation=45, ha="right"); ax.minorticks_off()
            if i == len(NBS) - 1: ax.set_xlabel("Matrix Size")
            if j == 0: ax.set_ylabel("Relative error")
    pad = 0.05 * (NS[-1] - NS[0] + 1); axs[0][0].set_xlim(NS[0] - pad, NS[-1] + pad); axs[0][0].set_ylim(2e-8, 6.0)
    axs[0][0].set_yticks([10.0 ** p for p in range(-7, 0)])
    h = [Line2D([], [], color=C[e], lw=1.9, ls=MODE[m]["ls"], marker=MODE[m]["marker"], ms=MODE[m]["ms"], mec=SURF, mew=0.9, label=f"{al(a)}: {MODE[m]['name']}")
         for e, a in enumerate(ACCS) for m in ("online", "offline")]     # the legend fills by column: ONLINE on the first row, OFFLINE on the second
    f.legend(handles=h, loc="upper center", ncol=len(ACCS), bbox_to_anchor=(0.5, 1.0 - 0.42 / f.get_figheight()), fontsize=9.5, handlelength=3.0, columnspacing=1.6)
    f.suptitle(f"{kl} (1, 0.1, 0.5): relative error against the matrix size", x=0.01, y=1.0, ha="left", fontsize=13, fontweight="bold")
    f.text(0.01, 0.0, "Relative error = ‖LLᵀ − A‖ / ‖A‖ against the FP64 matrix, one GB200. Colour: requested accuracy. Solid with stars: ONLINE; dashed with triangles: OFFLINE.\n"
           "A marker in the grey band at the top: that run lost positive definiteness (upper row ONLINE, lower row OFFLINE). Lower is better.", fontsize=9, color=INK2, va="top")
    f.subplots_adjust(top=1.0 - 1.35 / f.get_figheight(), hspace=0.16, wspace=0.05)
    for o in OUTS:
        for ext in ("png", "pdf"): f.savefig(f"{o}/matern_error_vs_size_k{k}{SUF}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(f); print("wrote", f"matern_error_vs_size_k{k}")
for k, kl in KINDS: fig(k, kl)
