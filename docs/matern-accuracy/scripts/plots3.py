# Relative error against the matrix size, one line per requested accuracy.
# Matern (sigma 1, beta 0.1, nu 0.5), problems 8 (2D Matern) and 4 (3D exponential = Matern at nu 0.5).
# usage: plots3.py <outdir>      Reads the summary tables M_g*.txt and M_px.txt.
import sys, os, re, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = os.environ.get("MXR") or os.path.expanduser("~/mx-runs")
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})
KINDS = [(8, "2D Matérn"), (4, "3D Matérn")]
MODES = [("offline", "OFFLINE"), ("online", "ONLINE")]
ACCS = [f"1.0e-{i}" for i in range(2, 10)]
al = lambda a: a.replace("1.0e-", "1e-")
# requested accuracy is ordered: one hue, light (loose) to dark (tight); every line is also labelled at its end
SEQ = ["#86b6ef", "#6da7ec", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#104281", "#0d366b"]
MK = ["o", "s", "D", "^", "v", "P", "X", "*"]
VAR = [("nofp8", "FP16 (no low tier)"), ("fp8_unscaled", "FP8 unscaled"), ("fp8", "FP8 scaled per tile"), ("mxfp8", "MXFP8 (OCP rule)")]

D = {}
for f in sorted(glob.glob(R + "/matern/M_g*.txt") + glob.glob(R + "/matern/M_px.txt")):
    for l in open(f):
        m = re.match(r"k(\d)_(\d+)_(\d+)_(1\.0e-\d+)_(offline|online)_(\S+)\s+residual=(\S+)\s+info=(\S+)\s+DP/SP/HP/low=(\S+)", l)
        if not m: continue
        k, n, nb, acc, mode, tag, res, info, g = m.groups()
        if g == "-" or re.search(r"Segmentation|abort|MPI_ERRORS", l): continue
        D[(int(k), int(n), int(nb), acc, mode, tag)] = (float(res) if res != "-" else None, int(info))
NS = sorted({n for (_, n, _, _, _, _) in D if n <= 65536}); NBS = sorted({nb for (_, _, nb, _, _, _) in D})
print(len(D), "runs; sizes", NS, "tiles", NBS)

def fig(k, kl, mode, ml):
    f, axs = plt.subplots(len(NBS), len(VAR), figsize=(3.75 * len(VAR) + 0.8, 3.0 * len(NBS) + 1.2), sharex=True, sharey=True, squeeze=False)
    for i, nb in enumerate(NBS):
        for j, (tag, lab) in enumerate(VAR):
            ax = axs[i][j]; ax.set_title(f"{lab}, tile {nb:,}")
            ends = []; lostall = {}
            for e, a in enumerate(ACCS):
                px, py, lost = [], [], []
                for n in NS:
                    r = D.get((k, n, nb, a, mode, tag))
                    if r is None: continue
                    if r[1] == 0 and r[0] is not None: px.append(n); py.append(r[0])
                    elif r[1] != 0: lost.append(n)
                if px:
                    ax.plot(px, py, color=SEQ[e], lw=2, marker=MK[e], ms=6.5 if MK[e] != "*" else 9, mec=SURF, mew=1.0, zorder=3 + e)
                    ends.append([py[-1], px[-1], e])
                for n in lost:
                    ax.plot([n], [1.0], color=SEQ[e], marker="X", ms=9, mec=INK, mew=1.1, ls="none", zorder=30, clip_on=False); lostall.setdefault(n, []).append(al(a))
            for n, la in lostall.items(): ax.text(n, 0.45, "lost at " + ", ".join(la), fontsize=8, color=INK, ha="center", va="top", fontweight="bold")
            # labels at the line ends, pushed apart where lines coincide (log scale)
            ends.sort(); gap = 0.62
            ys = [np.log10(y) for y, _, _ in ends]
            for _ in range(60):                      # push the labels apart, keeping each group centred on its lines
                moved = False
                for q in range(1, len(ys)):
                    d = gap - (ys[q] - ys[q - 1])
                    if d > 1e-9: ys[q - 1] -= d / 2; ys[q] += d / 2; moved = True
                if not moved: break
            for (y, x, e), yl in zip(ends, ys):
                ax.annotate(al(ACCS[e]), xy=(x, y), xytext=(x * 1.09, 10 ** yl), fontsize=8, color=INK, va="center", ha="left",
                            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=0, shrinkB=2) if abs(np.log10(y) - yl) > 0.05 else None)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
            ax.axhline(1.0, color=INK2, lw=0.6, ls=":")
            ax.set_xticks(NS); ax.set_xticklabels([f"{n:,}" for n in NS], rotation=30, ha="right"); ax.minorticks_off()
            if i == len(NBS) - 1: ax.set_xlabel("Matrix size N")
            if j == 0: ax.set_ylabel("Relative error")
    axs[0][0].set_xlim(NS[0] / 1.12, NS[-1] * 1.36); axs[0][0].set_ylim(1e-11, 4.0)
    for ax in axs.flat: ax.text(NS[0] / 1.08, 1.25, "positive definiteness lost", fontsize=8, color=INK2, va="bottom", ha="left")
    f.suptitle(f"{kl} (1, 0.1, 0.5), {ml}: relative error against the matrix size", x=0.01, y=1.0, ha="left", fontsize=13, fontweight="bold")
    f.text(0.01, 1.0 - 0.52 / f.get_figheight(), "One line per requested accuracy, labelled at its end (light: loose, dark: tight).", fontsize=9.5, color=INK2, va="top")
    f.text(0.01, 0.0, "Relative error = residual of the factorization, one GB200. An X on the dotted line: that run lost positive definiteness. "
           "In the three low-tier columns, the FP8 tier takes the GEMMs that FP16 takes in the first column.", fontsize=9, color=INK2, va="top")
    f.subplots_adjust(top=1.0 - 1.0 / f.get_figheight(), hspace=0.2, wspace=0.05)
    for ext in ("png", "pdf"): f.savefig(f"{OUT}/fig5_error_vs_N_k{k}_{mode}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(f); print("wrote", f"fig5_error_vs_N_k{k}_{mode}")
for k, kl in KINDS:
    for mode, ml in MODES: fig(k, kl, mode, ml)
