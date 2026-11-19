# Drop-in formats on the Matern matrices at N = 40,960, tile 2,048: relative error of every low tier, coloured by its ratio to FP16.
# usage: plots5.py <outdir> [<outdir2> ...]     Reads results_all.csv (run consolidate.py first). OCP scale rule only.
import sys, os, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

M = os.path.expanduser("~/mx-runs/matern"); OUTS = sys.argv[1:]
for o in OUTS: os.makedirs(o, exist_ok=True)
SURF, INK, INK2, DARK = "#fcfcfb", "#0b0b0b", "#52514e", "#3a3a38"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})
N, NB = "40960", "2048"
ACCS = [f"1.0e-{i}" for i in range(2, 10)]
ROWS = [("nofp8", "FP16 only (no low tier)"), ("fp8_unscaled", "FP8 unscaled"), ("fp8", "FP8 scaled per tile"), ("mxfp8", "MXFP8"),
        ("mxfp6_e2m3", "MXFP6 E2M3"), ("mxfp6_e3m2", "MXFP6 E3M2"), ("mxfp4", "MXFP4"), ("nvfp4", "NVFP4"), ("lad_8_6_4_ocp", "Ladder MXFP8 + MXFP6 + MXFP4")]
D = {(r["kind"], r["requested_accuracy"], r["mode"], r["variant"]): r for r in csv.DictReader(open(M + "/results_all.csv")) if r["N"] == N and r["NB"] == NB}
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#a9c8ee", "#eceae4", "#f4b89e", "#eb6834"])   # blue: below FP16, grey: equal, orange: above
norm = TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2)
fig, axs = plt.subplots(2, 2, figsize=(17.5, 9.4), sharex=True, sharey=True, squeeze=False)
for i, (k, kl) in enumerate((("8", "2D Matérn"), ("4", "3D Matérn"))):
    for j, mode in enumerate(("OFFLINE", "ONLINE")):
        ax = axs[i][j]; ax.set_title(f"{kl}, {mode}")
        for y, (tag, lab) in enumerate(ROWS):
            for x, a in enumerate(ACCS):
                r, ref = D.get((k, a, mode, tag)), D.get((k, a, mode, "nofp8"))
                if r is None: ax.text(x, y, "not run", ha="center", va="center", color=INK2, fontsize=7.5); continue
                if r["positive_definite"] == "no":
                    ax.add_patch(plt.Rectangle((x - .48, y - .45), .96, .9, color=DARK)); ax.text(x, y, "not PD", ha="center", va="center", color=SURF, fontsize=8.5, fontweight="bold"); continue
                e = float(r["residual"]); low = int(r["gemm_low"]); tot = sum(int(r[c]) for c in ("gemm_fp64", "gemm_fp32", "gemm_fp16", "gemm_low"))
                q = e / float(ref["residual"]) if ref and ref["positive_definite"] == "yes" else None
                if tag != "nofp8" and low == 0: col = SURF                                   # no GEMM reached the low tier: same run as FP16
                else: col = DIV(norm(np.clip(np.log10(q), -2, 2))) if q else "#dedcd5"
                ax.add_patch(plt.Rectangle((x - .48, y - .45), .96, .9, color=col))
                ax.text(x, y - 0.12, f"{e:.1e}", ha="center", va="center", color=INK, fontsize=8.5, fontweight="bold" if e > float(a) else "normal")
                ax.text(x, y + 0.24, "no low-tier GEMM" if (tag != "nofp8" and low == 0) else ("" if tag == "nofp8" else f"{100.0 * low / tot:.0f}% low"), ha="center", va="center", color=INK2, fontsize=6.8)
        ax.set_xlim(-.5, len(ACCS) - .5); ax.set_ylim(len(ROWS) - .5, -.5); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
        ax.set_xticks(range(len(ACCS))); ax.set_xticklabels([a.replace("1.0e-", "1e-") for a in ACCS]); ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([l for _, l in ROWS])
        if i == 1: ax.set_xlabel("Requested accuracy")
fig.suptitle("Matérn (1, 0.1, 0.5), N = 40,960, tile 2,048: relative error with each format as the low tier", x=0.01, y=0.995, ha="left", fontsize=13, fontweight="bold")
fig.subplots_adjust(top=0.93, bottom=0.11, hspace=0.16, wspace=0.03, right=0.885)
sm = plt.cm.ScalarMappable(norm=norm, cmap=DIV); cb = fig.colorbar(sm, cax=fig.add_axes([0.90, 0.36, 0.011, 0.30]), ticks=[-2, -1, 0, 1, 2])
cb.ax.set_yticklabels(["100× below FP16", "10× below", "equal to FP16", "10× above", "100× above FP16"]); cb.outline.set_visible(False)
fig.text(0.01, 0.035, "Each cell: relative error (residual), and the share of GEMMs that ran in the low tier. Colour: the error over that of the FP16-only run at the same accuracy. Bold: above the requested accuracy.\n"
         "not PD: the factorization lost positive definiteness. One format replaces FP8 in each row (OCP scale rule; NVFP4 has its own); the ladder picks among three formats per GEMM.", fontsize=9, color=INK2, va="top")
for o in OUTS:
    for ext in ("png", "pdf"): fig.savefig(f"{o}/matern_formats_N40960.{ext}", dpi=160, bbox_inches="tight")
print("wrote matern_formats_N40960;", len(D), "runs at this size")
