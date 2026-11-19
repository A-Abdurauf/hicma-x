# Matern (sigma 1, beta 0.1, nu 0.5) accuracy study on problems 8 (2D Matern) and 4 (3D exponential = Matern at nu 0.5).
# Question: does MXFP8 keep positive definiteness and accuracy where plain FP8 does not, and how close is it to FP16?
# Reads the summary tables M_g*.txt, M_s143.txt, M_px.txt.   usage: plots2.py <outdir>
import sys, os, re, glob, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
import numpy as np

R = os.environ.get("MXR") or os.path.expanduser("~/mx-runs")
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SURF, INK, INK2, GRID, DARK = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#3a3a38"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]   # reference palette, fixed order
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})

KINDS = [(8, "2D Matérn"), (4, "3D Matérn")]
MODES = [("offline", "OFFLINE"), ("online", "ONLINE")]
ACCS = [f"1.0e-{i}" for i in range(2, 10)]
al = lambda a: a.replace("1.0e-", "1e-")
# variant tag, label, colour slot, marker.  FP16 = no low tier: the GEMMs of the low tier run in FP16.
VAR = [("nofp8", "FP16 (no low tier)", C[0], "o"), ("fp8_unscaled", "FP8 unscaled", C[1], "X"), ("fp8", "FP8 scaled per tile", C[2], "s"),
       ("mxfp8", "MXFP8", C[6], "D"), ("mxfp8_nosat", "MXFP8, scale never clamps", C[3], "^")]
LOW = VAR[1:]

D = {}
for f in sorted(glob.glob(R + "/matern/M_g*.txt") + glob.glob(R + "/matern/M_s143*.txt") + glob.glob(R + "/matern/M_h*.txt") + glob.glob(R + "/matern/M_r65*.txt") + glob.glob(R + "/matern/M_px*.txt")):
    for l in open(f):
        m = re.match(r"k(\d)_(\d+)_(\d+)_(1\.0e-\d+)_(offline|online)_(\S+)\s+residual=(\S+)\s+info=(\S+)\s+DP/SP/HP/low=(\S+)", l)
        if not m: continue
        k, n, nb, acc, mode, tag, res, info, g = m.groups()
        crash = bool(re.search(r"Segmentation|abort|MPI_ERRORS", l)) or g == "-"
        D[(int(k), int(n), int(nb), acc, mode, tag)] = dict(res=float(res) if res != "-" else None, info=int(info) if info.lstrip("-").isdigit() else None,
            g=[int(x) for x in g.split("/")] if g != "-" else None, crash=crash)
get = lambda *key: D.get(key)
spd = lambda r: r is not None and not r["crash"] and r["info"] == 0          # positive definiteness kept
ok = lambda r: spd(r) and r["res"] is not None
used = lambda r: r is not None and r["g"] is not None and r["g"][3] > 0          # some GEMM ran in the low tier                               # ... and a residual was computed
SIZES = sorted({(n, nb) for (_, n, nb, _, _, _) in D if n <= 65536})
print(len(D), "runs;", len(SIZES), "sizes with a residual:", SIZES)

def save(fig, name):
    for ext in ("png", "pdf"): fig.savefig(f"{OUT}/{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig); print("wrote", name)

# ------------------------------------------------------------ 1. relative error against the request: one panel per size
def lines(k, kl, mode, ml):
    Ns = sorted({n for n, _ in SIZES}); NBs = sorted({nb for _, nb in SIZES})
    if not Ns: return
    fig, axs = plt.subplots(len(Ns), len(NBs), figsize=(4.3 * len(NBs) + 0.6, 3.1 * len(Ns) + 1.3), sharex=True, sharey=True, squeeze=False)
    xs = [float(a) for a in ACCS]
    for i, n in enumerate(Ns):
        for j, nb in enumerate(NBs):
            ax = axs[i][j]; ax.set_title(f"N = {n:,}, tile {nb:,}")
            ax.plot(xs, xs, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1, label="error = request")
            ax.fill_between(xs, xs, [1e3] * len(xs), color="#eb6834", alpha=0.05, lw=0, zorder=0)
            for v, (tag, lab, col, mk) in enumerate(VAR):
                px, py, fx = [], [], []
                for a in ACCS:
                    r = get(k, n, nb, a, mode, tag)
                    if r is None: continue
                    if ok(r): px.append(float(a)); py.append(r["res"])
                    else: fx.append(float(a))
                ax.plot(px, py, color=col, lw=2, marker=mk, ms=7.5, mec=SURF, mew=1.1, zorder=3 + v, label=lab)
                for x in fx: ax.plot([x * 1.2 ** (2 - v)], [1.0], color=col, marker=mk, ms=7.5, mec=INK, mew=1.1, ls="none", zorder=20, clip_on=False)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
            ax.axhline(1.0, color=INK2, lw=0.6, ls=":")
            if i == len(Ns) - 1: ax.set_xlabel("Requested accuracy")
            if j == 0: ax.set_ylabel("Relative error")
    axs[0][0].set_xlim(2.5e-2, 4e-10); axs[0][0].set_ylim(1e-11, 4.0)
    for ax in axs.flat: ax.text(6e-10, 1.25, "positive definiteness lost", fontsize=8.5, color=INK2, va="bottom", ha="right")
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h[1:] + h[:1], l[1:] + l[:1], loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0 - 0.55 / fig.get_figheight()), fontsize=9.5, handlelength=2.2, columnspacing=1.6)
    fig.suptitle(f"{kl} (1, 0.1, 0.5), {ml}: relative error against the requested accuracy", x=0.01, y=1.0, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.0, "Relative error = residual of the factorization. Shaded: above the request. A marker on the dotted line: that run lost positive definiteness.", fontsize=9, color=INK2, va="top")
    fig.subplots_adjust(top=1.0 - 1.15 / fig.get_figheight(), hspace=0.22, wspace=0.06)
    save(fig, f"fig1_error_k{k}_{mode}")
for k, kl in KINDS:
    for mode, ml in MODES: lines(k, kl, mode, ml)

# ------------------------------------------------------------ 2. how close to FP16: error of each low tier over the FP16 error
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#a9c8ee", "#eceae4", "#f4b89e", "#eb6834"])   # blue: better than FP16, grey: equal, orange: worse
def close(k, kl):
    rows = sorted({(n, nb) for (kk, n, nb, _, _, _) in D if kk == k})
    if not rows: return
    fig, axs = plt.subplots(len(LOW), 2, figsize=(2 * (0.78 * len(ACCS)) + 3.4, len(LOW) * (0.30 * len(rows) + 0.75) + 1.3), sharex=True, sharey=True, squeeze=False)
    norm = TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2)
    for i, (tag, lab, _, _) in enumerate(LOW):
        for j, (mode, ml) in enumerate(MODES):
            ax = axs[i][j]; ax.set_title(f"{lab}, {ml}")
            for y, (n, nb) in enumerate(rows):
                for x, a in enumerate(ACCS):
                    r, ref = get(k, n, nb, a, mode, tag), get(k, n, nb, a, mode, "nofp8")
                    if r is None: ax.text(x, y, "·", ha="center", va="center", color=INK2); continue
                    if not used(r) and spd(r): ax.text(x, y, "–", ha="center", va="center", color=INK2, fontsize=9); continue
                    if not spd(r):
                        ax.add_patch(plt.Rectangle((x - .48, y - .45), .96, .9, color=DARK)); ax.text(x, y, "lost", ha="center", va="center", color=SURF, fontsize=8, fontweight="bold"); continue
                    if r["res"] is None or not ok(ref):      # no residual at this size: positive definiteness only
                        ax.add_patch(plt.Rectangle((x - .48, y - .45), .96, .9, color="#dedcd5")); ax.text(x, y, "kept", ha="center", va="center", color=INK, fontsize=8); continue
                    q = r["res"] / ref["res"]
                    ax.add_patch(plt.Rectangle((x - .48, y - .45), .96, .9, color=DIV(norm(np.clip(np.log10(q), -2, 2)))))
                    ax.text(x, y, f"{q:.3g}" if q < 99.5 else f"{q:.0f}", ha="center", va="center", color=INK, fontsize=8, fontweight="bold" if r["res"] > float(a) else "normal")
            ax.set_xlim(-.5, len(ACCS) - .5); ax.set_ylim(len(rows) - .5, -.5); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
            ax.set_xticks(range(len(ACCS))); ax.set_xticklabels([al(a) for a in ACCS]); ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"N = {n:,}, tile {nb:,}" for n, nb in rows])
            if i == len(LOW) - 1: ax.set_xlabel("Requested accuracy")
    fig.suptitle(f"{kl} (1, 0.1, 0.5): relative error of each low tier over the FP16 error", x=0.01, y=1.0, ha="left", fontsize=13, fontweight="bold")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=DIV); cb = fig.colorbar(sm, ax=axs, shrink=0.35, pad=0.015, ticks=[-2, -1, 0, 1, 2])
    cb.ax.set_yticklabels(["100× smaller", "10× smaller", "equal to FP16", "10× larger", "100× larger"]); cb.outline.set_visible(False)
    fig.text(0.01, 0.0, "Number: relative error of the run divided by that of the run without a low tier (those GEMMs in FP16). 1 = as accurate as FP16. Bold: the error is above the request.\n"
             "lost: the factorization lost positive definiteness. kept: positive definite, no residual at this size (N = 143,360). –: no GEMM was sent to the low tier.", fontsize=9, color=INK2, va="top")
    save(fig, f"fig2_close_to_fp16_k{k}")
for k, kl in KINDS: close(k, kl)

# ------------------------------------------------------------ 3. summary: positive definiteness kept, and median error over FP16, per accuracy
def summary():
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 7.6), squeeze=False, sharex="col")
    out = {}
    for j, (k, kl) in enumerate(KINDS):
        a1, a2 = axs[0][j], axs[1][j]; w = 0.19
        for v, (tag, lab, col, mk) in enumerate(LOW):
            lost, med, xs2 = [], [], []
            for x, a in enumerate(ACCS):
                rs = [(r, D.get((kk, n, nb, aa, mode, "nofp8"))) for (kk, n, nb, aa, mode, t), r in D.items() if kk == k and aa == a and t == tag]
                if not rs: lost.append(0); continue
                nl = sum(not spd(r) for r, _ in rs); lost.append(nl)
                q = [r["res"] / ref["res"] for r, ref in rs if ok(r) and ok(ref) and used(r)]
                if q: med.append(float(np.median(q))); xs2.append(x)
                out[f"k{k} {tag} {al(a)}"] = dict(runs=len(rs), use_low_tier=sum(used(r) for r, _ in rs), lost=nl, median_over_fp16=float(np.median(q)) if q else None, max_over_fp16=float(max(q)) if q else None)
                a1.text(x + (v - 1.5) * w, nl + 0.15, str(nl) if nl else "", ha="center", va="bottom", fontsize=8, color=INK)
            a1.bar(np.arange(len(ACCS)) + (v - 1.5) * w, lost, w * 0.86, color=col, label=lab, lw=0)
            a2.plot(xs2, med, color=col, lw=2, marker=mk, ms=7.5, mec=SURF, mew=1.1, label=lab)
        ntot = max([len([1 for (kk, n, nb, aa, mode, t) in D if kk == k and aa == ACCS[0] and t == "fp8"]), 1])
        a1.set_title(f"{kl}: runs that lost positive definiteness"); a1.set_ylabel(f"Runs, of {ntot} per accuracy"); a1.grid(axis="y", color=GRID, lw=0.8); a1.set_axisbelow(True)
        a1.set_ylim(0, max(3, a1.get_ylim()[1] * 1.15)); a1.yaxis.get_major_locator().set_params(integer=True)
        a2.set_title(f"{kl}: median error over the FP16 error"); a2.set_yscale("log"); a2.axhline(1.0, color=INK2, lw=1, ls=(0, (4, 3))); a2.grid(True, color=GRID, lw=0.8); a2.set_axisbelow(True)
        a2.set_ylabel("Error / FP16 error"); a2.set_xticks(range(len(ACCS))); a2.set_xticklabels([al(a) for a in ACCS]); a2.set_xlabel("Requested accuracy")
    h, l = axs[0][0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.955), fontsize=9.5)
    fig.suptitle("Matérn (1, 0.1, 0.5): what each FP8 variant costs against FP16", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.01, "All matrix sizes, tile sizes and both decision modes pooled. Top: count of runs with POTRF info > 0. Bottom: median over the completed runs that sent GEMMs to the low tier; dashed line: equal to FP16.", fontsize=9, color=INK2)
    fig.subplots_adjust(top=0.87, hspace=0.25, wspace=0.16)
    save(fig, "fig3_summary")
    json.dump(out, open(f"{OUT}/summary.json", "w"), indent=1)
summary()
