# Markdown tables of the six configurations, read from the stored lines (no number is typed). usage: python3 tables.py
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "slides-throughput"))
from data import cfg_tv, cfg_ev, G4T
A = ["1e-2", "1e-4", "1e-6", "1e-8"]; MO = ("OFFLINE", "ONLINE")
NR = "not run"
cfg_t, cfg_e = cfg_tv, cfg_ev      # a float, None (positive definiteness lost) or NR
fe = lambda v: "fails" if v is None else v if v == NR else f"{v:.2e}"
ft = lambda v: "fails" if v is None else v if v == NR else f"{v:.1f}"
def tab(title, head, fn, names, fmt):
    print(f"\n{title}\n\n| Requested | " + " | ".join(head) + " |\n|---|" + "---|" * len(head))
    for a in A: print(f"| {a} | " + " | ".join(fmt(fn(a, m, n)) for n in names for m in MO) + " |")
H3 = ["Offline-base", "Online-base", "Offline-Tuned", "Online-Tuned", "Offline-Tuned-MX", "Online-Tuned-MX"]
tab("Accuracy (relative error, N = 40,960)", H3, cfg_e, ("base", "tuned", "tmx"), fe)
tab("Throughput (Tflop/s, N = 143,360, one GPU)", H3, cfg_t, ("base", "tuned", "tmx"), ft)
print("\nWhere the gain comes from (Tflop/s, OFFLINE / ONLINE)\n\n| Requested | base | pull request 15, unscaled FP8 | Tuned | Tuned-MX, FP16 copy only | Tuned-MX |\n|---|---|---|---|---|---|")
for a in A: print(f"| {a} | " + " | ".join(f"{ft(cfg_t(a, 'OFFLINE', n))} / {ft(cfg_t(a, 'ONLINE', n))}" for n in ("base", "pr15", "tuned", "tmx_cp1", "tmx")) + " |")
print("\nKept aside: Tuned without a tier below FP16 (OFFLINE / ONLINE)\n\n| Requested | relative error, N = 40,960 | Tflop/s, N = 143,360 |\n|---|---|---|")
for a in A: print(f"| {a} | {fe(cfg_e(a, 'OFFLINE', 'nofp8'))} / {fe(cfg_e(a, 'ONLINE', 'nofp8'))} | {ft(cfg_t(a, 'OFFLINE', 'nofp8'))} / {ft(cfg_t(a, 'ONLINE', 'nofp8'))} |")
print("\nFP64 by the Ozaki scheme at 1e-8, Tflop/s (OFFLINE / ONLINE): " + ", ".join(f"mask {k}: {ft(cfg_t('1e-8', 'OFFLINE', n))} / {ft(cfg_t('1e-8', 'ONLINE', n))}" for k, n in ((2, "nofp8"), (3, "oz3"), (7, "oz7"))))
if G4T:
    m = lambda a, mo, k: "/".join(f"{x:.1f}" for x in G4T[(a, mo, k)]) if G4T.get((a, mo, k)) else "fails or not run"
    print("\nFour GPUs, N = 286,720 (Tflop/s, every valid run)\n\n| Requested | Mode | Tuned | Tuned-MX | Tuned without a tier below FP16 |\n|---|---|---|---|---|")
    for a in ("1e-2", "1e-4", "1e-6"):
        for mo in MO: print(f"| {a} | {mo} | {m(a, mo, 'T_fp8u')} | {m(a, mo, 'MX_cp')} | {m(a, mo, 'T_cp')} |")
