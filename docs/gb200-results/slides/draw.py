# Draws the positive-definiteness table on the "Title only" slide of the built deck. Run after every build.
import sys; sys.dont_write_bytecode = True
SK = "/home/aabdurakhmanov/.claude/skills/synced/89bc21dc-3f79-4ab1-9ff7-35c38d35a94e_92ede5be-bb06-4da9-a28a-ccb080d50878/accl-slides"
sys.path.insert(0, SK + "/scripts"); import accl_deck as A
from pptx.util import Pt
deck = sys.argv[1]
prs = A.open_pres(deck)
def slide_titled(text):
    return next(s for s in prs.slides if "Title only" in s.slide_layout.name and text in A.title_ph(s).text_frame.text)

# ---- positive definiteness
slide = slide_titled("Positive definiteness")
head = ["Low tier below FP16", "1e-2 OFFLINE", "1e-2 ONLINE", "1e-4", "1e-6"]
rows = [("None", "kept", "kept", "kept", "kept"),
        ("FP8, one scale per tile", "kept", "lost", "kept", "kept"),
        ("MXFP8, OCP scale rule", "lost", "lost", "kept", "kept"),
        ("MXFP8, no-saturation rule", "kept", "lost", "kept", "kept"),
        ("MXFP6 E2M3", "kept", "lost", "kept", "kept"),
        ("MXFP4", "lost", "lost", "kept", "kept")]
x0, y0, w0, wc, h, gap = 48, 138, 304, 140, 46, 3
xs = [x0] + [x0 + w0 + i * wc for i in range(4)]
ws = [w0 - gap] + [wc - gap] * 4
for j, t in enumerate(head):
    A.draw_box(slide, xs[j], y0, ws[j], h - gap, t, fill="title", color="background", size=18, font="head", align="l" if j == 0 else "ctr")
for i, r in enumerate(rows):
    y = y0 + (i + 1) * h
    A.draw_box(slide, xs[0], y, ws[0], h - gap, r[0], fill="soft", color="text", size=18, font="body", align="l")
    for j in range(1, 5):
        kept = r[j] == "kept"
        A.draw_box(slide, xs[j], y, ws[j], h - gap, r[j], fill="teal" if kept else "orange", color="white" if kept else "ink", size=18, font="head", align="ctr")

# ---- gains over the initial code, with the relative error (rows: see gains.txt, written by gains.py)
slide = slide_titled("against the initial code")
head = ["Accuracy, decisions", "Low tier", "Initial", "Now", "Gain", "Relative error"]   # Tflop/s at N = 143,360; residual at N = 40,960
rows = [l.rstrip("\n").split("|") for l in open(sys.argv[2]) if l.strip()]
wsz = [206, 130, 124, 124, 110, 170]
h, gap, y0 = 30, 2, 136   # header and up to 10 rows end at y = 466, above the rail at 480
assert len(rows) <= 10
x = 48; xs = []
for w in wsz: xs.append(x); x += w
for j, t in enumerate(head):
    A.draw_box(slide, xs[j], y0, wsz[j] - gap, h - gap, t, fill="title", color="background", size=18, font="head", align="l" if j < 2 else "ctr")
for i, r in enumerate(rows):
    y = y0 + (i + 1) * h
    for j, t in enumerate(r):
        if j == 4: A.draw_box(slide, xs[j], y, wsz[j] - gap, h - gap, t, fill="teal", color="white", size=18, font="head", align="ctr")
        else: A.draw_box(slide, xs[j], y, wsz[j] - gap, h - gap, t, fill="soft", color="text", size=18, font="body", align="l" if j < 2 else "ctr")

# ---- format ladder: Tflop/s at N = 143,360 with the relative error at N = 40,960
slide = slide_titled("Format ladder")
head = ["Accuracy, decisions", "FP16 only", "MXFP8", "+ MXFP6", "+ MXFP6, MXFP4"]
LOST = "lost"
rows = [("1e-2 OFFLINE", "238.6 · 1.6e-5", "240.6 · 1.4e-4", "234.1 · 1.6e-4", LOST),
        ("1e-2 ONLINE",       "227.1 · 1.6e-5", LOST, LOST, LOST),
        ("1e-4 OFFLINE", "76.4 · 1.3e-6", "76.4 · 3.0e-6", "76.5 · 3.0e-6", "76.8 · 4.0e-6"),
        ("1e-4 ONLINE",       "171.4 · 1.5e-6", "172.3 · 2.0e-6", "169.6 · 2.4e-6", "172.7 · 2.9e-6"),
        ("1e-6 OFFLINE", "48.0 · 2.8e-7", "48.0 · 3.1e-7", "48.1 · 3.7e-7", "!48.2 · 1.1e-6"),
        ("1e-6 ONLINE",       "88.9 · 2.8e-7", "88.9 · 2.8e-7", "88.6 · 2.8e-7", "89.2 · 2.8e-7")]
wsz = [204, 165, 165, 165, 165]
h, gap, y0 = 43, 3, 136   # header and 6 rows end at y = 437; the legend takes two lines up to 477
x = 48; xs = []
for w in wsz: xs.append(x); x += w
for j, t in enumerate(head):
    A.draw_box(slide, xs[j], y0, wsz[j] - gap, h - gap, t, fill="title", color="background", size=18, font="head", align="l" if j == 0 else "ctr")
for i, r in enumerate(rows):
    y = y0 + (i + 1) * h
    for j, t in enumerate(r):
        if j == 0: A.draw_box(slide, xs[j], y, wsz[j] - gap, h - gap, t, fill="soft", color="text", size=18, font="body", align="l")
        elif t == LOST: A.draw_box(slide, xs[j], y, wsz[j] - gap, h - gap, "lost", fill="orange", color="ink", size=18, font="head", align="ctr")
        elif t.startswith("!"): A.draw_box(slide, xs[j], y, wsz[j] - gap, h - gap, t[1:], fill="gold", color="ink", size=18, font="body", align="ctr")
        else: A.draw_box(slide, xs[j], y, wsz[j] - gap, h - gap, t, fill="soft", color="text", size=18, font="body", align="ctr")
A.draw_box(slide, 48, 439, 864, 40, "Tflop/s at N = 143,360 · relative error at N = 40,960.\nlost: not positive definite. Gold: above the requested accuracy.", fill=None, color="text", size=14, font="body", align="l", anchor="t")

# ---- four GPUs: upstream main -> branch, Tflop/s, with the relative error at N = 40,960
slide = slide_titled("Four GPUs against the initial code")
head = ["Tiers, accuracy", "N = 143,360", "N = 204,800", "N = 286,720", "Rel. error"]
rows = [("FP16, 1e-2",               "551 → 677 +23%", "680 → 871 +28%", "785 → 1,020 +30%", "1.6e-5"),
        ("FP16 + FP8, 1e-2",         "377 → 620 +65%", "411 → 753 +83%", "443 → 869 +96%", "1.4e-4"),
        ("FP32 + FP16, 1e-4 ONLINE", "464 → 530 +14%", "584 → 666 +14%", "675 → 720 +7%", "1.5e-6"),
        ("... + FP8, 1e-4 ONLINE", "325 → 481 +48%", "362 → 591 +63%", "386 → 655 +69%", "2.0e-6"),
        ("FP32 + FP16, 1e-6",        "176 → 179 +2%", "205 → 211 +3%", "220 → 228 +4%", "2.8e-7")]
wsz = [226, 174, 174, 190, 100]
h, gap, y0 = 46, 3, 136
x = 48; xs = []
for w in wsz: xs.append(x); x += w
for j, t in enumerate(head):
    A.draw_box(slide, xs[j], y0, wsz[j] - gap, h - gap, t, fill="title", color="background", size=18, font="head", align="l" if j == 0 else "ctr")
for i, r in enumerate(rows):
    y = y0 + (i + 1) * h
    for j, t in enumerate(r):
        A.draw_box(slide, xs[j], y, wsz[j] - gap, h - gap, t, fill="soft", color="text", size=18, font="head" if j == 0 else "body", align="l" if j == 0 else "ctr")
A.draw_box(slide, 48, 420, 864, 20, "Tflop/s on four GPUs: upstream main → branch, same options. Relative error: residual at N = 40,960, the same for both.", fill=None, color="text", size=14, font="body", align="l")

# ---- NVFP4 against MXFP4: Tflop/s at N = 143,360 with the relative error at N = 40,960
slide = slide_titled("NVFP4 holds where MXFP4 breaks")
head = ["Accuracy, decisions", "FP16 only", "MXFP4", "NVFP4", "MXFP8 + NVFP4"]
rows = [("1e-2 OFFLINE", "238.5 · 1.6e-5", LOST, "220.0 · 1.5e-4", "219.7 · 2.0e-4"),
        ("1e-2 ONLINE",       "227.1 · 1.6e-5", LOST, LOST, LOST),
        ("1e-4 OFFLINE", "76.4 · 1.3e-6", "76.8 · 3.1e-6", "75.4 · 2.0e-6", "75.4 · 3.3e-6"),
        ("1e-4 ONLINE",       "172.6 · 1.5e-6", "173.2 · 2.4e-6", "161.1 · 2.0e-6", "161.6 · 2.3e-6"),
        ("1e-6 OFFLINE", "48.0 · 2.8e-7", "!48.1 · 1.1e-6", "47.8 · 7.2e-7", "47.8 · 7.2e-7"),
        ("1e-6 ONLINE",       "88.7 · 2.8e-7", "89.2 · 2.8e-7", "86.9 · 2.8e-7", "86.9 · 2.8e-7")]
wsz = [204, 165, 165, 165, 165]
h, gap, y0 = 43, 3, 136
x = 48; xs = []
for w in wsz: xs.append(x); x += w
for j, t in enumerate(head):
    A.draw_box(slide, xs[j], y0, wsz[j] - gap, h - gap, t, fill="title", color="background", size=18, font="head", align="l" if j == 0 else "ctr")
for i, r in enumerate(rows):
    y = y0 + (i + 1) * h
    for j, t in enumerate(r):
        if j == 0: A.draw_box(slide, xs[j], y, wsz[j] - gap, h - gap, t, fill="soft", color="text", size=18, font="body", align="l")
        elif t == LOST: A.draw_box(slide, xs[j], y, wsz[j] - gap, h - gap, "lost", fill="orange", color="ink", size=18, font="head", align="ctr")
        elif t.startswith("!"): A.draw_box(slide, xs[j], y, wsz[j] - gap, h - gap, t[1:], fill="gold", color="ink", size=18, font="body", align="ctr")
        else: A.draw_box(slide, xs[j], y, wsz[j] - gap, h - gap, t, fill="soft", color="text", size=18, font="body", align="ctr")
A.draw_box(slide, 48, 439, 864, 40, "Tflop/s at N = 143,360 · relative error at N = 40,960. MXFP4 through CUTLASS, NVFP4 through cuBLASLt.\nlost: not positive definite. Gold: above the requested accuracy.", fill=None, color="text", size=14, font="body", align="l", anchor="t")
# ---- the four names: share of the GEMMs per format, Tflop/s at N = 143,360 and relative error at N = 40,960
def cell(*a, **k):
    s = A.draw_box(*a, **k); s.text_frame.margin_left = s.text_frame.margin_right = Pt(4); return s
def breakdown(title, plain, groups, legend):
    slide = slide_titled(title)
    head = ["", "Run", "FP32", "FP16", "FP8", "MXFP8", "MXFP6", "MXFP4", "NVFP4", "Tflop/s", "Rel. error"]
    wsz = [50, 170, 60, 60, 60, 74, 74, 74, 74, 72, 96]
    h, gap, y0 = 30, 2, 136   # header and 9 rows end at y = 436; the legend takes two lines up to 478
    assert sum(wsz) == 864 and all(len(g[1]) == 3 for g in groups)
    x = 48; xs = []
    for w in wsz: xs.append(x); x += w
    for j, t in enumerate(head):
        if j: cell(slide, xs[j], y0, wsz[j] - gap, h - gap, t, fill="title", color="background", size=18, font="head", align="l" if j == 1 else "ctr")
    names = [plain, plain + "-mx", plain + "-mx NVFP4"]
    for g, (acc, rows) in enumerate(groups):
        yg = y0 + (3 * g + 1) * h
        cell(slide, xs[0], yg, wsz[0] - gap, 3 * h - gap, acc, fill="title", color="background", size=18, font="head", align="ctr")
        for i, r in enumerate(rows):
            y = yg + i * h
            cell(slide, xs[1], y, wsz[1] - gap, h - gap, names[i], fill="soft", color="text", size=18, font="head", align="l")
            for j, t in enumerate(r):
                k = j + 2
                if t == "lost": cell(slide, xs[k], y, wsz[k] - gap, h - gap, t, fill="orange", color="ink", size=18, font="head", align="ctr")
                elif t.startswith("!"): cell(slide, xs[k], y, wsz[k] - gap, h - gap, t[1:], fill="gold", color="ink", size=18, font="body", align="ctr")
                else: cell(slide, xs[k], y, wsz[k] - gap, h - gap, t, fill="soft", color="text", size=18, font="body", align="ctr")
    A.draw_box(slide, 48, 438, 864, 40, legend, fill=None, color="text", size=14, font="body", align="l", anchor="t")
D = "–"
breakdown("OFFLINE and OFFLINE-mx", "OFFLINE", [
    ("1e-2", [("0", "39.1", "60.9", D, D, D, D, "213.2", "1.4e-4"),
              ("0", "39.1", D, "3.4", "2.7", "54.9", D, "lost", "lost"),
              ("0", "39.1", D, "6.0", D, D, "54.9", "219.7", "2.0e-4")]),
    ("1e-4", [("37.3", "33.2", "29.5", D, D, D, D, "75.1", "3.0e-6"),
              ("37.3", "33.2", D, "2.8", "0.7", "25.9", D, "76.8", "4.0e-6"),
              ("37.3", "33.2", D, "3.6", D, D, "25.9", "75.4", "3.3e-6")]),
    ("1e-6", [("70.0", "14.5", "15.6", D, D, D, D, "47.7", "3.1e-7"),
              ("70.0", "14.5", D, "1.0", "0.3", "14.2", D, "48.2", "!1.1e-6"),
              ("70.0", "14.5", D, "1.3", D, D, "14.2", "47.8", "7.2e-7")])],
    "Formats: % of the 54,740 GEMMs at N = 143,360, one GPU. Relative error: residual at N = 40,960.\nlost: not positive definite, at both sizes. Gold: above the requested accuracy.")
breakdown("ONLINE and ONLINE-mx", "ONLINE", [
    ("1e-2", [(D, D, D, D, D, D, D, "lost", "1.7e-4"),
              (D, D, D, D, D, D, D, "lost", "3.1e-4"),
              (D, D, D, D, D, D, D, "lost", "2.2e-4")]),
    ("1e-4", [("6.3", "24.8", "68.9", D, D, D, D, "157.8", "2.0e-6"),
              ("6.3", "24.8", D, "4.5", "4.3", "60.2", D, "172.7", "2.9e-6"),
              ("6.3", "24.8", D, "8.8", D, D, "60.2", "161.6", "2.3e-6")]),
    ("1e-6", [("29.4", "28.3", "42.3", D, D, D, D, "86.3", "2.8e-7"),
              ("29.4", "28.3", D, "3.7", "3.5", "35.1", D, "89.2", "2.8e-7"),
              ("29.4", "28.3", D, "7.2", D, D, "35.1", "86.9", "2.8e-7")])],
    "Formats: % of the 54,740 GEMMs at N = 143,360, one GPU. Relative error: residual at N = 40,960.\nlost: not positive definite at N = 143,360; the 1e-2 runs complete at N = 40,960.")
A.sync(prs); A.save(prs, deck)
print("tables drawn")
