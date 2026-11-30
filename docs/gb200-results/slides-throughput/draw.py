# Draws the two tables on the "Title only" slides of the built deck (rows: gains_online.txt, gains_offline.txt, written by outline.py). usage: draw.py <deck.pptx>
import sys, os; sys.dont_write_bytecode = True
SK = os.environ.get("SK") or os.path.expanduser("~/.claude/skills/synced/89bc21dc-3f79-4ab1-9ff7-35c38d35a94e_92ede5be-bb06-4da9-a28a-ccb080d50878/accl-slides")
sys.path.insert(0, SK + "/scripts"); import accl_deck as A
HERE = os.path.dirname(os.path.abspath(__file__))
deck = sys.argv[1]
prs = A.open_pres(deck)
head = ["Accuracy", "Low tier", "Upstream", "PR 15", "Gain", "Relative error"]   # Tflop/s at N = 143,360; residual at N = 40,960
wsz = [150, 170, 130, 130, 130, 154]
h, gap, y0 = 30, 2, 136   # header and 9 rows end at y = 436; the footnote sits below, above the rail at 480
for mode in ("ONLINE", "OFFLINE"):
    slide = next(s for s in prs.slides if "Title only" in s.slide_layout.name and A.title_ph(s).text_frame.text.startswith(mode))
    rows = [l.rstrip("\n").split("|") for l in open(f"{HERE}/gains_{mode.lower()}.txt") if l.strip()]
    assert len(rows) <= 9
    x = 48; xs = []
    for w in wsz: xs.append(x); x += w
    for j, t in enumerate(head):
        A.draw_box(slide, xs[j], y0, wsz[j] - gap, h - gap, t, fill="title", color="background", size=18, font="head", align="l" if j < 2 else "ctr")
    for i, r in enumerate(rows):
        y = y0 + (i + 1) * h
        for j, t in enumerate(r):
            if j == 4: A.draw_box(slide, xs[j], y, wsz[j] - gap, h - gap, t, fill="teal", color="white", size=18, font="head", align="ctr")
            else: A.draw_box(slide, xs[j], y, wsz[j] - gap, h - gap, t, fill="soft", color="text", size=18, font="body", align="l" if j < 2 else "ctr")
    A.draw_box(slide, 48, y0 + 10 * h + 6, 864, 24, "* Upstream has no MXFP8: gain against upstream's FP8 per tile.  One GPU, 2D Matérn, N = 143,360; relative error at N = 40,960.",
               fill=None, color="text", size=14, font="body", align="l")
    print(mode, "table drawn:", len(rows), "rows")
A.save(prs, deck)
