# Draws the table of the "Title only" slide of the built deck (rows: gains.txt, written by outline.py). usage: draw.py <deck.pptx> <gains.txt>
import sys; sys.dont_write_bytecode = True
SK = "/home/aabdurakhmanov/.claude/skills/synced/89bc21dc-3f79-4ab1-9ff7-35c38d35a94e_92ede5be-bb06-4da9-a28a-ccb080d50878/accl-slides"
sys.path.insert(0, SK + "/scripts"); import accl_deck as A
deck = sys.argv[1]
prs = A.open_pres(deck)
slide = next(s for s in prs.slides if "Title only" in s.slide_layout.name and "against upstream" in A.title_ph(s).text_frame.text)
head = ["Accuracy, decisions", "Low tier", "Upstream", "PR 15", "Gain", "Relative error"]   # Tflop/s at N = 143,360; residual at N = 40,960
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
A.save(prs, deck)
print("table drawn:", len(rows), "rows")
