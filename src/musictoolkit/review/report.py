"""Bar-by-bar evidence for reviewing a transcription: the line's notes (beat position, pitch, loudness, which
model found them), the stem's attacks with their likely pitches (marked * when no line note is within 70 ms),
and raw model notes in the right-hand register that the line left out. Flags: MISS (a strong uncovered
attack), GRID (a note far from every slot), JUMP (a leap over a ninth).

  musictoolkit line-report LAYOUT rh-filled.json FROM TO [-e EVIDENCE]      (any meter)
"""

import numpy as np

from ..core.chart import Layout
from ..core.evidence import Evidence, add_evidence_argument
from ..core.formats import read_json
from ..core.pitch import name as nm

COMMAND = "line-report"
HELP = "Bar-by-bar evidence for a line: its notes, uncovered attacks and left-out model notes, with flags"


def add_arguments(p):
    p.add_argument("layout", help="the section's layout chart")
    p.add_argument("line", help="the line (rh-filled.json)")
    p.add_argument("first_bar", type=int, help="first bar to show")
    p.add_argument("last_bar", type=int, help="last bar to show")
    add_evidence_argument(p)


def run(args):
    E = Evidence(args.evidence)
    LAY = Layout(args.layout); line = read_json(args.line); lo, hi = args.first_bar, args.last_bar
    att = E.read("attacks.json"); pt = E.read("notes-pt.json"); bp = E.read("notes.json")
    pos = E.grid().beat_of
    SLOTS = [0, 1/4, 1/3, 1/2, 0.64, 2/3, 3/4, 1]
    lt = np.array([r["t"] for r in line])
    for bar in range(lo, hi + 1):
        d0 = LAY.downbeat(bar)                           # the bar's downbeat, beats from bar 1's
        a, b = d0 - 0.17, LAY.downbeat(bar + 1) - 0.17
        ch = LAY.bar_text(bar)
        ns = [r for r in line if a <= r["b"] < b]
        flags = []
        cells = []
        prev = None
        for r in ns:
            x = r["b"] - d0; fr = x - np.floor(x + 0.17)
            if min(abs(fr - s) for s in SLOTS) > 0.08: flags.append("GRID")
            if prev is not None and abs(r["p"] - prev) > 14: flags.append("JUMP")
            prev = r["p"]
            cells.append(f"{x + 1:.2f}:{nm(r['p'])}")
        atk = []
        for t in att:
            if not a <= t["b"] < b or not t["pitches"]: continue
            covered = len(lt) and np.min(np.abs(lt - t["t"])) < 0.07
            top = [p for p, s in t["pitches"] if p >= 58][:3]
            if not top: continue
            mark = "" if covered else "*"
            if not covered and t["pitches"][0][1] > 12 and t["pitches"][0][0] >= 60: flags.append("MISS")
            atk.append(f"{mark}{t['b'] - d0 + 1:.2f}:" + "/".join(nm(p) for p in top))
        raw = sorted({(round(pos(x["t"]) - d0 + 1, 2), nm(x["p"])) for x in pt + bp
                      if a <= pos(x["t"]) < b and x["p"] >= 60 and not (len(lt) and np.min(np.abs(lt - x["t"])) < 0.05 and any(abs(r["t"] - x["t"]) < 0.05 and r["p"] == x["p"] for r in ns))})
        print(f"bar {bar:3d} {ch:15s} {' '.join(sorted(set(flags)))}")
        print("   line   " + "  ".join(cells))
        print("   attack " + "  ".join(atk))
        if raw: print("   left   " + "  ".join(f"{p:.2f}:{n}" for p, n in raw))
