"""The bar-by-bar review view: per bar of a section, the line as built (the bar's head.txt line) and both note models'
notes from --min-pitch, clustered (50 ms), positions in beats from the barline with `quantize-line`'s local timing offset
taken out, so they read in the frame corrections are written in.


  musictoolkit review TUNEDIR SECTION FROM TO [--min-pitch 62]      (bar 0 = the section's pickup bar)


Each cluster: its position, then its notes top down as PITCH + velocity (the piano model's, or basic-pitch's
amplitude when only it heard the note), ' = the piano model only, " = basic-pitch only, * = the note the line took."""

import json

import numpy as np

from ..core.chart import Layout
from ..core.evidence import Evidence
from ..core.pitch import name as nm

COMMAND = "review"
HELP = "Review a built section bar by bar: the line as built beside both note models' notes"


def add_arguments(p):
    p.add_argument("tune", help="the transcription folder (transcription.json, head.txt)")
    p.add_argument("section", help="the section's name in transcription.json")
    p.add_argument("first_bar", type=int, help="first bar to show (0 = the section's pickup bar)")
    p.add_argument("last_bar", type=int, help="last bar to show")
    p.add_argument("--min-pitch", type=int, default=62, help="lowest MIDI pitch shown (default 62)")


def run(args):
    T, sec, lo, hi, minp = args.tune, args.section, args.first_bar, args.last_bar, args.min_pitch
    with open(f"{T}/transcription.json") as f:
        cfg = json.load(f)
    s = cfg["sections"][sec]
    lay = Layout(f"{T}/{s['layout']}")
    with open(f"{T}/head.txt") as f:
        head_lines = f.readlines()
    lines = [l for l in head_lines if l.strip() and not l.startswith(("#", "key:", "time:", "per-line:"))]
    # printed bar of this section's bar 0
    first = None; n = 0
    for it in cfg["sheet"]:
        if "text" in it: n += 1; continue
        a, b = it["bars"]
        if it["section"] == sec and first is None: first = n + 1 - a
        n += b - a + 1
    E = Evidence(f"{T}/{s['evidence']}")
    pos = E.grid().beat_of
    pt = E.read("notes-pt.json"); bp = E.read("notes.json"); line = E.read("rh-filled.json")
    # quantize-line's local offset (median deviation of near-beat line notes within 12 beats), which corrections are written after
    rb = np.array([pos(r["t"]) for r in line]); dv = rb - np.round(rb)
    def loff(b):
        m = (np.abs(rb - b) < 12) & (np.abs(dv) < 0.2)
        return float(np.median(dv[m])) if m.sum() >= 5 else 0.0
    ev = sorted([dict(x, src="pt") for x in pt if x["p"] >= minp] + [dict(x, src="bp") for x in bp if x["p"] >= minp], key=lambda x: x["t"])
    for bar in range(lo, hi + 1):
        d0, d1 = lay.downbeat(bar), lay.downbeat(bar + 1)          # the bar's downbeat and the next one's
        o = loff(d0 + (d1 - d0) / 2)
        print(f"--- bar {bar} (printed {first + bar}) {lay.bar_text(bar)}   [positions below have the local offset {o:+.2f} taken out]")
        print("  now: " + lines[first + bar - 1].strip())
        inb = [x for x in ev if d0 - 0.2 <= pos(x["t"]) < d1 - 0.2]
        cl, cur = [], []
        for x in inb:
            if cur and x["t"] - cur[0]["t"] > 0.05: cl.append(cur); cur = []
            cur.append(x)
        if cur: cl.append(cur)
        out = []
        for c in cl:
            b = pos(c[0]["t"]) - d0 - o
            ps = {}
            for x in c: ps.setdefault(x["p"], {})[x["src"]] = x["a"]
            ln = {r["p"] for r in line if abs(r["t"] - c[0]["t"]) < 0.06}
            it = []
            for p in sorted(ps, reverse=True):
                v = ps[p]; tag = "" if len(v) == 2 else ("'" if "pt" in v else '"')
                it.append(f"{'*' if p in ln else ''}{nm(p)}{tag}{int(100 * v.get('pt', v.get('bp', 0)))}")
            out.append(f"{b:.2f} " + " ".join(it))
        print("  ev:  " + " | ".join(out))
