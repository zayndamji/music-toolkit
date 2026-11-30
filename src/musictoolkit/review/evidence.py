"""Every raw note of a bar, both models side by side, for reviewing a transcription by hand.


  musictoolkit show-evidence LAYOUT FROM TO [--min-pitch 60] [-e EVIDENCE]      (any meter)


Per bar (bar 0 = the pickup bar): onsets clustered within 50 ms, each note as PITCH(pt velocity / bp amplitude),
'pt' or 'bp' only when one model found it, and '*' on the note the line (rh-filled.json) took. Beats count from 1.
"""

from ..core.chart import Layout
from ..core.evidence import Evidence, add_evidence_argument
from ..core.pitch import name as nm

COMMAND = "show-evidence"
HELP = "Every raw note of a section's bars, both note models side by side"


def add_arguments(p):
    p.add_argument("layout", help="the section's layout chart")
    p.add_argument("first_bar", type=int, help="first bar to show (0 = the pickup bar)")
    p.add_argument("last_bar", type=int, help="last bar to show")
    p.add_argument("--min-pitch", type=int, default=60, help="lowest MIDI pitch shown (default 60)")
    add_evidence_argument(p)


def run(args):
    E = Evidence(args.evidence)
    LAY = Layout(args.layout); lo, hi, minp = args.first_bar, args.last_bar, args.min_pitch
    pos = E.grid().beat_of
    pt = E.read("notes-pt.json"); bp = E.read("notes.json"); line = E.read("rh-filled.json")
    ev = [dict(x, src="pt") for x in pt] + [dict(x, src="bp") for x in bp]
    ev = [x for x in ev if x["p"] >= minp]; ev.sort(key=lambda x: x["t"])
    for bar in range(lo, hi + 1):
        d0, d1 = LAY.downbeat(bar), LAY.downbeat(bar + 1)            # the bar's downbeat and the next one's
        inb = [x for x in ev if d0 - 0.2 <= pos(x["t"]) < d1 - 0.2]
        cl, cur = [], []
        for x in inb:
            if cur and x["t"] - cur[0]["t"] > 0.05: cl.append(cur); cur = []
            cur.append(x)
        if cur: cl.append(cur)
        out = []
        for c in cl:
            b = pos(c[0]["t"]) - d0 + 1
            ps = {}
            for x in c: ps.setdefault(x["p"], {})[x["src"]] = x["a"]
            ln = {r["p"] for r in line if abs(r["t"] - c[0]["t"]) < 0.06}
            items = []
            for p in sorted(ps, reverse=True):
                s = ps[p]; tag = "" if len(s) == 2 else s and list(s)[0]
                items.append(f"{'*' if p in ln else ''}{nm(p)}({s.get('pt', 0):.2f}/{s.get('bp', 0):.2f}){'' if not tag else ' ' + tag}")
            out.append(f"{b:5.2f}: " + " ".join(items))
        print(f"bar {bar}")
        for o in out:
            print("   " + o)
