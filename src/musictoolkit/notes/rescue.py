"""Fill gaps in the right-hand line: an attack in the stem with no line note within 70 ms gets a note when a
raw model note (either model, Ab3 to E6) sits within 70 ms of it with a pitch among the attack's three likeliest,
the note is not a lower member of a three-note left-hand cluster, and it fits the line: under Eb4 only within a
fourth of the line notes on both sides, otherwise within a sixth of one of them.

  musictoolkit rescue [-e EVIDENCE]

Reads rh-merged.json, attacks.json, notes-pt.json, notes.json and beats.json; writes rh-filled.json and lists what it
added.
"""

import numpy as np

from ..core.evidence import Evidence, add_evidence_argument
from ..core.pitch import name as nm

COMMAND = "rescue"
HELP = "Fill gaps in the right-hand line from raw model notes at uncovered attacks"


def add_arguments(p):
    p.add_argument("--rh-low", type=int, default=56, help="lowest MIDI pitch of the soloist's line (default 56, Ab3)")
    p.add_argument("--rh-high", type=int, default=88, help="highest MIDI pitch of the line (default 88, E6)")
    p.add_argument("--line-low", type=int, default=63, help="under this MIDI pitch the line is less likely (default 63, Eb4)")
    add_evidence_argument(p)


def run(args):
    ev = Evidence(args.evidence)
    RH_LOW, RH_HIGH, LINE_LOW = args.rh_low, args.rh_high, args.line_low
    line = ev.read("rh-merged.json"); att = ev.read("attacks.json")
    raw = ev.read("notes-pt.json") + ev.read("notes.json")
    pos = ev.grid().beat_of
    added = []
    for a in att:
        if not a["pitches"] or any(abs(r["t"] - a["t"]) < 0.07 for r in line + added): continue
        likely = [p for p, s in a["pitches"][:3]]
        cands = [x for x in raw if abs(x["t"] - a["t"]) < 0.07 and RH_LOW <= x["p"] <= RH_HIGH and x["p"] in likely]
        if not cands: continue
        near = [r["p"] for r in line if abs(r["b"] - a["b"]) < 2]
        best = None
        for x in sorted(cands, key=lambda x: likely.index(x["p"])):
            cl = [y for y in raw if abs(y["t"] - x["t"]) < 0.05]
            if len({y["p"] for y in cl}) >= 3 and x["p"] < max(y["p"] for y in cl): continue
            if near and x["p"] < np.median(near) - 14: continue
            prv = [r for r in line if r["t"] < x["t"]][-1:]; nxt = [r for r in line if r["t"] > x["t"]][:1]
            if x["p"] < LINE_LOW and not (prv and nxt and abs(x["p"] - prv[0]["p"]) <= 5 and abs(x["p"] - nxt[0]["p"]) <= 5): continue
            if x["p"] >= LINE_LOW and prv and nxt and min(abs(x["p"] - prv[0]["p"]), abs(x["p"] - nxt[0]["p"])) > 9: continue
            best = x; break
        if best:
            r = {"t": best["t"], "e": best["e"], "p": best["p"], "a": best["a"], "b": pos(best["t"]), "be": pos(best["e"]), "added": True}
            added.append(r)
    out = sorted(line + added, key=lambda r: r["t"])
    for r in out:
        if r["be"] - r["b"] > 2: r["be"] = r["b"] + 2
    ev.write("rh-filled.json", out)
    print(len(added), "notes added (beat from the section's first downbeat:pitch):", " ".join(f"{r['b']:.2f}:{nm(r['p'])}" for r in added))
