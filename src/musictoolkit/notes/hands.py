"""Right hand from a clean piano transcription, as one best path. Each onset cluster (notes within 40 ms) offers
its top note, or nothing (left hand only). The path's cost adds: a leap from the previous right-hand note
(free up to a fourth, then growing), low register (under Eb4), a note that is not clearly the loudest of a chord
(the line is voiced on top and louder), a long held note inside a low cluster (comping), and skipping a cluster
whose top note sits high and loud (a melody note lost). Viterbi over the clusters, keeping the last chosen pitch
as state. A note an octave under the cluster's top is a candidate too (the models double some notes an octave up).

  musictoolkit right-hand notes.json -o rh.json [-e EVIDENCE]      (the section's beats.json places the notes)

--rh-low, --rh-high and --line-low set the soloist's register; the defaults suit a jazz pianist's right hand.
"""

import numpy as np

from ..core.evidence import Evidence, add_evidence_argument
from ..core.formats import read_json, write_json
from ..errors import InputError

COMMAND = "right-hand"
HELP = "Pick the right-hand line out of a piano transcription as one best path"


def add_arguments(p):
    p.add_argument("notes", help="a notes file (notes.json or notes-pt.json)")
    p.add_argument("-o", "--out", required=True, help="the line to write (rh.json, rh-pt.json)")
    p.add_argument("--rh-low", type=int, default=56, help="lowest MIDI pitch of the soloist's line (default 56, Ab3)")
    p.add_argument("--rh-high", type=int, default=88, help="highest MIDI pitch of the line (default 88, E6)")
    p.add_argument("--line-low", type=int, default=63, help="under this MIDI pitch the line is less likely (default 63, Eb4)")
    p.add_argument("--low", type=float, default=0.15, help="cost per minor third under --line-low (default 0.15)")
    p.add_argument("--loud", type=float, default=2.5, help="weight of a note's loudness against the median (default 2.5)")
    p.add_argument("--skip", type=float, default=1.3, help="cost of leaving out a cluster whose top is in the line's register (default 1.3)")
    add_evidence_argument(p)


def run(args):
    RH_LOW, RH_HIGH, LINE_LOW = args.rh_low, args.rh_high, args.line_low
    notes = read_json(args.notes)
    pos = Evidence(args.evidence).grid().beat_of
    notes = [n for n in notes if n["e"] - n["t"] >= 0.04]
    if not notes:
        raise InputError(f"{args.notes} has no notes of 40 ms or longer")
    cl, cur = [], [notes[0]]
    for n in notes[1:]:
        if n["t"] - cur[0]["t"] < 0.04: cur.append(n)
        else: cl.append(sorted(cur, key=lambda x: x["p"])); cur = [n]
    cl.append(sorted(cur, key=lambda x: x["p"]))
    vel = np.array([n["a"] for n in notes]); vmed = float(np.median(vel))
    LOW, LOUD, SKIP = args.low, args.loud, args.skip
    def note_cost(c):
        top = c[-1]; p = top["p"]; cost = -LOUD * (top["a"] - vmed)
        if p < LINE_LOW: cost += LOW * (LINE_LOW - p) / 3
        if len(c) >= 2:
            second = c[-2]
            if top["a"] < second["a"] + 0.03: cost += 0.8           # not voiced above the chord
            if p - second["p"] <= 2: cost += 0.6                   # a cluster top, not a line note
        if len(c) >= 3 and p < 67: cost += 1.2
        if top["e"] - top["t"] > 1.0 and len(c) >= 2: cost += 0.6
        if top["a"] < vmed - 0.1: cost += 0.5
        return cost
    def skip_cost(c):
        top = c[-1]; s = 0.0
        if top["p"] >= LINE_LOW: s += SKIP + max(0.0, top["a"] - vmed) * 4
        if len(c) == 1 and top["p"] >= 60: s += 0.5
        return s
    def leap(a, b):
        d = abs(a - b); return 0.0 if d <= 5 else (d - 5) * 0.12 + (0.8 if d > 12 else 0)
    # states: last right-hand pitch (or None at the start); keep the best per pitch
    states = {None: (0.0, [])}
    for c in cl:
        nxt = {}
        sc = skip_cost(c)
        # candidates: the top note, and the next one down when it is an octave under the top (the model doubled it)
        cands = [(c[-1], note_cost(c))]
        lower = [n for n in c[:-1] if c[-1]["p"] - n["p"] in (12, 24)]
        if lower: cands.append((lower[-1], note_cost(c[:-1] if c[:-1][-1] is lower[-1] else c) + 0.2))
        for last, (cost, path) in states.items():
            if last not in nxt or cost + sc < nxt[last][0]: nxt[last] = (cost + sc, path)
            for n, nc in cands:
                p = n["p"]; k = cost + nc + (leap(last, p) if last is not None else 0)
                if p not in nxt or k < nxt[p][0]: nxt[p] = (k, path + [n])
        states = nxt
    cost, path = min(states.values(), key=lambda v: v[0])
    out = [{"t": n["t"], "e": n["e"], "p": n["p"], "a": n["a"], "b": pos(n["t"]), "be": pos(n["e"])} for n in path]
    write_json(out, args.out)
    print(len(cl), "clusters,", len(out), "right-hand notes")
