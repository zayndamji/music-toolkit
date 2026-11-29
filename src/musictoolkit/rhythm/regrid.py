"""Beat positions again after a section's beat grid changes (a bar of its own meter, an ending re-anchored): every
evidence file that stores a note's beat next to its time gets the beat worked out again from the time on the new
grid, so the line (quantize-line) and the checks read the new bars. Times, pitches and levels stay as they are.

  musictoolkit regrid [-e EVIDENCE]      (after writing the section's new beats.json)

Files, where present: rh.json, rh-pt.json, rh-merged.json, rh-filled.json ("b" from "t", "be" from "e", "be" kept at
most two beats on as merge-lines and rescue keep it) and attacks.json ("b" from "t").
"""

import json

from ..core.evidence import Evidence, add_evidence_argument

COMMAND = "regrid"
HELP = "Work every stored beat in a section's evidence out again from its time, after its grid changed"


def add_arguments(p):
    add_evidence_argument(p)


def run(args):
    ev = Evidence(args.evidence)
    pos = ev.grid().beat_of
    for name in ("rh.json", "rh-pt.json", "rh-merged.json", "rh-filled.json", "attacks.json"):
        if not ev.exists(name): continue
        rows = ev.read(name); moved = 0
        for r in rows:
            b = round(pos(r["t"]), 3) if name == "attacks.json" else pos(r["t"])      # attacks rounds its beats
            moved += abs(b - r.get("b", b)) > 1e-3; r["b"] = b
            if "e" in r and "be" in r: r["be"] = min(pos(r["e"]), b + 2)
        ev.write(name, rows)
        print(f"{name}: {len(rows)} rows, {moved} moved")
