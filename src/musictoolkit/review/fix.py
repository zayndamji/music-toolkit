"""Add bar corrections to corrections.json from compact lines: BAR | PITCH:START:LEN ... | why
START and LEN in beats from the bar line, fractions allowed (2+1/3). An empty note list makes the bar a rest.

  musictoolkit add-corrections corrections.json < lines.txt

  12 | Bb4:0:1 C5:1:0.5 D5:1+1/2:2.5 | the run is a step lower on the record
"""

import json
import sys
from fractions import Fraction

COMMAND = "add-corrections"
HELP = "Add bars written by hand to a corrections file, from compact lines on standard input"


def add_arguments(p):
    p.add_argument("corrections", help="the corrections file (created if missing)")


def run(args):
    path = args.corrections
    try:
        with open(path) as f:
            corr = json.load(f)
    except FileNotFoundError:
        corr = {"bars": {}}
    num = lambda s: float(sum(Fraction(x) for x in s.split("+")))
    for line in sys.stdin:
        line = line.strip()
        if not line or line.startswith("#"): continue
        bar, notes, why = [x.strip() for x in line.split("|")]
        spec = []
        for tok in notes.split():
            p, st, ln = tok.split(":"); spec.append([num(st), p, num(ln)])
        corr["bars"][str(int(bar))] = {"notes": spec, "why": why}
    with open(path, "w") as f:
        json.dump(corr, f, indent=1)
    print(len(corr["bars"]), "bars corrected")
