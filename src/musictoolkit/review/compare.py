"""Two transcriptions side by side, bar by bar: notes as beat:pitch (beat 1.00 is the downbeat), and how many
onsets agree (same pitch within a sixth of a beat). Measure 1 is bar 0 (the pickup bar). Only the first voice of each
measure is read (up to its first <backup>).

  musictoolkit compare-musicxml A.musicxml B.musicxml [FROM TO]
"""

import re

from ..core.pitch import name as nm

COMMAND = "compare-musicxml"
HELP = "Two transcriptions side by side, bar by bar, with how many onsets agree"


def add_arguments(p):
    p.add_argument("a", help="the first MusicXML file")
    p.add_argument("b", help="the second MusicXML file")
    p.add_argument("first_bar", type=int, nargs="?", help="first bar to show (default 0, measure 1 being bar 0)")
    p.add_argument("last_bar", type=int, nargs="?", help="last bar to show (default the last)")


def run(args):
    PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    def bars(path):
        out = {}
        with open(path) as f:
            text = f.read()
        div = int(m.group(1)) if (m := re.search(r"<divisions>(\d+)</divisions>", text)) else 1
        for num, body in re.findall(r'<measure number="(\d+)"[^>]*>(.*?)</measure>', text, re.S):
            body = body.split("<backup>")[0]                # the first voice only
            pos, notes = 0.0, []
            for n in re.findall(r"<note\b[^>]*>(.*?)</note>", body, re.S):
                d = int(re.search(r"<duration>(\d+)", n).group(1)) / div
                chord = "<chord/>" in n
                st = re.search(r"<step>(\w)</step>\s*(?:<alter>(-?\d)</alter>)?\s*<octave>(\d)", n)
                if st and '<tie type="stop"/>' not in n:
                    p = 12 * (int(st.group(3)) + 1) + PC[st.group(1)] + int(st.group(2) or 0)
                    notes.append((round(pos - (d if chord else 0), 3) if chord else round(pos, 3), p))
                if not chord: pos += d
            out[int(num) - 1] = notes        # measure 1 is the pickup, bar 0
        return out
    a, b = bars(args.a), bars(args.b)
    lo, hi = (args.first_bar, args.last_bar) if args.last_bar is not None else (0, max(a))
    tot = agree = 0
    for bar in range(lo, hi + 1):
        x, y = a.get(bar, []), b.get(bar, [])
        m = sum(1 for s, p in x if any(abs(s - t) < 0.17 and p == q for t, q in y))
        tot += max(len(x), len(y)); agree += m
        flag = "" if m == len(x) == len(y) else "  <-- differs"
        print(f"bar {bar:3d}  A {' '.join(f'{s + 1:.2f}:{nm(p)}' for s, p in x)}")
        print(f"         B {' '.join(f'{s + 1:.2f}:{nm(p)}' for s, p in y)}{flag}")
    print(f"agreeing notes {agree} of {tot}")
