"""A line's notes bar by bar as beat:pitch (beat 1.00 is the downbeat), with each bar's chords.

  musictoolkit show-line LAYOUT FROM TO [LINE]      (LINE default rh.json)
"""

import os

from ..core.chart import Layout
from ..core.formats import read_json
from ..core.pitch import name as nm

COMMAND = "show-line"
HELP = "A line's notes bar by bar as beat:pitch"


def add_arguments(p):
    p.add_argument("layout", help="the section's layout chart")
    p.add_argument("first_bar", type=int, help="first bar to show")
    p.add_argument("last_bar", type=int, help="last bar to show")
    p.add_argument("line", nargs="?", default="rh.json", help="the line (default rh.json)")


def run(args):
    rh = read_json(args.line); LAY = Layout(args.layout); M = LAY.beats
    lo, hi = args.first_bar, args.last_bar
    for bar in range(lo, hi + 1):
        ns = [r for r in rh if M * (bar - 1) - 0.12 <= r["b"] < M * bar - 0.12]
        ch = LAY.bar_text(bar)
        print(f"{bar:3d} {ch:15s} " + "  ".join(f"{r['b'] - M * (bar - 1) + 1:4.2f}:{nm(r['p'])}" for r in ns))
