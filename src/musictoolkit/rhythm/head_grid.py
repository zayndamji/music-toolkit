"""Beat grids for the in-head and out-head around a transcribed solo, anchored to the solo's grid (piano time).

  musictoolkit head-grid DIR SOLO_EVIDENCE IN_EVIDENCE OUT_EVIDENCE LAYOUT.json

DIR holds beats-all.json from head-beats; the evidence folders are the solo's (its beats.json, the anchor) and the
heads' (their notes-pt.json); LAYOUT.json gives the meter and the form's length. Writes each head's beats.json into its
evidence folder.

The full-mix beat tracker (head-beats) is noisy against the solo's checked grid (median -35 ms, interquartile
-81 to +12 ms over the solo) and, under the brushes of the in-head, drifts a beat in bars 8 to 10. So:
- Out-head: the tracked beats from the solo grid's last downbeat on (the out-head's bar 1; the tracker runs regularly
  there), moved onto it, then smoothed (a line through nine beats).
- In-head: bar starts from the soloist's own downbeat chords (two or more notes under C4 struck together, within 0.15 s of
  where an even grid puts the bar), tied to the solo's first downbeat for bar 33 and smoothed over three bars; bars
  with no chord are interpolated; the beats split each bar evenly. Its pulse is the soloist's, not the band's, which
  the performance's centring makes no difference to beyond the in-bar timing.
Then both are refined onto the soloist's playing (`refine`): with no trustworthy band pulse in the heads, the pulse follows the soloist's
onsets bar by bar, so a player's steady beat doesn't hear the soloist drift ahead or behind for several bars (an interpolated
grid did, by up to a quarter beat). The joins with the solo's grid stay fixed.
Writes each head's beats.json (pickup, a chorus of beats and one more, after) and prints the checks.
"""

import json

import numpy as np

from ..core.chart import Layout
from ..errors import InputError

COMMAND = "head-grid"
HELP = "Head grids anchored to the solo's grid and refined onto the soloist's own playing"


def _read(path):
    with open(path) as f:
        return json.load(f)


def _write(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f)


def add_arguments(p):
    p.add_argument("dir", help="folder with beats-all.json from head-beats")
    p.add_argument("solo_evidence", help="the solo's evidence folder (its beats.json)")
    p.add_argument("in_evidence", help="the in-head's evidence folder (its notes-pt.json)")
    p.add_argument("out_evidence", help="the out-head's evidence folder (its notes-pt.json)")
    p.add_argument("layout", help="the solo's layout chart: the meter and the form's length")


def run(args):
    D, SOLO_EV, IN_EV, OUT_EV = args.dir, args.solo_evidence, args.in_evidence, args.out_evidence
    LAY = Layout(args.layout); B, F = LAY.beats, LAY.form_len
    CH = LAY.downbeat(F + 1)                             # beats in a chorus, each bar by its own meter

    def bar_starts(n):
        """Beat indices of the barlines of the bars wholly inside a grid of n beats (from bar 1), and the one after."""
        s = [0]
        while LAY.downbeat(len(s) + 1) <= n - 1: s.append(LAY.downbeat(len(s) + 1))
        return np.array(s)

    A = np.array(_read(f"{D}/beats-all.json"))
    solo = _read(f"{SOLO_EV}/beats.json")
    S0, SEND = solo["beats"][0], solo["beats"][-1]

    def smooth(t, k=4):
        i = np.arange(len(t)); out = np.empty(len(t))
        for j in i:
            lo, hi = max(0, j - k), min(len(t), j + k + 1)
            a, b = np.polyfit(i[lo:hi], t[lo:hi], 1); out[j] = a * j + b
        return out

    def chords(path, lo, hi):
        pt = _read(path)
        if not pt: raise InputError(f"{path} has no notes")
        cl, cur = [], [pt[0]]
        for n in pt[1:]:
            if n["t"] - cur[0]["t"] < 0.05: cur.append(n)
            else: cl.append(cur); cur = [n]
        cl.append(cur)
        return np.array([c[0]["t"] for c in cl if sum(1 for x in c if x["p"] < 60) >= 2 and lo <= c[0]["t"] <= hi])

    def onsets(path, lo, hi):
        """His note onsets (piano model, notes within 50 ms as one) between lo and hi seconds."""
        pt = sorted(x["t"] for x in _read(path) if lo <= x["t"] <= hi)
        out = []
        for t in pt:
            if not out or t - out[-1] > 0.05: out.append(t)
        return np.array(out)

    def refine(grid, ons, fixed, rounds=4):
        """Pull the pulse onto the soloist's playing: per bar, the median offset (in beats) of the soloist's onsets within a quarter beat of
        a beat, smoothed over three bars, moves that bar's beats; the beats in `fixed` (indices) stay where they are, and
        the correction fades to nothing over the bar next to each. His timing inside the bar is kept; a bar with fewer
        than three such onsets takes its neighbours' correction."""
        g = grid.copy(); s = bar_starts(len(g)); nb = len(s) - 1
        for _ in range(rounds):
            idx = np.arange(len(g))
            b = np.interp(ons, g, idx)
            dev = b - np.round(b); near = np.abs(dev) < 0.25
            d = np.full(nb, np.nan)
            for j in range(nb):
                m = near & (np.round(b) >= s[j]) & (np.round(b) < s[j + 1])
                if m.sum() >= 3: d[j] = np.median(dev[m])
            have = ~np.isnan(d)
            if not have.any(): break
            d = np.interp(np.arange(nb), np.arange(nb)[have], d[have])
            d = np.convolve(np.pad(d, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
            per_beat = np.interp(idx, s[:-1] + (np.diff(s) - 1) / 2, d)
            for f in fixed:
                w = np.clip(np.abs(idx - f) / B, 0, 1); per_beat *= w
            beat_len = np.gradient(g)
            g = g + per_beat * beat_len
            if not np.all(np.diff(g) > 0):
                raise InputError("refining the grid onto the soloist's onsets put beats out of order: check the heads' notes and beats-all.json")
        return g

    def wander(grid, ons):
        """Per-bar median offset of the soloist's near-beat onsets: its spread (beats) and the bars off by more than 0.1."""
        b = np.interp(ons, grid, np.arange(len(grid))); dev = b - np.round(b); near = np.abs(dev) < 0.25
        s = bar_starts(len(grid)); bar = np.searchsorted(s, np.round(b), side="right") - 1
        d = [np.median(dev[near & (bar == j)]) for j in range(len(s) - 1) if (near & (bar == j)).sum() >= 3]
        return float(np.std(d)), int(np.sum(np.abs(d) > 0.1))

    def report(name, grid, ch):
        iv = np.diff(grid)
        downs = grid[bar_starts(len(grid))]
        near = [1000 * (c - downs[np.argmin(np.abs(downs - c))]) for c in ch]
        near = [x for x in near if abs(x) < 120]
        print(f"{name}: bar 1 at {grid[0]:.3f} s, end {grid[-1]:.3f} s, BPM {60 / np.median(iv):.1f} "
              f"(beats {iv.min():.3f} to {iv.max():.3f} s); his chords near a downbeat: {len(near)}, median {np.median(near):+.0f} ms")

    # out-head
    k = int(np.argmin(np.abs(A - SEND)))
    raw = A[k:k + CH + 1] + (SEND - A[k])
    out = smooth(raw); out += SEND - out[0]
    ons = onsets(f"{OUT_EV}/notes-pt.json", out[0] - 0.3, out[-1] + 0.3)
    before = wander(out, ons)
    out = refine(out, ons, fixed=[0])
    print(f"head-out: per-bar wander of his onsets {before[0]:.3f} beat ({before[1]} bars over 0.1) -> {wander(out, ons)[0]:.3f} ({wander(out, ons)[1]})")
    pick = solo["beats"][-7:-1]
    _write({"beats": out.tolist(), "pickup": pick, "after": []}, f"{OUT_EV}/beats.json")
    report("head-out", out, chords(f"{OUT_EV}/notes-pt.json", SEND - 0.2, out[-1]))

    # in-head
    ch = chords(f"{IN_EV}/notes-pt.json", 0, S0)
    if not len(ch):
        raise InputError(f"no chords (two or more notes under C4 together) before the solo in {IN_EV}/notes-pt.json: the in-head has no bar 1")
    first = ch[0]                                       # the soloist's first downbeat chord: bar 1
    meter = np.array([LAY.bar_beats(j) for j in range(1, F + 1)]) / B      # each bar's length in bars of the chart's meter
    at = np.concatenate([[0], np.cumsum(meter)])         # where each bar starts, in those bars
    bar = (S0 - first) / at[-1]
    starts = np.full(F + 1, np.nan); starts[0], starts[F] = first, S0
    exp = first + bar * at
    for j in range(1, F):
        c = ch[np.abs(ch - exp[j]) < 0.15]
        if len(c): starts[j] = c[np.argmin(np.abs(c - exp[j]))]
    have = ~np.isnan(starts)
    print(f"head-in: bar starts from his chords in {have.sum() - 2} of {F - 1} bars")
    starts = np.interp(at, at[have], starts[have])
    lens = np.diff(starts) / meter                      # smoothed per bar of the chart's meter, then back to each bar's own
    lens = np.convolve(np.pad(lens, 1, mode="edge"), np.ones(3) / 3, mode="valid") * meter
    starts = first + np.concatenate([[0], np.cumsum(lens)]); starts = first + (starts - first) * (S0 - first) / (starts[-1] - first)
    nbt = [LAY.bar_beats(j + 1) for j in range(F)]
    grid = np.concatenate([np.linspace(starts[j], starts[j + 1], nbt[j] + 1)[:nbt[j]] for j in range(F)] + [[S0]])
    ons = onsets(f"{IN_EV}/notes-pt.json", grid[0] - 0.3, S0 + 0.3)
    before = wander(grid, ons)
    grid = refine(grid, ons, fixed=[CH])
    print(f"head-in: per-bar wander of his onsets {before[0]:.3f} beat ({before[1]} bars over 0.1) -> {wander(grid, ons)[0]:.3f} ({wander(grid, ons)[1]})")
    pick = (grid[0] - (grid[1] - grid[0]) * np.arange(6, 0, -1)).tolist()
    _write({"beats": grid.tolist(), "pickup": pick, "after": solo["beats"][1:7]}, f"{IN_EV}/beats.json")
    report("head-in", grid, ch)
