"""Quantize a transcribed line to its section's beat grid and write it in the melody text format (`text-to-musicxml`).
Any meter and key: both come from the layout chart (`musictoolkit.core.chart.Layout`), with the form's length and
section labels.
Each beat takes its own grid: eighths (the default, swung offbeats snap to the and), triplets (a note on
the first third, or three notes), sixteenths (four notes), sextuplets (six), 32nds (eight) or 32nd triplets (twelve: a ballad's runs). Notes run to the next note unless a real
gap (half a beat or more) leaves a rest. Spelling follows the chord and the key (`musictoolkit.core.chart.spell`).
--precise SECONDS (a horn's line: the build passes PRECISE): each note is written where it was played, not where a
swung eighth would put it. A beat takes the simplest grid (eighths, triplets, sixteenths, sextuplets, 32nds, 32nd
triplets, all straight) that puts every note in it within SECONDS of its place, else the closest; and a note ends where
it stops sounding, not at the next note, with a rest wherever the gap is REST_GAP seconds or more (its end takes a slot
of its beat's grid like a note).
A corrections file replaces whole bars with notes written by hand (bar 0 = the pickup bar; starts and lengths in beats
from the barline). --bars: bars after the pickup bar, a whole number of choruses; --label names the first section
when the line is one chorus (a head), else each chorus starts "Ch1", "Ch2"...

  musictoolkit quantize-line rh-filled.json LAYOUT.json -o line.txt [--corrections C.json] [--composed C.txt] [-e EVIDENCE]

Reads the section's beats.json, and levels.npz for a piano's note ends (a horn's line, from `horn-line`, carries its
own)."""

import numpy as np

from ..core.chart import Layout, spell as spell_note
from ..core.evidence import Evidence, add_evidence_argument
from ..core.formats import read_json
from ..core.pitch import midi
from ..errors import InputError

REST_GAP = 0.2            # seconds: --precise writes a rest where a note stops sounding this long before the next

COMMAND = "quantize-line"
HELP = "Quantize a transcribed line onto its beat grid and write it in the melody text format"


def add_arguments(p):
    p.add_argument("line", help="the line (a pianist's rh-filled.json, a horn's line.json)")
    p.add_argument("layout", help="the section's layout chart")
    p.add_argument("-o", "--out", required=True, help="the melody text file to write")
    p.add_argument("--corrections", help="bars written out by hand ({\"bars\": {bar: {\"notes\": [[start, name, length], ...]}}})")
    p.add_argument("--composed", help="melody text lines written by hand, appended after the transcribed bars")
    p.add_argument("--bars", type=int, help="bars after the pickup bar, a whole number of choruses (default one chorus)")
    p.add_argument("--label", help="the first section's label when the line is one chorus (default the layout's)")
    p.add_argument("--precise", type=float, help="write each note within this many seconds of where it was played, and end it where "
                   "it stops sounding (a horn: 0.07); default: swung eighths where they fit, notes held to the next")
    p.add_argument("--twin", type=float, default=0.3, help="the same pitch twice within this many beats is one note (default 0.3, for "
                   "the piano models' double detections; a horn line, whose repeats are tongued attacks, takes less)")
    add_evidence_argument(p)


def run(args):
    ev = Evidence(args.evidence)
    rh = read_json(args.line); lay = Layout(args.layout); out = args.out
    B = lay.beats
    corr = read_json(args.corrections) if args.corrections else {"bars": {}}
    # optional: bars written by hand (head-text lines, one per bar) appended after the transcribed ones
    composed = []
    if args.composed:
        with open(args.composed) as f:
            composed = [l.rstrip() for l in f if l.strip() and not l.startswith("#")]
    # a piano's line ends where its pitch's level falls (levels.npz); a horn's line (horn-line) carries its own ends
    lv = np.load(ev.path("levels.npz")) if ev.exists("levels.npz") else None
    if lv is not None: SEMI, LP0, LHOP, LSR, LT0 = lv["semi"], int(lv["p0"]), int(lv["hop"]), int(lv["sr"]), float(lv["t0"])
    tpos = ev.grid().beat_of
    def sound_end(r):
        """Beat position where the note's pitch falls 12 dB under its peak (pedal-free), at most two beats on."""
        if lv is None: return r["be"]
        k = r["p"] - LP0
        if not 0 <= k < SEMI.shape[0]: return r["be"]
        i0 = int((r["t"] - LT0) * LSR / LHOP); i1 = min(SEMI.shape[1], i0 + int(1.0 * LSR / LHOP))
        seg = SEMI[k, i0:i1]
        if len(seg) < 4: return r["be"]
        pk = int(np.argmax(seg[:6])); peak = seg[pk]
        below = np.where(seg[pk:] < peak - 12)[0]
        t_end = r["t"] + ((pk + below[0]) if len(below) else len(seg)) * LHOP / LSR
        return min(tpos(t_end), r["b"] + 2)
    # the same pitch detected twice within --twin beat is one note (the louder onset's time, the later end)
    rh.sort(key=lambda r: r["t"]); dd = []
    for r in rh:
        twin = next((q for q in dd[-4:] if q["p"] == r["p"] and abs(q["b"] - r["b"]) < args.twin), None)
        if twin:
            if r["a"] > twin["a"]: twin.update({k: r[k] for k in ("t", "b", "a")})
            twin["be"] = max(twin["be"], r["be"]); twin["e"] = max(twin["e"], r["e"])
        else: dd.append(dict(r))
    rh = dd
    # local timing offset: median offset of near-beat notes over eight bars, taken out
    bs = np.array([r["b"] for r in rh]); dev = bs - np.round(bs)
    for r in rh:
        m = (np.abs(bs - r["b"]) < 12) & (np.abs(dev) < 0.2)
        off = float(np.median(dev[m])) if m.sum() >= 5 else 0.0
        r["b"] = r["b"] - off
        r["be"] = sound_end(r) - (off if args.precise else 0.0)
    NB = args.bars if args.bars is not None else lay.form_len   # bars after the pickup bar: the choruses transcribed
    bar_chords = lay.chords                          # [(beat, symbol)] for bar 0 (pickup) .. NB
    # beats from the pickup bar's first beat: each bar by its own length (a "2/4" bar is two beats)
    P = lay.bar_beats(0)
    start = lambda bar: lay.downbeat(bar) + P        # bar's first beat
    blen = lay.bar_beats
    END = start(NB + 1)
    # 1. notes into beats (a note up to 0.17 beat early belongs to the next beat), each beat on the grid that fits
    # best: notes go to distinct slots in order (no two notes on one slot), cost = distance to the slot plus a
    # small price for the busier grids. A swung eighth's "and" is expected at 0.6 of the beat.
    from itertools import combinations
    SIX = [k / 6 for k in range(6)]
    EIGHT = [k / 8 for k in range(8)]; TWELVE = [k / 12 for k in range(12)]
    GRIDS = [("e", [0, .5], [0, .64], 0.0), ("t", [0, 1/3, 2/3], [0, 1/3, 2/3], 0.07), ("s", [0, .25, .5, .75], [0, .25, .5, .75], 0.12), ("x", SIX, SIX, 0.2),
             ("z", EIGHT, EIGHT, 0.3), ("w", TWELVE, TWELVE, 0.4)]   # 32nds and 32nd triplets: a ballad's runs, eight or twelve to a beat
    beats = {}
    def seconds(i):                          # the length of beat i (from the pickup bar's first beat) in seconds
        g = ev.grid(); return float(g.time_of(i - P + 1) - g.time_of(i - P))
    def into_beat(b, n):
        early = 0.17                         # a note up to this early is the next beat's ...
        if args.precise:                     # ... precise: only as early as the tolerance (an anticipation is written so)
            early = min(early, args.precise / max(seconds(int(np.floor(b + 0.17))), 1e-3))
        i = int(np.floor(b + early)); f = max(0.0, b - i)
        if 0 <= i < END: beats.setdefault(i, []).append({**n, "f": f})
    for k, r in enumerate(rh):
        r["id"] = k
        into_beat(r["b"] + P, r)            # beat 0 = the pickup bar's first beat
        # precise: where the note stops sounding REST_GAP before the next, its end takes a slot too (a rest follows)
        if args.precise and (rh[k + 1]["t"] if k + 1 < len(rh) else np.inf) - r["e"] >= REST_GAP and r["be"] > r["b"]:
            into_beat(r["be"] + P, {"p": None, "a": 0.0, "end_of": k})
    events, grid_of, dropped, qend = [], {}, 0, {}
    for i, ns in sorted(beats.items()):
        ns = sorted(ns, key=lambda n: n["f"])
        while len(ns) > 12:                  # more than twelve to a beat: drop the weakest (an end before a note)
            ns.remove(min(ns, key=lambda n: (n["p"] is not None, n["a"]))); dropped += 1
        best = None
        if args.precise:                     # the simplest straight grid with every note within --precise seconds
            tol = args.precise / max(seconds(i), 1e-3)
            for name, slots, _, price in GRIDS:
                if len(ns) > len(slots): continue
                # the notes choose the grid; an end (where a rest starts) takes the nearest free slot of it
                fit = min(((max([abs(n["f"] - slots[k]) for n, k in zip(ns, pick) if n["p"] is not None] or [0.0]),
                            sum(abs(n["f"] - slots[k]) * (1.0 if n["p"] is not None else 0.25) for n, k in zip(ns, pick)), pick)
                           for pick in combinations(range(len(slots)), len(ns))), key=lambda c: (c[1], c[0]))
                if fit[0] <= tol: best = (0, slots, fit[2]); break
                cost = fit[1] / len(ns) + price / 4
                if best is None or cost < best[0]: best = (cost, slots, fit[2])
        else:
            for name, slots, targets, price in GRIDS:
                if len(ns) > len(slots): continue
                for pick in combinations(range(len(slots)), len(ns)):
                    cost = sum(abs(n["f"] - targets[k]) for n, k in zip(ns, pick)) / len(ns) + price
                    if best is None or cost < best[0]: best = (cost, slots, pick)
        _, slots, pick = best
        grid_of[i] = slots
        for n, k in zip(ns, pick):
            if n["p"] is None: qend[n["end_of"]] = i + slots[k]
            else: events.append([i + slots[k], n["p"], n["a"], n["be"] + P, n["id"]])
    events.sort(key=lambda e: e[:4])
    fixed_end = {}
    for bar_s, spec in corr["bars"].items():
        bar = int(bar_s); b0 = start(bar)
        events = [e for e in events if not b0 <= e[0] < b0 + blen(bar)]
        qend = {k: q for k, q in qend.items() if not b0 <= q < b0 + blen(bar)}
        for st, name, ln in spec["notes"]:
            en = round((st + ln) * 24) / 24; st = round(st * 24) / 24; ln = en - st   # onto the notation's 24ths (triplets written to 4 decimals, 32nds as eighths of a beat)
            e = [b0 + st, midi(name), 1.0, b0 + st + ln, None]; events.append(e); fixed_end[round(b0 + st, 4)] = b0 + st + ln
        for i in range(b0, b0 + blen(bar)):
            sts = [round(e[0] - i, 4) for e in events if i <= e[0] < i + 1]
            six = [k / 6 for k in range(6)]
            grid_of[i] = TWELVE if any(min(abs(x - k / 12) for k in (1, 5, 7, 11)) < 1e-3 for x in sts) else EIGHT if any(min(abs(x - k / 8) for k in (1, 3, 5, 7)) < 1e-3 for x in sts) else six if any(min(abs(x - k / 6) for k in (1, 5)) < 1e-3 for x in sts) else [0, 1/3, 2/3] if any(abs(x - 1/3) < 1e-3 or abs(x - 2/3) < 1e-3 for x in sts) else [0, .25, .5, .75] if any(abs(x - .25) < 1e-3 or abs(x - .75) < 1e-3 for x in sts) else [0, .5]
    events.sort(key=lambda e: e[:4])
    # 2. durations: to the next note, or a rest when the note ends half a beat or more before it
    segs = []                                # (start, end, pitch or None)
    for k, (st, p, a, be, nid) in enumerate(events):
        nxt = events[k + 1][0] if k + 1 < len(events) else END
        end = nxt
        if round(st, 4) in fixed_end:
            segs.append((st, min(fixed_end[round(st, 4)], nxt), p)); continue
        if args.precise:                     # to its own end where a rest follows, else on to the next note
            q = qend.get(nid)
            segs.append((st, min(q, nxt) if q is not None and q > st + 1e-6 else nxt, p)); continue
        if nxt - be >= 0.5:                  # a real gap: end on the eighth grid after the note's own end
            end = max(st + (1/3 if grid_of.get(int(st)) == [0, 1/3, 2/3] else .25 if grid_of.get(int(st)) == [0, .25, .5, .75] else .125 if grid_of.get(int(st)) == EIGHT else 1/12 if grid_of.get(int(st)) == TWELVE else .5), np.ceil(be * 2) / 2)
            end = min(end, nxt)
        segs.append((st, end, p))
    # fill rests
    full, t = [], 0.0
    for st, en, p in segs:
        if st > t + 1e-6: full.append((t, st, None))
        full.append((st, en, p)); t = en
    if t < END - 1e-6: full.append((t, END, None))
    # 3. spelling: by the chord and the key; an accidental is written where it differs from the key or from the same
    # letter and octave earlier in the bar
    KEY = lay.signature()
    spell = lambda p, chord: spell_note(p, chord, lay)
    def dur_tokens(length, grid):
        """Tokens for a piece inside one beat or whole beats."""
        L24 = round(length * 24)
        if L24 % 2:                           # a 32nd grid: odd multiples of a 32nd
            odd = {3: ["32"], 9: ["16."], 15: ["8", "32"], 21: ["8.", "32"]}
            if L24 in odd: return odd[L24]
            raise InputError(f"can't write a note {length} beats long")
        L = L24 // 2
        table = {36: ["2."], 24: ["2"], 12: ["4"], 18: ["4."], 6: ["8"], 9: ["8."], 3: ["16"], 4: ["t8"], 8: ["t8", "t8"], 2: ["t16"], 10: ["t8", "t8", "t16"],
                 1: ["t32"], 5: ["t8", "t32"], 7: ["t8", "t16", "t32"], 11: ["t8", "t8", "t16", "t32"]}
        if L in table: return table[L]
        if L == 30: return ["2", "8"]
        if L == 33: return ["2", "8."]
        if L % 12 == 0:                       # whole beats held under one chord, in any meter
            out = []
            for v, name in ((48, "1"), (36, "2."), (24, "2"), (12, "4")):
                while L >= v: out.append(name); L -= v
            return out
        raise InputError(f"can't write a note {length} beats long")
    lines, prev_tie = [], False
    # labels: the pickup bar, each chorus's first bar (--label for a single chorus, else Ch1, Ch2...), each section's first
    labels = {0: "@Pickup"}
    for c in range(NB // lay.form_len):
        for n, label in lay.section_starts:
            labels[c * lay.form_len + n] = "@" + label.replace(" ", "")
        labels[c * lay.form_len + 1] = "@" + ((args.label or lay.section_starts[0][1]) if NB == lay.form_len else f"Ch{c + 1}")
    for bar in range(NB + 1):
        b0 = start(bar); bl = blen(bar); chords = dict(bar_chords(bar)); toks = []; state = {}
        # pieces of segments inside this bar, split at beat lines, then whole beats merged while one chord holds
        pieces = []
        for st, en, p in full:
            s, e = max(st, b0), min(en, b0 + bl)
            if e <= s + 1e-9: continue
            cuts = sorted({s, e} | {float(x) for x in range(int(np.ceil(s)), int(np.floor(e)) + 1) if s < x < e})
            for a, c in zip(cuts, cuts[1:]): pieces.append([a, c, p, st, en])
        merged = []
        for pc_ in pieces:
            if merged and merged[-1][2] == pc_[2] and merged[-1][3] == pc_[3] and abs(merged[-1][1] - pc_[0]) < 1e-9 \
               and abs(merged[-1][0] - round(merged[-1][0])) < 1e-9 and abs(pc_[1] - round(pc_[1])) < 1e-9 \
               and (round(pc_[0]) - b0) not in chords:
                merged[-1][1] = pc_[1]
            else: merged.append(pc_)
        for a, c, p, st, en in merged:
            beat = int(np.floor(a + 1e-9)) - b0
            ch = [v for k, v in sorted(chords.items()) if k <= beat][-1]
            lab = f"[{chords[beat]}] " if abs(a - (b0 + beat)) < 1e-9 and beat in chords else ""
            ds = dur_tokens(c - a, grid_of.get(int(a)))
            if p is None:
                toks.append(lab + " ".join(f"r/{d}" for d in ds)); continue
            stp, al, oc = spell(p, ch)
            cur = state.get((stp, oc), KEY.get(stp, 0))
            mark = "" if al == cur else {-1: "!b", 0: "!n", 1: "!s"}[al]
            state[(stp, oc)] = al
            tie_out = c < en - 1e-9
            parts = []
            for j, d in enumerate(ds):
                last_piece = j == len(ds) - 1
                parts.append(f"{stp}{oc}{mark if j == 0 else ''}/{d}" + ("~" if (not last_piece or tie_out) else ""))
            toks.append(lab + " ".join(parts))
        meter = f"{bl}/4 " if bl != B else ""             # a bar in its own meter says so, as in the chart
        lines.append((labels.get(bar, "") + " " + meter + " ".join(toks)).strip())
    head = ["# Written by musictoolkit quantize-line from the evidence and the corrections file; never edit by hand.",
            "# Build with musictoolkit text-to-musicxml.",
            f"key: {lay.key}", f"time: {B}/4", "per-line: 4"]
    if composed:
        head.insert(-3, f"# Bars {NB + 1} to {NB + len(composed)} are written by hand ({args.composed.split('/')[-1]}), not transcribed.")
    with open(out, "w") as f:
        f.write("\n".join(head + lines + composed) + "\n")
    print(len(events), "notes written;", sum(1 for x in full if x[2] is None), "rests;", dropped, "dropped (over twelve in a beat)")
    from collections import Counter
    print("beat grids:", Counter({2: "e", 3: "t", 4: "s", 6: "x", 8: "z", 12: "w"}[len(g)] for g in grid_of.values()))
