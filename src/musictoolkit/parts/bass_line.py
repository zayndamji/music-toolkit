"""The record's bass as one line, for the performance's "bass" part: the piano model's notes on the bass stem
(notes-bass.json), made into one voice, with whole bars written by hand from a corrections file. Any tune: meter, form
and chords come from the section's layout chart (core.chart.Layout).

  musictoolkit bass-line LAYOUT CORRECTIONS.json [--bars N] [--skip-first] [--report] [-e EVIDENCE]      (writes bass-line.json)

--bars: bars after the pickup bar (as `perform`); --skip-first leaves the pickup bar out (it belongs to the section
before); --report prints each bar: the line against the chart's roots.

Evidence, by fixed name: notes-bass-second.json if there (a second note model's notes on the bass stem, such as FiloBass
through `midi-to-notes`: its onsets are taken first and its pitch where pYIN hears nothing), notes-bass.json (`piano-notes` on the record's bass stem cut at the section's T0, times in
the record's time), beats.json (the section's grid) and bass-f0.npz (`bass-pitch`: the stem's pitch frame by frame and its
onsets; without it the model's notes alone make the line). The line:
- onsets from three sources, merged within 60 ms: the model's notes (E1 to G4), the stem's own onsets, and every place
  the stem's pitch moves to a new note and holds it for 0.12 s (a bass's legato moves and slides have no attack);
- each note's pitch: the stem's, 40 to 200 ms after the onset (rounded, or the model's candidate a semitone from it),
  else the lowest candidate the model heard there; an onset with neither is dropped;
- the same pitch again without an attack of its own (a pitch move or nothing but the stem's pitch) is one note, and a
  note struck again within 0.15 s while it sounds is one note;
- each note sounds until the next onset, or until the stem's pitch stops (unvoiced 0.1 s), at most 4 s;
- velocity: the model's where it heard the note, else from the stem onset's strength (within half to one and a half
  its median), as MIDI around 96 at the median (the band's bass sits about there), the spread halved.
Corrections (the tune folder): {"bars": {"<section bar>": {"notes": [[beat, "E2", length, vel?], ...], "why": ...}}},
bar 0 the pickup bar, beats from the barline; a written note takes the time of a line onset of its pitch class within
0.2 beat (as played), else of any onset within 0.12 beat, else its beat on the grid. A bar in the file replaces the line
there.
Writes bass-line.json: [{"t", "e", "p", "vel"}] in the record's time; `perform` places it on the grid as it places
the piano (the same smoothing and shift), so the bass lines up with the piano by construction.
"""

import json
import os

import numpy as np

from ..core.chart import Layout, root_of
from ..core.evidence import Evidence, add_evidence_argument
from ..core.pitch import NAMES, midi

COMMAND = "bass-line"
HELP = "Make the record's bass one line from the model's notes and the stem's pitch, with bars by hand"


def add_arguments(p):
    p.add_argument("layout", help="the section's layout chart")
    p.add_argument("corrections", help="bars written by hand ({\"bars\": {bar: {\"notes\": [[beat, \"E2\", length, vel?], ...]}}}; created empty if missing)")
    p.add_argument("--bars", type=int, help="bars after the pickup bar (default one chorus)")
    p.add_argument("--skip-first", action="store_true", help="leave the pickup bar out: it belongs to the section before")
    p.add_argument("--report", action="store_true", help="print each bar: the line against the chart's roots")
    add_evidence_argument(p)


def run(args):
    ev = Evidence(args.evidence)
    LAY = Layout(args.layout); CORR = args.corrections
    NB = args.bars if args.bars is not None else LAY.form_len; SKIP0 = args.skip_first
    LOW, HIGH = 28, 67                      # E1 to G4
    grid = ev.grid()
    beat_of, time_of = grid.beat_of, grid.time_of
    first_b = 0.0 if SKIP0 else LAY.downbeat(0)
    last_b = LAY.downbeat(NB + 1)
    raw = [n for n in ev.read("notes-bass.json") if LOW - 12 <= n["p"] <= HIGH + 12]
    F0 = dict(np.load(ev.path("bass-f0.npz"))) if ev.exists("bass-f0.npz") else None     # decompressed once
    DT = float(np.median(np.diff(F0["t"]))) if F0 is not None and len(F0["t"]) > 1 else 0.0116    # seconds per frame

    # --- one voice ----------------------------------------------------------------------------------------------
    def stem_pitch(t, span=(0.04, 0.2)):
        """The stem's pitch (MIDI, rounded) span after an onset, or None where it isn't voiced."""
        if F0 is None: return None
        m = (F0["t"] >= t + span[0]) & (F0["t"] < t + span[1]) & F0["voiced"]
        return int(round(float(np.median(F0["midi"][m])))) if m.sum() >= 3 else None

    cands = []                                   # (time, source, model pitches, level)
    raw.sort(key=lambda n: n["t"])
    for n in raw:
        if cands and cands[-1][1] == "model" and n["t"] - cands[-1][0] < 0.06: cands[-1][2].append(n); continue
        cands.append([n["t"], "model", [n], n["a"]])
    # a second note model on the stem (FiloBass, a jazz bass model), if the evidence holds one: its onsets sit on the stem's
    # own (the piano model's run about 27 ms early on a bass), and its pitch, where pYIN hears nothing, has fewer octave
    # errors than the piano model's
    SECOND = sorted((n for n in ev.read("notes-bass-second.json") if LOW <= n["p"] <= HIGH), key=lambda n: n["t"]) if ev.exists("notes-bass-second.json") else []
    for n in SECOND: cands.append([n["t"], "second", [], 0.0, n["p"]])
    if F0 is not None:
        for t, s in zip(F0["onsets"], F0["strength"]): cands.append([float(t), "stem", [], float(s)])
        # pitch moves: a new rounded pitch held 0.12 s (frames every ~11.6 ms)
        fr = np.round(F0["midi"]).astype(int); v = F0["voiced"]; hold = int(round(0.12 / DT))
        k = 1
        while k < len(fr) - hold:
            if v[k] and v[k - 1] and fr[k] != fr[k - 1] and np.all(fr[k:k + hold] == fr[k]) and np.all(v[k:k + hold]):
                cands.append([float(F0["t"][k]), "move", [], 0.0]); k += hold
            else: k += 1
    cands.sort(key=lambda c: c[0])
    onsets = []
    for c in cands:                              # merge within 60 ms: the second model's time first, then the model's or the stem's
        if onsets and c[0] - onsets[-1]["t"] < 0.06:
            o = onsets[-1]; o["src"].add(c[1]); o["model"] += c[2]; o["level"] = max(o["level"], c[3])
            if c[1] == "second": o["t"] = c[0]; o["second"] = c[4]
            elif "second" not in o["src"] and (c[1] == "model" or (c[1] == "stem" and "model" not in o["src"])): o["t"] = min(o["t"], c[0]) if c[1] != "move" else o["t"]
            continue
        onsets.append({"t": c[0], "src": {c[1]}, "model": list(c[2]), "level": c[3], **({"second": c[4]} if c[1] == "second" else {})})
    line = []
    for o in onsets:
        ps = sorted({n["p"] for n in o["model"]}); f0 = stem_pitch(o["t"])
        if f0 is not None and LOW <= f0 <= HIGH:
            near = [p for p in ps if abs(p - f0) == 1]
            p = f0 if not near or f0 in ps else near[0]
        elif "second" in o:                      # pYIN hears nothing: the second model's pitch
            p = o["second"]
        else:
            inside = [p for p in ps if LOW <= p <= HIGH]
            if not inside: continue
            p = inside[0]
        a = max((n["a"] for n in o["model"]), default=None)
        line.append({"t": o["t"], "p": p, "a": a, "level": o["level"], "attack": bool(o["src"] - {"move"})})
    merged = []
    for n in line:
        prev = merged[-1] if merged else None
        if prev and prev["p"] == n["p"] and (not n["attack"] or n["t"] - prev["t"] < 0.15): continue
        merged.append(n)
    line = merged
    def stops(t, until):
        """When the stem's pitch stops sounding after t (unvoiced for 0.1 s), at most `until`."""
        if F0 is None: return until
        m = (F0["t"] > t + 0.05) & (F0["t"] < until)
        tt, vv = F0["t"][m], F0["voiced"][m]
        run = 0
        for k in range(len(vv)):
            run = run + 1 if not vv[k] else 0
            if run * DT >= 0.1: return float(tt[k - run + 1])
        return until
    med_a = float(np.median([n["a"] for n in line if n["a"] is not None])) if any(n["a"] is not None for n in line) else 0.3
    med_s = float(np.median([n["level"] for n in line if n["a"] is None and n["level"] > 0])) if any(n["a"] is None and n["level"] > 0 for n in line) else 1.0
    for k, n in enumerate(line):
        nxt = line[k + 1]["t"] if k + 1 < len(line) else n["t"] + 4
        n["e"] = max(n["t"] + 0.05, min(stops(n["t"], min(nxt, n["t"] + 4)), nxt - 0.01))
        # the stem's onset strength is a rougher level than the model's velocity: kept within half to one and a half the median
        rel = n["a"] / med_a if n["a"] is not None else (float(np.clip(n["level"] / med_s, 0.5, 1.5)) if n["level"] > 0 else 0.8)
        n["vel"] = int(np.clip(round(96 * max(rel, 0.05) ** 0.5), 30, 127))
    for n in line: n["b"] = beat_of(n["t"])
    line = [n for n in line if first_b - 0.15 <= n["b"] < last_b - 0.15]

    # --- corrections: whole bars by hand --------------------------------------------------------------------------
    if not os.path.exists(CORR):
        with open(CORR, "w") as f:
            json.dump({"bars": {}}, f)
    with open(CORR) as f:
        corr = json.load(f)["bars"]
    for bar_s, spec in corr.items():
        bar = int(bar_s); b0 = LAY.downbeat(bar); b1 = b0 + LAY.bar_beats(bar)
        auto = [n for n in line if b0 - 0.15 <= n["b"] < b1 - 0.15]
        line = [n for n in line if n not in auto]
        for item in spec["notes"]:
            st, name, ln = item[:3]; p = midi(name)
            played = [n for n in auto if (n["p"] - p) % 12 == 0 and abs(n["b"] - (b0 + st)) < 0.2]
            src = min(played, key=lambda n: abs(n["b"] - (b0 + st))) if played else None
            # else any onset (the model's, the stem's, a pitch move) within 0.12 beat: the note's played time
            near = [o["t"] for o in onsets if abs(beat_of(o["t"]) - (b0 + st)) < 0.12]
            t = src["t"] if src else (min(near, key=lambda x: abs(beat_of(x) - (b0 + st))) if near else time_of(b0 + st))
            vel = item[3] if len(item) > 3 else (src["vel"] if src else int(np.median([n["vel"] for n in line + auto]) if line + auto else 96))
            line.append({"t": t, "e": max(t + 0.05, time_of(beat_of(t) + ln)), "p": p, "vel": int(vel), "b": beat_of(t), "fixed": True})
    line.sort(key=lambda n: n["t"])
    ev.write("bass-line.json", [{"t": round(n["t"], 4), "e": round(n["e"], 4), "p": n["p"], "vel": n["vel"]} for n in line])

    # --- report: the line against the chart's roots ----------------------------------------------------------------
    on_root = on_tone = changes = 0
    for bar in range(0 if not SKIP0 else 1, NB + 1):
        b0 = LAY.downbeat(bar); ns = [n for n in line if b0 - 0.15 <= n["b"] < b0 + LAY.bar_beats(bar) - 0.15]
        for beat, sym in LAY.chords(bar):
            changes += 1
            hit = [n for n in ns if abs(n["b"] - (b0 + beat)) < 0.2]
            root = root_of(sym.split("/")[-1] if "/" in sym else sym)[1]
            if any(n["p"] % 12 == root for n in hit): on_root += 1
            elif hit: on_tone += 1
        if args.report:
            print(f"{bar:3d} {LAY.bar_text(bar):28s} " + " ".join(f"{n['b'] - b0:4.2f}:{NAMES[n['p'] % 12]}{n['p'] // 12 - 1}{'*' if n.get('fixed') else ''}" for n in ns))
    print(f"bass-line.json: {len(line)} notes ({sum(1 for n in line if n.get('fixed'))} by hand); chord changes with the root struck on them "
          f"{on_root}/{changes}, another note {on_tone}, none {changes - on_root - on_tone}")
