"""The performance of a one-voice soloist (a saxophone, a trumpet): every notated note as it was played, from the
horn's line (`horn-line`), with the record's bass and drums.

  musictoolkit perform-line HEAD.musicxml FIRST LAYOUT.json -o OUT.json [--bars N] [--skip-first] [--no-smooth] [--drums] [-e EVIDENCE]

Arguments as `perform`'s: FIRST is the printed measure of the section's pickup bar; --bars the bars after it.
Evidence, by fixed name: line.json (`horn-line`), beats.json, and bass-line.json and drum-hits.json for the record's
parts (as `perform`).

Each notated note is matched to a line note of its pitch near where the notation puts it (within TOL_PITCH beat of it
plus the local timing offset `quantize-line` took out: a short note taking a beat's first slot moves the next one a
slot on), else to any line note within TOL beat (a pitch written by hand), else it keeps the notated
time plus the offset. Its onset is the line note's, its length how long the note sounds in the record (to the line
note's end, so a breath or a short note stays short), and its velocity the line note's level: velocity `level` plays
at the melody's level and each step is `dbPerVelocity` dB, so the record's dynamics come through as measured
(VELOCITY_REF at the line's energy-average level, DB_PER_VELOCITY dB a step, clipped to 1 to 127). The soloist's
on-beat notes are centred on the beat, as `perform` does.

Writes OUT.json as `perform` does: {source, level, dbPerVelocity, span, notes: [{bar, beat, length, midi, vel,
hand: "rh", t}], bass?, drums?}; no left hand.
"""

import json

import numpy as np

from ..core.chart import Layout
from ..core.evidence import Evidence, add_evidence_argument
from ..core.formats import RECORD_PARTS
from ..errors import InputError
from .perform import read_notated, record_parts, smoothed_grid

COMMAND = "perform-line"
HELP = "The performance of a one-voice soloist (horn): every notated note as played, with the bass and drums"

TOL = 0.3                  # beats: how far from its notated place a note's line note may be
TOL_PITCH = 0.6            # ... one of its pitch (quantize-line moves a note a slot on when a short one takes the beat's first)
VELOCITY_REF = 80          # the velocity of the line's energy-average level
DB_PER_VELOCITY = 0.3      # dB per velocity step: 30 dB from velocity 20 to 120


def add_arguments(p):
    p.add_argument("musicxml", help="the built lead sheet")
    p.add_argument("first", type=int, help="the printed measure of the section's pickup bar")
    p.add_argument("layout", help="the section's layout chart: meter, form and chords")
    p.add_argument("-o", "--out", required=True, help="the performance file to write")
    p.add_argument("--bars", type=int, help="bars after the pickup bar (default one chorus of the layout)")
    p.add_argument("--skip-first", action="store_true", help="leave the pickup bar out: it belongs to the section before")
    p.add_argument("--no-smooth", dest="smooth", action="store_false", help="the grid is smooth already: don't smooth it")
    p.add_argument("--drums", action="store_true", help="add the record's drums from drum-hits.json")
    p.add_argument("--comps", default="", help="the record's comping parts to add from comp-PART.json, comma-separated (piano,guitar)")
    add_evidence_argument(p)


def run(args):
    ev = Evidence(args.evidence)
    LAY = Layout(args.layout); B = LAY.beats
    NB = args.bars if args.bars is not None else LAY.form_len
    FIRST, SKIP0 = args.first, args.skip_first
    RAW, GB, OFF, beat_of, time_of = smoothed_grid(ev, args.smooth)
    notated = read_notated(args.musicxml, FIRST, NB)
    if SKIP0: notated = [n for n in notated if n["bar"] != FIRST]
    if not notated:
        raise InputError(f"no notes in measures {FIRST} to {FIRST + NB} of {args.musicxml}")
    for n in notated: n["nb"] = LAY.downbeat(n["bar"] - FIRST) + n["pos"]
    line = ev.read("line.json")
    for x in line: x["b"] = beat_of(x["t"])
    lb = np.array([x["b"] for x in line]); dev = lb - np.round(lb)
    def local_offset(b):                     # as quantize-line took it out: near-beat notes within 12 beats
        m = (np.abs(lb - b) < 12) & (np.abs(dev) < 0.2)
        return float(np.median(dev[m])) if m.sum() >= 5 else 0.0

    used, how = set(), {"pitch": 0, "time": 0, "none": 0}
    for n in notated:
        exp = n["nb"] + local_offset(n["nb"])
        same = [k for k, x in enumerate(line) if k not in used and x["p"] == n["midi"] and abs(x["b"] - exp) <= TOL_PITCH]
        cands = [k for k, x in enumerate(line) if k not in used and abs(x["b"] - exp) <= TOL]
        pick = min(same or cands, key=lambda k: abs(line[k]["b"] - exp)) if same or cands else None
        if pick is None:
            n["t"] = time_of(exp); n["db"] = None; n["e"] = time_of(exp + n["len"]); how["none"] += 1
        else:
            used.add(pick); x = line[pick]; n["t"] = x["t"]; n["e"] = x["e"]; n["db"] = x["db"]; how["pitch" if same else "time"] += 1
        n["b"] = beat_of(n["t"])
    dbs = np.array([n["db"] for n in notated if n["db"] is not None])
    ref = float(10 * np.log10(np.mean(10 ** (dbs / 10)))) if len(dbs) else 0.0     # the energy-average level
    med = float(np.median(dbs)) if len(dbs) else 0.0
    for n in notated:
        db = n["db"] if n["db"] is not None else med
        n["vel"] = int(np.clip(round(VELOCITY_REF + (db - ref) / DB_PER_VELOCITY), 1, 127))
        n["length"] = float(np.clip(beat_of(n["e"]) - n["b"], 0.08, 4.0 * B))

    on_beat = [n["b"] - round(n["b"]) for n in notated if abs(n["b"] - round(n["b"])) < 0.2]
    if not on_beat:
        raise InputError("no note within 0.2 beat of a beat, to centre the soloist's timing on")
    SHIFT = float(np.median(on_beat))
    for n in notated: n["b"] -= SHIFT
    span0, span1 = (-0.15 if SKIP0 else LAY.downbeat(0) - 0.15), LAY.downbeat(NB + 1) - 0.15
    def place(b):
        bar, _ = LAY.locate(b + 0.15); return FIRST + bar, b - LAY.downbeat(bar)
    out = [{"bar": n["bar"], "beat": round(n["b"] - LAY.downbeat(n["bar"] - FIRST), 3), "length": round(n["length"], 3),
            "midi": n["midi"], "vel": n["vel"], "hand": "rh", "t": round(n["t"], 4)} for n in notated]
    out.sort(key=lambda o: (o["bar"], o["beat"], o["midi"]))
    doc = {"source": "Machine transcription from the soloist's stem: pitches from its pitch track, timing, lengths and levels as played.",
           "level": VELOCITY_REF, "dbPerVelocity": DB_PER_VELOCITY, "span": [FIRST + (1 if SKIP0 else 0), FIRST + NB], "notes": out}
    doc.update(record_parts(ev, beat_of, SHIFT, span0, span1, place, args.drums, [c for c in args.comps.split(",") if c]))
    with open(args.out, "w") as f:
        json.dump(doc, f, separators=(",", ":"))

    played = np.array([n["t"] for n in notated if n["db"] is not None])
    written = np.array([time_of(n["nb"]) for n in notated if n["db"] is not None])
    vels = [n["vel"] for n in notated]
    print(f"{len(notated)} notes: matched by pitch {how['pitch']}, by time only {how['time']}, none {how['none']}; "
          f"on-beat notes moved {1000 * SHIFT * float(np.median(np.diff(GB))):+.1f} ms to centre on the beat")
    if len(played):
        print(f"  as played against as written: median {1000 * np.median(np.abs(played - written)):.0f} ms apart; "
              f"velocity 5/50/95th pct {np.percentile(vels, [5, 50, 95]).round().astype(int).tolist()} "
              f"({DB_PER_VELOCITY * (np.percentile(vels, 95) - np.percentile(vels, 5)):.0f} dB); {len(line) - len(used)} line notes not written")
    print(f"wrote {args.out}: {len(out)} notes" + "".join(f"; {k} {len(doc[k])}" for k in RECORD_PARTS if k in doc))
