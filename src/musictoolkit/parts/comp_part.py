"""The record's comping instrument (a piano, a guitar) as notes, from several note models on its stem, for the
performance's part of that name and its staff.

  musictoolkit comp-part PART STEMS [--rival OTHER] [--low E2] [--high E6] [-e EVIDENCE]      (writes comp-PART.json)

PART names the instrument and its files: the stem STEMS/*_PART.wav (or PART.wav), and in the evidence notes-PART.json,
the primary model's notes on that stem (Transkun, through `midi-to-notes`), plus any notes-PART-*.json: other models on
the same stem, each a confirming opinion (Riley's guitar models, say). --rival: the other comping instrument, whose stem
(and notes-RIVAL.json, if there) bleed into this one's.

A note of the primary model is kept unless it is bleed: the rival stem is BLEED_DB or more louder than this stem at its
pitch over its first 30 to 150 ms, and the rival's model has the same note (within ONSET). A kept note no other model
hears stays only if this stem sounds it within SOFT_DB of the part's typical note (its 75th percentile level): a model
alone on a soft note is often hearing an overtone or bleed. A note two confirming models agree on (same pitch, onsets
within ONSET) that the primary missed is added, unless it is bleed. Also dropped: a note QUIET_DB under the part's
typical at a pitch the section's soloist sounds then, or its bass an octave either way (line.json, rh-filled.json,
bass-line.json in the evidence: their bleed into this stem), any note FAINT_DB under the typical (leakage both models
may hear), and an overtone (an octave, twelfth or two octaves over a note struck with it,
OVERTONE_DB quieter than that note). Notes keep the primary model's velocity (a
confirming model's for an added note) and ends.

Writes comp-PART.json: [{"t", "e", "p", "vel"}] in the record's time; `perform` places it on the section's grid like the
record's bass, so the band's parts keep the record's timing against each other.
"""

import json

import numpy as np

from ..core.audio import stem_path
from ..core.evidence import Evidence, add_evidence_argument
from ..core.pitch import midi as midi_of_name
from ..errors import InputError

COMMAND = "comp-part"
HELP = "The record's piano or guitar as notes, from several models on its stem with the other stem's bleed taken out"

BLEED_DB = 6.0     # the rival stem this much louder at a note's pitch, with the rival's model hearing it: bleed
QUIET_DB = 12.0    # a note this far under the part's typical, at a pitch the soloist or the bass sounds then: their bleed
OVERTONE_DB = 6.0  # a note an octave, twelfth or two octaves over a note struck with it, this much quieter: its overtone
FAINT_DB = 24.0    # a note this far under the part's typical is leakage, not a note played (both models may hear it)
SOFT_DB = 15.0     # an unconfirmed note this far under the part's typical note level goes
ONSET = 0.06       # seconds: two models' notes of one pitch within this are the same note


def add_arguments(p):
    p.add_argument("part", help="the instrument: its stem and evidence files are named for it (piano, guitar)")
    p.add_argument("stems", help="the record's stems folder")
    p.add_argument("--rival", help="the other comping instrument, whose stem bleeds into this one (guitar for the piano)")
    p.add_argument("--low", default="A0", help="the lowest pitch to keep (default A0)")
    p.add_argument("--high", default="C8", help="the highest pitch to keep (default C8)")
    add_evidence_argument(p)


def levels(path, sr=22050, hop=256, p0=21, n=88):
    """Each semitone's level in dB over time in a stem (a CQT from A0): (dB array [pitch - p0, frame], frame times)."""
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=librosa.midi_to_hz(p0), n_bins=n, bins_per_octave=12))
    return librosa.amplitude_to_db(C, ref=1.0, top_db=None), librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=hop)


def run(args):
    import glob
    import os
    ev = Evidence(args.evidence); part = args.part
    lo, hi = midi_of_name(args.low), midi_of_name(args.high)
    if not ev.exists(f"notes-{part}.json"):
        raise InputError(f"no notes-{part}.json in {ev.folder}: the primary model's notes on the {part} stem (midi-to-notes)")
    inside = lambda ns: [n for n in ns if lo <= n["p"] <= hi]
    primary = inside(ev.read(f"notes-{part}.json"))
    others = [inside(ev.read(os.path.basename(f))) for f in sorted(glob.glob(ev.path(f"notes-{part}-*.json")))]
    rival = inside(ev.read(f"notes-{args.rival}.json")) if args.rival and ev.exists(f"notes-{args.rival}.json") else []
    own, ft = levels(stem_path(args.stems, part))
    riv = levels(stem_path(args.stems, args.rival))[0] if args.rival else None

    def level(L, n):
        k = n["p"] - 21
        m = (ft >= n["t"] + 0.03) & (ft < n["t"] + 0.15)
        return float(L[k, m].max()) if m.any() and 0 <= k < L.shape[0] else -120.0
    def heard(ns, n):
        return any(x["p"] == n["p"] and abs(x["t"] - n["t"]) < ONSET for x in ns)
    def bleed(n):
        return riv is not None and level(riv, n) - level(own, n) >= BLEED_DB and (not rival or heard(rival, n))

    typical = float(np.percentile([level(own, n) for n in primary], 75)) if primary else 0.0
    # the parts already transcribed in this section (the soloist's line, the record's bass): their bleed into this stem
    soloist = [n for name in ("line.json", "rh-filled.json") if ev.exists(name) for n in ev.read(name)]
    bass = ev.read("bass-line.json") if ev.exists("bass-line.json") else []
    def sounding(xs, n, pitches):
        return any(x["p"] in pitches and x["t"] < n["t"] + ONSET and x["e"] > n["t"] + 0.03 for x in xs)
    def theirs(n):
        """A quiet note at a pitch the soloist sounds then, or the bass in any octave near (a bass's leakage)."""
        return level(own, n) < typical - QUIET_DB and (sounding(soloist, n, {n["p"]}) or sounding(bass, n, {n["p"] - 12, n["p"], n["p"] + 12}))
    def overtone(n, chord):
        return any(n["p"] - m["p"] in (12, 19, 24) and level(own, m) - level(own, n) >= OVERTONE_DB for m in chord)
    kept, counts = [], {"bleed": 0, "soft": 0, "confirmed": 0, "alone": 0, "added": 0, "theirs": 0, "overtone": 0, "faint": 0}
    for n in primary:
        if bleed(n): counts["bleed"] += 1; continue
        if level(own, n) < typical - FAINT_DB: counts["faint"] += 1; continue
        if theirs(n): counts["theirs"] += 1; continue
        if overtone(n, [m for m in primary if m is not n and abs(m["t"] - n["t"]) < ONSET]): counts["overtone"] += 1; continue
        votes = sum(heard(o, n) for o in others)
        if others and votes == 0 and level(own, n) < typical - SOFT_DB: counts["soft"] += 1; continue
        counts["confirmed" if votes else "alone"] += 1
        kept.append({"t": n["t"], "e": n["e"], "p": n["p"], "vel": int(np.clip(round(127 * n["a"]), 1, 127))})
    # a note two other models agree on that the primary missed
    if len(others) >= 2:
        for n in others[0]:
            if heard(primary, n) or not any(heard(o, n) for o in others[1:]) or bleed(n): continue
            kept.append({"t": n["t"], "e": n["e"], "p": n["p"], "vel": int(np.clip(round(127 * n["a"]), 1, 127))}); counts["added"] += 1
    kept.sort(key=lambda n: (n["t"], n["p"]))
    ev.write(f"comp-{part}.json", [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in n.items()} for n in kept])
    agree = [np.mean([heard(o, n) for n in primary]) for o in others]
    print(f"comp-{part}.json: {len(kept)} notes from {len(primary)} of the primary model's"
          + (f" ({', '.join(f'{a:.0%}' for a in agree)} heard by each other model)" if others else "")
          + f"; {counts['confirmed']} confirmed, {counts['alone']} the primary's alone, {counts['added']} added from two others;"
          f" dropped {counts['bleed']} as {args.rival or 'the other'} stem's bleed, {counts['theirs']} as the soloist's or the bass's bleed,"
          f" {counts['overtone']} overtones, {counts['faint']} too faint, {counts['soft']} soft and unconfirmed")
