"""The performance layer of a transcription: every notated solo note as it was played, plus the left hand.

  musictoolkit perform HEAD.musicxml FIRST LAYOUT.json -o OUT.json [--bars N] [--skip-first] [--no-smooth] [--drums] [-e EVIDENCE]

--bars: bars after the pickup bar (default one chorus of the layout); --skip-first leaves the pickup bar out (it
belongs to the section before); --no-smooth: the grid is smooth already; --lh-top and --lh-low: the left hand's register.

HEAD.musicxml is the built lead sheet; FIRST is the printed measure of the solo's pickup bar (bar 0 of
`quantize-line`, three beats before the beat grid's first downbeat). Every measure from FIRST to the last one
to FIRST + --bars is read, its first voice only (up to a <backup>). Evidence, by fixed name: notes-pt.json (piano model:
onsets, ends, velocities), notes.json (basic-pitch), attacks.json (`attacks`, with the pitches struck),
levels.npz (per-semitone level in dB), beats.json (the record's beat grid, in this file's time).

Writes OUT.json, the performance:
  {source, level, dbPerVelocity, span: [first, last], notes: [{bar, beat, length, midi, vel, hand}]}
Each note also carries t, its onset in the piano file (seconds), for checks against the record (`balance`); the
build moves it to a sidecar so the performance file stays lean. bar is the printed measure, beat the onset in beats from its downbeat as played (may be under 0 or past the bar's
end), length in beats, vel a MIDI velocity (the piano model's), hand "rh" or "lh". level is the right hand's
energy-average velocity, which a player can play at the head's level; dbPerVelocity
the level change per velocity step, fitted against the file's measured levels.

Right hand: each notated note is matched to an onset of its pitch near where the notation puts it (plus the local
timing offset `quantize-line` took out): the piano model first, then basic-pitch, then an attack carrying the pitch;
else it keeps the notated time plus the offset. Velocity from the piano model's note at that onset (any octave),
else estimated from the level at its pitch. Length: until its level falls 12 dB under its peak, a damper stops it or
its pitch is struck again, and at least until the line's next note unless damped (held_end; the right hand).
Left hand: the piano model's notes no right-hand note took, minus its octave doublings of a right-hand note (any
octave above it, or under it unless basic-pitch hears that note too), notes over the sounding right-hand note, notes from G4 up (right-hand notes the line left out; up to C5 kept when basic-pitch hears them too), duplicates and likely bass bleed (under E2, or a short root or fifth on the beat under G2;
with notes-bass.json, the bass stem's notes, also a lone note under C3 the bass plays at the same time); plus, through the
same filters, basic-pitch's notes at a stem attack where the piano model heard nothing (chords it missed whole).
The beat grid is smoothed first (a local line through nine beats): tracked beats sit on 11.6 ms frames (--no-smooth skips it).
"""

import json
import re

import numpy as np

from ..core.chart import Layout, root_of
from ..core.evidence import Evidence, add_evidence_argument
from ..core.formats import RECORD_PARTS
from ..errors import InputError

COMMAND = "perform"
HELP = "The performance of a transcribed section: every notated note as played, with the left hand, bass and drums"


def add_arguments(p):
    p.add_argument("musicxml", help="the built lead sheet")
    p.add_argument("first", type=int, help="the printed measure of the section's pickup bar")
    p.add_argument("layout", help="the section's layout chart: meter, form and chords")
    p.add_argument("-o", "--out", required=True, help="the performance file to write")
    p.add_argument("--bars", type=int, help="bars after the pickup bar (default one chorus of the layout)")
    p.add_argument("--skip-first", action="store_true", help="leave the pickup bar out: it belongs to the section before")
    p.add_argument("--no-smooth", dest="smooth", action="store_false", help="the grid is smooth already (head-grid's): don't smooth it")
    p.add_argument("--drums", action="store_true", help="add the record's drums from drum-hits.json")
    p.add_argument("--comps", default="", help="the record's comping parts to add from comp-PART.json, comma-separated (piano,guitar)")
    p.add_argument("--lh-top", type=int, default=67, help="left-hand notes from this MIDI pitch up are right-hand notes the line left out (default 67, G4)")
    p.add_argument("--lh-low", type=int, default=40, help="left-hand notes under this MIDI pitch are bass bleed (default 40, E2)")
    add_evidence_argument(p)


def smoothed_grid(ev, smooth=True):
    """The section's beats.json as (raw beats, smoothed beats, pickup count, beat_of, time_of). Smoothing fits a local
    line through nine beats (tracked beats sit on 11.6 ms frames); smooth=False for a grid already smooth and fitted to
    the playing (head-grid's): smoothing it again would blur its bar-by-bar corrections back out. Beat 0 is chorus 1's
    downbeat."""
    g = ev.read("beats.json")
    RAW = np.array(g["pickup"] + g["beats"] + g["after"]); OFF = len(g["pickup"])
    idx = np.arange(len(RAW))
    GB = np.empty_like(RAW)
    for i in idx:
        lo, hi = max(0, i - 4), min(len(RAW), i + 5)
        a, b = np.polyfit(idx[lo:hi], RAW[lo:hi], 1)
        GB[i] = a * i + b
    if not smooth: GB = RAW.copy()
    if not np.all(np.diff(GB) > 0):
        raise InputError(f"{ev.path('beats.json')}: the beats are not in order" + (" after smoothing (try --no-smooth)" if smooth else ""))
    beat_of = lambda t: float(np.interp(t, GB, idx) - OFF)
    time_of = lambda b: float(np.interp(b + OFF, idx, GB))
    return RAW, GB, OFF, beat_of, time_of


def read_notated(XML, FIRST, NBARS):
    """The line's notes in printed measures FIRST to FIRST + NBARS of a lead sheet, its first voice only (up to a
    <backup>), tied notes joined: [{bar, pos (beats in the bar), len, midi}]."""
    STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    with open(XML) as f:
        xml = f.read()
    div = int(re.search(r"<divisions>(\d+)</divisions>", xml).group(1))
    measures = {int(n): body for n, body in re.findall(r'<measure number="(\d+)"[^>]*>(.*?)</measure>', xml, re.S)}
    notated = []                      # {bar, pos (beats in bar), len, midi}
    held = {}
    for m in range(FIRST, FIRST + NBARS + 1):
        if m not in measures:
            raise InputError(f"{XML} has no measure {m} (the section is measures {FIRST} to {FIRST + NBARS})")
        pos = 0.0
        body = measures[m].split("<backup>")[0]         # the line's voice only: a second voice or staff follows <backup>
        for n in re.findall(r"<note\b[^>]*>(.*?)</note>", body, re.S):
            d = int(re.search(r"<duration>(\d+)", n).group(1)) / div
            chord = "<chord/>" in n
            start = last if chord else pos
            if not chord: last = pos; pos += d
            p = re.search(r"<step>([A-G])</step>(?:\s*<alter>(-?\d+)</alter>)?\s*<octave>(\d)</octave>", n)
            if not p or "<grace" in n: continue
            midi = 12 * (int(p.group(3)) + 1) + STEP[p.group(1)] + int(p.group(2) or 0)
            ties = re.findall(r'<tie type="(start|stop)"/>', n)
            if "stop" in ties and midi in held:
                held[midi]["len"] += d
                if "start" not in ties: del held[midi]
                continue
            note = {"bar": m, "pos": start, "len": d, "midi": midi}
            notated.append(note)
            if "start" in ties: held[midi] = note
    return notated


def record_parts(ev, beat_of, SHIFT, span0, span1, place, drums=False, comps=()):
    """The record's bass, drums and comping, when the evidence holds them (bass-line's bass-line.json; drum-hits'
    drum-hits.json when `drums`, the tune's choice; comp-part's comp-PART.json for each part in `comps`, piano or
    guitar), all in the record's time: on the same smoothed grid and with the same shift as the soloist, so the parts keep
    the record's timing against each other. {"bass": [...], "drums": [...], "piano": [...]...} as present."""
    doc = {}
    for part in comps:
        if not ev.exists(f"comp-{part}.json"): continue
        doc[part] = []
        for x in ev.read(f"comp-{part}.json"):
            b = beat_of(x["t"]) - SHIFT
            if not span0 <= b < span1: continue
            bar, beat = place(b)
            doc[part].append({"bar": bar, "beat": round(beat, 3), "length": round(max(0.05, beat_of(x["e"]) - beat_of(x["t"])), 3), "midi": x["p"], "vel": x["vel"]})
    if ev.exists("bass-line.json"):
        doc["bass"] = []
        for x in ev.read("bass-line.json"):
            b = beat_of(x["t"]) - SHIFT
            if not span0 <= b < span1: continue
            bar, beat = place(b)
            doc["bass"].append({"bar": bar, "beat": round(beat, 3), "length": round(max(0.05, beat_of(x["e"]) - beat_of(x["t"])), 3), "midi": x["p"], "vel": x["vel"]})
    if drums and ev.exists("drum-hits.json"):
        doc["drums"] = []
        for x in ev.read("drum-hits.json"):
            b = beat_of(x["t"]) - SHIFT
            if not span0 <= b < span1: continue
            bar, beat = place(b)
            doc["drums"].append({"bar": bar, "beat": round(beat, 3), "drum": x["drum"], "vel": x["vel"], **({"db": x["db"]} if x.get("db") else {})})
    return doc


def run(args):
    ev = Evidence(args.evidence)
    XML, FIRST, OUT = args.musicxml, args.first, args.out
    LAY = Layout(args.layout)                    # the section's layout chart: meter, form and chords
    B = LAY.beats
    SOLO_BARS = args.bars if args.bars is not None else LAY.form_len   # bars after the pickup bar
    # the left hand's register: notes from LH_TOP up are right-hand notes the line left out, under LH_LOW are bleed
    # (a piano's left hand comping; defaults G4 and E2)
    LH_TOP, LH_LOW = args.lh_top, args.lh_low

    # --- the beat grid, smoothed -------------------------------------------------------------------------
    RAW, GB, OFF, beat_of, time_of = smoothed_grid(ev, args.smooth)
    idx = np.arange(len(RAW))
    grid_jitter = 1000 * np.std(RAW - GB)

    # --- the lead sheet: notes by printed measure --------------------------------------------------------
    notated = read_notated(XML, FIRST, SOLO_BARS)
    # --skip-first: the pickup bar belongs to the section before (an out-head's bar 0 is the solo's last bar): leave it out.
    SKIP0 = args.skip_first
    if SKIP0: notated = [n for n in notated if n["bar"] != FIRST]
    for n in notated: n["nb"] = LAY.downbeat(n["bar"] - FIRST) + n["pos"]     # notated beat on the record's grid

    # --- evidence ------------------------------------------------------------------------------------------
    pt = ev.read("notes-pt.json"); bp = ev.read("notes.json"); att = ev.read("attacks.json")
    for src in (pt, bp):
        for x in src: x["b"] = beat_of(x["t"])
    for x in att: x["b"] = beat_of(x["t"])
    lv = np.load(ev.path("levels.npz")); SEMI, P0, HOP, SR, T0 = lv["semi"], int(lv["p0"]), int(lv["hop"]), int(lv["sr"]), float(lv["t0"])
    fr = lambda t: int(round((t - T0) * SR / HOP))
    def level(t, p):
        k = p - P0
        if not 0 <= k < SEMI.shape[0]: return None
        i = fr(t)
        seg = SEMI[k, max(0, i - 1):i + 6]
        return float(seg.max()) if len(seg) else None

    # the local timing offset quantize-line took out: median deviation of near-beat right-hand notes over 24 beats
    rh_raw = ev.read("rh-filled.json")
    rb = np.array([beat_of(r["t"]) for r in rh_raw]); dev = rb - np.round(rb)
    def local_offset(b):
        m = (np.abs(rb - b) < 12) & (np.abs(dev) < 0.2)
        return float(np.median(dev[m])) if m.sum() >= 5 else 0.0

    # --- right hand: match each notated note to an onset -----------------------------------------------------
    TOL = 0.25
    used = {"pt": set(), "bp": set(), "att": set()}
    def nearest(src, name, p, b, ok=lambda x: True):
        best = None
        for k, x in enumerate(src):
            if k in used[name] or abs(x["b"] - b) > TOL or not ok(x): continue
            if name != "att" and x["p"] != p: continue
            if best is None or abs(x["b"] - b) < abs(src[best]["b"] - b): best = k
        return best
    how = {"pt": 0, "bp": 0, "att": 0, "none": 0}
    for n in notated:
        n["off"] = local_offset(n["nb"])
        exp = n["nb"] + n["off"]
        for name, src, ok in (("pt", pt, None), ("bp", bp, None), ("att", att, lambda x, p=n["midi"]: any(q == p for q, _ in x["pitches"][:3]))):
            k = nearest(src, name, n["midi"], exp, ok or (lambda x: True))
            if k is not None:
                used[name].add(k); n["t"] = src[k]["t"]; n["src"] = name; how[name] += 1
                break
        else:
            n["t"] = time_of(exp); n["src"] = "none"; how["none"] += 1
        n["b"] = beat_of(n["t"])
        # velocity: the piano model's note at this onset, in its octave or another
        cands = [x for x in pt if abs(x["t"] - n["t"]) < 0.05 and (x["p"] - n["midi"]) % 12 == 0]
        cands.sort(key=lambda x: (abs(x["p"] - n["midi"]) > 0, abs(x["t"] - n["t"])))
        n["a"] = cands[0]["a"] if cands else None
        n["lvl"] = level(n["t"], n["midi"])

    # velocity from level where the piano model had no note: level = alpha*a + beta*pitch + c, fitted on the rest
    fit = [n for n in notated if n["a"] is not None and n["lvl"] is not None]
    if not notated:
        raise InputError(f"no notes in measures {FIRST} to {FIRST + SOLO_BARS} of {XML}")
    if not fit:
        raise InputError("no notated note has both a piano-model velocity (notes-pt.json) and a level (levels.npz) to fit dynamics on")
    X = np.array([[n["a"], n["midi"], 1.0] for n in fit]); Y = np.array([n["lvl"] for n in fit])
    alpha, beta, c0 = np.linalg.lstsq(X, Y, rcond=None)[0]
    for n in notated:
        if n["a"] is None:
            n["a"] = float(np.clip((n["lvl"] - beta * n["midi"] - c0) / alpha, 0.1, 0.95)) if n["lvl"] is not None else float(np.median([m["a"] for m in fit]))
            n["est"] = True

    # length: how long the note is held. Measured on two records (2026-11-28), a pianist's notes are still sounding when
    # the hand's next note comes in 96 to 99% of cases, and only 6 to 14% show a damper's steep fall first; but the stem's
    # level also carries the room's reverb, so the level's slow tail is not the key held (ending notes only at the pitch's
    # floor held them past the record's 20 dB-down point for 34 to 70% of notes: a pedal wash the maintainer heard). So a
    # note ends where its level falls 12 dB under its peak (its clearly loud part), or a damper stops it (DAMP_DB within
    # 100 ms, staying down), or its pitch is struck again; and, unless a damper stopped it first, it lasts at least until
    # the hand's next note (legato). At most HOLD_MAX seconds.
    DAMP_DB, LOUD_DB, HOLD_MAX = 15.0, 12.0, 4.0
    def held_end(t, p, t_next, t_same):
        """(end time, why) for a note at t of pitch p; t_next the hand's next onset, t_same the pitch's next one."""
        k = p - P0
        if not 0 <= k < SEMI.shape[0]: return None, None
        i0 = fr(t); cap = min(SEMI.shape[1], i0 + int(HOLD_MAX * SR / HOP))
        if t_same is not None: cap = min(cap, fr(t_same) - 1)
        seg = SEMI[k, i0:cap]
        if len(seg) < 4: return None, None
        pk = int(np.argmax(seg[:6])); peak = seg[pk]; w = max(1, int(0.1 * SR / HOP))
        end, why = len(seg), "held"
        for i in range(pk + 1, len(seg)):
            if i + 2 * w <= len(seg) and seg[i] - seg[i + w] >= DAMP_DB and seg[i + w:i + 2 * w].max() <= seg[i] - DAMP_DB + 3:
                end, why = i + w // 2, "damped"; break
            if seg[i] < peak - LOUD_DB: end, why = i, "faded"; break
        if why != "damped" and t_next is not None and fr(t_next) - i0 > end: end, why = min(fr(t_next) - i0, len(seg)), "legato"
        return t + end * HOP / SR, why
    held_why = {}
    rh_on = sorted(n["t"] for n in notated)
    for j, n in enumerate(notated):
        t_next = next((x for x in rh_on if x > n["t"] + 0.04), None)
        t_same = next((m["t"] for m in notated[j + 1:] if m["midi"] == n["midi"] and m["t"] > n["t"] + 0.04), None)
        e, why = held_end(n["t"], n["midi"], t_next, t_same)
        held_why[why] = held_why.get(why, 0) + 1
        end_b = beat_of(e) if e else n["b"] + n["len"]
        n["length"] = float(np.clip(end_b - n["b"], 0.08, 4.0 * B))

    # --- left hand ---------------------------------------------------------------------------------------------
    span0, span1 = (-0.15 if SKIP0 else LAY.downbeat(0) - 0.15), LAY.downbeat(SOLO_BARS + 1) - 0.15
    # the line's note at its loudest, for telling the left hand's notes from it: from its onset until its level falls
    # 12 dB under its peak (to its pitch's next onset at most)
    def loud_end(t, p, t_same):
        k = p - P0
        if not 0 <= k < SEMI.shape[0]: return None
        i0 = fr(t); seg = SEMI[k, i0:min(SEMI.shape[1], i0 + int(1.2 * SR / HOP))]
        if len(seg) < 4: return None
        pk = int(np.argmax(seg[:6])); below = np.where(seg[pk:] < seg[pk] - 12)[0]
        e = t + ((pk + below[0]) if len(below) else len(seg)) * HOP / SR
        return min(e, time_of(beat_of(t_same) - 0.02)) if t_same is not None else e
    rh_times = []
    for j, n in enumerate(notated):
        nxt = next((m["b"] for m in notated[j + 1:] if m["midi"] == n["midi"]), None)
        e = loud_end(n["t"], n["midi"], None)
        end_b = beat_of(e) if e else n["b"] + n["len"]
        if nxt is not None: end_b = min(end_b, nxt - 0.02)
        rh_times.append((n["t"], n["midi"], time_of(n["b"] + float(np.clip(end_b - n["b"], 0.08, 2.5)))))
    drop = {"right hand's note": 0, "over the right hand": 0, "G4 or higher": 0, "duplicate": 0, "under E2": 0, "bass bleed": 0,
            "the bass stem's note": 0}
    # Optional: the bass stem's own notes (notes-bass.json in the evidence folder: piano-notes on the record's bass stem, cut at
    # the same T0). A low left-hand note the bass plays at the same time, in any octave, is bleed (an acoustic bass's
    # tremolo or walking line leaking into the piano stem); a note struck in a chord with other piano notes stays.
    BASS = ev.read("notes-bass.json") if ev.exists("notes-bass.json") else []
    def bass_note(x):
        return any(abs(y["t"] - x["t"]) < 0.06 and (y["p"] - x["p"]) % 12 == 0 for y in BASS)
    def in_chord(x, n=2):
        return sum(1 for y in pt if y is not x and abs(y["t"] - x["t"]) < 0.04 and y["p"] != x["p"]) >= n
    bled = []
    def chord_root(b):
        """Pitch class of the chord sounding at beat b of the section (beat 0 = bar 1)."""
        bar, beat = LAY.locate(b); return root_of(LAY.chord_at(bar, beat))[1]
    def confirmed(x):
        """basic-pitch heard the note too (same pitch, onsets within 60 ms)."""
        return any(abs(y["t"] - x["t"]) < 0.06 and y["p"] == x["p"] for y in bp)
    lh = []
    for k, x in enumerate(pt):
        if k in used["pt"] or not span0 <= x["b"] < span1: continue
        dur = x["e"] - x["t"]
        # the piano model's octave doubling of a line note; an octave under it that basic-pitch hears too is the left hand
        if any(abs(x["t"] - t) < 0.06 and (x["p"] - p) % 12 == 0 and (x["p"] >= p or not confirmed(x)) for t, p, _ in rh_times):
            drop["right hand's note"] += 1; continue
        over = [p for t, p, e in rh_times if t - 0.03 <= x["t"] < e]
        if over and x["p"] >= max(over): drop["over the right hand"] += 1; continue
        # His left hand comps under G4 here; higher notes are right-hand ones the reviewed line didn't keep, except an inner
        # voice up to C5 (under the sounding line, checked above) that basic-pitch hears too: it sounds on the record.
        if x["p"] >= LH_TOP and not (x["p"] <= LH_TOP + 5 and confirmed(x)): drop["G4 or higher"] += 1; continue
        if x["p"] < LH_LOW: drop["under E2"] += 1; continue
        r = chord_root(x["b"])
        on_beat = abs(x["b"] - round(x["b"])) < 0.15
        if x["p"] < LH_LOW + 3 and dur < 0.12 and on_beat and r is not None and (x["p"] - r) % 12 in (0, 7): drop["bass bleed"] += 1; continue
        if BASS and x["p"] < 48 and bass_note(x) and not in_chord(x): drop["the bass stem's note"] += 1; bled.append(x); continue
        if bled and any(abs(y["t"] - x["t"]) < 0.02 and x["p"] - y["p"] in (12, 24) for y in bled[-3:]) and not in_chord(x, 3):
            drop["the bass stem's note"] += 1; continue           # the bleed's own octave, struck with it
        if any(abs(x["t"] - y["t"]) < 0.08 and y["p"] == x["p"] for y in lh): drop["duplicate"] += 1; continue
        lh.append(x)
    # Chords the piano model missed whole: a basic-pitch note at a stem attack with no piano-model note within 70 ms, through
    # the same filters; its velocity the left hand's median (basic-pitch's amplitude hardly follows the piano model's
    # velocity: r 0.06 where both heard a note, on a ballad record), its end basic-pitch's (pedal-free).
    lh_vel = float(np.median([x["a"] for x in lh])) if lh else float(np.median([x["a"] for x in pt]))
    pt_t = np.array(sorted(x["t"] for x in pt)); at_t = np.array(sorted(x["t"] for x in att))
    near = lambda arr, t, d: len(arr) and np.min(np.abs(arr - t)) < d
    from_bp = 0
    for x in bp:
        if not span0 <= x["b"] < span1 or not LH_LOW <= x["p"] < LH_TOP: continue
        if near(pt_t, x["t"], 0.07) or not near(at_t, x["t"], 0.05): continue
        if any(abs(x["t"] - t) < 0.06 and (x["p"] - p) % 12 == 0 for t, p, _ in rh_times): continue
        over = [p for t, p, e in rh_times if t - 0.03 <= x["t"] < e]
        if over and x["p"] >= max(over): continue
        r = chord_root(x["b"]); dur = x["e"] - x["t"]
        if x["p"] < LH_LOW + 3 and dur < 0.12 and abs(x["b"] - round(x["b"])) < 0.15 and r is not None and (x["p"] - r) % 12 in (0, 7): continue
        if BASS and x["p"] < 48 and bass_note(x): continue
        if any(abs(x["t"] - y["t"]) < 0.08 and y["p"] == x["p"] for y in lh): continue
        lh.append({**x, "a": lh_vel, "src": "bp"}); from_bp += 1

    # --- global placement: the soloist's on-beat notes centred on the beat ------------------------------------------------
    # The beat grid (librosa on the drum and bass stems) and the note models are different detectors: the flux attacks
    # run about 30 ms ahead of both models, which agree within 4 ms. So the absolute offset to the band isn't measurable
    # here; the soloist's timing is kept relative to it, with the median on-beat note on the beat.
    on_beat = [n["b"] - round(n["b"]) for n in notated if abs(n["b"] - round(n["b"])) < 0.2]
    if not on_beat:
        raise InputError("no right-hand note within 0.2 beat of a beat, to centre the soloist's timing on")
    SHIFT = float(np.median(on_beat))
    for n in notated: n["b"] -= SHIFT
    # the left hand keeps the piano model's own ends (they follow the pedal): its comping chords are often short, and the
    # legato rule above was measured on right-hand lines only
    for x in lh: x["e_held"] = x["e"]
    for x in lh: x["b"] -= SHIFT; x["eb"] = beat_of(x["e_held"]) - SHIFT

    # --- write --------------------------------------------------------------------------------------------------
    def place(b):
        """Printed measure and beat in it; a note up to 0.15 beat before a barline belongs to the next bar."""
        bar, _ = LAY.locate(b + 0.15); return FIRST + bar, b - LAY.downbeat(bar)
    # The velocity that plays at the head's level: the line's energy average, so the solo is as loud as the head overall
    # and the line's dynamics spread around it.
    K = float(alpha) / 127
    vels = np.array([127 * n["a"] for n in notated])
    level_ref = round(float((10 / K) * np.log10(np.mean(10 ** (K * vels / 10)))), 1)
    out = []
    for n in notated:
        out.append({"bar": n["bar"], "beat": round(n["b"] - LAY.downbeat(n["bar"] - FIRST), 3), "length": round(n["length"], 3),
                    "midi": n["midi"], "vel": int(np.clip(round(127 * n["a"]), 1, 127)), "hand": "rh", "t": round(n["t"], 4)})
    for x in lh:
        bar, beat = place(x["b"])
        out.append({"bar": bar, "beat": round(beat, 3), "length": round(float(np.clip(x["eb"] - x["b"], 0.1, float(B))), 3),
                    "midi": x["p"], "vel": int(np.clip(round(127 * x["a"]), 1, 127)), "hand": "lh", "t": round(x["t"], 4)})
    out.sort(key=lambda o: (o["bar"], o["beat"], o["midi"]))
    doc = {"source": "Machine transcription from a piano stem: timing and velocities from the piano model and the attack detector; "
                     "left hand from the piano model.",
           "level": level_ref, "dbPerVelocity": round(K, 3), "span": [FIRST + (1 if SKIP0 else 0), FIRST + SOLO_BARS], "notes": out}
    # The record's bass and drums, when the evidence holds them (bass-line's bass-line.json; drum-hits'
    # drum-hits.json with --drums, the tune's choice), both in the record's time: on the same smoothed grid and with the same
    # shift as the piano, so the three keep the record's timing against each other.
    doc.update(record_parts(ev, beat_of, SHIFT, span0, span1, place, args.drums, [c for c in args.comps.split(",") if c]))
    with open(OUT, "w") as f:
        json.dump(doc, f, separators=(",", ":"))

    # --- report -------------------------------------------------------------------------------------------------
    at = np.array([x["t"] for x in att])
    def err_ms(times):
        """Signed error to the nearest attack: its median (the detector's bias) and the spread around it (MAD, 90th pct)."""
        e = np.array([t - at[np.argmin(np.abs(at - t))] for t in times]); m = np.abs(e) < 0.08; e = e[m]
        d = np.abs(e - np.median(e))
        return 1000 * np.median(e), 1000 * np.median(d), 1000 * np.percentile(d, 90), m.mean()
    played = [n["t"] for n in notated]
    grid = [time_of(n["nb"] + n["off"]) for n in notated]
    plain = [time_of(n["nb"]) for n in notated]
    print(f"grid: smoothing moved beats by {grid_jitter:.1f} ms (SD); on-beat notes moved {1000 * SHIFT * float(np.median(np.diff(GB))):+.1f} ms to centre on the beat")
    print(f"right hand: {len(notated)} notes; onsets from the piano model {how['pt']}, basic-pitch {how['bp']}, an attack {how['att']}, none {how['none']} "
          f"({(len(notated) - how['none']) / len(notated):.0%} matched); velocity estimated from level for {sum(1 for n in notated if n.get('est'))}")
    for name, ts in (("as played", played), ("as written + local offset", grid), ("as written", plain)) if len(at) else ():
        bias, mad, p90, cov = err_ms(ts)
        print(f"  against the attack detector, {name}: bias {bias:+.1f} ms, spread around it median {mad:.1f} ms, 90th pct {p90:.1f} ms, {cov:.0%} within 80 ms")
    offs = [n["b"] - np.floor(n["b"] + 1e-9) for n in notated]
    r = np.corrcoef([n["a"] for n in fit], [n["lvl"] for n in fit])[0, 1]
    print(f"  dynamics: level = {alpha:.1f} dB x velocity {beta:+.2f} dB/semitone; velocity vs level r {r:.2f}; "
          f"velocity 5/50/95th pct {np.percentile([127 * n['a'] for n in notated], [5, 50, 95]).round().astype(int).tolist()} "
          f"(spread {alpha * (np.percentile([n['a'] for n in notated], 95) - np.percentile([n['a'] for n in notated], 5)):.0f} dB)")
    print(f"left hand: {len(lh)} notes ({len(lh) / max(1, SOLO_BARS):.1f} a bar; {from_bp} basic-pitch's alone), "
          f"median pitch {int(np.median([x['p'] for x in lh])) if lh else '-'}; dropped " +
          ", ".join(f"{v} {k}" for k, v in drop.items()))
    print("right-hand note ends: " + ", ".join(f"{k} {v}" for k, v in sorted(held_why.items(), key=lambda kv: str(kv[0]))))
    print(f"wrote {OUT}: {len(out)} notes, level {level_ref}" + "".join(f"; {k} {len(doc[k])}" for k in RECORD_PARTS if k in doc))
