"""The soloist's line from a one-voice stem (a saxophone, a trumpet): notes from its pitch track, for `quantize-line`.

  musictoolkit horn-line [--low Ab2] [--high C6] [--hold 0.045] [-e EVIDENCE]      (writes line.json)

Evidence, by fixed name: line-f0.npz (`line-pitch`: the stem's pitch, level and onsets frame by frame), beats.json
(the section's grid), and notes.json if there (`basic-pitch-notes` on the same stem: a second opinion per note).

A horn slurs most notes (no attack between them, only a move in pitch), tongues some (an attack, often at the same
pitch), bends into notes (a scoop from under the pitch) and shakes long ones (vibrato, about a quarter tone either
way). So:
- the tuning: the record's offset from A440 (the median of each confident frame's distance to its nearest semitone)
  is taken out first (old records run fast or slow);
- sounding frames: voiced, pYIN's probability over 0.25 and the level within 35 dB of the take's loud notes, or a
  probability over 0.05 within 15 dB of them (pYIN is less sure of a quick run's notes);
- a note starts where sound starts after a gap (a breath, a rest), where the pitch moves to another semitone and
  stays there for --hold seconds (a slur: the median pitch over the hold is 0.6 semitone or more from the note's),
  and where the stem has an attack while the pitch holds (a tongued repeat or a semitone slur the move rule misses
  under vibrato: the level rises 4 dB from a dip in the 60 ms before and basic-pitch starts a note there, or it rises
  9 dB; and with basic-pitch's notes, it must start a note there of the pitch before or after: vibrato on a held note
  dips the level as far as a tongue);
- each note's pitch is the median over its middle (from 30% in, or 40 ms, to the last 15%), which steps over a
  scoop and averages out vibrato; a note under 80 ms a semitone or two under the next, run straight into it and
  under half its length, is that note's scoop: one note, from the scoop's start;
- the same pitch back within SAME_GAP (70 ms), or a same-pitch note under TAIL (0.25 s) within TAIL_GAP (0.12 s) of the
  last, with no basic-pitch onset of that pitch, is the last note after a dip (one note);
- a note shorter than 50 ms with no attack of its own goes (a slide's passing pitch), and the same pitch twice with
  no attack between is one note, as is a fragment under 0.1 s run straight into its own pitch (a split scoop);
- each note sounds from its first frame to its last (its level falls 20 dB under its peak, the sound stops, or the
  next note starts), and on while its own pitch's level in the stem stays within SUSTAIN_DB of its level over the note
  (its 90th percentile), up to the next note: pYIN loses a held note where another instrument's bleed is louder (a
  guitar alone under the horn), though the horn still sounds it;
- "a": the note's level (the loudest frame in its first 150 ms), 0.05 to 1 on a scale where the take's median note
  is 0.5 and 20 dB is 0.5 more or less, for `quantize-line`'s choices; "db" the level itself, for `perform-line`.
Then the checks a stem with another instrument's bleed in it needs (a guitar's chords under a saxophone):
- the octave: pYIN sometimes reads a note an octave low (or high). The note takes the octave above or below where
  the stem sounds that pitch at least OCTAVE_DB louder (each semitone's level, line-f0.npz's semi) and it carries on
  from the notes around it better, or where basic-pitch hears it there and it carries on better (checked again on the
  final line, once the bleed is out);
- a held note: a pitch with no attack of its own, more than a fifth from the note before, while that note's pitch
  stays as loud as it was (within HELD_DB), is bleed under the held note, which carries on through it;
- a low note UNDER (9) semitones or more under both neighbours: bleed under the horn (a guitar's bass note louder for
  pYIN than the horn's own), its neighbours within 0.3 s (not across a rest). Where the stem sounds a pitch within two
  semitones of the neighbours' range within UNDER_DB (8 dB) of the note's, the note takes it (or the note before carries on, when it is that pitch); else it goes where
  pYIN is unsure (under 0.75) or basic-pitch doesn't hear it;
- bleed in a rest: a note pYIN is unsure of (median probability under 0.5), or a quiet one (BLEED_DB under the take's
  loud notes) it is not sure of (under 0.75) or basic-pitch hears nothing at all near, that basic-pitch doesn't hear,
  goes. pYIN is sure of a piano's clean note leaking into the stem, so its certainty can't clear a quiet one.
- a gap: a basic-pitch note of 50 ms or more where the line is silent, while the stem's level is within RESCUE_DB of
  the take's loud notes and within an octave of the notes around it, is a note pYIN lost in a quick run ("rescued").
With notes.json, each note says whether basic-pitch heard it ("bp": "same", "octave" for 12 semitones off, "other"
for another pitch, "none").

line.json: [{"t", "e", "p", "a", "db", "b", "be", "attack", "bp"?}] in the record's time, b and be on the section's
grid, the notes from the grid's first beat (its pickup) to its last (line-f0.npz may cover the whole record); `quantize-line` reads it as it reads a pianist's rh-filled.json.
"""

import numpy as np

from ..core.evidence import Evidence, add_evidence_argument
from ..core.pitch import midi as midi_of_name
from ..errors import InputError

COMMAND = "horn-line"
HELP = "Make a horn's line (one voice: saxophone, trumpet) from its pitch track, for quantize-line"

PROB_MIN = 0.25          # pYIN's voicing probability for a sounding frame
PROB_LOUD = 0.05         # ... for a loud one (within LOUD_WITHIN dB of the take's loud notes): pYIN is less sure in quick runs
LOUD_WITHIN = 15.0
FLOOR_DB = 35.0          # sounding frames are within this of the take's loud notes (95th percentile of voiced frames)
MOVE = 0.6               # semitones from the note's pitch that count as a move
ATTACK_RISE = 4.0        # dB the level rises from a dip in the 60 ms before, for a stem onset basic-pitch hears too to start a note
TONGUE_RISE = 9.0        # ... for one basic-pitch doesn't
ONSET_TOL = 0.06         # seconds: basic-pitch's onset this near confirms a repeat of the pitch sounding
TAIL, TAIL_GAP = 0.25, 0.12   # a same-pitch note this short this soon after the last, unconfirmed: its tail
REJOIN_GAP = 0.1         # seconds: the same pitch either side of a gap the bleed checks left, no new onset: one note
SAME_GAP = 0.07          # seconds: the same pitch again this soon, with no attack (a slide's passing pitch dropped between), is one note
MIN_NOTE = 0.05          # seconds: shorter notes without an attack are a slide's passing pitch
END_DB = 20.0            # a note's sound ends this far under its peak
OCTAVE_DB = 3.0          # the other octave must sound this much louder in the stem to replace pYIN's
HELD_DB = 6.0            # a held note still sounding within this of its level is still the note
SUSTAIN_DB = 12.0        # a note carries on while its pitch stays this close to its level over the note
BLEED_DB = 20.0          # a quiet note pYIN is unsure of sits this far under the take's loud notes
UNDER = 9                # semitones under both neighbours that make a note suspect (bleed sits under the horn)
UNDER_DB = 8.0           # ... the horn's pitch near the neighbours' sounding within this of it shows the horn is there
RESCUE_DB = 12.0         # a basic-pitch note fills a gap in the line where the stem is within this of the loud notes


def add_arguments(p):
    p.add_argument("--low", default="Ab2", help="the lowest pitch to keep (default Ab2)")
    p.add_argument("--high", default="C6", help="the highest pitch to keep (default C6)")
    p.add_argument("--hold", type=float, default=0.045, help="seconds a new pitch must hold to be a slurred note (default 0.045)")
    add_evidence_argument(p)


def tuning_offset(midi, ok):
    """The record's offset from A440 in semitones: the median distance of confident frames to their nearest semitone."""
    d = midi[ok] - np.round(midi[ok])
    return float(np.median(d)) if len(d) > 100 else 0.0


def run(args):
    from scipy.ndimage import median_filter
    ev = Evidence(args.evidence)
    if not ev.exists("line-f0.npz"):
        raise InputError(f"no line-f0.npz in {ev.folder}: run line-pitch first")
    F = dict(np.load(ev.path("line-f0.npz")))
    T, M, V, P, DB = F["t"].astype(float), F["midi"].astype(float), F["voiced"].astype(bool), F["prob"].astype(float), F["db"].astype(float)
    DT = float(np.median(np.diff(T)))
    lo, hi = midi_of_name(args.low), midi_of_name(args.high)
    grid = ev.grid()

    sound = V & (P > PROB_MIN) & (M >= lo - 0.5) & (M <= hi + 0.5)
    loud = float(np.percentile(DB[sound], 95)) if sound.sum() > 50 else float(DB.max())
    # pYIN is less sure in a quick run: a loud frame counts from a lower probability
    sound = V & (M >= lo - 0.5) & (M <= hi + 0.5) & (((P > PROB_MIN) & (DB > loud - FLOOR_DB)) | ((P > PROB_LOUD) & (DB > loud - LOUD_WITHIN)))
    tune = tuning_offset(M, sound & (P > 0.6))
    M = np.where(sound, M - tune, 0.0)
    # a little smoothing over 5 frames (29 ms) on sounding frames, so one stray frame doesn't make a move
    Ms = np.where(sound, median_filter(np.where(sound, M, np.nan_to_num(M)), size=5, mode="nearest"), 0.0)

    # stem attacks that start a note while the pitch holds (a tongued repeat): the level rises ATTACK_RISE dB from a dip
    # in the 60 ms before and basic-pitch starts a note there too, or it rises TONGUE_RISE dB (a clear tongue); a long
    # note's vibrato moves the level by a few dB without a new note
    BP = ev.read("notes.json") if ev.exists("notes.json") else None
    bp_on = np.array(sorted(x["t"] for x in BP)) if BP else np.array([])
    w = max(1, int(round(0.06 / DT)))
    attack_frames = set()
    for t_on in F["onsets"]:
        k = int(np.searchsorted(T, t_on))
        if not 0 < k < len(T) - 2: continue
        dip = DB[max(0, k - w):k + 1].min(); peak = DB[k:min(len(T), k + w)].max()
        heard = len(bp_on) and np.min(np.abs(bp_on - t_on)) < 0.06
        if peak - dip >= TONGUE_RISE or (peak - dip >= ATTACK_RISE and (heard or BP is None)): attack_frames.add(k)
    near_attack = lambda k, d=3: any(j in attack_frames for j in range(k - d, k + d + 1))
    def onset_of_pitch(t, p):
        """basic-pitch starts a note of pitch p within ONSET_TOL of t (always true without basic-pitch's notes)."""
        return BP is None or any(x["p"] == p and abs(x["t"] - t) < ONSET_TOL for x in BP)

    # --- segments: runs of sounding frames, split at slurred moves and tongued attacks -------------------------------
    hold = max(2, int(round(args.hold / DT)))
    segs = []                       # [first frame, last frame, attack at start]
    k = 0; N = len(T)
    while k < N:
        if not sound[k]: k += 1; continue
        a = k; cur = Ms[k]; seg_start = k; attack = True     # sound after a gap: an attack (a breath, a rest)
        k += 1
        while k < N and sound[k]:
            ahead = Ms[k:k + hold]; ok = sound[k:k + hold]
            if len(ahead) == hold and ok.all() and abs(np.median(ahead) - cur) >= MOVE and abs(Ms[k] - cur) >= MOVE:
                segs.append([seg_start, k - 1, attack]); seg_start = k; attack = near_attack(k); cur = float(np.median(ahead)); k += 1; continue
            # a repeat of the pitch sounding needs basic-pitch to start a note of that pitch there too: a held note's
            # vibrato can dip the level as far as a tongue does
            after = int(round(float(np.median(Ms[k:k + hold])))) if len(Ms[k:k + hold]) else int(round(cur))
            if k in attack_frames and k - seg_start > hold and (onset_of_pitch(float(T[k]), int(round(cur))) or onset_of_pitch(float(T[k]), after)):
                segs.append([seg_start, k - 1, attack]); seg_start = k; attack = True; cur = float(np.median(Ms[k:k + hold][sound[k:k + hold]])) if sound[k:k + hold].any() else cur; k += 1; continue
            # follow the pitch slowly inside a note (a long scoop or a drifting note)
            cur = 0.9 * cur + 0.1 * Ms[k] if abs(Ms[k] - cur) < MOVE else cur
            k += 1
        segs.append([seg_start, k - 1, attack])

    notes = []
    for a, b, attack in segs:
        n = b - a + 1
        mid0 = a + max(int(0.3 * n), min(int(round(0.04 / DT)), n // 2)); mid1 = b - int(0.15 * n)
        mid = Ms[mid0:mid1 + 1] if mid1 >= mid0 else Ms[a:b + 1]
        p = int(round(float(np.median(mid))))
        if not lo <= p <= hi: continue
        dur = T[b] - T[a] + DT
        i1 = min(b + 1, a + int(round(0.15 / DT)) + 1)
        notes.append({"k0": a, "k1": b, "t": float(T[a]), "e": float(T[b] + DT), "p": p, "attack": bool(attack),
                      "db": float(DB[a:i1].max()), "dur": dur, "prob": float(np.median(P[a:b + 1]))})
    # a scoop: a short note a semitone under the next, slurred into it, is that note's start
    out = []
    for n in notes:
        if out and out[-1]["p"] in (n["p"] - 1, n["p"] - 2) and out[-1]["dur"] < 0.08 and n["dur"] > 2 * out[-1]["dur"] and out[-1]["k1"] + 3 >= n["k0"]:
            s = out.pop(); n = {**n, "k0": s["k0"], "t": s["t"], "attack": s["attack"], "db": max(s["db"], n["db"]), "dur": n["dur"] + s["dur"]}
        out.append(n)
    notes = out
    # slide pitches: short and no attack; the same pitch twice with no attack between is one note
    notes = [n for n in notes if n["dur"] >= MIN_NOTE or n["attack"]]
    out = []
    for n in notes:
        gap = T[n["k0"]] - T[out[-1]["k1"]] if out else 9.0
        tail = (out and out[-1]["p"] == n["p"] and (gap <= SAME_GAP or (n["dur"] < TAIL and gap < TAIL_GAP))
                and not onset_of_pitch(n["t"], n["p"]))
        if tail:                                 # a short dip and the same pitch back: the note's tail, not a new note
            out[-1]["k1"] = n["k1"]; out[-1]["e"] = n["e"]; out[-1]["dur"] += n["dur"]; continue
        if out and out[-1]["p"] == n["p"] and (not n["attack"] or out[-1]["dur"] < 0.1) and T[n["k0"]] - T[out[-1]["k1"]] <= SAME_GAP:
            out[-1]["k1"] = n["k1"]; out[-1]["e"] = n["e"]; out[-1]["dur"] += n["dur"]; continue
        out.append(n)
    notes = out
    # each note's sound: until its level falls END_DB under its peak (within the note)
    for n in notes:
        seg = DB[n["k0"]:n["k1"] + 1]; pk = int(np.argmax(seg)); below = np.where(seg[pk:] < seg[pk] - END_DB)[0]
        if len(below): n["e"] = float(T[n["k0"] + pk + below[0]])

    # --- checks against the stem's levels and basic-pitch ------------------------------------------------------------
    SEMI = F["semi"].astype(float) if "semi" in F else None; SP0 = int(F["p0"]) if "p0" in F else 0
    def level(p, k0, k1):
        """The median level of pitch p over frames k0..k1 in the stem (None outside the stored range)."""
        if SEMI is None or not 0 <= p - SP0 < SEMI.shape[0] or k1 < k0: return None
        return float(np.median(SEMI[p - SP0, k0:k1 + 1]))
    def middle(n):
        m = n["k1"] - n["k0"] + 1; return n["k0"] + m // 4, n["k1"] - m // 8
    def heard(n):
        if BP is None: return "-", None
        ov = [x for x in BP if x["t"] < n["e"] - 0.02 and x["e"] > n["t"] + 0.02 and abs(x["t"] - n["t"]) < max(0.12, 0.5 * (n["e"] - n["t"]))]
        if any(x["p"] == n["p"] for x in ov): return "same", None
        octs = [x for x in ov if abs(x["p"] - n["p"]) == 12]
        if octs: return "octave", octs[0]["p"]
        return ("other", None) if ov else ("none", None)
    counts = {"octave": 0, "held": 0, "bleed": 0}
    # the octave
    for i, n in enumerate(notes):
        ctx = [m["p"] for m in notes[max(0, i - 3):i] + notes[i + 1:i + 4]]
        if not ctx: continue
        c = float(np.median(ctx)); k0, k1 = middle(n); here_ = level(n["p"], k0, k1)
        bp, bp_alt = heard(n)
        for q in (n["p"] + 12, n["p"] - 12):
            if not lo <= q <= hi or abs(q - c) >= abs(n["p"] - c): continue
            there = level(q, k0, k1)
            if (here_ is not None and there is not None and there >= here_ + OCTAVE_DB) or bp_alt == q:
                n["p"] = q; n["octave_fixed"] = True; counts["octave"] += 1; break
    # a held note's bleed
    out = []
    for n in notes:
        prev = out[-1] if out else None
        if prev is not None and not n["attack"] and abs(n["p"] - prev["p"]) > 7 and n["k0"] - prev["k1"] <= 3:
            before = level(prev["p"], max(prev["k0"], prev["k1"] - int(round(0.1 / DT))), prev["k1"])
            during = level(prev["p"], *middle(n))
            if before is not None and during is not None and during >= before - HELD_DB:
                prev["k1"] = n["k1"]; prev["e"] = n["e"]; prev["dur"] += n["dur"]; prev["under_fixed"] = True; counts["held"] += 1; continue
        out.append(n)
    notes = out
    # bleed in a rest
    out = []
    for n in notes:
        bp, _ = heard(n)
        unsure = n["prob"] < 0.5 or (n["db"] < loud - BLEED_DB and (n["prob"] < 0.75 or bp == "none"))
        if unsure and bp not in ("same", "-"): counts["bleed"] += 1; continue
        out.append(n)
    notes = out
    # gaps: a basic-pitch note where the line is silent (pYIN lost a quick run), while the stem is loud and near the
    # notes around it
    if BP is not None:
        counts["rescued"] = 0
        def k_of(t): return int(np.clip(np.searchsorted(T, t), 0, len(T) - 1))
        for x in BP:
            if x["e"] - x["t"] < MIN_NOTE or not lo <= x["p"] <= hi: continue
            if any(min(n["e"], x["e"]) - max(n["t"], x["t"]) > 0.3 * (x["e"] - x["t"]) for n in notes): continue
            k0, k1 = k_of(x["t"]), k_of(x["e"])
            if k1 <= k0 or float(np.median(DB[k0:k1 + 1])) < loud - RESCUE_DB: continue
            ctx = sorted(notes, key=lambda n: abs(n["t"] - x["t"]))[:4]
            if not ctx or abs(x["p"] - np.median([n["p"] for n in ctx])) > 12: continue
            notes.append({"k0": k0, "k1": k1, "t": x["t"], "e": x["e"], "p": x["p"], "attack": True, "db": float(DB[k0:min(k1, k0 + int(round(0.15 / DT))) + 1].max()),
                          "dur": x["e"] - x["t"], "prob": float(np.median(P[k0:k1 + 1])), "rescued": True})
            counts["rescued"] += 1
        notes.sort(key=lambda n: n["t"])
        for a_, b_ in zip(notes, notes[1:]):            # a rescued note and its neighbours don't overlap
            if a_["e"] > b_["t"]: a_["e"] = b_["t"]
    # a low note far under both neighbours (another instrument's bass note, louder for pYIN than the horn): the horn's
    # pitch near its neighbours' when the stem sounds one about as loud, the note before carrying on when it is that
    # pitch, else it goes where pYIN or basic-pitch doubts it
    counts["under"] = 0
    out = []
    for i, n in enumerate(notes):
        nb = [m for m in (out[-1] if out else None, notes[i + 1] if i + 1 < len(notes) else None)
              if m is not None and (m["t"] - n["e"] if m["t"] > n["t"] else n["t"] - m["e"]) < 0.3]     # not across a rest
        if nb and n["p"] <= min(m["p"] for m in nb) - UNDER:
            k0, k1 = middle(n); own = level(n["p"], k0, k1)
            near = range(min(m["p"] for m in nb) - 2, max(m["p"] for m in nb) + 3)
            lv = [(level(q, k0, k1), q) for q in near if lo <= q <= hi]
            lv = [x for x in lv if x[0] is not None]
            best = max(lv) if lv else None
            if best is not None and own is not None and best[0] >= own - UNDER_DB:
                counts["under"] += 1
                prev = out[-1] if out else None
                if prev is not None and best[1] == prev["p"] and n["k0"] - prev["k1"] <= 3:
                    prev["k1"] = n["k1"]; prev["e"] = n["e"]; prev["dur"] += n["dur"]; prev["under_fixed"] = True; continue
                n["p"] = best[1]; n["under_fixed"] = True
            elif n["prob"] < 0.75 or heard(n)[0] not in ("same", "-"):
                counts["under"] += 1; continue
        out.append(n)
    notes = out
    # held on while its own pitch still sounds, up to the next note (pYIN lost it under another instrument's bleed)
    for i, n in enumerate(notes):
        if SEMI is None or not 0 <= n["p"] - SP0 < SEMI.shape[0] or n["k1"] <= n["k0"]: continue
        row = SEMI[n["p"] - SP0]; own = float(np.percentile(row[n["k0"]:n["k1"] + 1], 90))
        stop = notes[i + 1]["t"] if i + 1 < len(notes) else np.inf
        k = n["k1"]
        while k + 1 < len(T) and T[k + 1] < stop and row[k + 1] >= own - SUSTAIN_DB: k += 1
        if k > n["k1"]:
            n["k1"] = k; n["e"] = float(T[k]); n["dur"] = n["e"] - n["t"]; counts["sustained"] = counts.get("sustained", 0) + 1
    # a corrected note (bleed taken out of it) touching one of its own pitch is that note, as is the same pitch back after
    # a gap the bleed checks left (a piece of another instrument under a held note taken out), with no new onset
    out = []
    for n in notes:
        prev = out[-1] if out else None
        if prev is not None and prev["p"] == n["p"] and (
                ((prev.get("under_fixed") or n.get("under_fixed")) and n["t"] - prev["e"] < 0.06)
                or (n["t"] - prev["e"] < REJOIN_GAP and not onset_of_pitch(n["t"], n["p"]))):
            prev["e"] = max(prev["e"], n["e"]); prev["k1"] = max(prev["k1"], n["k1"]); prev["dur"] = prev["e"] - prev["t"]; continue
        out.append(n)
    notes = out
    # the octave again on the final line: a check made before bleed came out judged the notes around against it
    for i, n in enumerate(notes):
        bp, alt = heard(n)
        ctx = [m["p"] for m in notes[max(0, i - 3):i] + notes[i + 1:i + 4]]
        if bp == "octave" and ctx and lo <= alt <= hi and abs(alt - np.median(ctx)) < abs(n["p"] - np.median(ctx)):
            n["p"] = alt; n["octave_fixed"] = True; counts["octave"] += 1
    for n in notes: n["bp"] = heard(n)[0]

    if not notes:
        raise InputError("no notes found in line-f0.npz (is the stem the soloist's, and the range right?)")
    # the section only: notes inside its grid (pickup to after), as a cut stem would give
    g0, g1 = float(grid.times[0]), float(grid.times[-1])
    notes = [n for n in notes if g0 - 0.05 <= n["t"] < g1]
    if not notes:
        raise InputError(f"no notes inside the section's grid ({g0:.2f} to {g1:.2f} s)")
    med = float(np.median([n["db"] for n in notes]))
    for n in notes:
        n["a"] = float(np.clip(0.5 + (n["db"] - med) / 40, 0.05, 1.0))
        n["b"] = grid.beat_of(n["t"]); n["be"] = grid.beat_of(n["e"])
    keep = ("t", "e", "p", "a", "db", "b", "be", "attack", "bp", "prob", "octave_fixed", "under_fixed", "rescued")
    ev.write("line.json", [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in n.items() if k in keep} for n in notes])
    bp_counts = {}
    for n in notes: bp_counts[n.get("bp", "-")] = bp_counts.get(n.get("bp", "-"), 0) + 1
    print(f"line.json: {len(notes)} notes, tuning {100 * tune:+.0f} cents, {sum(n['attack'] for n in notes)} attacked "
          f"({len(notes) - sum(n['attack'] for n in notes)} slurred); median length {np.median([n['e'] - n['t'] for n in notes]):.2f} s"
          + (f"; basic-pitch: " + ", ".join(f"{k} {v}" for k, v in sorted(bp_counts.items())) if BP is not None else "")
          + f"; octave moved {counts['octave']}, held-note bleed {counts['held']}, low bleed {counts['under']}, rest bleed dropped {counts['bleed']}, rescued from basic-pitch {counts.get('rescued', 0)}, held on {counts.get('sustained', 0)}")
