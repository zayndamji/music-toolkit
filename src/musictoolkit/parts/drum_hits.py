"""The record's drums as hits of a drum kit, for the performance's "drums" part: onsets in the drum stem, each
classified by its spectrum and decay into one of the kit's sounds (brushTap, brush, pedal, kick, ride, crash). Made
for brushes and a light kit (a ballad trio), any tune.

  musictoolkit drum-hits DRUMS.wav BASS.wav T0 T1 [-e EVIDENCE]      (writes drum-hits.json)

T0, T1: the section's span in the record's time (seconds); for the last section, end T1 at the final chord, before any
applause. The whole stem is analysed, so every section's levels share one reference: a quiet head stays quiet against
the solo. The bass stem tells a kick from the bass's own notes bleeding into the drum stem.

Onsets: spectral flux over 150 Hz to 14 kHz, peaks at least 45 ms apart, kept when the level (over 150 Hz) rises 6 dB
or more over its median in the half second before. Brushes stir all the time: their bristles make a grain of small
peaks about every 90 ms, scattered through the beat, which rise over the instant before but not over the stirring's
own level; a stroke stands out of it (measured on a ballad trio: 3.5 strokes a bar in the solo, 92% on the beat; in the
heads, where the brushes stir, under one a bar). In a quiet passage the grain rises over near silence too, so a hit
must also peak within 12 dB of the take's median hit. Every rise below is against the band's median in the half second
before, since the sweep keeps every band up. Per onset:
- a cymbal (crash or ride): the 6 to 11 kHz band 4 dB or more over its level before the hit 0.3 s later, and the
  level falling less than 2.5 dB in its first 60 ms (a brush stroke drops 4 to 9 dB); crash when it also rises 12 dB
  and stays 5 dB up at 0.8 s, else ride;
- kick: the band under 150 Hz rises 12 dB or more and the drum stem is louder there than the bass stem (the bass
  bleeding into the drum stem rises as much, but stays under the bass stem's own level);
- pedal (the hi-hat foot): the 300 Hz to 3 kHz band rises 3 dB more than 1.5 to 6 kHz and 5 dB more than over 6 kHz;
- brushTap: every other stroke.
Brush sweeps have no onset of their own: the stem's sustained 1.5 to 8 kHz level (smoothed over 0.25 s, strokes taken
out) is read on every other beat of the section's grid, from its first downbeat, and a sweep starts on each such beat
while that level is within 25 dB of the take's median (under it the brushes have stopped).
Levels: each sound's median over the take plays at a reference velocity, a light ballad kit's (brushTap 0.42,
brush 0.5, pedal 0.32, kick 0.1, ride 0.3, crash 0.3). A hit d dB louder or softer moves its velocity along the kit's
level curve (level = 0.45 + 0.55 velocity, about 7 dB from end to end) by half of d, within the curve, and the rest
of d goes into "db", for a player to apply as gain: the hit's level against the others is the record's.
Writes drum-hits.json: [{"t", "drum", "vel", "db"}] in the record's time; `perform` places it on the grid with the piano.
"""

import numpy as np

from ..core.evidence import Evidence, add_evidence_argument

COMMAND = "drum-hits"
HELP = "Turn a drum stem into hits of a kit: onsets classified by spectrum and decay, plus brush sweeps"


def add_arguments(p):
    p.add_argument("drums", help="the drum stem")
    p.add_argument("bass", help="the bass stem (tells a kick from the bass bleeding into the drum stem)")
    p.add_argument("t0", type=float, help="the section's start in the recording (seconds)")
    p.add_argument("t1", type=float, help="the section's end (seconds): for the last section, the final chord, before any applause")
    add_evidence_argument(p)


def run(args):
    import librosa
    ev = Evidence(args.evidence)
    drums_wav, bass_wav, T0, T1 = args.drums, args.bass, args.t0, args.t1
    sr, hop, nfft = 22050, 128, 1024
    y, _ = librosa.load(drums_wav, sr=sr, mono=True)
    yb, _ = librosa.load(bass_wav, sr=sr, mono=True)
    S = np.abs(librosa.stft(y, n_fft=nfft, hop_length=hop)) + 1e-9
    SB = np.abs(librosa.stft(yb, n_fft=nfft, hop_length=hop)) + 1e-9
    f = librosa.fft_frequencies(sr=sr, n_fft=nfft)
    time_of = lambda fr: float(librosa.frames_to_time(fr, sr=sr, hop_length=hop))
    fr_of = lambda s: int(round(s * sr / hop))
    db_of = lambda X, lo, hi: 10 * np.log10((X[(f >= lo) & (f < hi)] ** 2).sum(0) + 1e-12)
    LOW, MID, HIGH, AIR, SWEEP = db_of(S, 30, 150), db_of(S, 300, 3000), db_of(S, 1500, 6000), db_of(S, 6000, 11000), db_of(S, 1500, 8000)
    ALL = db_of(S, 150, sr / 2 + 1)
    BASS_LOW = db_of(SB, 30, 150)
    flux = np.r_[0, np.maximum(0, np.diff(np.log1p(50 * S[(f >= 150) & (f < 14000)]), axis=1)).sum(0)]
    flux = flux / (np.percentile(flux, 99) + 1e-9)
    gap = fr_of(0.045)
    peaks = librosa.util.peak_pick(flux, pre_max=gap, post_max=gap, pre_avg=fr_of(0.1), post_avg=fr_of(0.1), delta=0.07, wait=gap)

    # --- strokes over the whole take ------------------------------------------------------------------------------
    hits = []
    for p in peaks:
        if p < fr_of(0.5): continue
        before = lambda x: float(np.median(x[p - fr_of(0.5):p - fr_of(0.03)]))
        top = lambda x: float(x[p:p + 6].max())
        rise = top(ALL) - before(ALL)
        if rise < 6: continue
        r_low, r_mid, r_high, r_air = (top(x) - before(x) for x in (LOW, MID, HIGH, AIR))
        later = lambda s: float(AIR[min(len(AIR) - 1, p + fr_of(s))]) - before(AIR)
        drop60 = top(ALL) - float(ALL[min(len(ALL) - 1, p + fr_of(0.06))])
        if later(0.3) >= 4 and drop60 < 2.5: kind = "crash" if rise >= 12 and later(0.8) >= 5 else "ride"
        elif r_low >= 12 and top(LOW) > float(BASS_LOW[p:p + 6].max()): kind = "kick"
        elif r_mid >= r_high + 3 and r_mid >= r_air + 5: kind = "pedal"
        else: kind = "brushTap"
        hits.append({"t": time_of(p), "drum": kind, "db": top(ALL)})
    # the bristles' grain in a quiet passage rises over near silence: a stroke peaks near the take's other strokes
    floor = float(np.median([h["db"] for h in hits])) - 12 if hits else 0
    hits = [h for h in hits if h["db"] >= floor]

    # --- sweeps: the sustained level between strokes, read every other beat of the section's grid -------------------
    sm = SWEEP.copy()
    for h in hits:                                     # strokes out: the level just before each stroke holds over it
        a = fr_of(h["t"]); sm[a:a + fr_of(0.08)] = sm[max(0, a - 2)]
    w = fr_of(0.25); sm = np.convolve(sm, np.ones(w) / w, mode="same")
    reference = float(np.median(sm))
    # each sound's median level over the whole take, before keeping the section's hits
    take = {k: float(np.median([h["db"] for h in hits if h["drum"] == k])) for k in {h["drum"] for h in hits}}
    take["brush"] = reference
    hits = [h for h in hits if T0 <= h["t"] < T1]
    grid = ev.grid(); GB, NPK = grid.times, grid.offset
    for k, bt in enumerate(GB):
        if (k - NPK) % 2 or not T0 <= bt < T1: continue          # every other beat from the section's first downbeat
        a = fr_of(bt)
        lvl = float(sm[a:a + fr_of(0.5)].mean()) if 0 <= a < len(sm) else -200
        if lvl > reference - 25: hits.append({"t": float(bt), "drum": "brush", "db": lvl})

    # --- levels: velocity along the kit's curve, the rest as gain -------------------------------------------------
    SITE = {"brushTap": 0.42, "brush": 0.5, "pedal": 0.32, "kick": 0.1, "ride": 0.3, "crash": 0.3}
    out = []
    for h in hits:
        v0 = SITE[h["drum"]]; d = h["db"] - take[h["drum"]]
        v = float(np.clip(((0.45 + 0.55 * v0) * 10 ** (d / 40) - 0.45) / 0.55, 0.02, 1.0))
        reached = 20 * np.log10((0.45 + 0.55 * v) / (0.45 + 0.55 * v0))
        out.append({"t": round(h["t"], 4), "drum": h["drum"], "vel": int(np.clip(round(127 * v), 1, 127)), "db": round(float(np.clip(d - reached, -40, 12)), 1)})
    out.sort(key=lambda h: h["t"])
    ev.write("drum-hits.json", out)
    from collections import Counter
    print(f"drum-hits.json: {len(out)} hits " + str(dict(Counter(h["drum"] for h in out))))
