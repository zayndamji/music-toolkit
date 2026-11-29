"""A track's average profile: what a band plays per bar, on average, to model a style on it.

  musictoolkit analyze-profile TRACK.m4a
  musictoolkit analyze-profile TRACK.m4a --bpm 160 --bar1 5.9 --form 32 -o profile.json

Prints tempo, swing, where bar 1 falls, an onset profile per frequency band on a grid of 6 steps a beat (so
straight and swung eighths both show), the share of energy per band, and the loudness of each form bar. Per band it
also gives how busy and how varied the part is: hits per bar (onset peaks), how alike the bars are (the mean
correlation of each bar's onsets with the average bar: near 1 is the same pattern every bar), the spread of per-bar
energy in dB (dynamics), and where it sits in the stereo field (share of energy on the left; 0.5 is centred).

Without --bpm the tempo is found from the onsets and refined to 0.01 BPM over the whole track, folded into 90 to 200
BPM (a ballad reads double: pass --bpm). Bar 1 is guessed from the strongest low-band beat; pass --bar1 (seconds)
when you know it better.
"""

import json
import os

import numpy as np

from ..core import audio, peaks, spectrum
from ..rhythm import tempo

COMMAND = "analyze-profile"
HELP = "Measure a track's average profile: tempo, swing, onsets per band, balance, dynamics, stereo"

SR = 22050
HOP = 256
N_FFT = 1024
BANDS = {"sub": (40, 110), "low-mid": (110, 250), "mid": (250, 1500), "upper": (1500, 5000), "hat": (6000, 11000)}


def _spread(energy):
    """Standard deviation of per-bar energy in dB, leaving out near-silent bars (count-in, fade, tail)."""
    db = 10 * np.log10(energy + 1e-12)
    keep = db > np.median(db) - 20
    return round(float(np.std(db[keep])), 1)


def _at(env, t, fps):
    i = int(round(t * fps))
    return env[max(0, i - 1):i + 2].max() if 0 <= i < len(env) else 0.0


def measure(x, stereo, bpm=None, bar1=None, form=32, beats=4, track=""):
    """The profile of a track as a dict. `x`: mono samples at 22050 Hz; `stereo`: (2, samples) at the same rate."""
    fps = SR / HOP
    S, f = spectrum.stft_magnitude(x, SR, N_FFT, HOP)
    full = spectrum.band_flux(S, f, 40, 11000)
    bpm = bpm or tempo.refine_tempo(full, fps, tempo.autocorr_tempo(full, fps))
    beat = 60 / bpm
    bar = beats * beat
    steps = 6 * beats

    # Beat phase: where onsets line up best with the beat grid.
    phases = np.linspace(0, beat, 48, endpoint=False)
    start = float(np.argmax(np.abs(x) > 0.02)) / SR
    score = [sum(_at(full, start + p + k * beat, fps) for k in range(200)) for p in phases]
    phase = start + phases[int(np.argmax(score))]
    if bar1 is None:
        # The beat with the strongest low-band onsets over the first bars is taken as beat 1.
        sub = spectrum.band_flux(S, f, *BANDS["sub"])
        cand = [sum(_at(sub, phase + (k + beats * m) * beat, fps) for m in range(16)) for k in range(beats)]
        bar1 = phase + int(np.argmax(cand)) * beat
    nbars = int((len(x) / SR - bar1) / bar) - 1

    profiles, busy = {}, {}
    SL, _ = spectrum.stft_magnitude(stereo[0], SR, N_FFT, HOP)
    SRt, _ = spectrum.stft_magnitude(stereo[1], SR, N_FFT, HOP)
    for name, (lo, hi) in BANDS.items():
        env = spectrum.band_flux(S, f, lo, hi)
        grid = np.array([[_at(env, bar1 + b * bar + s * bar / steps, fps) for s in range(steps)] for b in range(nbars)])
        p = grid.mean(0)
        profiles[name] = (p / p.max()).round(2).tolist()
        # Hits per bar, likeness of bars, dynamics and stereo position.
        frames = peaks.mean_std_peaks(env) / fps
        per_bar = np.histogram(frames, bins=bar1 + bar * np.arange(nbars + 1))[0]
        alike = [np.corrcoef(g, p)[0, 1] for g in grid if g.std() > 0]
        sel = (f >= lo) & (f < hi)
        energy = np.array([(S[int((bar1 + b * bar) * fps):int((bar1 + (b + 1) * bar) * fps), sel] ** 2).sum()
                           for b in range(nbars)])
        left, right = (SL[:, sel] ** 2).sum(), (SRt[:, sel] ** 2).sum()
        busy[name] = {"hits_per_bar": round(float(per_bar.mean()), 1), "bar_likeness": round(float(np.mean(alike)), 2),
                      "bar_energy_spread_db": _spread(energy),
                      "left_share": round(float(left / (left + right + 1e-12)), 2)}

    # Swing: offbeat eighths at 3/6 of the beat are straight, at 4/6 swung (2:1).
    hat = np.array(profiles["hat"]).reshape(beats, 6).mean(0)
    straight, swung = hat[3], hat[4]
    ratio = "swung (about 2:1)" if swung > straight * 1.15 else "straight" if straight > swung * 1.15 else "unclear"

    P = S ** 2
    total = sum(P[:, (f >= lo) & (f < hi)].sum() for lo, hi in BANDS.values())
    share = {name: round(10 * np.log10(P[:, (f >= lo) & (f < hi)].sum() / total), 1) for name, (lo, hi) in BANDS.items()}

    loud = np.zeros(form)
    count = np.zeros(form)
    for b in range(nbars):
        seg = x[int((bar1 + b * bar) * SR):int((bar1 + (b + 1) * bar) * SR)]
        if len(seg):
            loud[b % form] += 20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-9)
            count[b % form] += 1
    loud = (loud / np.maximum(count, 1)).round(1).tolist()

    return {"track": track, "bpm": round(bpm, 1), "bar1": round(bar1, 3), "bars": nbars, "swing": ratio,
            "swing_offbeat_straight_vs_swung": [round(float(straight), 2), round(float(swung), 2)],
            "band_share_db": share, f"onset_profiles_{steps}_per_bar": profiles, "form_bar_db": loud, "per_band": busy}


def report(result):
    """The profile as text, one table per measure."""
    steps = next(int(k.split("_")[2]) for k in result if k.startswith("onset_profiles_"))
    profiles, busy = result[f"onset_profiles_{steps}_per_bar"], result["per_band"]
    lines = [f"tempo {result['bpm']} BPM, bar 1 at {result['bar1']} s, {result['bars']} bars, feel: {result['swing']}",
             "band share dB: " + " ".join(f"{k} {v}" for k, v in result["band_share_db"].items())]
    head = "".join(("1" if s == 0 else str(s // 6 + 1)) if s % 6 == 0 else ("." if s % 3 else "&") for s in range(steps))
    lines.append(f"{'':8} {' '.join(f'{c:>2}' for c in head)}")
    for name, p in profiles.items():
        lines.append(f"{name:8} {' '.join(f'{round(v * 99):2d}' for v in p)}")
    lines.append("loudness by form bar (dB): " + " ".join(f"{v}" for v in result["form_bar_db"]))
    lines.append(f"{'':8} hits/bar  likeness  spread dB  left share")
    for name, b in busy.items():
        lines.append(f"{name:8} {b['hits_per_bar']:8}  {b['bar_likeness']:8}  {b['bar_energy_spread_db']:9}  {b['left_share']:10}")
    return "\n".join(lines)


def add_arguments(p):
    p.add_argument("track", help="the recording (any format ffmpeg reads)")
    p.add_argument("--bpm", type=float, help="tempo, if known")
    p.add_argument("--bar1", type=float, help="time of bar 1 in seconds, if known")
    p.add_argument("--form", type=int, default=32, help="bars in the form (default 32)")
    p.add_argument("--beats", type=int, default=4, choices=(3, 4, 5), help="beats per bar (default 4)")
    p.add_argument("-o", "--out", help="also write the results as JSON here")


def run(args):
    result = measure(audio.decode(args.track, SR), audio.decode(args.track, SR, channels=2),
                     args.bpm, args.bar1, args.form, args.beats, track=args.track)
    print(report(result))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=1)
        print(f"wrote {args.out}")
