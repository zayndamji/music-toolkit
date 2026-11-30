"""A recording's rough key, to check it against a chart (concert pitch).

  musictoolkit key-guess TRACK.m4a [TRACK2.m4a ...] [--skip 5] [--seconds 150]
  musictoolkit key-guess TRACK.mp4 --chart chords.txt       # the best transposition of a chart

Decodes with ffmpeg, builds a pitch-class profile (chroma) from 55 to 2000 Hz, and correlates it with the
Krumhansl-Kessler major and minor profiles. Prints the best three keys with scores, plus the strongest bass pitch
classes (55 to 220 Hz), which in a backing track are usually the tonic and dominant. Jazz harmony moves a lot, so
treat this as a sanity check (does a track sound in the key its title says, or in a transposed version?), not as
truth: tunes full of secondary dominants fool it.

--chart takes any text of chord symbols, builds a pitch-class template from the chord tones (roots counted twice),
and reports which transposition of that chart fits the recording best. "+0 semitones" means the recording is in the
chart's key. This is the better check for harmonically busy tunes, though a track harmonized differently can fit
another key better.

It also prints the pitch classes of the last 4 seconds of sound ("ending"): most performances end on the tonic, so
the bass there is a third opinion. A tuning offset near +/-50 cents means the track is between keys (sped up, or
old tape).
"""

import re

import numpy as np

from ..core import audio
from ..core.pitch import NAMES
from ..errors import InputError

COMMAND = "key-guess"
HELP = "Guess a recording's key from its pitch-class profile, and fit a chart's transposition to it"

SR = 11025
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
ROOTS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def chroma(x, lo, hi, n=8192, hop=2048, ref=440.0):
    """(mean magnitude per bin, MIDI pitch per bin) of the bins from lo to hi Hz, over every frame of x (at 11025 Hz)."""
    if len(x) < n:
        raise InputError(f"{len(x) / SR:.2f} s of audio is shorter than one {n / SR:.2f} s frame")
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop] * np.hanning(n)
    S = np.abs(np.fft.rfft(frames, axis=1)).mean(0)
    f = np.fft.rfftfreq(n, 1 / SR)
    ok = (f >= lo) & (f <= hi)
    midi = 69 + 12 * np.log2(f[ok] / ref)
    return S[ok], midi


def profile(S, midi, offset=0.0):
    """A pitch-class profile (sums to 1) from `chroma`'s bins, rounded after taking out a tuning offset (semitones)."""
    pc = np.mod(np.round(midi - offset), 12).astype(int)
    c = np.bincount(pc, weights=S, minlength=12)
    return c / (c.sum() or 1)


def tuning(S, midi):
    """The tuning offset in semitones (-0.5 to 0.5): the energy-weighted mean of each bin's distance to a semitone."""
    dev = midi - np.round(midi)
    w = S ** 2
    ang = np.angle(np.sum(w * np.exp(2j * np.pi * dev)))
    return ang / (2 * np.pi)


def chord_pcs(sym):
    """The pitch classes of a chord symbol's basic tones (root first), or None."""
    m = re.match(r"([A-G])([#b]?)(.*)", sym)
    if not m:
        return None
    r = (ROOTS[m.group(1)] + {"#": 1, "b": -1, "": 0}[m.group(2)]) % 12
    q = m.group(3).split("/")[0]
    if q.startswith(("m7b5", "h", "ø")):
        iv = [0, 3, 6, 10]
    elif q.startswith(("dim", "o")):
        iv = [0, 3, 6, 9]
    elif q.startswith("maj") or q.startswith("^"):
        iv = [0, 4, 7, 11]
    elif q.startswith(("m", "-")) and not q.startswith("maj"):
        iv = [0, 3, 7, 10 if "7" in q or "9" in q or "11" in q else 9 if "6" in q else 7]
    elif q.startswith("sus"):
        iv = [0, 5, 7, 10]
    elif q.startswith(("7", "9", "13", "11", "alt")):
        iv = [0, 4, 7, 10]
    elif q.startswith("6"):
        iv = [0, 4, 7, 9]
    else:
        iv = [0, 4, 7]
    return [(r + i) % 12 for i in iv]


def chart_template(text):
    """A pitch-class template (sums to 1) from every chord symbol in a text, roots counted twice."""
    t = np.zeros(12)
    for sym in re.findall(r"(?<![A-Za-z])[A-G][#b]?[a-z0-9#^()\-]*(?:/[A-G][#b]?)?", text):
        pcs = chord_pcs(sym)
        if pcs:
            t[pcs] += 1
            t[pcs[0]] += 1
    return t / (t.sum() or 1)


def key_scores(c):
    """[(correlation, "Eb major"), ...] for all 24 keys, best first."""
    scores = []
    for k in range(12):
        scores.append((np.corrcoef(c, np.roll(MAJ, k))[0, 1], NAMES[k] + " major"))
        scores.append((np.corrcoef(c, np.roll(MIN, k))[0, 1], NAMES[k] + " minor"))
    scores.sort(reverse=True)
    return scores


def add_arguments(p):
    p.add_argument("tracks", nargs="+", help="recordings (any format ffmpeg reads)")
    p.add_argument("--skip", type=float, default=5, help="seconds to skip at the start (default 5)")
    p.add_argument("--seconds", type=float, default=150, help="seconds to measure (default 150)")
    p.add_argument("--chart", help="a text file of chord symbols, to fit its transposition")


def run(args):
    for t in args.tracks:
        whole = audio.decode(t, SR, start=0)                 # decoded once: the measured span and the ending
        a = int(round(args.skip * SR))
        x = whole[a:a + int(round(args.seconds * SR))] if args.seconds else whole[a:]
        S, m = chroma(x, 55, 2000)
        off = tuning(S, m)
        c = profile(S, m, off)
        scores = key_scores(c)
        Sb, mb = chroma(x, 55, 220)
        b = profile(Sb, mb, off)
        bass = [NAMES[i] for i in np.argsort(b)[::-1][:3]]
        print(f"{t}\n  key: " + ", ".join(f"{n} ({s:.2f})" for s, n in scores[:3]) +
              f"\n  bass pitch classes: {' '.join(bass)}   tuning offset: {off * 100:+.0f} cents")
        env = np.convolve(np.abs(whole), np.ones(1024) / 1024, "same")
        loud = np.where(env > env.max() * 0.05)[0]
        end = loud[-1] if len(loud) else len(whole)
        seg = whole[max(0, end - 4 * SR):end]
        Se, me = chroma(seg, 55, 2000)
        Sbe, mbe = chroma(seg, 40, 180)
        ce, be = profile(Se, me, off), profile(Sbe, mbe, off)
        print(f"  ending ({end / SR:.0f} s): pitch classes {' '.join(NAMES[i] for i in np.argsort(ce)[::-1][:4])}"
              f", bass {' '.join(NAMES[i] for i in np.argsort(be)[::-1][:2])}")
        if args.chart:
            with open(args.chart, encoding="utf-8", errors="replace") as f:
                tmpl = chart_template(f.read())
            fits = sorted(((np.corrcoef(c, np.roll(tmpl, k))[0, 1], k) for k in range(12)), reverse=True)
            shown = ", ".join(f"{(k + 6) % 12 - 6:+d} ({r:.2f})" for r, k in fits[:3])
            print(f"  chart fit, semitones from the chart's key: {shown}")
