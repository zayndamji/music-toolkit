"""A one-voice stem's pitch frame by frame (librosa's pYIN), its level and its onsets, for `horn-line`: a saxophone,
trumpet or any other instrument that plays one note at a time. The piano note models don't fit a horn (they hear its
overtones as notes and stop a slurred note only where the next is tongued); a horn is one voice, which pYIN follows
well, and slurred notes show as moves in its pitch.

  musictoolkit line-pitch HORN.wav T0 T1 [--low Ab2] [--high C6] [-e EVIDENCE]      (writes line-f0.npz)

T0 and T1: the span to track in the record's time (seconds), with some room either side. --low and --high: the
instrument's sounding range with some room (the defaults suit a tenor saxophone: concert Ab2 to Eb5, up to C6 for
its altissimo).

line-f0.npz: t (frame times, the record's time), midi (pitch as a real MIDI number, 0 where unvoiced), voiced, prob
(pYIN's voicing probability), db (the stem's level, RMS dB over the frame), semi (each semitone's level in dB, a
CQT one bin a semitone, rows from p0 = --low minus an octave to --high plus an octave), onsets and strength (librosa's onsets in
the stem and their strength over its 99th percentile). Frames every 128 samples at 22050 Hz (5.8 ms).
"""

import numpy as np

from ..core.evidence import Evidence, add_evidence_argument
from ..core.pitch import midi as midi_of_name
from ..errors import InputError

COMMAND = "line-pitch"
HELP = "Track a one-voice stem's pitch frame by frame (pYIN), its level and its onsets"

SR, HOP = 22050, 128


def add_arguments(p):
    p.add_argument("wav", help="the soloist's stem")
    p.add_argument("t0", type=float, help="where to start in the recording (seconds), with some room")
    p.add_argument("t1", type=float, help="where to stop (seconds), with some room")
    p.add_argument("--low", default="Ab2", help="the lowest pitch to look for (default Ab2, a tenor saxophone's low Bb)")
    p.add_argument("--high", default="C6", help="the highest pitch to look for (default C6)")
    add_evidence_argument(p)


def track(y, sr, hop, fmin, fmax, frame_length=2048):
    """pYIN on y in 30 s pieces, each read with 2 s either side (pYIN on minutes at once runs out of memory):
    (f0 Hz with NaN unvoiced, voiced flags, voicing probability), one per hop."""
    import librosa
    CH, PAD = 30 * sr // hop * hop, 2 * sr // hop * hop
    parts = []
    for a in range(0, len(y), CH):
        lo = max(0, a - PAD)
        f, v, p = librosa.pyin(y[lo:a + CH + PAD], fmin=fmin, fmax=fmax, sr=sr, frame_length=frame_length, hop_length=hop)
        k = (a - lo) // hop; n = -(-min(CH, len(y) - a) // hop)
        parts.append((f[k:k + n], v[k:k + n], p[k:k + n]))
    return tuple(np.concatenate([x[i] for x in parts]) for i in range(3))


def run(args):
    import librosa
    ev = Evidence(args.evidence)
    lo, hi = midi_of_name(args.low), midi_of_name(args.high)
    if hi <= lo + 12:
        raise InputError(f"--high {args.high} must be more than an octave above --low {args.low}")
    start = max(0.0, args.t0)
    if args.t1 <= start + 1:
        raise InputError("T1 must be at least a second after T0")
    y, _ = librosa.load(args.wav, sr=SR, mono=True, offset=start, duration=args.t1 - start)
    # a little dither: pYIN's numba helpers crash on stretches of digital silence (a stem's quiet start)
    y = y + 1e-5 * np.random.default_rng(0).standard_normal(len(y)).astype(y.dtype)
    f0, voiced, prob = track(y, SR, HOP, librosa.midi_to_hz(lo), librosa.midi_to_hz(hi))
    n = len(f0)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=HOP)[0][:n]
    rms = np.pad(rms, (0, n - len(rms)), mode="edge")
    db = 20 * np.log10(rms + 1e-6)
    t = start + librosa.frames_to_time(np.arange(n), sr=SR, hop_length=HOP)
    midi = np.where(voiced, librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0)), 0.0)
    # each semitone's level (a CQT, one bin a semitone, an octave either side of the range), for horn-line's octave and
    # bleed checks: which pitch the stem really sounds loudest
    p0 = lo - 12
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(p0), n_bins=hi + 12 - p0 + 1, bins_per_octave=12))
    semi = librosa.amplitude_to_db(C, ref=1.0, top_db=None)[:, :n]
    semi = np.pad(semi, ((0, 0), (0, n - semi.shape[1])), mode="edge")
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP, backtrack=False, delta=0.05)
    np.savez_compressed(ev.path("line-f0.npz"), t=t.astype(np.float32), midi=midi.astype(np.float32), voiced=voiced,
                        prob=prob.astype(np.float32), db=db.astype(np.float32), semi=semi.astype(np.float16), p0=p0,
                        onsets=(start + librosa.frames_to_time(on, sr=SR, hop_length=HOP)).astype(np.float32),
                        strength=(env[on] / (np.percentile(env, 99) + 1e-9)).astype(np.float32))
    print(f"line-f0.npz: {n} frames, {voiced.mean():.0%} voiced, {len(on)} onsets")
