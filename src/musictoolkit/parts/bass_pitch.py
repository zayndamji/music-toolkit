"""The bass stem's pitch frame by frame (librosa's pYIN, E1 to G4) and its onsets, for `bass-line`: the piano model on
a bass stem misses notes (a bass's soft attacks, legato moves) and doubles them an octave up or hears pedals an octave
down; a bass is one voice, which pYIN follows well, and the stem's own onsets catch the attacks the model misses.

  musictoolkit bass-pitch BASS.wav T0 T1 [-e EVIDENCE]      (writes bass-f0.npz, worth keeping after the stems go)

T0 and T1: the section's span in the record's time (seconds), with some room either side.
"""

import numpy as np

from ..core.evidence import Evidence, add_evidence_argument

COMMAND = "bass-pitch"
HELP = "Track a bass stem's pitch frame by frame (pYIN) and its onsets"


def add_arguments(p):
    p.add_argument("wav", help="the bass stem")
    p.add_argument("t0", type=float, help="the section's start in the recording (seconds), with some room")
    p.add_argument("t1", type=float, help="the section's end (seconds), with some room")
    add_evidence_argument(p)


def run(args):
    import librosa
    ev = Evidence(args.evidence)
    wav, t0, t1 = args.wav, args.t0, args.t1
    sr, hop = 22050, 256
    start = max(0.0, t0)
    y, _ = librosa.load(wav, sr=sr, mono=True, offset=start, duration=t1 - start)
    # a little dither: pYIN's numba helpers crash on stretches of digital silence (a stem's quiet start)
    y = y + 1e-5 * np.random.default_rng(0).standard_normal(len(y)).astype(y.dtype)
    # in 30 s pieces (pYIN on minutes of audio at once runs out of memory), each read with 2 s either side
    CH, PAD = 30 * sr // hop * hop, 2 * sr // hop * hop
    parts = []
    for a in range(0, len(y), CH):
        lo = max(0, a - PAD)
        f, v, p = librosa.pyin(y[lo:a + CH + PAD], fmin=librosa.note_to_hz("E1"), fmax=librosa.note_to_hz("G4"), sr=sr, frame_length=4096, hop_length=hop)
        k = (a - lo) // hop; n = min(CH, len(y) - a) // hop
        parts.append((f[k:k + n], v[k:k + n], p[k:k + n]))
    f0, voiced, prob = (np.concatenate([x[i] for x in parts]) for i in range(3))
    t = start + librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop)
    midi = np.where(voiced, librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0)), 0.0)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop, backtrack=False, delta=0.05)
    np.savez_compressed(ev.path("bass-f0.npz"), t=t.astype(np.float32), midi=midi.astype(np.float32), voiced=voiced, prob=prob.astype(np.float32),
                        onsets=(start + librosa.frames_to_time(on, sr=sr, hop_length=hop)).astype(np.float32),
                        strength=(env[on] / (np.percentile(env, 99) + 1e-9)).astype(np.float32))
    print(f"bass-f0.npz: {len(t)} frames, {voiced.mean():.0%} voiced, {len(on)} onsets")
