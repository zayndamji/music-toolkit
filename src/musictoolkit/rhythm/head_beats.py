"""Beat grids for the head choruses around a transcribed solo, in the piano file's time.

  musictoolkit head-beats STEMS SOLO_BEATS.json TIMEMAP.json LAYOUT.json OUTDIR [--choruses 3] [--bpm 152]
                          [--in-layout L] [--out-layout L] [--in-shift N] [--out-shift N]

STEMS holds the record's drums.wav and bass.wav (or one *_drums.wav and *_bass.wav). The beat runs on through the
take, so the whole record is beat-tracked once (drums and bass, librosa, from --bpm) and mapped into the piano file's
time by TIMEMAP.json ({"a", "b"}: piano time = t x (1 + a) + b); the solo's known first downbeat (SOLO_BEATS.json)
anchors it: the in-head starts one chorus of beats before, the out-head --choruses choruses after. --in-layout and
--out-layout give a head its own layout chart when it isn't one chorus of LAYOUT (an intro vamp before the in-head, an
out-head of one section and an ending). Each head's downbeat is the shift of -1, 0 or +1 beat with the bass root
strongest on beat 1; --in-shift and --out-shift fix it (0 keeps the band's pulse unbroken). A head that starts before
the first tracked beat gets beats before it at the first tracked beats' median spacing. Writes OUTDIR/beats-all.json
(every tracked beat) and OUTDIR/head-in/beats.json, OUTDIR/head-out/beats.json.
"""

import json
import os

import numpy as np

from ..core.audio import stem_path
from ..core.chart import Layout, root_of

COMMAND = "head-beats"
HELP = "Beat grids for the in-head and out-head around a solo, from the record's tracked beat"


def add_arguments(p):
    p.add_argument("stems", help="folder with the record's drums.wav and bass.wav (or one *_drums.wav and *_bass.wav)")
    p.add_argument("solo_beats", help="the solo's beats.json")
    p.add_argument("timemap", help="timemap.json: the record's time to the piano file's")
    p.add_argument("layout", help="the solo's layout chart")
    p.add_argument("outdir", help="where beats-all.json and head-in/, head-out/ go")
    p.add_argument("--choruses", type=int, default=3, help="the solo's choruses (default 3)")
    p.add_argument("--bpm", type=float, default=152.0, help="the tracker's starting tempo (default 152)")
    p.add_argument("--in-layout", help="the in-head's own layout chart (default LAYOUT)")
    p.add_argument("--out-layout", help="the out-head's own layout chart (default LAYOUT)")
    p.add_argument("--in-shift", type=int, help="the in-head's downbeat shift (default: the best root fit)")
    p.add_argument("--out-shift", type=int, help="the out-head's downbeat shift (default: the best root fit)")


def run(args):
    import librosa

    stems, out, lay_path = args.stems, args.outdir, args.layout
    with open(args.solo_beats) as f:
        solo = json.load(f)
    with open(args.timemap) as f:
        tm = json.load(f)
    LAY = Layout(lay_path)
    CH = LAY.downbeat(LAY.form_len + 1)          # beats in a chorus, each bar by its own meter
    N = args.choruses
    to_piano = lambda t: t * (1 + tm["a"]) + tm["b"]
    sr, hop = 22050, 256
    drums, bass = stem_path(stems, "drums"), stem_path(stems, "bass")
    d, _ = librosa.load(drums, sr=sr, mono=True)
    b, _ = librosa.load(bass, sr=sr, mono=True)
    env = librosa.onset.onset_strength(y=d, sr=sr, hop_length=hop) + 0.7 * librosa.onset.onset_strength(y=b, sr=sr, hop_length=hop)
    tempo, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=hop, start_bpm=args.bpm, tightness=300, units="time")
    beats = to_piano(np.array(beats))
    with open(f"{out}/beats-all.json", "w") as f:
        json.dump(beats.tolist(), f)
    print(f"tracked {len(beats)} beats, tempo {np.round(tempo, 1)}; first {beats[0]:.2f} s, last {beats[-1]:.2f} s (piano time)")
    C = librosa.feature.chroma_cqt(y=b, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("E1"), n_octaves=3)
    ct = to_piano(librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=hop))

    def root_fit(i0, n, lay):
        v = []
        for bar in range(n):
            i = i0 + lay.downbeat(bar + 1)
            if i < 0 or i >= len(beats):
                continue
            t = beats[i]
            m = (ct >= t - 0.03) & (ct < t + 0.12)
            if m.any():
                c = C[:, m].mean(1)
                v.append(c[root_of(lay.chords(bar % lay.form_len + 1)[0][1])[1]] / (c.sum() + 1e-9))
        return float(np.mean(v)) if v else 0.0

    k = int(np.argmin(np.abs(beats - solo["beats"][0])))
    print(f"solo downbeat {solo['beats'][0]:.3f} s matches tracked beat {k} at {beats[k]:.3f} s ({1000 * (beats[k] - solo['beats'][0]):+.0f} ms)")
    IN = Layout(args.in_layout or lay_path)
    OUT = Layout(args.out_layout or lay_path)
    for name, lay, start in (("head-in", IN, k - IN.downbeat(IN.form_len + 1)), ("head-out", OUT, k + N * CH)):
        hf = lay.form_len
        HC = lay.downbeat(hf + 1)
        fits = {s: root_fit(start + s, hf, lay) for s in (-1, 0, 1)}
        forced = args.in_shift if name == "head-in" else args.out_shift
        s = forced if forced is not None else max(fits, key=fits.get)
        i0 = start + s
        bt = beats
        if i0 < 0:
            # the head starts before the first tracked beat: beats before it at the first beats' median spacing
            step = float(np.median(np.diff(beats[:9])))
            pad = 6 - i0
            bt = np.concatenate([beats[0] - step * np.arange(pad, 0, -1), beats])
            print(f"  {name}: bar 1 is {-i0} beats before the first tracked beat; {pad} beats added before it, {step:.3f} s apart")
            i0 += pad
        grid = bt[max(0, i0):i0 + HC + 1]
        pickup = bt[max(0, i0 - 6):max(0, i0)]
        after = bt[i0 + HC + 1:i0 + HC + 7]
        iv = np.diff(grid)
        print(f"{name}: root on beat 1 for shifts -1/0/+1: " + " / ".join(f"{fits[x]:.3f}" for x in (-1, 0, 1)) +
              f"; bar 1 at {grid[0]:.2f} s, {len(grid)} beats to {grid[-1]:.2f} s, {len(pickup)} pickup beats, BPM {60 / np.median(iv):.1f}")
        os.makedirs(f"{out}/{name}", exist_ok=True)
        with open(f"{out}/{name}/beats.json", "w") as f:
            json.dump({"beats": grid.tolist(), "pickup": pickup.tolist(), "after": after.tolist()}, f)
