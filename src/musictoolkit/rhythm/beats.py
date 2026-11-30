"""Beat grid for a solo's choruses: beats tracked on the drum and bass stems, the downbeat chosen by the chart's roots.

  musictoolkit beats STEMS LAYOUT.json T_START T_END [--shift 0] [--choruses 3] [--bpm 150] [-e EVIDENCE]

STEMS holds drums.wav and bass.wav (or isolate-piano's one *_drums.wav and *_bass.wav). librosa tracks the beat on
drums plus 0.7 x bass, from --bpm (roughly the
record's tempo; a ballad needs its own, or the tracker locks onto double time). Of the tracked beats within a second
of T_START (roughly the solo's first downbeat, seconds), the one whose next CHORUSES choruses best fit the layout's
bass roots, beat by beat, in the bass stem's chroma is the first downbeat; --shift moves it by whole beats (the
correction `downbeat` finds). Any meter and form. Writes beats.json in the evidence folder: pickup (six beats
before), beats (the choruses' beats and one more), after (six).
"""

import numpy as np

from ..core.audio import stem_path
from ..core.chart import Layout, root_of
from ..core.evidence import Evidence, add_evidence_argument
from ..errors import InputError

COMMAND = "beats"
HELP = "Beat grid for a solo from the drum and bass stems, its downbeat fitted to the chart's roots"


def add_arguments(p):
    p.add_argument("stems", help="folder with drums.wav and bass.wav (or one *_drums.wav and *_bass.wav)")
    p.add_argument("layout", help="the section's layout chart")
    p.add_argument("t_start", type=float, help="roughly the solo's first downbeat (seconds)")
    p.add_argument("t_end", type=float, help="the solo's end (seconds)")
    p.add_argument("--shift", type=int, default=0, help="beats to move the downbeat by (default 0)")
    p.add_argument("--choruses", type=int, default=3, help="the solo's choruses (default 3)")
    p.add_argument("--bpm", type=float, default=150.0, help="the tracker's starting tempo (default 150)")
    add_evidence_argument(p)


def run(args):
    import librosa

    ev = Evidence(args.evidence)
    sep, lay = args.stems, Layout(args.layout)
    t_start, t_end, shift, N = args.t_start, args.t_end, args.shift, args.choruses
    F = lay.form_len
    CH = lay.downbeat(F + 1)                     # beats in a chorus, each bar by its own meter
    sr, hop = 22050, 256
    drums, bass = stem_path(sep, "drums"), stem_path(sep, "bass")
    d, _ = librosa.load(drums, sr=sr, mono=True)
    b, _ = librosa.load(bass, sr=sr, mono=True)
    env = librosa.onset.onset_strength(y=d, sr=sr, hop_length=hop) + 0.7 * librosa.onset.onset_strength(y=b, sr=sr, hop_length=hop)
    tempo, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=hop, start_bpm=args.bpm, tightness=300, units="time")
    beats = np.array(beats)
    print("tracked tempo", np.round(tempo, 1), "beats", len(beats))
    C = librosa.feature.chroma_cqt(y=b, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("E1"), n_octaves=3)
    ct = librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=hop)
    # the root sounding on each beat of a chorus
    seq = []
    for k in range(1, F + 1):
        ch = lay.chords(k)
        seq += [root_of([s for bb, s in ch if bb <= i][-1])[1] for i in range(lay.bar_beats(k))]

    def chroma_at(t0, t1):
        m = (ct >= t0) & (ct < t1)
        v = C[:, m].mean(1) if m.any() else np.zeros(12)
        return v / (v.sum() + 1e-9)

    pad = max(2.0, 7 * float(np.median(np.diff(beats))))      # room for six beats either side, at any tempo
    inside = beats[(beats > t_start - pad) & (beats < t_end + pad)]
    best = None
    for k in range(len(inside) - N * CH):
        if abs(inside[k] - t_start) > 1.0:
            continue
        g = inside[k:k + N * CH + 1]
        s = np.mean([chroma_at(g[i], g[i + 1])[seq[i % CH]] for i in range(len(g) - 1)])
        if best is None or s > best[0]:
            best = (s, k)
    if best is None:
        raise InputError(f"no tracked beat within 1 s of {t_start} s has {N} choruses ({N * CH} beats) after it before "
                         f"{t_end} s: check T_START, T_END, --choruses and --bpm")
    s, k = best
    k += shift
    if k < 0 or k + N * CH + 1 > len(inside):
        raise InputError(f"--shift {shift} moves the grid past the tracked beats (downbeat at beat {k}, "
                         f"{N * CH + 1} beats needed of {len(inside)})")
    grid = inside[k:k + N * CH + 1]
    print("downbeat", round(grid[0], 3), "fit", round(s, 3), "end", round(grid[-1], 3))
    iv = np.diff(grid)
    print("beat interval median", round(np.median(iv), 3), "min", round(iv.min(), 3), "max", round(iv.max(), 3))
    for c in range(N):
        print(f" chorus {c+1} start {grid[c*CH]:.2f}s  BPM {60/np.median(iv[c*CH:(c+1)*CH]):.1f}")
    ev.write("beats.json", {"beats": grid.tolist(), "pickup": inside[max(0, k - 6):k].tolist(),
                            "after": inside[k + N * CH + 1:k + N * CH + 7].tolist()})
    print(f"wrote {ev.path('beats.json')}")
