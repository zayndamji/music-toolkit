"""Which beat is beat 1: the solo grid (beats.json) scored with the bass root on beat 1, shifted by -1, 0 and +1 beat.

  musictoolkit downbeat STEMS LAYOUT.json [--choruses 3] [--record RECORD] [-e EVIDENCE]

A whole-bar root fit can't tell a one-beat shift apart; beat 1 alone can. Rerun `beats` with the --shift that wins.
The root test fails where the bass holds a note across the downbeat (a ballad's vamp: the root held from beat 1 reads
as strong on beat 2 too). With --record (the record or the piano stem) it also prints a chord-tone fit: the share of
each chord's tones (root, third or fourth, fifth) in the record's chroma while the chart says it sounds, every chord
of every bar. Where the two disagree, settle it on the head: fit the written melody to the soloist's notes.
"""

import numpy as np

from ..core.audio import stem_path
from ..core.chart import Layout, root_of
from ..core.evidence import Evidence, add_evidence_argument

COMMAND = "downbeat"
HELP = "Score a solo grid's beat 1 against the bass roots (and the record's chord tones) at shifts of -1, 0, +1"


def add_arguments(p):
    p.add_argument("stems", help="folder with drums.wav and bass.wav (or one *_drums.wav and *_bass.wav)")
    p.add_argument("layout", help="the section's layout chart")
    p.add_argument("--choruses", type=int, default=3, help="the solo's choruses (default 3)")
    p.add_argument("--record", help="the record or piano stem, for the chord-tone fit")
    add_evidence_argument(p)


def run(args):
    import librosa

    sep, lay, N = args.stems, Layout(args.layout), args.choruses
    F = lay.form_len
    nbeats = max(lay.bar_beats(k) for k in range(1, F + 1))     # the longest bar's beats
    sr, hop = 22050, 128
    bass, drums = stem_path(sep, "bass"), stem_path(sep, "drums")
    b, _ = librosa.load(bass, sr=sr, mono=True)
    d, _ = librosa.load(drums, sr=sr, mono=True)
    C = librosa.feature.chroma_cqt(y=b, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("E1"), n_octaves=3)
    ct = librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=hop)
    benv = librosa.onset.onset_strength(y=b, sr=sr, hop_length=hop)
    denv = librosa.onset.onset_strength(y=d, sr=sr, hop_length=hop)
    bt = librosa.frames_to_time(np.arange(len(benv)), sr=sr, hop_length=hop)    # the envelopes' own frame times (their
    dt = librosa.frames_to_time(np.arange(len(denv)), sr=sr, hop_length=hop)    # count can differ from the chroma's by one)
    g = Evidence(args.evidence).read("beats.json")
    allb = np.array(g["pickup"] + g["beats"])
    off = len(g["pickup"])
    for shift in (-1, 0, 1):
        rs, acc = [], [[] for _ in range(nbeats)]
        for bar in range(N * F - 1):
            i = off + shift + lay.downbeat(bar + 1)
            if i < 0 or i + lay.bar_beats(bar + 1) > len(allb):
                continue                                  # a shift before the pickup's first beat or past the grid
            t = allb[i]
            m = (ct >= t - 0.03) & (ct < t + 0.12)
            v = C[:, m].mean(1)
            rs.append(v[root_of(lay.chords(bar + 1)[0][1])[1]] / v.sum())
            for k in range(lay.bar_beats(bar + 1)):
                tt = allb[i + k]
                acc[k].append(benv[(bt >= tt - 0.04) & (bt < tt + 0.06)].max() + denv[(dt >= tt - 0.04) & (dt < tt + 0.06)].max())
        print("shift", shift, "root on beat 1 %.3f" % np.mean(rs), "onset strength by beat", [round(float(np.mean(a)), 2) for a in acc])

    if args.record:
        y, _ = librosa.load(args.record, sr=22050, mono=True)
        R = librosa.feature.chroma_cqt(y=y, sr=22050, hop_length=512, fmin=librosa.note_to_hz("C2"), n_octaves=5)
        rt = librosa.times_like(R, sr=22050, hop_length=512)

        def tones(sym):
            _, r, q = root_of(sym)
            third = 5 if "sus" in q else 3 if q.startswith("m") and not q.startswith("maj") else 4
            return {r, (r + third) % 12, (r + 7) % 12}

        for shift in (-1, 0, 1):
            share = []
            for bar in range(N * F):
                i, nb = off + shift + lay.downbeat(bar + 1), lay.bar_beats(bar + 1)
                if i < 0 or i + nb >= len(allb):
                    continue
                ch = lay.chords(bar + 1)
                for j, (bb, sym) in enumerate(ch):
                    end = ch[j + 1][0] if j + 1 < len(ch) else nb
                    m = (rt >= allb[i + bb]) & (rt < allb[i + end])
                    v = R[:, m].mean(1)
                    v = v / (v.sum() + 1e-9)
                    share.append(sum(v[k] for k in tones(sym)))
            print("shift", shift, "chord tones while the chart's chord sounds %.3f" % np.mean(share))
