"""How well a lead sheet covers the piano stem's attacks: attacks covered, notes on an attack, timing error.

  musictoolkit coverage LAYOUT FIRST A.musicxml [B.musicxml ...] --t0 T0 [-e EVIDENCE]


FIRST is the printed measure of the section's pickup bar; the section's grid (beats.json) maps its measures to time."""

import re

import numpy as np

from ..core.chart import Layout
from ..core.evidence import Evidence, add_evidence_argument

COMMAND = "coverage"
HELP = "How well a lead sheet covers the piano stem's attacks"


def add_arguments(p):
    p.add_argument("layout", help="the section's layout chart")
    p.add_argument("first", type=int, help="the printed measure of the section's pickup bar")
    p.add_argument("musicxml", nargs="+", help="one or more lead sheets to score")
    p.add_argument("--t0", type=float, required=True, help="where piano-solo.wav was cut in the recording (seconds)")
    add_evidence_argument(p)


def run(args):
    import librosa
    E = Evidence(args.evidence)
    LAY, FIRST = Layout(args.layout), args.first
    g = E.read("beats.json"); GB = np.array(g["pickup"] + g["beats"] + g["after"]); off = len(g["pickup"])
    END = off + len(g["beats"]) - 1
    def onsets_of(xml):
        out = []
        with open(xml) as f:
            text = f.read()
        DIV = int(re.search(r"<divisions>(\d+)</divisions>", text).group(1))
        for num, body in re.findall(r'<measure number="(\d+)"[^>]*>(.*?)</measure>', text, re.S):
            body = body.split("<backup>")[0]                   # the line's staff only
            pos = 0.0
            for n in re.findall(r"<note>(.*?)</note>", body):
                d = int(re.search(r"<duration>(\d+)", n).group(1)) / DIV
                if "<chord/>" in n: continue
                if "<pitch>" in n and '<tie type="stop"/>' not in n:
                    k = int(num) - FIRST                    # the section's bar (0 the pickup bar; under 0 before it)
                    beat = (LAY.downbeat(k) if k >= 0 else LAY.downbeat(0) + LAY.beats * k) + pos
                    out.append(float(np.interp(beat, np.arange(len(GB)) - off, GB)))
                pos += d
        return np.array(out)
    y, sr = librosa.load(E.path("piano-solo.wav"), sr=22050, mono=True)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=256)); f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    env = np.maximum(0, np.diff(np.log1p(S[(f > 320) & (f < 2500)] * 50), axis=1)).sum(0)
    ons = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=256, units="time", delta=0.03, wait=2) + args.t0
    ons = ons[(ons >= GB[off] - 0.4) & (ons < GB[END])]
    for name in args.musicxml:
        t = onsets_of(name); t = t[(t >= GB[off] - 0.4) & (t < GB[END])]
        rec = np.mean([np.min(np.abs(t - o)) < 0.08 for o in ons]); prec = np.mean([np.min(np.abs(ons - x)) < 0.08 for x in t])
        err = np.array([np.min(np.abs(ons - x)) for x in t]); m = err < 0.08
        print(f"{name}: {len(t)} notes; stem attacks covered {rec:.0%}; notes on a stem attack {prec:.0%}; timing error on matched notes median {1000*np.median(err[m]):.0f} ms, 90th pct {1000*np.percentile(err[m],90):.0f} ms")
