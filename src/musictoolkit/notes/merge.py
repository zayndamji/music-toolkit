"""Union of the two models' right-hand lines. A note both found is kept (basic-pitch's end, which ignores
the pedal); a note only one found is kept when the stem shows a fresh attack at its pitch (energy at the
fundamental and 2nd partial in the 70 ms after the onset at least 1.5 times the 70 ms before).

  musictoolkit merge-lines --t0 T0 [-e EVIDENCE]

Reads rh-pt.json (the piano model's line), rh.json (basic-pitch's) and piano-solo.wav; writes rh-merged.json. A note
held more than two beats is cut to two (the pedal).
"""

import numpy as np

from ..core import audio
from ..core.evidence import Evidence, add_evidence_argument

COMMAND = "merge-lines"
HELP = "Join the two models' right-hand lines, keeping a note one model found where the stem shows its attack"


def add_arguments(p):
    p.add_argument("--t0", type=float, required=True, help="where piano-solo.wav was cut in the recording (seconds)")
    add_evidence_argument(p)


def run(args):
    ev = Evidence(args.evidence)
    pt = ev.read("rh-pt.json"); bp = ev.read("rh.json")
    SR = 22050; T0 = args.t0   # where piano-solo.wav was cut
    x = audio.decode(ev.path("piano-solo.wav"), SR)
    def band(t, p):
        i = int((t - T0) * SR); n = 1536
        if i < 0 or i + n > len(x): return 0.0
        sp = np.abs(np.fft.rfft(x[i:i + n] * np.hanning(n))); tot = 0.0
        for h in (1, 2):
            k = int(round(440 * 2 ** ((p - 69) / 12) * h / (SR / n))); tot += sp[max(k - 1, 0):k + 2].max()
        return tot
    def attack(t, p): return band(t + 0.005, p) / (band(t - 0.075, p) + 1e-6)
    used = set(); out = []; both = only_pt = only_bp = dropped = 0
    for a in pt:
        m = [j for j, b in enumerate(bp) if j not in used and abs(b["t"] - a["t"]) < 0.08 and b["p"] == a["p"]]
        if m:
            j = m[0]; used.add(j); out.append({**a, "e": bp[j]["e"], "be": bp[j]["be"]}); both += 1
        elif attack(a["t"], a["p"]) >= 1.5: out.append(a); only_pt += 1
        else: dropped += 1
    for j, b in enumerate(bp):
        if j in used: continue
        if any(abs(o["t"] - b["t"]) < 0.08 for o in out): dropped += 1; continue   # a different pitch already there
        if attack(b["t"], b["p"]) >= 1.5: out.append(b); only_bp += 1
        else: dropped += 1
    out.sort(key=lambda r: r["t"])
    # pedal: a note held more than two beats before a rest is cut to two beats
    for r in out:
        if r["be"] - r["b"] > 2: r["be"] = r["b"] + 2
    ev.write("rh-merged.json", out)
    print(f"both {both}, piano model only {only_pt}, basic-pitch only {only_bp}, dropped {dropped}, total {len(out)}")
