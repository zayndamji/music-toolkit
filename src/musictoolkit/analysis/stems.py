"""A band's structure bar by bar, from its separated stems: what the drums, piano and bass play and how it repeats.

  musictoolkit analyze-stems STEMDIR --bpm 129 --bar1 1.38 [-o structure.json] [--start S] [--end S]

STEMDIR holds the stems as drums.wav, bass.wav and piano.wav (or isolate-piano's one *_drums.wav, *_bass.wav and
*_piano.wav), and optionally other.wav and vocals.wav (the horns, as Demucs names them; without them no bar counts as
having horns). A measure with no value (a silent stem, too few bars) is null in the JSON. The beat is tracked with a
dynamic-programming tracker seeded with the tempo; then each bar lists the onsets of the kick, snare and cymbals (the
drum stem split by band), piano and bass on 6 steps a beat (swung skips land on step 4 of the beat, straight eighths
on step 3). In 4/4 swing, beat 1 is moved to where the ride's skip notes fall after beats 2 and 4 (--shift sets it
instead, --straight turns it off). Prints the structure: comping density and its spells, where in the phrase the drums
get busy, where the snare falls and whether it answers the piano, how the ride repeats, and how the piano's rhythm
repeats. A 3/4 bar fails the end metrics; measure a waltz's stems on a fixed grid instead.
"""

import json
import sys
from collections import Counter

import numpy as np

from ..core import audio, peaks, spectrum
from ..core.formats import finite
from ..errors import InputError
from ..rhythm import tempo

COMMAND = "analyze-stems"
HELP = "Measure a band's structure bar by bar from its stems: comping, drum spells, ride and piano patterns"

SR = 22050
HOP = 128
N_FFT = 1024
ALPHA = 0.3
THRESHOLDS = {"snare_ratio": 2.5, "kick": 0.4, "snare": 0.3, "cym": 0.3, "piano": 0.6, "bass": 0.3}


def _flux(S, f, lo, hi):
    return spectrum.band_flux(S, f, lo, hi, gain=100)


def _onsets(env, k=1.5, mind=6, alpha=None, glob=False):
    """Peaks above a threshold: a share of the strong peaks around them (4 s), or of the whole track's (`glob`, for
    sparse parts like snare comping), and well above the median. Returns (frames, strengths)."""
    w = int(4 * SR / HOP)
    med = peaks.running(env, w, np.median)
    top = np.full_like(env, np.quantile(env, 0.997)) if glob else peaks.running(env, w, lambda v: np.quantile(v, 0.985))
    thr = np.maximum(med * (1 + k), (alpha or ALPHA) * top) + 1e-6
    keep = peaks.merge_close(env, peaks.local_maxima(env, thr), mind)
    return keep, env[keep] if len(keep) else np.array([])


def measure(stems, bpm, bar1, start=0.0, end=1e9, beats=4, shift=None, swing=True, form=32, thresholds=None,
            log=lambda line: print(line, file=sys.stderr)):
    """The structure as a dict. `stems`: {"drums", "bass", "piano", and optionally "other", "vocals"} -> mono
    samples at 22050 Hz. `thresholds`: onset thresholds per part (THRESHOLDS), as a share of the strong peaks."""
    th = {**THRESHOLDS, **(thresholds or {})}
    horns = "other" in stems and "vocals" in stems
    B = beats
    steps = 6 * B

    st = stems
    Sd, f = spectrum.stft_magnitude(st["drums"], SR, N_FFT, HOP, dtype=np.float32)
    Sb, _ = spectrum.stft_magnitude(st["bass"], SR, N_FFT, HOP, dtype=np.float32)
    Sp, _ = spectrum.stft_magnitude(st["piano"], SR, N_FFT, HOP, dtype=np.float32)
    kick = _flux(Sd, f, 30, 120)
    snare = _flux(Sd, f, 180, 1200)
    cym = _flux(Sd, f, 5000, 11000)
    bassf = _flux(Sb, f, 40, 400)
    pianof = _flux(Sp, f, 150, 4000)
    t_frames = spectrum.frame_times(len(kick), SR, HOP, N_FFT)

    # beats from drums + bass
    env = cym / (cym.std() + 1e-9) + bassf / (bassf.std() + 1e-9) + 0.5 * kick / (kick.std() + 1e-9)
    beats = tempo.track_beats(env, bpm, SR, HOP)
    bt = t_frames[beats]
    # refine each beat to the nearest strong onset within 25 ms? keep DP result.
    k0 = int(np.argmin(np.abs(bt - bar1)))
    if shift is not None:
        k0 += shift
    elif B == 4 and swing:
        # Swing: the ride's skip notes fall after beats 2 and 4. Score each beat phase by the cymbal
        # onsets two thirds of the way to the next beat, and crashes (the strongest cymbal hits) on 1.
        ci, cs = _onsets(cym, k=1.2, mind=6, alpha=th['cym'])
        cb = np.interp(t_frames[ci], bt, np.arange(len(bt)), left=-1, right=-1)
        skip = np.zeros(4)
        for x in cb[cb >= 0]:
            fr = x - np.floor(x)
            if 0.5 <= fr <= 0.8:
                skip[int(np.floor(x)) % 4] += 1
        strong = cs > np.quantile(cs, 0.97) if len(cs) else []
        crash = np.zeros(4)
        for x in cb[(cb >= 0) & strong]:
            if abs(x - round(x)) < 0.15:
                crash[int(round(x)) % 4] += 1
        best, score = 0, -1e9
        for sh in (-1, 0, 1, 2):
            ph = (k0 + sh) % 4
            sc = skip[(ph + 1) % 4] + skip[(ph + 3) % 4] - skip[ph] - skip[(ph + 2) % 4]
            sc = sc * 1.0 + 0.5 * (crash[ph] - crash[(ph + 2) % 4]) - 0.01 * abs(sh)
            if sc > score:
                best, score = sh, sc
        log(f"downbeat shift {best} beats (skip by phase {skip.tolist()}, crashes {crash.tolist()})")
        k0 += best
    first = k0 % B
    bt = bt[first:]
    nb = (len(bt) - 1) // B
    bars_t = [bt[i * B] for i in range(nb + 1)]
    bar_offset = (k0 - first) // B  # index of the bar that starts at bar1

    def place(times):
        """Beat index (float) of each time, by the tracked beats."""
        return np.interp(times, bt, np.arange(len(bt)), left=-1, right=-1)

    # instrument onsets
    inst = {}
    for name, e, k, mind, al, gl in [("kick", kick, 2.0, 8, th['kick'], True), ("snare", snare, 2.0, 8, th['snare'], True), ("cym", cym, 1.2, 6, th['cym'], False), ("piano", pianof, 1.5, 8, th['piano'], False), ("bass", bassf, 1.5, 10, th['bass'], False)]:
        idx, s = _onsets(e, k=k, mind=mind, alpha=al, glob=gl)
        tt = t_frames[idx]
        inst[name] = (tt, s)

    # snare hits that are really cymbal bleed: the snare band peak far weaker than the cymbal's at the same frame
    tt, s = inst["snare"]
    mid = (f >= 180) & (f < 1200)
    high = (f >= 3000) & (f < 11000)
    def ratio(t):
        fr = int(round((t * SR - N_FFT / 2) / HOP))
        lo, hi = max(0, fr - 1), fr + 3
        return Sd[lo:hi, mid].sum() / (Sd[lo:hi, high].sum() + 1e-9)
    # The ride alone has a typical mid-to-high ratio; a snare stroke lifts it well above that.
    base = np.median([ratio(t) for t in inst["cym"][0]]) if len(inst["cym"][0]) else 0
    keep = np.array([ratio(t) > th['snare_ratio'] * base for t in tt], bool) if len(tt) else np.array([], bool)
    inst["snare"] = (tt[keep], s[keep])

    # per-bar energies (to find drum solos, horn presence)
    def rms_bar(x):
        out = []
        for i in range(nb):
            s0, s1 = int(bars_t[i] * SR), int(bars_t[i + 1] * SR)
            seg = x[s0:s1]
            out.append(float(np.sqrt(np.mean(seg ** 2)) + 1e-9))
        return np.array(out)

    e_bass = rms_bar(st["bass"])
    e_horn = rms_bar(st["other"]) + rms_bar(st["vocals"]) if horns else np.zeros(nb)
    e_piano = rms_bar(st["piano"])
    e_drums = rms_bar(st["drums"])

    grid = {}
    strength = {}
    for name, (tt, s) in inst.items():
        b = place(tt)
        g = np.zeros((nb, steps), np.int8)
        sv = np.zeros((nb, steps), np.float32)
        for bi, si in zip(b, s):
            if bi < 0:
                continue
            bar = int(bi // B)
            if bar >= nb:
                continue
            pos = int(round((bi - bar * B) * 6)) % steps
            # a hit rounding up to step 0 of the next bar
            if (bi - bar * B) * 6 > steps - 0.5:
                bar += 1
                pos = 0
                if bar >= nb:
                    continue
            g[bar, pos] = 1
            sv[bar, pos] = max(sv[bar, pos], si)
        grid[name] = g
        strength[name] = sv

    times = np.array(bars_t[:-1])
    use = (times >= start) & (times <= end)
    # drum solo / trading bars: bass nearly silent while drums play
    bass_on = e_bass > 0.25 * np.median(e_bass[use])
    play = use & bass_on & (e_drums > 0.2 * np.median(e_drums[use]))
    horn = e_horn > 0.35 * np.median(e_horn[use]) if np.median(e_horn[use]) > 0.02 * np.median(e_piano[use]) else np.zeros(nb, bool)

    out = {"bpm_tracked": float(60 / np.median(np.diff(bt))), "bars": int(nb), "bars_used": int(play.sum()), "bar_offset": bar_offset}
    idx = np.where(play)[0]
    formpos = (np.arange(nb) - bar_offset) % form
    phrase = formpos % 8 if form % 8 == 0 else formpos % 4 + 4 * ((formpos // 4) % 2)

    def count(name, mask=None):
        g = grid[name]
        if mask is not None:
            g = g * mask
        return g.sum(1)

    on_beat = np.zeros(steps, np.int8)
    on_beat[::6] = 1
    off_beat = 1 - on_beat
    # Snare comping: all snare hits except plain backbeats are counted
    sn = count("snare")
    kk_off = count("kick", off_beat)  # kick bombs (off the quarter grid)
    comp = sn  # the kick band of the drum stem carries the bass's leakage: snare only

    def autocorr(x, lag=1):
        x = np.asarray(x, float)
        if len(x) <= lag + 2 or x.std() == 0:
            return float("nan")
        return float(np.corrcoef(x[:-lag], x[lag:])[0, 1])

    # contiguous runs of used bars, for autocorrelations
    def runs(mask):
        r, cur = [], []
        for i in range(nb):
            if mask[i]:
                cur.append(i)
            elif cur:
                r.append(cur)
                cur = []
        if cur:
            r.append(cur)
        return [x for x in r if len(x) >= 8]

    def lagcorr(series, mask, lag=1):
        xs, ys = [], []
        for r in runs(mask):
            v = series[r]
            xs += list(v[:-lag])
            ys += list(v[lag:])
        if len(xs) < 10 or np.std(xs) == 0:
            return float("nan")
        return float(np.corrcoef(xs, ys)[0, 1])

    def jacc(a_, b_):
        u = (a_ | b_).sum()
        return float((a_ & b_).sum() / u) if u else 1.0

    def lagjacc(name, mask, lag):
        g = grid[name].astype(bool)
        vals = [jacc(g[i], g[i + lag]) for i in range(nb - lag) if mask[i] and mask[i + lag]]
        return float(np.mean(vals)) if vals else float("nan")

    d = {}
    d["snare_per_bar"] = float(sn[play].mean())
    d["kick_off_per_bar"] = float(kk_off[play].mean())
    d["comp_zero_bars"] = float((comp[play] == 0).mean())
    d["comp_lag1"] = lagcorr(comp, play, 1)
    d["comp_lag2"] = lagcorr(comp, play, 2)
    d["comp_lag4"] = lagcorr(comp, play, 4)
    # spells: share of busy bars (>= 2 hits) whose neighbour is busy too, vs chance
    busy = comp >= 2
    pb = busy[play].mean()
    nbrs = [busy[i + 1] for i in idx if i + 1 < nb and play[i + 1] and busy[i]]
    d["busy_share"] = float(pb)
    d["busy_after_busy"] = float(np.mean(nbrs)) if nbrs else float("nan")
    d["comp_by_phrase8"] = [float(comp[play & (phrase == p)].mean()) for p in range(8)]
    # fill-like bars: 4+ snare/tom hits in the last two beats
    late = np.zeros(steps, np.int8)
    late[steps - 12:] = 1
    fills = count("snare", late)
    d["fill_by_phrase8"] = [float((fills[play & (phrase == p)] >= 3).mean()) for p in range(8)]
    d["snare_profile"] = [round(float(v), 3) for v in (grid["snare"][play].mean(0))]
    d["kick_profile"] = [round(float(v), 3) for v in (grid["kick"][play].mean(0))]
    d["cym_profile"] = [round(float(v), 3) for v in (grid["cym"][play].mean(0))]
    d["piano_profile"] = [round(float(v), 3) for v in (grid["piano"][play].mean(0))]
    d["bass_profile"] = [round(float(v), 3) for v in (grid["bass"][play].mean(0))]

    # snare with piano: share of snare hits within one step of a piano hit, vs the piano a bar later
    def coincide(shift):
        hit = tot = 0
        for i in idx:
            j = i + shift
            if j >= nb or not play[j]:
                continue
            ps = np.where(grid["piano"][j])[0]
            for s_ in np.where(grid["snare"][i])[0]:
                tot += 1
                hit += bool(len(ps)) and np.min(np.abs(ps - s_)) <= 0
        return hit / tot if tot else float("nan")
    d["snare_with_piano"] = coincide(0)
    d["snare_with_piano_chance"] = float(np.nanmean([coincide(1), coincide(2)]))
    # snare right after a piano hit (1 to 3 steps later): answering
    def answer(shift):
        hit = tot = 0
        for i in idx:
            j = i + shift
            if j >= nb or not play[j]:
                continue
            ps = np.where(grid["piano"][j])[0]
            for s_ in np.where(grid["snare"][i])[0]:
                tot += 1
                hit += bool(len(ps)) and bool(((s_ - ps >= 1) & (s_ - ps <= 3)).any())
        return hit / tot if tot else float("nan")
    d["snare_after_piano"] = answer(0)
    d["snare_after_piano_chance"] = float(np.nanmean([answer(1), answer(2)]))
    # per-bar coupling of densities
    pc = count("piano")
    m = play
    d["corr_piano_drumcomp"] = float(np.corrcoef(pc[m], comp[m])[0, 1]) if pc[m].std() and comp[m].std() else float("nan")

    # ride: bars as binary patterns on the 24 steps
    cg = grid["cym"].astype(bool)
    pats = ["".join("x" if v else "." for v in cg[i]) for i in idx]
    cnt = Counter(pats)
    top = cnt.most_common(3)
    d["ride_top_share"] = float(top[0][1] / len(pats)) if pats else float("nan")
    d["ride_top"] = [(p, c) for p, c in top]
    d["ride_jacc_lag1"] = lagjacc("cym", play, 1)
    d["ride_jacc_lag2"] = lagjacc("cym", play, 2)
    d["ride_jacc_lag4"] = lagjacc("cym", play, 4)
    # where the ride departs from its usual: Jaccard to the track's mean pattern by phrase position
    meanpat = cg[play].mean(0) > 0.5
    d["ride_dev_by_phrase8"] = [float(np.mean([1 - jacc(cg[i], meanpat) for i in idx if phrase[i] == p])) for p in range(8)]

    # piano rhythm: comping bars (horn present, or all bars when there are no horns)
    pm = play & (horn if horn.any() else np.ones(nb, bool))
    # leave out bars where the piano solos: far busier than its median
    pmed = np.median(pc[pm]) if pm.any() else 0
    pm = pm & (pc <= max(6, 2 * pmed))
    d["piano_bars"] = int(pm.sum())
    d["piano_per_bar"] = float(pc[pm].mean())
    d["piano_zero_bars"] = float((pc[pm] == 0).mean())
    d["piano_lag1"] = lagcorr(pc, pm, 1)
    d["piano_lag2"] = lagcorr(pc, pm, 2)
    d["piano_jacc_lag1"] = lagjacc("piano", pm, 1)
    d["piano_jacc_lag2"] = lagjacc("piano", pm, 2)
    d["piano_jacc_lag4"] = lagjacc("piano", pm, 4)
    d["piano_jacc_lag8"] = lagjacc("piano", pm, 8)
    d["piano_by_phrase8"] = [float(pc[pm & (phrase == p)].mean()) for p in range(8)]
    # piano on the and of 4 (step 22 or 23) and on beat 1 of the next bar: anticipations
    g = grid["piano"]
    d["piano_and4"] = float(g[pm][:, 22:24].max(1).mean())
    d["piano_on1"] = float(g[pm][:, 0:2].max(1).mean())
    d["piano_profile_comp"] = [round(float(v), 3) for v in g[pm].mean(0)]
    # repeated cells: share of bars whose piano rhythm (steps, ±1) equals the previous bar's
    def same(a_, b_):
        return a_.sum() > 0 and jacc(a_, b_) >= 0.99
    gb = g.astype(bool)
    d["piano_repeat_prev"] = float(np.mean([same(gb[i], gb[i - 1]) for i in np.where(pm)[0] if i > 0 and pm[i - 1]]))
    d["piano_repeat_2back"] = float(np.mean([same(gb[i], gb[i - 2]) for i in np.where(pm)[0] if i > 1 and pm[i - 2]]))

    out.update(d)
    out["series"] = {"comp": comp.tolist(), "piano": pc.tolist(), "play": play.tolist(), "horn": horn.tolist(), "phrase": phrase.tolist(), "bar_times": [float(x) for x in times]}
    out["grid"] = {k: v.tolist() for k, v in grid.items()}
    return out


def report(out):
    """The metrics as text, without the per-bar series, grids and profiles."""
    lines = []
    show = {k: v for k, v in out.items() if k not in ("series", "grid") and not k.endswith("_profile") and k != "piano_profile_comp"}
    for k, v in show.items():
        if isinstance(v, float):
            v = round(v, 3)
        elif isinstance(v, list) and v and isinstance(v[0], float):
            v = [round(x, 2) for x in v]
        lines.append(f"{k}: {v}")
    return "\n".join(lines)


def read_stems(folder, names=("drums", "bass", "piano", "other", "vocals")):
    """The stems in a folder as {name: samples}, from <name>.wav or the one *_<name>.wav (`audio.stem_path`); drums,
    bass and piano must be there."""
    out = {}
    for name in names:
        try:
            path = audio.stem_path(folder, name)
        except InputError:
            if name in ("drums", "bass", "piano"):
                raise
            continue
        out[name] = audio.decode(path, SR)
    return out


def add_arguments(p):
    p.add_argument("stems", help="folder with drums.wav, bass.wav, piano.wav or one *_drums.wav, *_bass.wav, *_piano.wav (and other.wav, vocals.wav)")
    p.add_argument("--bpm", type=float, required=True, help="tempo, to seed the beat tracker")
    p.add_argument("--bar1", type=float, required=True, help="time of bar 1 in seconds")
    p.add_argument("--start", type=float, default=0.0, help="seconds to skip at the start")
    p.add_argument("--end", type=float, default=1e9, help="seconds to stop at")
    p.add_argument("--beats", type=int, default=4, help="beats per bar (default 4)")
    p.add_argument("--shift", type=int, default=None, help="beats to move bar 1 by (else found from the ride in swing)")
    p.add_argument("--straight", dest="swing", action="store_false", help="don't look for swing to place beat 1")
    p.add_argument("--form", type=int, default=32, help="bars in the form (default 32)")
    for name, value in THRESHOLDS.items():
        p.add_argument(f"--{name.replace('_', '-')}", type=float, default=value, dest=name,
                       help=f"onset threshold for the {name.replace('_', ' ')} (default {value})")
    p.add_argument("-o", "--out", help="write the results as JSON here")


def run(args):
    out = measure(read_stems(args.stems), args.bpm, args.bar1, args.start, args.end, args.beats, args.shift,
                  args.swing, args.form, {k: getattr(args, k) for k in THRESHOLDS})
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(finite(out), fh)
    print(report(out))
    if args.out:
        print(f"wrote {args.out}")
