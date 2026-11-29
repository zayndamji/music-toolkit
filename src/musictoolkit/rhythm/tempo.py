"""Tempo from an onset envelope, and a dynamic-programming beat tracker."""

import numpy as np


def autocorr_tempo(flux, fps, lo=60, hi=240, fold=(90, 200)):
    """Tempo (BPM) at the strongest autocorrelation lag of an onset envelope between `lo` and `hi` BPM, doubled or
    halved into the `fold` range. Uses 10 s to 130 s of a track longer than 140 s (past the count-in)."""
    seg = flux[int(10 * fps):int(130 * fps)] if len(flux) > 140 * fps else flux
    seg = seg - seg.mean()
    ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
    lags = np.arange(len(ac)) / fps
    ok = (lags > 60 / hi) & (lags < 60 / lo)
    best = lags[ok][np.argmax(ac[ok])]
    bpm = 60 / best
    while bpm < fold[0]:
        bpm *= 2
    while bpm > fold[1]:
        bpm /= 2
    return bpm


def refine_tempo(flux, fps, bpm, span=0.02, step=0.01, phases=24):
    """The tempo within +-span of `bpm`, in steps of `step` BPM, whose beat grid (at the best of `phases` phases)
    lines up best with the onsets over the whole envelope. A tempo off by a fraction of a BPM drifts a beat over a few
    minutes and flattens anything measured on the grid."""
    best, score = bpm, -1.0
    n = len(flux)
    for cand in np.arange(bpm * (1 - span), bpm * (1 + span), step):
        beat = 60 / cand * fps
        k = np.arange(int(n / beat) - 1) * beat
        for ph in np.linspace(0, beat, phases, endpoint=False):
            v = flux[(k + ph).astype(int)].sum()
            if v > score:
                best, score = cand, v
    return float(best)


def track_beats(env, bpm, sr, hop, tightness=100.0):
    """Beat frames of an onset envelope (one value per hop of `hop` samples at `sr` Hz): Ellis's dynamic-programming
    tracker seeded with `bpm`. Each beat follows the previous one by half to twice the beat period, penalized by
    tightness times the squared log of its ratio to the period."""
    period = 60.0 / bpm * sr / hop
    env = env / (env.std() + 1e-9)
    n = len(env)
    score = env.copy()
    back = np.full(n, -1)
    lo, hi = int(round(period / 2)), int(round(period * 2))
    taus = np.arange(lo, hi + 1)
    pen = -tightness * np.log(taus / period) ** 2
    for t in range(hi, n):
        cand = score[t - taus] + pen
        k = np.argmax(cand)
        score[t] = env[t] + cand[k]
        back[t] = t - taus[k]
    t = n - hi + np.argmax(score[n - hi:])      # the best end in the last period
    beats = [t]
    while back[t] >= 0:
        t = back[t]
        beats.append(t)
    return np.array(beats[::-1])
