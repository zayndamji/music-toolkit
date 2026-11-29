"""Picking peaks (onsets) out of an envelope: local maxima over a threshold, spaced apart, refined between frames."""

import numpy as np


def local_maxima(env, threshold):
    """Indices of frames higher than both neighbours (a plateau counts once, at its last frame) and above
    `threshold`, a number or an array as long as `env`. The first and last frames never count."""
    thr = threshold[1:-1] if np.ndim(threshold) else threshold
    mid = env[1:-1]
    return np.where((mid > thr) & (mid >= env[:-2]) & (mid > env[2:]))[0] + 1


def mean_std_peaks(env, k=1.0):
    """Local maxima above the envelope's mean plus k standard deviations."""
    return local_maxima(env, env.mean() + k * env.std())


def strongest_apart(env, idx, min_distance):
    """The peaks of `idx` kept strongest first, each one dropped when a kept peak lies less than `min_distance`
    frames from it; returned in time order."""
    keep = []
    taken = np.zeros(len(env), bool)
    for j in idx[np.argsort(-env[idx])]:
        if not taken[max(0, j - min_distance + 1):j + min_distance].any():
            keep.append(j)
            taken[j] = True
    return np.array(sorted(keep), dtype=int)


def merge_close(env, idx, min_distance):
    """The peaks of `idx` in time order, where one closer than `min_distance` frames to the last kept peak replaces
    it when it is higher and is dropped otherwise."""
    keep = []
    last = -10**9
    for j in idx:
        if j - last >= min_distance:
            keep.append(j)
            last = j
        elif env[j] > env[keep[-1]]:
            keep[-1] = j
            last = j
    return np.array(keep, dtype=int)


def parabolic(env, idx):
    """(positions, heights): each peak's position refined between frames by a parabola through it and its two
    neighbours (moved at most half a frame), and its frame's height."""
    a, b, c = env[idx - 1], env[idx], env[idx + 1]
    den = a - 2 * b + c
    ok = np.abs(den) > 1e-9
    d = np.where(ok, 0.5 * (a - c) / np.where(ok, den, 1), 0)
    return idx + np.clip(d, -0.5, 0.5), b


def running(x, width, fn, step=None):
    """A running statistic over `width` frames centred on each frame (edges padded with the end values), computed
    once per block of `step` frames (default width // 8) and held over the block: fast for long envelopes.
    `fn` takes a 1-D window and returns a number (np.median, or lambda w: np.quantile(w, 0.9))."""
    pad = width // 2
    xp = np.pad(x, pad, mode="edge")
    out = np.empty_like(x)
    step = step or max(1, width // 8)
    for i in range(0, len(x), step):
        out[i:i + step] = fn(xp[i:i + width])
    return out
