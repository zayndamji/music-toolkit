"""Magnitude spectra and band envelopes, in plain numpy."""

import numpy as np

from ..errors import InputError

CHUNK = 4096        # frames transformed at a time (a multiple of 8, so the FFT batches rows as it would all at once)


def stft_magnitude(x, sr, n_fft, hop, window_dtype=None, dtype=None):
    """Magnitude spectrum of every full frame of `x`: (S, freqs), S shaped (frames, n_fft // 2 + 1).

    Frames start every `hop` samples with no padding, so frame i covers samples i * hop to i * hop + n_fft and its
    centre is at (i * hop + n_fft / 2) / sr seconds. The window is a Hann window (`np.hanning`); `window_dtype`
    float32 keeps the whole transform in float32. `dtype` casts the result. Frames are transformed CHUNK at a time,
    so a long track never holds every windowed frame at once.
    """
    if len(x) < n_fft:
        raise InputError(f"audio of {len(x)} samples is shorter than one {n_fft}-sample frame")
    win = np.hanning(n_fft)
    if window_dtype is not None:
        win = win.astype(window_dtype)
    view = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    S = None
    for i in range(0, len(view), CHUNK):
        part = np.abs(np.fft.rfft(view[i:i + CHUNK] * win, axis=1))
        if dtype is not None:
            part = part.astype(dtype)
        if S is None:
            S = np.empty((len(view), part.shape[1]), part.dtype)
        S[i:i + CHUNK] = part
    return S, np.fft.rfftfreq(n_fft, 1 / sr)


def frame_times(n_frames, sr, hop, n_fft=0):
    """Times (seconds) of frames from `stft_magnitude`: their starts, or their centres when `n_fft` is given."""
    return (np.arange(n_frames) * hop + n_fft / 2) / sr


def band_flux(S, freqs, lo, hi, gain=10.0):
    """Onset envelope of one frequency band: the rise of log(1 + gain * band energy) from frame to frame, negative
    changes set to 0. S is (frames, bins) from `stft_magnitude`; the band is lo <= f < hi Hz."""
    e = np.log1p(gain * S[:, (freqs >= lo) & (freqs < hi)].sum(1))
    return np.maximum(0, np.diff(e, prepend=e[0]))
