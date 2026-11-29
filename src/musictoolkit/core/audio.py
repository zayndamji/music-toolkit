"""Reading audio files into numpy arrays.

`decode` runs ffmpeg and returns float32 samples exactly as ffmpeg resamples them; it needs only numpy and an ffmpeg
on the PATH. `load` reads through librosa instead (its resampler), for tools whose numbers were measured that way.
"""

import subprocess

import numpy as np


def decode(path, sr, channels=1, start=None, duration=None):
    """Samples of an audio or video file at `sr` Hz, as float32.

    channels=1 gives a 1-D array; more gives shape (channels, samples). `start` and `duration` (seconds) seek before
    decoding, so only that span is read.
    """
    cmd = ["ffmpeg", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", str(start)]
    if duration is not None:
        cmd += ["-t", str(duration)]
    cmd += ["-i", str(path), "-ac", str(channels), "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    x = np.frombuffer(raw, dtype=np.float32)
    return x if channels == 1 else x.reshape(-1, channels).T


def load(path, sr, mono=True, offset=0.0, duration=None):
    """Samples through librosa.load (soxr resampling), as float32. Needs the `analysis` extra."""
    import librosa

    y, _ = librosa.load(str(path), sr=sr, mono=mono, offset=offset, duration=duration)
    return y
