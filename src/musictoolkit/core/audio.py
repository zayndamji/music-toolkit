"""Reading audio files into numpy arrays.

`decode` runs ffmpeg and returns float32 samples exactly as ffmpeg resamples them; it needs only numpy and an ffmpeg
on the PATH. `load` reads through librosa instead (its resampler), for tools whose numbers were measured that way.
"""

import os
import subprocess

import numpy as np

from ..errors import InputError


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


def stem_path(folder, name):
    """A stem in a folder: <name>.wav, else the one <anything>_<name>.wav (as `isolate-piano` names them; not a
    _stem_<name> or _no_<name> file). InputError when there is none, or more than one."""
    plain = os.path.join(folder, f"{name}.wav")
    if os.path.exists(plain):
        return plain
    found = sorted(f for f in (os.listdir(folder) if os.path.isdir(folder) else [])
                   if f.endswith(f"_{name}.wav") and not f.endswith((f"_stem_{name}.wav", f"_no_{name}.wav")))
    if len(found) == 1:
        return os.path.join(folder, found[0])
    if found:
        raise InputError(f"more than one *_{name}.wav in {folder} ({', '.join(found)}): name the one to use {name}.wav")
    raise InputError(f"no {name}.wav or *_{name}.wav in {folder}")


def load(path, sr, mono=True, offset=0.0, duration=None):
    """Samples through librosa.load (soxr resampling), as float32. Needs the `analysis` extra."""
    import librosa

    y, _ = librosa.load(str(path), sr=sr, mono=mono, offset=offset, duration=duration)
    return y
