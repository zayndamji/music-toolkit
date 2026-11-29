"""Beat grids: when each beat of a section falls in a recording, and mapping between times and beats.

A beat grid file (beats.json) holds three lists of times in seconds:
  {"pickup": [...], "beats": [...], "after": [...]}
"beats" are the section's own beats from its first downbeat on, "pickup" the beats before it (the pickup bar),
"after" a few beats past its end. Beat 0 is the first time in "beats"; pickup beats count negative.
"""

import json

import numpy as np


class BeatGrid:
    def __init__(self, times, offset=0):
        """`times`: every beat's time in seconds, in order; `offset`: how many of them come before beat 0."""
        self.times = np.asarray(times, dtype=float)
        self.offset = int(offset)
        self._idx = np.arange(len(self.times))

    @classmethod
    def from_dict(cls, grid, after=True):
        """A grid from a beats.json dict; after=False leaves out the "after" beats."""
        times = list(grid.get("pickup", [])) + list(grid["beats"]) + (list(grid.get("after", [])) if after else [])
        return cls(times, len(grid.get("pickup", [])))

    @classmethod
    def read(cls, path, after=True):
        with open(path) as f:
            return cls.from_dict(json.load(f), after)

    def beat_of(self, t):
        """Beat position (real) of time t, interpolated between beats; clamped to the grid's ends."""
        return float(np.interp(t, self.times, self._idx) - self.offset)

    def beats_of(self, ts):
        """`beat_of` for an array of times."""
        return np.interp(ts, self.times, self._idx) - self.offset

    def time_of(self, b):
        """Time of beat position b (real), interpolated between beats; clamped to the grid's ends."""
        return float(np.interp(b + self.offset, self._idx, self.times))

    def __len__(self):
        return len(self.times)
