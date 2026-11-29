"""A section's evidence folder: the files a transcription is built from, by fixed names.

One folder per section of a recording (a solo, a head), holding what the tools measured in it:
  piano-solo.wav   the piano stem cut at the section's start (T0 seconds into the recording)
  notes-pt.json    the piano model's notes; notes.json basic-pitch's; notes-bass.json the piano model on the bass stem
  beats.json       the section's beat grid (`musictoolkit.core.grid`)
  attacks.json     attacks in the stem with the pitches struck (`attacks`); levels.npz per-semitone levels
  rh.json, rh-pt.json, rh-merged.json, rh-filled.json   the right-hand line as it is built
  bass-f0.npz, bass-line.json, drum-hits.json            the record's bass and drums
Times in every file are seconds in the recording's time; beats count from the section's bar 1 downbeat.
Tools that work on one section take its folder as -e/--evidence (default: the current folder).
"""

import json
import os

from .grid import BeatGrid


class Evidence:
    def __init__(self, folder="."):
        self.folder = folder

    def path(self, name):
        return os.path.join(self.folder, name)

    def exists(self, name):
        return os.path.exists(self.path(name))

    def read(self, name):
        with open(self.path(name)) as f:
            return json.load(f)

    def write(self, name, obj, **kw):
        with open(self.path(name), "w") as f:
            json.dump(obj, f, **kw)

    def grid(self, after=True):
        return BeatGrid.read(self.path("beats.json"), after)


def add_evidence_argument(p):
    p.add_argument("-e", "--evidence", default=".", help="the section's evidence folder (default: the current folder)")
