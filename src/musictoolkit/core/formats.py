"""The JSON files the tools pass between them.

Notes (a note model's output, a line):  [{"t": onset s, "e": end s, "p": MIDI pitch, "a" or "v": strength}, ...]
  A line adds "b" (onset beat) and "be" (end beat) on its section's beat grid.
Attacks:  [{"t": s, "b": beat, "env": strength, "pitches": [[MIDI, rise], ...]}, ...], strongest pitch first.
Beat grids: see `musictoolkit.core.grid`.
"""

import json


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(obj, path, compact=False):
    """Write JSON; compact=True leaves out the spaces after separators (smaller files for long note lists)."""
    with open(path, "w") as f:
        json.dump(obj, f, separators=(",", ":") if compact else None)


def read_notes(path):
    """A notes file, sorted by onset then pitch."""
    return sorted(read_json(path), key=lambda n: (n["t"], n["p"]))
