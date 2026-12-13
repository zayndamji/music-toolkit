"""The JSON files the tools pass between them.

Notes (a note model's output, a line):  [{"t": onset s, "e": end s, "p": MIDI pitch, "a" or "v": strength}, ...]
  A line adds "b" (onset beat) and "be" (end beat) on its section's beat grid.
Attacks:  [{"t": s, "b": beat, "env": strength, "pitches": [[MIDI, rise], ...]}, ...], strongest pitch first.
Beat grids: see `musictoolkit.core.grid`.
"""

import json
import math


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(obj, path, compact=False):
    """Write JSON; compact=True leaves out the spaces after separators (smaller files for long note lists)."""
    with open(path, "w") as f:
        json.dump(obj, f, separators=(",", ":") if compact else None)


def finite(obj):
    """obj with every NaN or infinite float (nested in dicts, lists and tuples) as None, so JSON gets null, not NaN."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    return obj


def read_notes(path):
    """A notes file, sorted by onset then pitch."""
    return sorted(read_json(path), key=lambda n: (n["t"], n["p"]))


# The record's parts a performance can hold besides the soloist's notes, in score order: each one's staff on the lead
# sheet (`part-staves`). "staves" lists (clef, lowest pitch on that staff) top to bottom; "octave": written that many
# octaves above the sound; "unpitched": a drum kit. Adding a part is an entry here and the step that writes its notes.
RECORD_PARTS = {
    "piano": {"name": "Piano", "abbreviation": "Pno.", "staves": [("G2", 60), ("F4", 0)], "octave": 0},
    "guitar": {"name": "Guitar", "abbreviation": "Gtr.", "staves": [("G2", 0)], "octave": 1},
    "bass": {"name": "Bass", "abbreviation": "Bs.", "staves": [("F4", 0)], "octave": 1},
    "drums": {"name": "Drums", "abbreviation": "Dr.", "staves": [("percussion", 0)], "octave": 0, "unpitched": True},
}
