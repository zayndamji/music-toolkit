"""Notes from any note model's MIDI file, as the toolkit's notes file, so a model run outside the toolkit (FiloBass,
Transkun, a guitar model) can join a section's evidence.

  musictoolkit midi-to-notes MODEL.mid -o notes.json [--t0 0] [--low E1] [--high C8]

Times in the file plus --t0 (where the audio the model heard starts in the recording); "a" is the MIDI velocity / 127.
--low and --high keep only that range. Needs pretty_midi (installed with basic-pitch, the `transcribe` extra).
"""

import json

from ..core.pitch import midi as midi_of_name

COMMAND = "midi-to-notes"
HELP = "Read a note model's MIDI file into the toolkit's notes file"


def add_arguments(p):
    p.add_argument("midi", help="the model's MIDI file")
    p.add_argument("-o", "--out", required=True, help="notes file to write")
    p.add_argument("--t0", type=float, default=0.0, help="seconds to add to every time: where the audio starts in the recording")
    p.add_argument("--low", default="A0", help="the lowest pitch to keep (default A0)")
    p.add_argument("--high", default="C8", help="the highest pitch to keep (default C8)")


def run(args):
    import pretty_midi
    lo, hi = midi_of_name(args.low), midi_of_name(args.high)
    m = pretty_midi.PrettyMIDI(args.midi)
    out = [{"t": round(n.start + args.t0, 4), "e": round(n.end + args.t0, 4), "p": int(n.pitch), "a": round(n.velocity / 127, 3)}
           for inst in m.instruments if not inst.is_drum for n in inst.notes if lo <= n.pitch <= hi]
    out.sort(key=lambda n: (n["t"], n["p"]))
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"{len(out)} notes from {args.midi}")
    print(f"wrote {args.out}")
