"""Piano transcription (ByteDance, Kong et al. 2021) of a piano stem: every note with its onset, end, pitch and
velocity. The weights are loaded weights-only.

  musictoolkit piano-notes piano-solo.wav --t0 134 -o notes-pt.json

Writes the notes (times in the recording's time: the cut's times plus --t0) and the model's MIDI file next to them.
Needs the `transcribe` extra, piano_transcription_inference and the weights (README, Install).
"""

import json
import os

from ..errors import InputError

DEFAULT_WEIGHTS = os.path.join(os.path.expanduser("~"), ".cache", "musictoolkit", "piano.pth")

COMMAND = "piano-notes"
HELP = "Transcribe a piano stem's notes with the ByteDance piano model"


def add_arguments(p):
    p.add_argument("wav", help="the piano stem (or a cut of it)")
    p.add_argument("-o", "--out", default="notes-pt.json", help="notes file to write (default notes-pt.json); OUT.mid is written too")
    p.add_argument("--t0", type=float, default=0.0, help="seconds to add to every time: where the cut starts in the recording")
    p.add_argument("--weights", default=DEFAULT_WEIGHTS, help=f"the model's weights (default {DEFAULT_WEIGHTS})")


def run(args):
    import librosa
    from piano_transcription_inference import PianoTranscription, sample_rate
    wav, weights, out_path, offset = args.wav, args.weights, args.out, args.t0
    if not os.path.exists(weights):
        raise InputError(f"no piano model weights at {weights}; download them (README, Install) or pass --weights")
    audio, _ = librosa.load(wav, sr=sample_rate, mono=True)
    t = PianoTranscription(device="cpu", checkpoint_path=weights)
    res = t.transcribe(audio, out_path + ".mid")
    out = [{"t": round(float(e["onset_time"]) + offset, 4), "e": round(float(e["offset_time"]) + offset, 4), "p": int(e["midi_note"]), "a": round(float(e["velocity"]) / 127, 3)} for e in res["est_note_events"]]
    out.sort(key=lambda n: (n["t"], n["p"]))
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(len(out), "notes")
    print(f"wrote {out_path}")
