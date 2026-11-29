"""Note transcription with basic-pitch (Spotify, Bittner et al. 2022) on its ONNX model: onsets, ends, pitches and
amplitudes, 60 Hz to 2.1 kHz (it hears nothing above about C7).

  musictoolkit basic-pitch-notes piano-solo.wav --t0 134 -o notes.json

Times are in the recording's time (the cut's times plus --t0). Needs the `transcribe` extra and basic-pitch
(README, Install).
"""

import json

COMMAND = "basic-pitch-notes"
HELP = "Transcribe a stem's notes with Spotify's basic-pitch model"


def add_arguments(p):
    p.add_argument("wav", help="the stem (or a cut of it)")
    p.add_argument("-o", "--out", default="notes.json", help="notes file to write (default notes.json)")
    p.add_argument("--t0", type=float, default=0.0, help="seconds to add to every time: where the cut starts in the recording")


def run(args):
    from basic_pitch.inference import predict, Model
    from basic_pitch import ICASSP_2022_MODEL_PATH
    import pathlib
    onnx = pathlib.Path(ICASSP_2022_MODEL_PATH).with_suffix(".onnx") if not str(ICASSP_2022_MODEL_PATH).endswith(".onnx") else ICASSP_2022_MODEL_PATH
    model = Model(str(pathlib.Path(ICASSP_2022_MODEL_PATH).parent / "nmp.onnx"))
    _, midi, notes = predict(args.wav, model, onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=50, minimum_frequency=60, maximum_frequency=2100, melodia_trick=True, multiple_pitch_bends=False)
    offset = args.t0
    out = [{"t": round(s + offset, 4), "e": round(e + offset, 4), "p": int(p), "a": round(float(a), 3)} for s, e, p, a, *_ in notes]
    out.sort(key=lambda n: (n["t"], n["p"]))
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(len(out), "notes")
    print(f"wrote {args.out}")
