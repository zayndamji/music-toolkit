"""Isolate the piano from an audio file with Demucs, fully local; optionally the bass and drums too.

  musictoolkit isolate-piano record.mp3
  musictoolkit isolate-piano song.wav --out output --format wav --keep-rest
  musictoolkit isolate-piano trio.mp3 --model htdemucs_ft --rhythm roformer --format wav

Writes <out>/<name>_piano.<fmt>; with --keep-rest <name>_no_piano.<fmt>; with --rhythm <name>_bass.<fmt> and
<name>_drums.<fmt>; with --keep-stems <name>_stem_<drums|bass|...>.<fmt>, the main model's raw stems. With --format
wav the folder serves `beats`, `downbeat`, `head-beats` and `analyze-stems` as it is (one record per folder).
First run downloads the models (Demucs to ~/.cache/torch; BS-Roformer-SW, 667 MB, to --models,
~/.cache/musictoolkit/models by default). Needs the `separate` extra (and `roformer` for --rhythm roformer).

Models (--model):
- htdemucs_6s (default): a dedicated piano stem. It sometimes files whole piano passages under "other" or "guitar",
  heard as the piano muting; the dropout repair (on by default) fades those stems back in wherever they are louder
  than the piano (0.4 s smoothing). --no-repair turns it off, e.g. for songs with a real guitar or synth part. It can
  also file an acoustic bass under "guitar" (on one trio record the bass stem was near silent for bars on
  end), and the repair then moves the bass into the piano: use htdemucs_ft for a piano trio.
- htdemucs_ft: the fine-tuned four-stem model (vocals, drums, bass, other); the piano is its "other" stem, so it suits
  records whose only instruments are piano, bass and drums. On that trio it left well under half of htdemucs_6s's bass
  in the piano (notes under E2: 29 against 75 in 92 s of solo) and kept the left hand. No repair.

Rhythm stems (--rhythm), for beat tracking and bass-root tests:
- demucs: the main model's bass and drums.
- roformer: BS-Roformer-SW (six stems, through audio-separator). Its bass was the cleanest measured (within about
  1 dB of the record's low end throughout, where both Demucs models lost bass) but its piano drops some left-hand
  voicing notes, so only its bass and drums are kept. About 5 minutes per 140 s of audio on CPU. Its weights have no
  clear license (local use only, never committed or shipped).
"""

import glob
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from ..errors import InputError

COMMAND = "isolate-piano"
HELP = "Isolate the piano from a recording with Demucs (and the bass and drums), fully local"

CONFUSED_WITH_PIANO = ("other", "guitar")   # htdemucs_6s stems that sometimes hold the piano
FRAME_S = 0.1                  # envelope resolution for the repair
SOFT_DB = 6.0                  # piano leads by >= this -> nothing mixed in
SMOOTH_S = 0.4                 # crossfade length for the repair gain
ROFORMER = "BS-Roformer-SW.ckpt"
DEFAULT_MODELS = Path.home() / ".cache" / "musictoolkit" / "models"


def envelope_db(x, hop: int) -> np.ndarray:
    mono = x.mean(0).numpy()
    n = len(mono) // hop
    frames = mono[: n * hop].reshape(n, hop)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-6)


def repair_gain(piano, cand, sr: int):
    """Per-sample gain (0..1) for how much of `cand` to add back into the piano, and the share of frames over 0.5."""
    import torch
    hop = int(FRAME_S * sr)
    diff = envelope_db(cand, hop) - envelope_db(piano, hop)
    w = np.clip((diff + SOFT_DB) / SOFT_DB, 0.0, 1.0)
    k = max(1, int(SMOOTH_S / FRAME_S))
    w = np.convolve(np.pad(w, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    t = np.arange(piano.shape[-1])
    gain = np.interp(t, (np.arange(len(w)) + 0.5) * hop, w)
    return torch.from_numpy(gain).to(piano.dtype), float((w > 0.5).mean())


def roformer_rhythm(src: Path, sr: int, length: int, models: Path) -> dict:
    """Bass and drums from BS-Roformer-SW, as tensors (channels, samples) at the Demucs sample rate and length."""
    import soundfile as sf
    import torch
    from audio_separator.separator import Separator
    with tempfile.TemporaryDirectory() as tmp:
        sep = Separator(model_file_dir=str(models), output_dir=tmp, output_format="WAV", sample_rate=sr)
        sep.load_model(ROFORMER)
        sep.separate(str(src))
        out = {}
        for stem in ("bass", "drums"):
            found = glob.glob(os.path.join(tmp, f"*({stem})*.wav"))
            if not found:
                raise InputError(f"{ROFORMER} wrote no {stem} stem for {src}")
            path = found[0]
            x, fs = sf.read(path, always_2d=True, dtype="float32")
            if fs != sr:
                raise InputError(f"{ROFORMER}'s {stem} stem is at {fs} Hz, not the {sr} Hz asked for")
            x = torch.from_numpy(x.T.copy())
            x = x[:, :length] if x.shape[1] >= length else torch.nn.functional.pad(x, (0, length - x.shape[1]))
            out[stem] = x
        return out


def add_arguments(p):
    p.add_argument("inputs", nargs="+", type=Path, help="audio/video files to process")
    p.add_argument("--out", type=Path, default=Path("output"), help="output folder (default: output)")
    p.add_argument("--format", choices=["mp3", "wav", "flac"], default="mp3")
    p.add_argument("--mp3-bitrate", type=int, default=320)
    p.add_argument("--model", choices=["htdemucs_6s", "htdemucs_ft"], default="htdemucs_6s",
                    help="htdemucs_6s: its piano stem (default); htdemucs_ft: its 'other' stem, for a piano trio")
    p.add_argument("--shifts", type=int, default=2,
                    help="random-shift passes averaged together; higher = cleaner but slower (default 2)")
    p.add_argument("--no-repair", action="store_true", help="don't restore piano passages htdemucs_6s mislabels")
    p.add_argument("--keep-rest", action="store_true", help="also save everything except the piano")
    p.add_argument("--rhythm", choices=["none", "demucs", "roformer"], default="none",
                    help="also save <name>_bass and <name>_drums: from the main model, or from BS-Roformer-SW")
    p.add_argument("--keep-stems", action="store_true",
                    help="also save every raw stem of the main model as <name>_stem_<stem>")
    p.add_argument("--models", type=Path, default=DEFAULT_MODELS, help=f"where BS-Roformer-SW's weights go (default {DEFAULT_MODELS})")
    # Apple's MPS backend hits an unsupported conv1d size in htdemucs, so CPU is the default there.
    p.add_argument("--device", help="torch device (default cuda when available, else cpu)")


def run(args):
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    import demucs.api

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    sep = demucs.api.Separator(model=args.model, device=device, shifts=args.shifts, progress=True)
    sr = sep.samplerate

    for src in args.inputs:
        if not src.is_file():
            print(f"skip: {src} not found", file=sys.stderr)
            continue
        print(f"\n==> {src.name}: {args.model} on {device}")
        _, stems = sep.separate_audio_file(src)
        stems = {k: v.cpu() for k, v in stems.items()}

        if args.model == "htdemucs_ft":
            piano = stems["other"]
        else:
            piano = stems["piano"]
            if not args.no_repair:
                cand = sum(stems[k] for k in CONFUSED_WITH_PIANO)
                gain, frac = repair_gain(piano, cand, sr)
                piano = piano + gain * cand
                print(f"repair: restored mislabelled piano on {frac * 100:.0f}% of the track")
        rest = sum(stems.values()) - piano

        outputs = {"piano": piano}
        if args.keep_rest:
            outputs["no_piano"] = rest
        if args.rhythm == "demucs":
            outputs.update(bass=stems["bass"], drums=stems["drums"])
        elif args.rhythm == "roformer":
            print(f"rhythm: {ROFORMER}")
            outputs.update(roformer_rhythm(src, sr, piano.shape[-1], args.models))
        if args.keep_stems:
            outputs.update({f"stem_{k}": v for k, v in stems.items()})
        for name, wav in outputs.items():
            dest = args.out / f"{src.stem}_{name}.{args.format}"
            demucs.api.save_audio(wav, dest, samplerate=sr, bitrate=args.mp3_bitrate,
                                  bits_per_sample=24 if args.format != "mp3" else 16)
            print(f"saved {dest}")
