"""The musictoolkit command: one subcommand per tool.

  musictoolkit --version
  musictoolkit <command> --help

Conventions every command follows:
- Inputs are positional arguments; the output is -o/--out, defaulting to a name next to the input.
- Settings are long flags named for what they set, each with a default; nothing is read from the environment.
- A command prints one line per file it writes. A problem with the input (InputError, a missing file, a failed
  ffmpeg run) stops it with a one-line message (exit 1).

A command lives in its module as COMMAND (its name), HELP (one line), add_arguments(parser) and run(args). Modules
that need heavy libraries (torch, librosa) import them inside run, so --help stays fast. List the module in
COMMAND_MODULES to add it.
"""

import argparse
import importlib
import subprocess
import sys

from . import __version__
from .errors import InputError

COMMAND_MODULES = (
    "musictoolkit.analysis.profile",
    "musictoolkit.analysis.stems",
    "musictoolkit.analysis.timeline",
    "musictoolkit.harmony.key",
    "musictoolkit.notation.chord_tones",
    "musictoolkit.notation.left_hand",
    "musictoolkit.notation.melody_text",
    "musictoolkit.notation.part_staves",
    "musictoolkit.notation.quantize",
    "musictoolkit.notes.attacks",
    "musictoolkit.notes.bp_model",
    "musictoolkit.notes.hands",
    "musictoolkit.notes.horn_line",
    "musictoolkit.notes.line_pitch",
    "musictoolkit.notes.merge",
    "musictoolkit.notes.midi_notes",
    "musictoolkit.notes.piano_model",
    "musictoolkit.notes.rescue",
    "musictoolkit.parts.balance",
    "musictoolkit.parts.bass_line",
    "musictoolkit.parts.bass_pitch",
    "musictoolkit.parts.comp_part",
    "musictoolkit.parts.drum_hits",
    "musictoolkit.parts.perform",
    "musictoolkit.parts.perform_line",
    "musictoolkit.review.compare",
    "musictoolkit.review.cover",
    "musictoolkit.review.evidence",
    "musictoolkit.review.fix",
    "musictoolkit.review.report",
    "musictoolkit.review.review",
    "musictoolkit.review.show",
    "musictoolkit.rhythm.beats",
    "musictoolkit.rhythm.downbeat",
    "musictoolkit.rhythm.ending",
    "musictoolkit.rhythm.head_beats",
    "musictoolkit.rhythm.head_grid",
    "musictoolkit.rhythm.regrid",
    "musictoolkit.rhythm.rubato",
    "musictoolkit.separate.isolate",
    "musictoolkit.transcription.build",
)


def commands():
    """{name: module} of every command."""
    out = {}
    for name in COMMAND_MODULES:
        mod = importlib.import_module(name)
        out[mod.COMMAND] = mod
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="musictoolkit", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"musictoolkit {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for name, mod in sorted(commands().items()):
        doc = (mod.__doc__ or "").strip()
        p = sub.add_parser(name, help=mod.HELP, description=doc or mod.HELP,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
        mod.add_arguments(p)
        p.set_defaults(run=mod.run)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "run", None):
        parser.print_help()
        return 0
    try:
        return args.run(args) or 0
    except InputError as e:
        message = str(e)
    except FileNotFoundError as e:
        message = f"{e.filename}: {e.strerror or 'not found'}" if e.filename else str(e)
    except subprocess.CalledProcessError as e:
        message = f"{e.cmd[0] if isinstance(e.cmd, (list, tuple)) else e.cmd} failed (exit {e.returncode})"
        err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        lines = [l.strip() for l in err.splitlines() if l.strip()]
        if lines:
            message += ": " + lines[-1]
    print(f"musictoolkit {args.command}: {message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
