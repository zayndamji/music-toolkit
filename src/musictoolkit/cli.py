"""The musictoolkit command: one subcommand per tool.

  musictoolkit --version
  musictoolkit <command> --help

Conventions every command follows:
- Inputs are positional arguments; the output is -o/--out, defaulting to a name next to the input.
- Settings are long flags named for what they set, each with a default; nothing is read from the environment.
- A command prints one line per file it writes. A problem with the input stops it with a one-line message (exit 1).

A command lives in its module as COMMAND (its name), HELP (one line), add_arguments(parser) and run(args). Modules
that need heavy libraries (torch, librosa) import them inside run, so --help stays fast. List the module in
COMMAND_MODULES to add it.
"""

import argparse
import importlib
import sys

from . import __version__
from .errors import InputError

COMMAND_MODULES = (
    "musictoolkit.analysis.profile",
    "musictoolkit.analysis.stems",
    "musictoolkit.analysis.timeline",
    "musictoolkit.notation.melody_text",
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
        print(f"musictoolkit {args.command}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
