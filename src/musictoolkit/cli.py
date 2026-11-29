"""The musictoolkit command: one subcommand per tool.

  musictoolkit --version
  musictoolkit <command> --help

Each module adds its commands to COMMANDS as it moves in: name -> (one-line help, function that takes the
subparser and fills its arguments, function that runs the parsed arguments).
"""

import argparse
import sys

from . import __version__

COMMANDS: dict = {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="musictoolkit", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"musictoolkit {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for name, (help_text, add_arguments, run) in sorted(COMMANDS.items()):
        p = sub.add_parser(name, help=help_text, description=help_text)
        add_arguments(p)
        p.set_defaults(run=run)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "run", None):
        parser.print_help()
        return 0
    return args.run(args) or 0


if __name__ == "__main__":
    sys.exit(main())
