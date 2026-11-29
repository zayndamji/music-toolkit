"""Errors the tools raise."""


class InputError(ValueError):
    """A problem with a tool's input (a file it can't read, a bar that doesn't add up). The command line shows its
    message as one line instead of a traceback."""
