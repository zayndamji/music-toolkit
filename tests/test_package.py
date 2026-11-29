import contextlib
import importlib
import io
import unittest

import musictoolkit
from musictoolkit import cli


class PackageTest(unittest.TestCase):
    def test_modules_import(self):
        for name in musictoolkit.MODULES:
            importlib.import_module(f"musictoolkit.{name}")

    def test_version(self):
        out = io.StringIO()
        with self.assertRaises(SystemExit) as done, contextlib.redirect_stdout(out):
            cli.main(["--version"])
        self.assertEqual(out.getvalue().strip(), f"musictoolkit {musictoolkit.__version__}")
        self.assertEqual(done.exception.code, 0)

    def test_no_command_prints_help(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main([]), 0)
        self.assertIn("usage: musictoolkit", out.getvalue())


if __name__ == "__main__":
    unittest.main()
