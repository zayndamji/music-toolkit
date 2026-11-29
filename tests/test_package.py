import importlib
import unittest

import musictoolkit
from musictoolkit import cli


class PackageTest(unittest.TestCase):
    def test_modules_import(self):
        for name in musictoolkit.MODULES:
            importlib.import_module(f"musictoolkit.{name}")

    def test_version(self):
        with self.assertRaises(SystemExit) as done:
            cli.main(["--version"])
        self.assertEqual(done.exception.code, 0)

    def test_no_command_prints_help(self):
        self.assertEqual(cli.main([]), 0)


if __name__ == "__main__":
    unittest.main()
