import contextlib
import io
import os
import re
import tempfile
import unittest

from musictoolkit import cli
from musictoolkit.errors import InputError
from musictoolkit.notation import melody_text as mt

MELODY = """\
# a made-up melody
key: F
title: Test Tune
@A [F7] F4/4 A4/4 C5/4 E5!b/4
[Bb7] D5/t8 C5/t8 B4/t8 A4/2.
2/4 [C7] G4/8 A4/8 B4!n/4
@B [F] A4+C5+F5/1
"""


def measures(xml):
    return re.findall(r"<measure .*?</measure>", xml)


class MelodyTextTest(unittest.TestCase):
    def test_bars_and_attributes(self):
        xml = mt.to_musicxml(MELODY)
        ms = measures(xml)
        self.assertEqual(len(ms), 4)
        self.assertIn("<work-title>Test Tune</work-title>", xml)
        self.assertIn("<divisions>12</divisions><key><fifths>-1</fifths></key>", ms[0])
        self.assertIn("<rehearsal>A</rehearsal>", ms[0])
        self.assertIn('<kind text="7">dominant</kind>', ms[0])
        self.assertIn("<step>E</step><alter>-1</alter>", ms[0])
        self.assertIn("<accidental>flat</accidental>", ms[0])
        # The meter changes for one bar and back.
        self.assertIn("<time><beats>2</beats>", ms[2])
        self.assertIn("<time><beats>4</beats>", ms[3])
        self.assertIn("light-light", ms[2])
        self.assertIn("light-heavy", ms[3])

    def test_triplets_and_chords(self):
        ms = measures(mt.to_musicxml(MELODY))
        self.assertEqual(ms[1].count("<time-modification>"), 3)
        self.assertEqual(ms[1].count('<tuplet type="start" bracket="yes"/>'), 1)
        self.assertEqual(ms[1].count('<tuplet type="stop"/>'), 1)
        self.assertEqual(ms[3].count("<chord/>"), 2)
        self.assertIn("<step>B</step><octave>4</octave>", ms[2])            # B natural in F, marked !n

    def test_32nds_double_the_divisions(self):
        xml = mt.to_musicxml("key: C\nC5/32 D5/32 E5/32 F5/32 G5/8 A5/2 r/4")
        self.assertIn("<divisions>24</divisions>", xml)
        self.assertIn("<type>32nd</type>", xml)

    def test_transpose(self):
        xml = mt.to_musicxml("key: D\ntranspose: -M2\n[E7] F5/1")
        self.assertIn("<fifths>0</fifths>", xml)
        self.assertIn("<step>E</step><octave>5</octave>", xml)
        self.assertIn("<root-step>D</root-step>", xml)

    def test_two_voices(self):
        xml = mt.to_musicxml("key: C\nC5/2 D5/2 && E4/1")
        self.assertIn("<backup><duration>48</duration></backup>", xml)
        self.assertIn("<stem>down</stem>", xml)

    def test_tie_over_the_barline_keeps_the_accidental(self):
        # Printed music: G-sharp tied into the next bar is still G-sharp there, with no sign; a later G is natural.
        ms = measures(mt.to_musicxml("key: C\n[C] r/2 G4!s/2~\nG4/2 G4/2\n"))
        notes = re.findall(r"<note>.*?</note>", ms[1])
        self.assertIn("<step>G</step><alter>1</alter>", notes[0])
        self.assertNotIn("<accidental>", notes[0])
        self.assertNotIn("<alter>", notes[1])
        self.assertIn("<accidental>natural</accidental>", notes[1])

    def test_errors(self):
        for bad in ("key: C\nC5/4 D5/4", "key: C\nC5/3 D5/4 E5/2", "key: C\n[C7zz] C5/1", "key: H\nC5/1",
                    "key: C\ntranspose: up\nC5/1", "key: C\nC5/1 && D5/1 && E5/1"):
            with self.assertRaises(InputError):
                mt.to_musicxml(bad)

    def test_default_names(self):
        self.assertEqual(str(mt.default_out("a/b/head.txt")), "a/b/head.musicxml")
        self.assertEqual(str(mt.default_out("x/tune.head.txt")), "x/tune.musicxml")
        self.assertEqual(str(mt.default_out("melody.txt")), "melody.musicxml")
        self.assertEqual(mt.default_title("a/blues/head.txt"), "blues")
        self.assertEqual(mt.default_title("x/tune.head.txt"), "tune")

    def test_command(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "tune.head.txt")
            with open(src, "w") as f:
                f.write(MELODY)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(["text-to-musicxml", src]), 0)
            self.assertTrue(os.path.exists(os.path.join(d, "tune.musicxml")))
            with open(src, "w") as f:
                f.write("key: C\nC5/4\n")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(cli.main(["text-to-musicxml", src]), 1)
            self.assertIn("bar 1 voice 1 adds up to 1.0 beats, not 4", err.getvalue())


if __name__ == "__main__":
    unittest.main()
