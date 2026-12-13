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

    def test_tied_accidental_is_shown_again_later_in_the_bar(self):
        # A-flat tied into the next bar has no sign there; a later A-flat in that bar prints its flat again.
        ms = measures(mt.to_musicxml("key: C\n[C] r/2 A4!b/2~\nA4/2 A4!b/2\n"))
        notes = re.findall(r"<note>.*?</note>", ms[1])
        self.assertIn("<step>A</step><alter>-1</alter>", notes[0])
        self.assertNotIn("<accidental>", notes[0])
        self.assertIn("<alter>-1</alter>", notes[1])
        self.assertIn("<accidental>flat</accidental>", notes[1])
        # A tied note in the key signature changes nothing: a later B-flat in F needs no sign.
        ms = measures(mt.to_musicxml("key: F\n[F] r/2 B4/2~\nB4/2 B4/2\n"))
        self.assertNotIn("<accidental>", ms[1])

    def test_respell_accidentals(self):
        # A chord note copied from a D-flat line note carries its flat; worked out again, its F needs none in C, and
        # the D-flat after the tied one keeps its flat.
        xml = mt.to_musicxml("key: C\n[C] r/2 D5!b/2~\nD5/2 D5!b/2\n")
        m = measures(xml)[1]
        line = re.findall(r"<note>.*?</note>", m)
        copy = line[1].replace("<note>", "<note><chord/>").replace("<step>D</step><alter>-1</alter><octave>5",
                                                                     "<step>F</step><octave>4")
        self.assertIn("<accidental>flat</accidental>", copy)
        out = mt.respell_accidentals(line[0] + line[1] + copy, 0)
        notes = re.findall(r"<note>.*?</note>", out)
        self.assertNotIn("<accidental>", notes[0])
        self.assertIn("<accidental>flat</accidental>", notes[1])
        self.assertNotIn("<accidental>", notes[2])
        # Measures the converter writes come back unchanged.
        for bar in measures(mt.to_musicxml(MELODY)):
            self.assertEqual(mt.respell_accidentals(bar, -1), bar)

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


class PartStavesTest(unittest.TestCase):
    def test_record_parts_stack_under_the_lead_sheet(self):
        import json
        chart = {"key": "F", "beatsPerBar": 4, "form": [{"label": "A", "bars": ["F7", "Bb7", "2/4 C7", "F"]}]}
        perf = {"notes": [], "bass": [{"bar": 1, "beat": -0.05, "length": 1, "midi": 41, "vel": 90},
                                      {"bar": 1, "beat": 1.0, "length": 1, "midi": 45, "vel": 90},
                                      {"bar": 1, "beat": 1.02, "length": 0.1, "midi": 44, "vel": 60},   # an ornament on the same eighth
                                      {"bar": 2, "beat": 0, "length": 2, "midi": 46, "vel": 90}],
                "drums": [{"bar": 1, "beat": 0, "drum": "kick", "vel": 80}, {"bar": 1, "beat": 0, "drum": "ride", "vel": 80},
                          {"bar": 1, "beat": 1, "drum": "brushTap", "vel": 60}]}
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "head.txt")
            with open(src, "w") as f:
                f.write(MELODY)
            for name, obj in (("chart.json", chart), ("perf.json", perf)):
                with open(os.path.join(d, name), "w") as f:
                    json.dump(obj, f)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["text-to-musicxml", src]), 0)
                xml_path = os.path.join(d, "head.musicxml")
                self.assertEqual(cli.main(["part-staves", xml_path, os.path.join(d, "perf.json"), os.path.join(d, "chart.json")]), 0)
            with open(xml_path) as f:
                xml = f.read()
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["part-staves", xml_path, os.path.join(d, "perf.json"), os.path.join(d, "chart.json")]), 1)
        parts = dict(re.findall(r'<part id="([^"]+)">(.*?)</part>', xml, re.S))
        self.assertEqual(sorted(parts), ["P-bass", "P-drums", "P1"])
        for pid in ("P-bass", "P-drums"):
            self.assertEqual(len(measures(parts[pid])), len(measures(parts["P1"])))   # bar for bar, the 2/4 bar too
        self.assertIn("<beats>2</beats>", parts["P-bass"])
        bass1 = measures(parts["P-bass"])[0]
        self.assertIn("<octave-change>-1</octave-change>", bass1)
        # written an octave up: F2 reads F3, the ornament under the A2 is left out (one voice)
        self.assertEqual(re.findall(r"<step>([A-G])</step>(?:<alter>-?1</alter>)?<octave>(\d)", bass1)[:2], [("F", "3"), ("A", "3")])
        self.assertNotIn("<chord/>", bass1)
        drums1 = measures(parts["P-drums"])[0]
        self.assertIn("<notehead>x</notehead>", drums1)          # the ride
        self.assertEqual(drums1.count("<unpitched>"), 3)
        self.assertIn('<rest measure="yes"/>', measures(parts["P-drums"])[1])


if __name__ == "__main__":
    unittest.main()
