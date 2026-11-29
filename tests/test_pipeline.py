"""The transcription commands on a made-up section: an evidence folder with a steady grid and a simple line."""

import contextlib
import io
import json
import os
import tempfile
import unittest

import numpy as np

from musictoolkit import cli
from musictoolkit.core.evidence import Evidence
from musictoolkit.harmony import key

BEAT = 0.5           # 120 BPM
T0 = 10.0            # the section's first downbeat in the recording

LAYOUT = {"key": "F", "beatsPerBar": 4, "intro": {"bars": ["C7"]},
          "form": [{"label": "A", "bars": ["F7", "Bb7", "F7", "C7"]}]}


def read(path):
    with open(path) as f:
        return f.read()


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def quiet(argv, stdin=None):
    """Run a command, returning (exit code, printed text)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        code = cli.main(argv)
    return code, out.getvalue()


class Section:
    """A temporary evidence folder: beats.json, a line of quarter notes on F7 / Bb7 tones, and levels.npz."""

    def __init__(self, d):
        self.dir = d
        self.ev = Evidence(d)
        beats = [T0 + BEAT * k for k in range(17)]
        self.ev.write("beats.json", {"pickup": [T0 - BEAT * k for k in range(4, 0, -1)], "beats": beats, "after": [T0 + 8.5, T0 + 9]})
        pitches = [65, 69, 72, 75, 70, 74, 77, 68, 65, 69, 72, 75, 67, 70, 72, 76]
        notes = [{"t": T0 + BEAT * k + 0.01, "e": T0 + BEAT * (k + 1) - 0.05, "p": p, "a": 0.6} for k, p in enumerate(pitches)]
        self.notes = notes
        self.ev.write("notes.json", notes)
        self.ev.write("notes-pt.json", notes)
        # per-semitone levels F3 upward: each note loud from its onset, falling off after
        hop, sr, p0 = 256, 22050, 53
        frames = int((BEAT * 20) * sr / hop)
        semi = np.full((60, frames), -80.0, np.float32)
        for n in notes:
            i0 = int((n["t"] - (T0 - 2)) * sr / hop)
            semi[n["p"] - p0, i0:i0 + int(0.4 * sr / hop)] = -10
        np.savez_compressed(os.path.join(d, "levels.npz"), semi=semi, p0=p0, hop=hop, sr=sr, t0=T0 - 2)
        self.layout = os.path.join(d, "layout.json")
        with open(self.layout, "w") as f:
            json.dump(LAYOUT, f)


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.s = Section(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_right_hand_takes_the_line(self):
        code, _ = quiet(["right-hand", self.s.ev.path("notes.json"), "-o", self.s.ev.path("rh.json"), "-e", self.s.dir])
        self.assertEqual(code, 0)
        rh = self.s.ev.read("rh.json")
        self.assertEqual([r["p"] for r in rh], [n["p"] for n in self.s.notes])
        self.assertAlmostEqual(rh[2]["b"], 2.02, places=5)

    def test_regrid_moves_stored_beats(self):
        self.s.ev.write("rh-filled.json", [{"t": T0 + 1.0, "e": T0 + 1.4, "p": 70, "a": 0.5, "b": 99, "be": 99}])
        quiet(["regrid", "-e", self.s.dir])
        r = self.s.ev.read("rh-filled.json")[0]
        self.assertAlmostEqual(r["b"], 2.0)
        self.assertAlmostEqual(r["be"], 2.8)

    def test_quantize_then_musicxml(self):
        quiet(["right-hand", self.s.ev.path("notes.json"), "-o", self.s.ev.path("rh-filled.json"), "-e", self.s.dir])
        txt = os.path.join(self.s.dir, "line.txt")
        code, out = quiet(["quantize-line", self.s.ev.path("rh-filled.json"), self.s.layout, "-o", txt, "--label", "Solo", "-e", self.s.dir])
        self.assertEqual(code, 0, out)
        lines = [l for l in read(txt).splitlines() if l and not l.startswith("#")]
        self.assertEqual(lines[:2], ["key: F", "time: 4/4"])
        self.assertTrue(lines[4].startswith("@Solo [F7] F4/4 A4/4 C5/4 E5!b/4"), lines[4])
        self.assertEqual(len(lines), 3 + 5)          # header (key, time, per-line) + pickup + four bars
        code, _ = quiet(["text-to-musicxml", txt])
        self.assertEqual(code, 0)
        self.assertIn("<rehearsal>Solo</rehearsal>", read(os.path.join(self.s.dir, "line.musicxml")))

    def test_corrections_replace_a_bar(self):
        corr = os.path.join(self.s.dir, "corrections.json")
        lines = "2 | Bb4:0:2 D5:2:1+1/2 F5:3+1/2:1/2 | written by hand\n"
        old_stdin = __import__("sys").stdin
        __import__("sys").stdin = io.StringIO(lines)
        try:
            quiet(["add-corrections", corr])
        finally:
            __import__("sys").stdin = old_stdin
        self.assertEqual(json.loads(read(corr))["bars"]["2"]["notes"], [[0.0, "Bb4", 2.0], [2.0, "D5", 1.5], [3.5, "F5", 0.5]])
        quiet(["right-hand", self.s.ev.path("notes.json"), "-o", self.s.ev.path("rh-filled.json"), "-e", self.s.dir])
        txt = os.path.join(self.s.dir, "line.txt")
        quiet(["quantize-line", self.s.ev.path("rh-filled.json"), self.s.layout, "-o", txt, "--corrections", corr, "-e", self.s.dir])
        bar2 = [l for l in read(txt).splitlines() if l and not l.startswith(("#", "key", "time", "per-line"))][2]
        self.assertEqual(bar2, "[Bb7] B4/2 D5/4~ D5/8 F5/8")        # B4 reads as Bb in F; notes split at beat lines

    def test_ending_grid_slows_to_its_anchors(self):
        path = self.s.ev.path("beats.json")
        code, _ = quiet(["ending-grid", path, "4", "2", str(T0 + 4.0 + 2.4), str(T0 + 4.0 + 2.4 + 3.0)])
        self.assertEqual(code, 0)
        g = json.loads(read(path))
        b = g["beats"]
        self.assertAlmostEqual(b[12], T0 + 6.4)
        self.assertAlmostEqual(b[16], T0 + 9.4)
        steps = np.diff(b[8:])
        self.assertTrue(np.all(np.diff(steps) > 0))          # each beat longer than the one before
        self.assertTrue(os.path.exists(path + ".tracked"))

    def test_show_line(self):
        quiet(["right-hand", self.s.ev.path("notes.json"), "-o", self.s.ev.path("rh.json"), "-e", self.s.dir])
        code, out = quiet(["show-line", self.s.layout, "1", "2", self.s.ev.path("rh.json")])
        self.assertEqual(code, 0)
        self.assertIn("1 F7", out)
        self.assertIn("1.02:F4", out)


class CompareTest(unittest.TestCase):
    def test_compare_musicxml(self):
        from musictoolkit.notation import melody_text
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.musicxml"), os.path.join(d, "b.musicxml")
            write(a, melody_text.to_musicxml("key: C\nC5/4 D5/4 E5/4 F5/4\nG5/1"))
            write(b, melody_text.to_musicxml("key: C\nC5/4 D5/4 E5/4 G5/4\nG5/1"))
            code, out = quiet(["compare-musicxml", a, b])
        self.assertEqual(code, 0)
        self.assertIn("agreeing notes 4 of 5", out)
        self.assertIn("<-- differs", out)


class KeyTest(unittest.TestCase):
    def test_chart_template_and_scores(self):
        t = key.chart_template("Bb7 | Eb7 | Bb7 | F7 Eb7 | Bbmaj7")
        self.assertEqual(int(np.argmax(t)), 10)             # Bb, the root most often
        major = np.roll(key.MAJ, 3) / key.MAJ.sum()          # an Eb major profile
        self.assertEqual(key.key_scores(major)[0][1], "Eb major")
        self.assertEqual(key.chord_pcs("Am7b5"), [9, 0, 3, 7])

    def test_tuning(self):
        S = np.ones(5)
        self.assertAlmostEqual(float(key.tuning(S, np.array([60.2, 61.2, 62.2, 63.2, 64.2]))), 0.2, places=6)


class SeparateTest(unittest.TestCase):
    def test_repair_gain_follows_the_louder_stem(self):
        try:
            import torch
        except ImportError:
            self.skipTest("needs torch")
        from musictoolkit.separate import isolate
        sr = 8000
        t = torch.arange(4 * sr) / sr
        piano = torch.sin(2 * np.pi * 220 * t).repeat(2, 1) * (t < 2)        # the piano drops out after 2 s
        other = torch.sin(2 * np.pi * 330 * t).repeat(2, 1) * (t >= 2)       # ... into "other"
        gain, share = isolate.repair_gain(piano, other, sr)
        self.assertLess(float(gain[: sr].max()), 0.01)
        self.assertGreater(float(gain[3 * sr:].min()), 0.99)
        self.assertAlmostEqual(share, 0.5, delta=0.06)


if __name__ == "__main__":
    unittest.main()
