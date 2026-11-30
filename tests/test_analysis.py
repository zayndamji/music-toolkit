import contextlib
import io
import json
import os
import tempfile
import unittest
import warnings

import numpy as np

from musictoolkit import cli
from musictoolkit.analysis import profile, stems, timeline
from musictoolkit.errors import InputError
from musictoolkit.rhythm import tempo

SR = 22050
BPM = 120.0


def clicks(seconds, bpm=BPM, start=0.5, seed=0, swing=True):
    """A made-up band: a low thump on every beat and a hi-hat-like noise burst on beats and swung offbeats."""
    rng = np.random.default_rng(seed)
    x = np.zeros(int(seconds * SR), np.float32)
    beat = 60 / bpm
    t = start
    k = 0
    while t < seconds - 0.2:
        i = int(t * SR)
        n = np.arange(int(0.08 * SR))
        x[i:i + len(n)] += (0.6 * np.sin(2 * np.pi * 70 * n / SR) * np.exp(-n / 600)).astype(np.float32)
        for off in ((0.0, 2 / 3) if swing else (0.0, 0.5)):
            j = int((t + off * beat) * SR)
            m = int(0.03 * SR)
            x[j:j + m] += (0.2 * rng.standard_normal(m) * np.exp(-np.arange(m) / 150)).astype(np.float32)
        t += beat
        k += 1
    return x


def write_wav(path, x):
    import wave
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


class TempoTest(unittest.TestCase):
    def test_tempo_from_clicks(self):
        fps = SR / 256
        env = np.zeros(int(60 * fps))
        env[(np.arange(0, 60, 60 / BPM) * fps).astype(int)] = 1.0
        found = tempo.refine_tempo(env, fps, tempo.autocorr_tempo(env, fps))
        self.assertAlmostEqual(found, BPM, delta=0.5)

    def test_track_beats(self):
        sr, hop = 22050, 128
        fps = sr / hop
        env = np.zeros(int(30 * fps))
        env[(np.arange(1, 29, 0.5) * fps).astype(int)] = 1.0
        b = tempo.track_beats(env, BPM, sr, hop)
        self.assertAlmostEqual(float(np.median(np.diff(b))) / fps, 0.5, delta=0.01)


class ProfileTest(unittest.TestCase):
    def test_click_track(self):
        x = clicks(40)
        r = profile.measure(x, np.vstack([x, 0.5 * x]), form=8)
        self.assertAlmostEqual(r["bpm"], BPM, delta=1)
        self.assertEqual(r["swing"], "swung (about 2:1)")
        self.assertGreater(r["per_band"]["hat"]["left_share"], 0.7)
        self.assertEqual(len(r["form_bar_db"]), 8)
        self.assertIn("tempo 12", profile.report(r))

    def test_given_grid(self):
        x = clicks(30, swing=False)
        r = profile.measure(x, np.vstack([x, x]), bpm=BPM, bar1=0.5, beats=3, form=4)
        self.assertEqual(r["bar1"], 0.5)
        self.assertEqual(r["swing"], "straight")
        self.assertIn("onset_profiles_18_per_bar", r)


class TimelineTest(unittest.TestCase):
    def test_click_track(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r = timeline.measure(clicks(60), BPM, 0.5, form=8, label="clicks")
        self.assertEqual(r["bars"], 28)
        self.assertAlmostEqual(r["tempo"]["fitted_bpm"], BPM, delta=0.5)
        self.assertEqual(len(r["series"]["total_db"]), 28)
        self.assertEqual(len(r["by_form_pos"]), 8)
        on = r["swing_offbeat_pos_by_chorus"]
        self.assertTrue(all(v is None or 0.6 < v < 0.72 for v in on))

    def test_bar_1_before_the_track(self):
        # bar 1 a quarter beat before 0 s (a pickup cut off): its frames clip to 0 s instead of wrapping to the end
        x = clicks(30, start=0.125)
        with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            wav, out = os.path.join(d, "t.wav"), os.path.join(d, "t.json")
            write_wav(wav, x)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["analyze-timeline", wav, "--bpm", "120", "--bar1", "-0.125", "--form", "4", "-o", out]), 0)
            with open(out) as f:
                text = f.read()
        r = json.loads(text)
        self.assertEqual(r["bar1"], -0.125)
        self.assertGreater(r["series"]["total_db"][0], -60)          # bar 1's energy measured from 0 s, not lost


class StemsTest(unittest.TestCase):
    def test_read_stems_needs_the_rhythm_section(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(InputError):
                stems.read_stems(d)

    def test_isolate_piano_names_and_null_for_nan(self):
        # isolate-piano's file names, and a silent piano: its correlations have no value, written as null, not NaN
        band = clicks(40)
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            write_wav(os.path.join(d, "rec_drums.wav"), band)
            write_wav(os.path.join(d, "rec_bass.wav"), band * 0.5 + 0.01 * rng.standard_normal(len(band)).astype(np.float32))
            write_wav(os.path.join(d, "rec_piano.wav"), np.zeros(len(band), np.float32))
            write_wav(os.path.join(d, "rec_no_piano.wav"), band)
            self.assertEqual(sorted(stems.read_stems(d)), ["bass", "drums", "piano"])
            out = os.path.join(d, "s.json")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["analyze-stems", d, "--bpm", "120", "--bar1", "0.5", "--form", "8", "-o", out]), 0)
            with open(out) as f:
                text = f.read()
        self.assertNotIn("NaN", text)
        self.assertIsNone(json.loads(text)["corr_piano_drumcomp"])

    def test_without_horn_stems(self):
        band = clicks(60)
        rng = np.random.default_rng(1)
        parts = {"drums": band, "bass": band * 0.5 + 0.01 * rng.standard_normal(len(band)).astype(np.float32),
                 "piano": 0.05 * rng.standard_normal(len(band)).astype(np.float32)}
        log = io.StringIO()
        with warnings.catch_warnings(), contextlib.redirect_stderr(log):
            warnings.simplefilter("ignore", RuntimeWarning)
            r = stems.measure(parts, BPM, 0.5, form=8, log=lambda line: print(line, file=log))
        self.assertFalse(any(r["series"]["horn"]))
        self.assertGreater(r["bars"], 20)
        self.assertAlmostEqual(r["bpm_tracked"], BPM, delta=2)
        self.assertIn("snare_per_bar", stems.report(r))


if __name__ == "__main__":
    unittest.main()
