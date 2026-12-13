import os
import shutil
import tempfile
import unittest
import wave

import numpy as np

from musictoolkit.core import audio, chart, formats, grid, peaks, pitch, spectrum
from musictoolkit.errors import InputError

# A made-up layout chart: a pickup bar, an eight-bar chorus in F with a two-beat bar.
LAYOUT = {
    "key": "F",
    "beatsPerBar": 4,
    "intro": {"bars": ["C7"]},
    "form": [
        {"label": "A", "bars": ["F7", "Bb7", "F7", "Cm7 F7"]},
        {"label": "B", "bars": ["Bb7", "Bb7 / Bdim7 /", "2/4 Gm7", "C7"]},
    ],
}


def write_wav(path, x, sr, channels=1):
    data = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())


class PitchTest(unittest.TestCase):
    def test_names(self):
        self.assertEqual(pitch.name(60), "C4")
        self.assertEqual(pitch.name(63), "Eb4")
        self.assertEqual(pitch.name(21), "A0")
        for n in ("C4", "Bb2", "F#3", "Cb4", "F##3", "Ebb5"):
            self.assertEqual(pitch.midi(n), {"C4": 60, "Bb2": 46, "F#3": 54, "Cb4": 59, "F##3": 55, "Ebb5": 74}[n])
        for m in range(21, 109):
            self.assertEqual(pitch.midi(pitch.name(m)), m)

    def test_frequencies(self):
        self.assertAlmostEqual(float(pitch.hz(69)), 440.0)
        self.assertAlmostEqual(float(pitch.hz(81)), 880.0)
        self.assertAlmostEqual(float(pitch.midi_of_hz(261.6255653)), 60.0, places=5)

    def test_bins_near(self):
        f = np.arange(0, 1000, 10.0)
        self.assertEqual(list(f[pitch.bins_near(f, 440.0)]), [430.0, 440.0, 450.0])
        self.assertEqual(list(f[pitch.bins_near(f, 444.0, tol=0.001)]), [440.0])


class GridTest(unittest.TestCase):
    def setUp(self):
        self.g = grid.BeatGrid.from_dict({"pickup": [0.0, 0.5], "beats": [1.0, 1.5, 2.0, 2.5], "after": [3.0]})

    def test_beats_and_times(self):
        self.assertEqual(self.g.offset, 2)
        self.assertEqual(len(self.g), 7)
        self.assertEqual(self.g.beat_of(1.0), 0.0)
        self.assertEqual(self.g.beat_of(0.0), -2.0)
        self.assertEqual(self.g.beat_of(1.25), 0.5)
        self.assertEqual(self.g.time_of(3), 2.5)
        self.assertEqual(self.g.time_of(-1.5), 0.25)
        self.assertEqual(list(self.g.beats_of([1.0, 3.0])), [0.0, 4.0])

    def test_without_after(self):
        g = grid.BeatGrid.from_dict({"pickup": [0.5], "beats": [1.0, 1.5], "after": [2.0]}, after=False)
        self.assertEqual(len(g), 3)
        self.assertEqual(g.beat_of(9.0), 1.0)

    def test_read(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "beats.json")
            formats.write_json({"pickup": [], "beats": [2.0, 3.0]}, p)
            self.assertEqual(grid.BeatGrid.read(p).beat_of(2.5), 0.5)


class PeaksTest(unittest.TestCase):
    def test_local_maxima(self):
        env = np.array([0, 3, 1, 2, 2, 0, 5, 0, 1.0])
        self.assertEqual(list(peaks.local_maxima(env, 0.5)), [1, 4, 6])
        self.assertEqual(list(peaks.local_maxima(env, 2.5)), [1, 6])
        self.assertEqual(list(peaks.local_maxima(env, np.full(9, 4.0))), [6])

    def test_spacing(self):
        env = np.array([0, 3, 0, 5, 0, 0, 0, 4, 0, 0.0])
        idx = peaks.local_maxima(env, 0)
        self.assertEqual(list(peaks.strongest_apart(env, idx, 3)), [3, 7])
        self.assertEqual(list(peaks.merge_close(env, idx, 3)), [3, 7])
        self.assertEqual(list(peaks.merge_close(env, idx, 5)), [3])

    def test_parabolic(self):
        pos, h = peaks.parabolic(np.array([0, 1, 2, 1, 0.0]), np.array([2]))
        self.assertEqual(list(pos), [2.0])
        self.assertEqual(list(h), [2.0])
        pos, _ = peaks.parabolic(np.array([0, 2, 2, 0.0]), np.array([1]))
        self.assertAlmostEqual(float(pos[0]), 1.5)

    def test_running(self):
        x = np.arange(20, dtype=float)
        out = peaks.running(x, 5, np.median, step=1)
        self.assertEqual(out[10], 10.0)
        self.assertEqual(out[0], 0.0)


class SpectrumTest(unittest.TestCase):
    def test_sine_peaks_at_its_bin(self):
        sr, n = 8000, 1024
        f0 = 40 * sr / n
        x = np.sin(2 * np.pi * f0 * np.arange(sr) / sr).astype(np.float32)
        S, f = spectrum.stft_magnitude(x, sr, n, 256)
        self.assertEqual(S.shape, (1 + (sr - n) // 256, n // 2 + 1))
        self.assertEqual(f[np.argmax(S.mean(0))], f0)
        S32, _ = spectrum.stft_magnitude(x, sr, n, 256, window_dtype=np.float32, dtype=np.float32)
        self.assertEqual(S32.dtype, np.float32)

    def test_chunks_match_one_transform(self):
        x = np.random.default_rng(3).standard_normal(spectrum.CHUNK * 64 + 5000).astype(np.float32)
        frames = np.lib.stride_tricks.sliding_window_view(x, 1024)[::64] * np.hanning(1024)
        S, _ = spectrum.stft_magnitude(x, 22050, 1024, 64, dtype=np.float32)
        self.assertGreater(len(S), spectrum.CHUNK)
        self.assertTrue(np.array_equal(S, np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)))

    def test_shorter_than_a_frame(self):
        with self.assertRaises(InputError):
            spectrum.stft_magnitude(np.zeros(1000), 22050, 1024, 128)

    def test_band_flux_marks_a_click(self):
        sr, hop = 8000, 128
        x = np.zeros(sr, np.float32)
        x[4000:4040] = 1.0
        S, f = spectrum.stft_magnitude(x, sr, 512, hop)
        e = spectrum.band_flux(S, f, 100, 3000)
        self.assertTrue((e >= 0).all())
        t = spectrum.frame_times(len(e), sr, hop)[np.argmax(e)]
        self.assertTrue(3900 / sr < t + 512 / sr and t < 4040 / sr)


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class AudioTest(unittest.TestCase):
    def test_decode(self):
        sr = 16000
        x = 0.5 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "tone.wav")
            write_wav(p, x, sr)
            y = audio.decode(p, sr)
            self.assertEqual(y.dtype, np.float32)
            self.assertEqual(len(y), sr)
            self.assertLess(np.abs(y - x).max(), 1e-3)
            self.assertEqual(len(audio.decode(p, sr, start=0.25, duration=0.5)), sr // 2)
            self.assertEqual(audio.decode(p, 8000, channels=2).shape, (2, 8000))


class StemPathTest(unittest.TestCase):
    def test_plain_or_isolate_piano_names(self):
        with tempfile.TemporaryDirectory() as d:
            for f in ("rec_piano.wav", "rec_no_piano.wav", "rec_stem_drums.wav", "rec_drums.wav"):
                open(os.path.join(d, f), "w").close()
            self.assertEqual(audio.stem_path(d, "piano"), os.path.join(d, "rec_piano.wav"))
            self.assertEqual(audio.stem_path(d, "drums"), os.path.join(d, "rec_drums.wav"))
            with self.assertRaises(InputError):
                audio.stem_path(d, "bass")
            open(os.path.join(d, "drums.wav"), "w").close()
            self.assertEqual(audio.stem_path(d, "drums"), os.path.join(d, "drums.wav"))
            open(os.path.join(d, "other_piano.wav"), "w").close()
            with self.assertRaises(InputError):                     # two records' stems: which one?
                audio.stem_path(d, "piano")


class ChartTest(unittest.TestCase):
    def setUp(self):
        self.lay = chart.Layout(LAYOUT)

    def test_layout(self):
        self.assertEqual((self.lay.beats, self.lay.form_len, self.lay.pickup), (4, 8, "C7"))
        self.assertEqual(self.lay.section_starts, [(1, "A"), (5, "B")])
        self.assertEqual([self.lay.bar_beats(k) for k in range(0, 9)], [4, 4, 4, 4, 4, 4, 4, 2, 4])
        self.assertEqual([self.lay.downbeat(k) for k in (0, 1, 2, 7, 8, 9, 10)], [-4, 0, 4, 24, 26, 30, 34])
        self.assertEqual(self.lay.locate(25), (7, 1))
        self.assertEqual(self.lay.locate(27), (8, 1))
        self.assertEqual(self.lay.locate(-1), (0, 3))
        self.assertEqual(self.lay.bar_text(9), "F7")

    def test_chords(self):
        self.assertEqual(self.lay.chords(4), [(0, "Cm7"), (2, "F7")])
        self.assertEqual(self.lay.chords(6), [(0, "Bb7"), (2, "Bdim7")])
        self.assertEqual(self.lay.chords(7), [(0, "Gm7")])
        self.assertEqual(self.lay.chord_at(6, 3), "Bdim7")
        self.assertEqual(chart.bar_chords("Dm7 G7", 5), [(0, "Dm7"), (3, "G7")])
        with self.assertRaises(ValueError):
            chart.bar_chords("C D E", 4)

    def test_key_and_spelling(self):
        self.assertEqual(self.lay.signature(), {"B": -1})
        self.assertEqual(chart.Layout({**LAYOUT, "key": "Dm"}).key, "F")
        self.assertEqual(chart.spell(59, "Bb7", self.lay), ("C", -1, 4))
        self.assertEqual(chart.spell(66, "D7", self.lay), ("F", 1, 4))
        self.assertEqual(chart.spell(68, "C7(#5)", self.lay), ("A", -1, 4))
        self.assertEqual(chart.spell(61, "F7", self.lay), ("D", -1, 4))
        self.assertEqual(chart.spell(70, "Bdim7", self.lay), ("B", -1, 4))

    def test_repeat_bars_in_a_layout(self):
        lay = chart.Layout({**LAYOUT, "form": [{"label": "A", "bars": ["%", "F7", "%", "2/4 Gm7", "%"]}]})
        self.assertEqual(lay.form, ["C7", "F7", "F7", "2/4 Gm7", "2/4 Gm7"])
        self.assertEqual(lay.chords(3), [(0, "F7")])
        self.assertEqual(lay.downbeat(6), 16)

    def test_flat_13_is_not_a_natural_13(self):
        self.assertNotIn(9, chart.spelled_by_chord("Dm7b5b13"))
        self.assertIn(9, chart.spelled_by_chord("Dm7b5(13)"))

    def test_sheet(self):
        c = {**LAYOUT, "form": LAYOUT["form"] + [{"label": "A", "bars": ["%", "F7"]}]}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "chart.json")
            formats.write_json(c, p)
            s = chart.Sheet(p)
        self.assertEqual(len(s.bars), 11)
        self.assertEqual(s.bars[9], "C7")
        self.assertEqual(s.start(9), 30)
        self.assertEqual(s.chord_at(5, 3), "F7")

    def test_sheet_of_an_arrangement(self):
        # the chart shape the site reads: intro, solos, out-head and ending under "arrangement", printed in that order
        c = {"key": "F", "beatsPerBar": 4, "form": [{"label": "A", "bars": ["F7", "Bb7"]}],
             "arrangement": {"intro": {"label": "Intro", "bars": ["C7"]}, "afterHead": [{"label": "Pickup", "bars": ["Gm7 C7"]}],
                             "solos": [{"label": "A", "bars": ["F7", "2/4 Bb7"]}], "outHead": [{"label": "A", "bars": ["F7", "D7"]}],
                             "ending": [{"label": "End", "bars": ["F6"]}]}}
        s = chart.Sheet(c)
        self.assertEqual(s.bars, ["C7", "F7", "Bb7", "Gm7 C7", "F7", "2/4 Bb7", "F7", "D7", "F6"])
        self.assertEqual(s.start(9), 30)
        # solos named by form index with no out-head reuse the head's bars: nothing new printed
        c2 = {**c, "arrangement": {"solos": [0]}}
        self.assertEqual(chart.Sheet(c2).bars, ["F7", "Bb7"])


class FormatsTest(unittest.TestCase):
    def test_finite(self):
        self.assertEqual(formats.finite({"a": float("nan"), "b": [1.5, float("inf"), (2, float("nan"))], "c": "x"}),
                         {"a": None, "b": [1.5, None, [2, None]], "c": "x"})

    def test_round_trip(self):
        notes = [{"t": 1.0, "e": 1.5, "p": 64, "a": 0.5}, {"t": 0.5, "e": 0.9, "p": 60, "a": 0.4},
                 {"t": 0.5, "e": 0.9, "p": 55, "a": 0.3}]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "notes.json")
            formats.write_json(notes, p, compact=True)
            with open(p) as f:
                self.assertNotIn(" ", f.read())
            self.assertEqual([n["p"] for n in formats.read_notes(p)], [55, 60, 64])


if __name__ == "__main__":
    unittest.main()
