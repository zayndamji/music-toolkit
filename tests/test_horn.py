"""The one-voice soloist's commands (line-pitch, horn-line, perform-line) and rubato-grid, on made-up audio."""

import json
import os
import tempfile
import unittest

import numpy as np

from musictoolkit.core.evidence import Evidence

from test_pipeline import LAYOUT, SR, quiet, write_wav

BEAT = 0.5
T0 = 2.0             # the first downbeat


def horn(notes, seconds):
    """A made-up horn: five harmonics, a short attack, vibrato on notes longer than 0.4 s, phase kept across slurs.
    `notes`: (start, end, MIDI, tongued) in seconds; a tongued note's level dips 20 dB for 25 ms at its start."""
    x = np.zeros(int(seconds * SR), np.float32); f = np.zeros(len(x)); amp = np.zeros(len(x))
    for st, en, p, tongued in notes:
        i0, i1 = int(st * SR), int(en * SR); t = np.arange(i1 - i0) / SR
        vib = 0.25 * np.sin(2 * np.pi * 5.5 * t) * np.clip((t - 0.15) / 0.2, 0, 1) if en - st > 0.4 else 0
        f[i0:i1] = 440 * 2 ** ((p + vib - 69) / 12)
        a = np.minimum(1, t / 0.02) * np.minimum(1, (en - st - t) / 0.02)
        if tongued: a = a * np.where(t < 0.025, 0.1, 1)
        amp[i0:i1] = np.maximum(amp[i0:i1], a)
    phase = 2 * np.pi * np.cumsum(f) / SR
    for h, g in enumerate((1, 0.6, 0.4, 0.25, 0.15), 1):
        x += (g * np.sin(h * phase)).astype(np.float32)
    return 0.2 * x * amp


class HornTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.d = self.tmp.name; self.ev = Evidence(self.d)
        self.ev.write("beats.json", {"pickup": [T0 - BEAT * k for k in range(4, 0, -1)], "beats": [T0 + BEAT * k for k in range(17)],
                                     "after": [T0 + BEAT * k for k in range(17, 21)]})
        self.layout = os.path.join(self.d, "layout.json")
        with open(self.layout, "w") as f:
            json.dump(LAYOUT, f)

    def tearDown(self):
        self.tmp.cleanup()

    def test_slurs_breaths_and_a_tongued_repeat(self):
        # a slurred run on the beats, a breath, then a long note with vibrato and the same pitch tongued again
        notes = [(T0, T0 + 0.5, 65, True), (T0 + 0.5, T0 + 1.0, 69, False), (T0 + 1.0, T0 + 1.5, 72, False), (T0 + 1.5, T0 + 1.9, 70, False),
                 (T0 + 2.5, T0 + 3.5, 68, True), (T0 + 3.5, T0 + 4.0, 68, True), (T0 + 4.0, T0 + 4.5, 63, False)]
        write_wav(os.path.join(self.d, "horn.wav"), horn(notes, T0 + 6))
        code, out = quiet(["line-pitch", os.path.join(self.d, "horn.wav"), "0", str(T0 + 6), "-e", self.d])
        self.assertEqual(code, 0, out)
        code, out = quiet(["horn-line", "-e", self.d])
        self.assertEqual(code, 0, out)
        line = self.ev.read("line.json")
        self.assertEqual([n["p"] for n in line], [p for _, _, p, _ in notes])
        for n, (st, en, _, _) in zip(line, notes):
            self.assertLess(abs(n["t"] - st), 0.04)
            self.assertLess(abs(n["b"] - (st - T0) / BEAT), 0.1)
        self.assertLess(line[3]["e"], T0 + 2.0)                          # the breath ends the note

    def _track(self, frames, midi, semi_loud):
        """A hand-made line-f0.npz: pYIN's `midi` per frame, and the stem loudest at `semi_loud` per frame."""
        n = len(midi); t = 1.0 + np.arange(n) * 0.0058
        semi = np.full((70, n), -60.0); p0 = 32
        for k, p in enumerate(semi_loud): semi[p - p0, k] = 0.0
        np.savez_compressed(os.path.join(self.d, "line-f0.npz"), t=t.astype(np.float32), midi=np.array(midi, np.float32),
                            voiced=np.array([m > 0 for m in midi]), prob=np.full(n, 0.95, np.float32), db=np.full(n, -20.0, np.float32),
                            semi=semi.astype(np.float16), p0=p0, onsets=np.array([t[0]], np.float32), strength=np.array([1.0], np.float32))

    def test_octave_from_the_stems_levels(self):
        # pYIN reads the middle note an octave low; the stem sounds it an octave up
        seq = [67] * 80 + [48] * 80 + [64] * 80
        self._track(240, seq, [67] * 80 + [60] * 80 + [64] * 80)
        code, out = quiet(["horn-line", "-e", self.d])
        self.assertEqual(code, 0, out)
        self.assertEqual([n["p"] for n in self.ev.read("line.json")], [67, 60, 64])

    def test_low_bleed_under_a_held_note(self):
        # another instrument's low note louder for pYIN while the horn carries on at its pitch
        seq = [67] * 80 + [53] * 50 + [67] * 30 + [64] * 80
        loud = [67] * 80 + [53] * 50 + [67] * 30 + [64] * 80
        self._track(240, seq, loud)
        F = dict(np.load(os.path.join(self.d, "line-f0.npz")))
        F["semi"] = F["semi"].astype(float); F["semi"][67 - 32, 80:130] = -4.0      # the horn still sounds, 4 dB under the bleed
        np.savez_compressed(os.path.join(self.d, "line-f0.npz"), **{**F, "semi": F["semi"].astype(np.float16)})
        code, out = quiet(["horn-line", "-e", self.d])
        self.assertEqual(code, 0, out)
        self.assertEqual([n["p"] for n in self.ev.read("line.json")], [67, 64])

    def test_held_on_while_its_pitch_sounds(self):
        # pYIN loses the held G4 for 40 frames (another instrument's bleed louder for it) while the stem still sounds G4
        seq = [67] * 80 + [0] * 40 + [64] * 80
        self._track(200, seq, [67] * 120 + [64] * 80)
        code, out = quiet(["horn-line", "-e", self.d])
        self.assertEqual(code, 0, out)
        line = self.ev.read("line.json")
        self.assertEqual([n["p"] for n in line], [67, 64])
        self.assertGreater(line[0]["e"], 1.0 + 115 * 0.0058)                # on to the E4, not where pYIN lost it (frame 79)

    def test_quiet_bleed_pyin_is_sure_of(self):
        # a piano's clean E4 leaking into the stem in a rest, 25 dB under the horn: pYIN is sure of it, basic-pitch hears nothing
        seq = [67] * 100 + [0] * 30 + [64] * 30 + [0] * 30 + [65] * 100
        self._track(290, seq, [67] * 100 + [67] * 30 + [64] * 30 + [65] * 30 + [65] * 100)
        F = dict(np.load(os.path.join(self.d, "line-f0.npz")))
        F["db"] = F["db"].astype(float); F["db"][130:160] = -45.0; F["db"][100:130] = -70.0; F["db"][160:190] = -70.0
        np.savez_compressed(os.path.join(self.d, "line-f0.npz"), **{**F, "db": F["db"].astype(np.float32)})
        self.ev.write("notes.json", [{"t": 1.0, "e": 1.58, "p": 67, "a": 0.8}, {"t": 2.1, "e": 2.68, "p": 65, "a": 0.8}])
        code, out = quiet(["horn-line", "-e", self.d])
        self.assertEqual(code, 0, out)
        self.assertEqual([n["p"] for n in self.ev.read("line.json")], [67, 65])

    def test_quantize_and_perform_a_horn_line(self):
        pitches = [65, 69, 72, 75, 70, 74, 77, 68]
        line = [{"t": T0 + BEAT * k + 0.01, "e": T0 + BEAT * (k + 1) - 0.02, "p": p, "a": 0.5, "db": -20.0 + k,
                 "b": k + 0.02, "be": k + 0.96, "attack": True} for k, p in enumerate(pitches)]
        self.ev.write("line.json", line)
        txt = os.path.join(self.d, "line.txt")
        code, out = quiet(["quantize-line", os.path.join(self.d, "line.json"), self.layout, "-o", txt, "--bars", "4", "--twin", "0.12", "-e", self.d])
        self.assertEqual(code, 0, out)
        code, out = quiet(["text-to-musicxml", txt])
        self.assertEqual(code, 0, out)
        perf = os.path.join(self.d, "perf.json")
        code, out = quiet(["perform-line", os.path.join(self.d, "line.musicxml"), "1", self.layout, "-o", perf, "--bars", "4", "-e", self.d])
        self.assertEqual(code, 0, out)
        with open(perf) as f:
            doc = json.load(f)
        self.assertEqual([n["midi"] for n in doc["notes"]], pitches)
        self.assertTrue(all(n["hand"] == "rh" for n in doc["notes"]))
        vels = [n["vel"] for n in doc["notes"]]
        self.assertEqual(vels, sorted(vels))                           # louder in the record, louder played
        self.assertAlmostEqual((vels[-1] - vels[0]) * doc["dbPerVelocity"], 7.0, delta=0.5)


    def test_precise_writes_where_played_and_held(self):
        # 60 BPM: a short note and a breath, a late offbeat (a sixteenth, not the swung "and"), a long held note, a last note
        self.ev.write("beats.json", {"pickup": [T0 - k for k in range(4, 0, -1)], "beats": [T0 + k for k in range(17)],
                                     "after": [T0 + k for k in range(17, 21)]})
        notes = [(0.0, 0.45, 65), (0.76, 1.0, 67), (1.0, 2.92, 69), (3.02, 3.4, 70)]
        line = [{"t": T0 + b, "e": T0 + be, "p": p, "a": 0.5, "db": -20.0, "b": b, "be": be, "attack": True} for b, be, p in notes]
        self.ev.write("line.json", line)
        txt = os.path.join(self.d, "line.txt")
        code, out = quiet(["quantize-line", os.path.join(self.d, "line.json"), self.layout, "-o", txt, "--bars", "4", "--twin", "0.12",
                           "--precise", "0.07", "-e", self.d])
        self.assertEqual(code, 0, out)
        code, out = quiet(["text-to-musicxml", txt])
        self.assertEqual(code, 0, out)
        from musictoolkit.parts.perform import read_notated
        got = [(n["pos"], n["len"], n["midi"]) for n in read_notated(os.path.join(self.d, "line.musicxml"), 2, 0)]
        self.assertEqual(got, [(0.0, 0.5, 65), (0.75, 0.25, 67), (1.0, 2.0, 69), (3.0, 0.5, 70)])

class RubatoTest(unittest.TestCase):
    def test_chords_found_where_they_are_played(self):
        chords = {"F7": [53, 57, 60, 63], "Bb7": [58, 62, 65, 68], "C7": [48, 52, 55, 58]}
        played = [("F7", 0.5, 2.0), ("Bb7", 2.0, 5.5), ("F7", 5.5, 6.5), ("C7", 6.5, 9.0)]     # out of time: 1.5, 3.5, 1, 2.5 s
        x = np.zeros(int(10 * SR), np.float32)
        for name, a, b in played:
            i0, i1 = int(a * SR), int(b * SR); t = np.arange(i1 - i0) / SR
            for p in chords[name]:
                x[i0:i1] += (0.1 * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * t) * np.exp(-t / 3)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            write_wav(os.path.join(d, "rec_guitar.wav"), x)
            lay = os.path.join(d, "layout.json")
            with open(lay, "w") as f:
                json.dump(LAYOUT, f)
            code, out = quiet(["rubato-grid", d, lay, "0.5", "9.0", "-e", d])
            self.assertEqual(code, 0, out)
            g = Evidence(d).read("beats.json")
            downbeats = g["beats"][0:17:4]
            for want, got in zip([0.5, 2.0, 5.5, 6.5, 9.0], downbeats):
                self.assertLess(abs(want - got), 0.25, (want, got, out))
            code, out = quiet(["rubato-grid", d, lay, "0.5", "9.0", "--pin", "2:2=3.0", "-e", d])
            self.assertNotEqual(code, 0)                               # no chord starts on bar 2's beat 2


class CompPartTest(unittest.TestCase):
    def test_bleed_dropped_confirmed_kept_agreed_added(self):
        tone = lambda p, a, b, amp: (np.arange(int(4 * SR)) >= a * SR) * (np.arange(int(4 * SR)) < b * SR) * amp * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * np.arange(int(4 * SR)) / SR)
        piano = tone(60, 0.5, 1.5, 0.3) + tone(67, 2.5, 3.5, 0.3)        # C4, then G4
        guitar = tone(64, 1.0, 2.0, 0.3)                                  # E4, loud in the guitar stem
        piano = piano + 0.02 * tone(64, 1.0, 2.0, 1.0)                    # the guitar's E4 bleeding into the piano stem, 24 dB down
        with tempfile.TemporaryDirectory() as d:
            write_wav(os.path.join(d, "rec_piano.wav"), piano.astype(np.float32)); write_wav(os.path.join(d, "rec_guitar.wav"), guitar.astype(np.float32))
            ev = Evidence(d)
            ev.write("notes-piano.json", [{"t": 0.5, "e": 1.5, "p": 60, "a": 0.6}, {"t": 1.0, "e": 2.0, "p": 64, "a": 0.3}])   # C4, and the bleed
            ev.write("notes-piano-a.json", [{"t": 0.51, "e": 1.5, "p": 60, "a": 0.6}, {"t": 2.5, "e": 3.5, "p": 67, "a": 0.5}])
            ev.write("notes-piano-b.json", [{"t": 0.5, "e": 1.5, "p": 60, "a": 0.6}, {"t": 2.52, "e": 3.5, "p": 67, "a": 0.5}])
            ev.write("notes-guitar.json", [{"t": 1.0, "e": 2.0, "p": 64, "a": 0.7}])
            code, out = quiet(["comp-part", "piano", d, "--rival", "guitar", "-e", d])
            self.assertEqual(code, 0, out)
            notes = ev.read("comp-piano.json")
        self.assertEqual([(n["p"], round(n["t"], 1)) for n in notes], [(60, 0.5), (67, 2.5)])

    def test_soloist_bleed_and_overtones_dropped(self):
        tone = lambda p, a, b, amp: (np.arange(int(4 * SR)) >= a * SR) * (np.arange(int(4 * SR)) < b * SR) * amp * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * np.arange(int(4 * SR)) / SR)
        # C3 and E3 struck together at 0.5 s, a faint-ish C4 over them (an overtone, 12 dB under the C3); a quiet Bb4 the
        # tenor holds at 2 s (its bleed, 16 dB under); a loud G3 at 3 s
        guitar = tone(48, 0.5, 1.5, 0.3) + tone(52, 0.5, 1.5, 0.3) + tone(60, 0.5, 1.5, 0.075) + tone(70, 2.0, 2.8, 0.05) + tone(55, 3.0, 3.8, 0.3)
        with tempfile.TemporaryDirectory() as d:
            write_wav(os.path.join(d, "rec_guitar.wav"), guitar.astype(np.float32))
            ev = Evidence(d)
            ev.write("notes-guitar.json", [{"t": 0.5, "e": 1.5, "p": 48, "a": 0.6}, {"t": 0.5, "e": 1.5, "p": 52, "a": 0.6},
                                           {"t": 0.5, "e": 1.5, "p": 60, "a": 0.3}, {"t": 2.0, "e": 2.8, "p": 70, "a": 0.2},
                                           {"t": 3.0, "e": 3.8, "p": 55, "a": 0.6}])
            ev.write("line.json", [{"t": 1.9, "e": 2.9, "p": 70, "a": 0.5}])
            code, out = quiet(["comp-part", "guitar", d, "-e", d])
            self.assertEqual(code, 0, out)
            self.assertEqual([n["p"] for n in ev.read("comp-guitar.json")], [48, 52, 55])


if __name__ == "__main__":
    unittest.main()
