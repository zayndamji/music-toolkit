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
# the same chorus with a bar in its own meter and a Gb7 (14 beats a chorus)
OWN_METER = {"key": "F", "beatsPerBar": 4, "intro": {"bars": ["C7"]},
             "form": [{"label": "A", "bars": ["F7", "2/4 Gb7", "F7", "C7"]}]}
SR = 22050
ROOTS = {"F7": 41, "Gb7": 42, "C7": 36}          # the bass plays the root in the octave from E1


def write_wav(path, x, sr=SR):
    import wave
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def band_stems(d, seconds=30.0, first=0.5, layout=OWN_METER):
    """Made-up rhythm stems in isolate-piano's names: a noise click on every beat (drums) and the layout's root on
    every beat (bass), 120 BPM, the first downbeat at `first` seconds, choruses of the layout from there."""
    from musictoolkit.core.chart import Layout
    lay = Layout(layout)
    roots = [ROOTS[lay.chord_at(k, b)] for k in range(1, lay.form_len + 1) for b in range(lay.bar_beats(k))]
    rng = np.random.default_rng(0)
    drums, bass = np.zeros(int(seconds * SR), np.float32), np.zeros(int(seconds * SR), np.float32)
    n = np.arange(int(0.45 * SR)); m = int(0.03 * SR)
    for k in range(int((seconds - first) / BEAT) - 1):
        i = int((first + k * BEAT) * SR)
        drums[i:i + m] += 0.5 * rng.standard_normal(m) * np.exp(-np.arange(m) / 120)
        hz = 440 * 2 ** ((roots[k % len(roots)] - 69) / 12)
        bass[i:i + len(n)] += 0.5 * np.sin(2 * np.pi * hz * n / SR) * np.exp(-n / (0.2 * SR))
    write_wav(os.path.join(d, "rec_drums.wav"), drums)
    write_wav(os.path.join(d, "rec_bass.wav"), bass)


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

    def test_review_commands_count_a_bar_in_its_own_meter(self):
        lay = os.path.join(self.s.dir, "own.json")
        with open(lay, "w") as f:
            json.dump(OWN_METER, f)
        quiet(["right-hand", self.s.ev.path("notes.json"), "-o", self.s.ev.path("rh.json"), "-e", self.s.dir])
        code, out = quiet(["show-line", lay, "2", "3", self.s.ev.path("rh.json")])
        self.assertEqual(code, 0)
        bars = out.splitlines()
        self.assertIn("2/4 Gb7", bars[0])
        self.assertEqual(bars[0].count(":"), 2)                    # two beats: notes 5 and 6
        self.assertIn("1.02:F5", bars[1])                         # bar 3 starts on beat 6, the line's seventh note
        self.s.ev.write("rh-filled.json", self.s.ev.read("rh.json"))
        code, out = quiet(["show-evidence", lay, "3", "3", "-e", self.s.dir])
        self.assertEqual(code, 0)
        self.assertIn("1.02: *F5", out)

    def test_perform_reads_the_first_voice_only(self):
        quiet(["right-hand", self.s.ev.path("notes.json"), "-o", self.s.ev.path("rh-filled.json"), "-e", self.s.dir])
        self.s.ev.write("attacks.json", [])
        head = os.path.join(self.s.dir, "head.musicxml")
        from musictoolkit.notation import melody_text
        write(head, melody_text.to_musicxml("key: F\n[C7] r/1\n[F7] F4/4 A4/4 C5/4 E5!b/4 && F3/1\n[Bb7] B4/4 D5/4 F5/4 A4!b/4\n"
                                            "[F7] F4/4 A4/4 C5/4 E5!b/4\n[C7] G4/4 B4/4 C5/4 E5/4\n"))
        out = os.path.join(self.s.dir, "performance.json")
        code, text = quiet(["perform", head, "1", self.s.layout, "-o", out, "-e", self.s.dir])
        self.assertEqual(code, 0, text)
        rh = [n for n in json.loads(read(out))["notes"] if n["hand"] == "rh"]
        self.assertEqual([n["midi"] for n in rh], [n["p"] for n in self.s.notes])     # no F3 from the second voice
        self.assertTrue(all(-0.2 < n["beat"] < 4 for n in rh))

    def test_perform_refuses_evidence_without_velocities(self):
        quiet(["right-hand", self.s.ev.path("notes.json"), "-o", self.s.ev.path("rh-filled.json"), "-e", self.s.dir])
        self.s.ev.write("attacks.json", [])
        self.s.ev.write("notes-pt.json", [])
        head = os.path.join(self.s.dir, "head.musicxml")
        from musictoolkit.notation import melody_text
        write(head, melody_text.to_musicxml("key: F\n[C7] r/1\n" + "[F7] F4/4 A4/4 C5/4 E5!b/4\n" * 4))
        out = os.path.join(self.s.dir, "performance.json")
        code, _ = quiet(["perform", head, "1", self.s.layout, "-o", out, "-e", self.s.dir])
        self.assertEqual(code, 1)
        self.assertFalse(os.path.exists(out))

    def test_empty_input_is_an_input_error(self):
        self.s.ev.write("empty.json", [])
        code, _ = quiet(["right-hand", self.s.ev.path("empty.json"), "-o", self.s.ev.path("rh.json"), "-e", self.s.dir])
        self.assertEqual(code, 1)
        self.assertFalse(os.path.exists(self.s.ev.path("rh.json")))
        code, _ = quiet(["key-guess", self.s.ev.path("empty.json")])        # not audio: ffmpeg's error, one line
        self.assertEqual(code, 1)
        code, _ = quiet(["show-line", self.s.layout, "1", "2", os.path.join(self.s.dir, "missing.json")])
        self.assertEqual(code, 1)

    def test_head_grid_counts_a_bar_in_its_own_meter(self):
        # in-head bars 1-4 at 13, 15, 16 (the 2/4 bar), 18 s; the solo from 20 s; the out-head from the solo's end
        d = self.s.dir
        lay = os.path.join(d, "own.json")
        with open(lay, "w") as f:
            json.dump(OWN_METER, f)
        solo, hin, hout = (os.path.join(d, x) for x in ("solo", "in", "out"))
        for x in (solo, hin, hout):
            os.makedirs(x)
        write(os.path.join(d, "beats-all.json"), json.dumps([BEAT * k for k in range(100)]))
        S0 = 20.0
        Evidence(solo).write("beats.json", {"pickup": [], "beats": [S0 + BEAT * k for k in range(15)], "after": []})
        beats_in = [13 + BEAT * k for k in range(14)]
        chords = [13.0, 15.0, 16.0, 18.0]
        notes = [{"t": t, "e": t + 0.3, "p": 72, "a": 0.5} for t in beats_in]
        notes += [{"t": t, "e": t + 0.3, "p": p, "a": 0.5} for t in chords for p in (48, 52)]
        Evidence(hin).write("notes-pt.json", sorted(notes, key=lambda n: n["t"]))
        Evidence(hout).write("notes-pt.json", [{"t": 27 + BEAT * k, "e": 27.3 + BEAT * k, "p": p, "a": 0.5} for k in range(14) for p in (48, 52, 72)])
        code, out = quiet(["head-grid", d, solo, hin, hout, lay])
        self.assertEqual(code, 0, out)
        g = Evidence(hin).read("beats.json")["beats"]
        self.assertEqual(len(g), 15)
        np.testing.assert_allclose(g, beats_in + [S0], atol=1e-6)
        self.assertEqual(len(Evidence(hout).read("beats.json")["beats"]), 15)

    def test_ending_grid_refuses_an_anchor_before_the_downbeat(self):
        code, _ = quiet(["ending-grid", self.s.ev.path("beats.json"), "4", "2", str(T0 + 1.0)])
        self.assertEqual(code, 1)

    def test_bass_line_reads_the_pitch_track_frame_step(self):
        # a pitch track on 20 ms frames: an F2 from T0, a 120 ms gap (a stop: 0.1 s unvoiced), then F2 again to T0 + 2
        self.s.ev.write("notes-bass.json", [{"t": T0, "e": T0 + 1.9, "p": 41, "a": 0.5}])
        t = np.arange(T0 - 1, T0 + 8, 0.02)
        voiced = ((t >= T0) & (t < T0 + 1.0)) | ((t >= T0 + 1.12) & (t < T0 + 2.0))
        np.savez_compressed(self.s.ev.path("bass-f0.npz"), t=t, midi=np.full(len(t), 41.0), voiced=voiced,
                            onsets=np.array([]), strength=np.array([]))
        code, out = quiet(["bass-line", self.s.layout, os.path.join(self.s.dir, "bass-corr.json"), "-e", self.s.dir])
        self.assertEqual(code, 0, out)
        line = self.s.ev.read("bass-line.json")
        self.assertEqual(len(line), 1)
        self.assertAlmostEqual(line[0]["e"], T0 + 1.0, delta=0.03)

    def test_bass_line_takes_a_second_models_onsets_and_pitch(self):
        # the piano model hears an F2 30 ms early and an octave-low Bb0; a second model hears both on time and right; the
        # stem's pitch track is silent over the second note (pYIN unvoiced)
        self.s.ev.write("notes-bass.json", [{"t": T0 - 0.03, "e": T0 + 0.9, "p": 41, "a": 0.5}, {"t": T0 + 0.97, "e": T0 + 1.9, "p": 22 + 12, "a": 0.5}])
        self.s.ev.write("notes-bass-second.json", [{"t": T0, "e": T0 + 0.9, "p": 41, "a": 0.8}, {"t": T0 + 1.0, "e": T0 + 1.9, "p": 46, "a": 0.8}])
        t = np.arange(T0 - 1, T0 + 8, 0.02)
        np.savez_compressed(self.s.ev.path("bass-f0.npz"), t=t, midi=np.full(len(t), 41.0), voiced=(t >= T0) & (t < T0 + 0.9),
                            onsets=np.array([]), strength=np.array([]))
        code, out = quiet(["bass-line", self.s.layout, os.path.join(self.s.dir, "bass-corr.json"), "-e", self.s.dir])
        self.assertEqual(code, 0, out)
        line = self.s.ev.read("bass-line.json")
        self.assertEqual([n["p"] for n in line], [41, 46])
        self.assertAlmostEqual(line[0]["t"], T0, delta=0.005)
        self.assertAlmostEqual(line[1]["t"], T0 + 1.0, delta=0.005)

    def test_midi_to_notes(self):
        import pretty_midi
        m = pretty_midi.PrettyMIDI(); inst = pretty_midi.Instrument(program=32)
        inst.notes += [pretty_midi.Note(velocity=100, pitch=41, start=1.0, end=1.5), pretty_midi.Note(velocity=64, pitch=90, start=2.0, end=2.5)]
        m.instruments.append(inst)
        path = os.path.join(self.s.dir, "bass.mid"); m.write(path)
        out = os.path.join(self.s.dir, "n.json")
        code, text = quiet(["midi-to-notes", path, "-o", out, "--t0", "10", "--high", "G4"])
        self.assertEqual(code, 0, text)
        with open(out) as f:
            notes = json.load(f)
        self.assertEqual(notes, [{"t": 11.0, "e": 11.5, "p": 41, "a": 0.787}])

    def test_head_grid_refuses_empty_notes(self):
        d = self.s.dir
        for x in ("solo", "in", "out"):
            os.makedirs(os.path.join(d, x))
        write(os.path.join(d, "beats-all.json"), json.dumps([BEAT * k for k in range(100)]))
        Evidence(os.path.join(d, "solo")).write("beats.json", {"pickup": [], "beats": [20 + BEAT * k for k in range(17)], "after": []})
        Evidence(os.path.join(d, "in")).write("notes-pt.json", [])
        Evidence(os.path.join(d, "out")).write("notes-pt.json", [])
        code, _ = quiet(["head-grid", d, os.path.join(d, "solo"), os.path.join(d, "in"), os.path.join(d, "out"), self.s.layout])
        self.assertEqual(code, 1)

    def test_show_line(self):
        quiet(["right-hand", self.s.ev.path("notes.json"), "-o", self.s.ev.path("rh.json"), "-e", self.s.dir])
        code, out = quiet(["show-line", self.s.layout, "1", "2", self.s.ev.path("rh.json")])
        self.assertEqual(code, 0)
        self.assertIn("1 F7", out)
        self.assertIn("1.02:F4", out)


class StemsTest(unittest.TestCase):
    """beats, downbeat and head-beats on made-up stems with isolate-piano's names and a layout with a 2/4 bar."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        band_stems(self.d)
        self.layout = os.path.join(self.d, "own.json")
        with open(self.layout, "w") as f:
            json.dump(OWN_METER, f)

    def tearDown(self):
        self.tmp.cleanup()

    def test_beats_and_downbeat(self):
        code, out = quiet(["beats", self.d, self.layout, "7.5", "15", "--choruses", "1", "--bpm", "120", "-e", self.d])
        self.assertEqual(code, 0, out)
        g = Evidence(self.d).read("beats.json")
        self.assertEqual(len(g["beats"]), 15)                    # 4 + 2 + 4 + 4 beats and the next downbeat
        self.assertAlmostEqual(g["beats"][0], 7.5, delta=0.05)
        g["pickup"] = []                                          # shift -1 must not read the grid's last beat
        Evidence(self.d).write("beats.json", g)
        code, out = quiet(["downbeat", self.d, self.layout, "--choruses", "1", "-e", self.d])
        self.assertEqual(code, 0, out)
        self.assertIn("shift 0 root on beat 1", out)

    def test_beats_refuses_a_grid_it_cannot_place(self):
        args = ["beats", self.d, self.layout, "7.5", "15", "--choruses", "1", "--bpm", "120", "-e", self.d]
        self.assertEqual(quiet(args[:3] + ["200", "215"] + args[5:])[0], 1)           # no beat near T_START
        self.assertEqual(quiet(args + ["--shift", "100"])[0], 1)                       # past the tracked beats
        self.assertEqual(quiet(args + ["--shift", "-100"])[0], 1)
        self.assertFalse(Evidence(self.d).exists("beats.json"))

    def test_head_beats_before_the_first_tracked_beat(self):
        # the solo's first downbeat at 2.5 s: the in-head's 14 beats start before the record
        solo, tm = os.path.join(self.d, "solo.json"), os.path.join(self.d, "timemap.json")
        write(solo, json.dumps({"beats": [2.5 + BEAT * k for k in range(15)]}))
        write(tm, json.dumps({"a": 0, "b": 0}))
        out = os.path.join(self.d, "heads")
        os.makedirs(out)
        code, text = quiet(["head-beats", self.d, solo, tm, self.layout, out, "--choruses", "1", "--bpm", "120",
                            "--in-shift", "0", "--out-shift", "0"])
        self.assertEqual(code, 0, text)
        g = json.loads(read(os.path.join(out, "head-in", "beats.json")))
        self.assertEqual(len(g["beats"]), 15)
        self.assertAlmostEqual(g["beats"][-1], 2.5, delta=0.05)          # the in-head ends on the solo's downbeat
        np.testing.assert_allclose(np.diff(g["beats"]), BEAT, atol=0.05)
        self.assertEqual(len(json.loads(read(os.path.join(out, "head-out", "beats.json")))["beats"]), 15)


class CompareTest(unittest.TestCase):
    def test_first_voice_and_its_divisions(self):
        from musictoolkit.notation import melody_text
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.musicxml"), os.path.join(d, "b.musicxml")
            write(a, melody_text.to_musicxml("key: C\nC5/4 D5/4 E5/4 F5/8 G5/32 A5/32 B5/32 C6/32 && C4/1"))
            write(b, melody_text.to_musicxml("key: C\nC5/4 D5/4 E5/4 F5/8 G5/32 A5/32 B5/32 C6/32"))
            code, out = quiet(["compare-musicxml", a, b])
        self.assertEqual(code, 0)
        self.assertIn("agreeing notes 8 of 8", out)
        self.assertIn("2.00:D5", out)
        self.assertIn("4.50:G5", out)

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

    def test_shorter_than_a_frame(self):
        from musictoolkit.errors import InputError
        with self.assertRaises(InputError):
            key.chroma(np.zeros(1000), 55, 2000)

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
