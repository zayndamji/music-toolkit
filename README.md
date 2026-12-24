# musictoolkit

Command-line tools and a Python library for analyzing, transcribing and notating music from recordings.

musictoolkit takes a recording apart and writes down what was played. It separates the instruments, finds the beat grid, transcribes a soloist's line and the record's bass and drums, measures how a band plays bar by bar, and writes the result as MusicXML and a performance file with every note as played. Every tool takes the meter, form and key from a chart, so none is tied to one song or style.

## Install

Needs Python 3.12 and ffmpeg. From a clone of this repo:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[analysis]"
```

Add extras for the heavier tools: `separate` (Demucs), `roformer` (BS-Roformer-SW for bass and drums), `transcribe` (note models). The two note-model packages install on their own, without their dependencies (basic-pitch's do not build on Python 3.12; it runs on onnxruntime):

```bash
.venv/bin/python -m pip install -e ".[transcribe]"
.venv/bin/python -m pip install --no-deps piano_transcription_inference==0.0.6 basic-pitch==0.4.0
```

The piano model's weights (172 MB) go where `piano-notes` looks by default:

```bash
mkdir -p ~/.cache/musictoolkit
curl -L -o ~/.cache/musictoolkit/piano.pth "https://zenodo.org/record/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
```

Demucs downloads its models to `~/.cache/torch` on first use, and BS-Roformer-SW to `~/.cache/musictoolkit/models` (667 MB; its weights have no clear license, so keep them for local use). No weights or audio are ever part of this repo.

### More note models (optional)

Transkun (piano), Xavier Riley's jazz models (FiloBass, FiloSax, guitar, piano) and ADTOF (drums) need other package versions, so they live in an environment of their own, `.venv-pilot`. This builds it from pinned versions and downloads Riley's five models to `~/.cache/musictoolkit-pilot/riley` (about 2 GB in all; `PYTHON` picks the Python 3.12):

```bash
note-models/setup.sh
```

Delete `.venv-pilot` whenever you like and run the script again to get it back. Each model writes MIDI, which `midi-to-notes` turns into evidence for `bass-line` and `comp-part`:

```bash
R=~/.cache/musictoolkit-pilot/riley
.venv-pilot/bin/transkun PIANO.wav piano.mid --device mps
.venv-pilot/bin/midi_transcription BASS.wav bass.mid --instrument bass --checkpoint $R/filobass_20000_iterations.pth
.venv-pilot/bin/adtof --audio DRUMS.wav --out drums.mid
```

Riley's `piano.pth` loads only with `--instrument saxophone` (the name just picks the architecture). ADTOF's weights are for non-commercial use (CC BY-NC-SA 4.0).

## Use

```bash
musictoolkit --help
musictoolkit <command> --help
musictoolkit text-to-musicxml head.txt      # a typed melody to MusicXML
```

`python -m musictoolkit` works the same. Every command takes its inputs as arguments and writes to `-o` (by default next to the input) or to the section's evidence folder (`-e`, by default the current folder). Settings are long flags with defaults, never environment variables. A problem with the input stops the command with a one-line message.

### Analysis

| Command | What it does |
|---|---|
| `analyze-profile` | A track's average profile: tempo, swing, bar 1, onsets per band on 6 steps a beat, band balance, loudness per form bar, how busy, varied, loud and wide each band is |
| `analyze-timeline` | A track bar by bar on a drift-corrected grid: variety, timing spread, swing and accents per chorus, cymbals, comping register, fills, crashes, and the per-bar energy arc |
| `analyze-stems` | A band's structure from its stems: kick, snare, ride, piano and bass per bar, comping spells, how the ride and piano repeat, the snare answering the piano |
| `key-guess` | A recording's rough key from its pitch-class profile, and the transposition of a chart that fits it best |

### Notation

| Command | What it does |
|---|---|
| `text-to-musicxml` | A melody typed in a short text format (notes, chords, sections, triplets to 32nd triplets, two voices) as MusicXML |
| `quantize-line` | A transcribed line onto its beat grid, in that text format, spelled by chord and key, with bars written by hand |
| `chord-tones` | A pianist's right-hand octaves and voicings under the line, added to the lead sheet |
| `left-hand-staff` | A pianist's left hand from a performance, on a bass staff under the lead sheet |
| `part-staves` | The record's piano, guitar, bass and drums from a performance, as parts of their own under the lead sheet |

### Transcription

| Command | What it does |
|---|---|
| `isolate-piano` | The piano (and the bass and drums) isolated from a recording with Demucs, fully local |
| `beats`, `downbeat` | A solo's beat grid from the drum and bass stems, and which beat is beat 1 |
| `head-beats`, `head-grid` | Grids for the heads around a solo, anchored to it and refined onto the soloist's playing |
| `ending-grid`, `regrid` | A ritardando into the last chord; stored beats worked out again after a grid changes |
| `rubato-grid` | A grid for a passage out of time (a rubato intro, a free ending): the chart's chords aligned to the band's harmony |
| `piano-notes`, `basic-pitch-notes` | Notes from the two note models (ByteDance piano transcription, Spotify basic-pitch) |
| `attacks` | Attacks in the piano stem and the pitches struck at each |
| `right-hand`, `merge-lines`, `rescue` | The right-hand line: one best path through each model's notes, the two joined, gaps filled at uncovered attacks |
| `line-pitch`, `horn-line` | A one-voice soloist's line (saxophone, trumpet): pYIN on its stem, checked against basic-pitch and the stem's levels for octave errors and other instruments' bleed |
| `bass-pitch`, `bass-line` | The record's bass as one line, from the model's notes, a second model's (FiloBass) if given, and the stem's pYIN pitch |
| `midi-to-notes` | Any note model's MIDI (FiloBass, Transkun, a guitar model) as a notes file, to join a section's evidence |
| `comp-part` | The record's piano or guitar from several models on its stem (Transkun, Riley's guitar models), the other stem's bleed taken out |
| `drum-hits` | The record's drums as kit hits (brushTap, brush, pedal, kick, ride, crash) |
| `perform` | A section's performance: every notated note as played (timing, velocity, length), the left hand, bass and drums |
| `perform-line` | The same for a one-voice soloist: every notated note at its played time, length and level, with the bass and drums |
| `build-transcription` | A transcription folder built from its evidence into head.txt, head.musicxml and performance.json |
| `balance` | The hands' balance calibrated against the record from a rendered take |

### Review

| Command | What it does |
|---|---|
| `review` | A built section bar by bar: the line as built beside both models' notes, in the frame corrections are written in |
| `show-evidence`, `line-report`, `show-line` | Raw model notes per bar; a line's notes with uncovered attacks and flags; a line as beat:pitch |
| `compare-musicxml` | Two transcriptions side by side, with how many onsets agree |
| `coverage` | How well a lead sheet covers the piano stem's attacks |
| `add-corrections` | Bars written by hand added to a corrections file from compact lines |

As a library:

```python
from musictoolkit.core import audio, spectrum, peaks, grid

x = audio.decode("take.wav", 22050)
S, freqs = spectrum.stft_magnitude(x, 22050, 1024, 128)
env = spectrum.band_flux(S, freqs, 6000, 11000)      # cymbal onsets
hits = peaks.mean_std_peaks(env)
beat = grid.BeatGrid.read("beats.json").beat_of(12.5)
```

## Transcribing a solo

1. **Stems.** `musictoolkit isolate-piano record.mp3 --out stems --format wav`. For a piano trio use `--model htdemucs_ft --rhythm roformer`: it keeps the bass out of the piano, and the RoFormer's bass and drums are the cleanest for the beat grid.
2. **Layout charts.** The tune's chart reduced to a pickup bar (`intro.bars[0]`) and one chorus of form sections (`musictoolkit.core.chart` has the format). A bar of another length starts with its meter ("2/4 G7").
3. **Evidence.** One folder per section (in-head, solo, out-head) holding `piano-solo.wav`, the piano stem cut at the section's start T0 (`ffmpeg -ss T0 -t LEN -ac 1 -ar 44100`). Every evidence command takes the folder as `-e`; `musictoolkit.core.evidence` lists its files.
4. **Notes.** `piano-notes piano-solo.wav --t0 T0` and `basic-pitch-notes piano-solo.wav --t0 T0`; with a bass on the record, also `piano-notes` on the bass stem cut at the same T0, as `notes-bass.json`.
5. **Beat grid.** `beats STEMS LAYOUT T_START T_END --bpm N`, then `downbeat STEMS LAYOUT --record RECORD`, and `beats` again with the winning `--shift`. STEMS holds `drums.wav` and `bass.wav`, or is step 1's folder as it is (one record's `*_drums.wav` and `*_bass.wav`; `analyze-stems` reads `*_piano.wav` the same way). Heads: `head-beats`, or `head-grid` where the band's pulse drifts; `ending-grid` for a ritardando; `regrid` after a grid changes.
6. **The line.** `right-hand notes.json -o rh.json`, `right-hand notes-pt.json -o rh-pt.json`, `merge-lines --t0 T0`, `attacks --t0 T0`, `rescue`. `--rh-low`, `--rh-high` and `--line-low` set the soloist's register.
7. **Bass, drums and comping.** `bass-pitch BASS.wav T0 T1` and `drum-hits DRUMS.wav BASS.wav T0 T1` per section; a second bass model's notes (FiloBass through `midi-to-notes`) as `notes-bass-second.json`. A piano or guitar beside the soloist: each model's notes on its stem through `midi-to-notes` (`notes-piano.json`, `notes-piano-*.json`), then `comp-part piano STEMS --rival guitar`, and `"comps"` on the section in `transcription.json`. A part the record plays but that isn't transcribed (brushes): `"rests": {"drums": "stems/Song_drums.wav"}` in `transcription.json`, and the band's part sits out wherever that stem is silent.
8. **Build.** A `transcription.json` in the tune folder names the sections, their evidence, layouts and corrections files, and the order of the printed bars (`build-transcription --help` has the format). `musictoolkit build-transcription TUNEDIR` writes head.txt, head.musicxml and performance.json; the lead sheet carries a pianist's left hand and the record's bass and drums on staves of their own.
9. **Review.** `review TUNEDIR SECTION FROM TO` bar by bar, with `show-evidence` and `line-report` in the section's folder. Write whole bars into its corrections file (`add-corrections` takes compact lines) and build again. Both models over one; a note only the piano model hears an octave over one both hear is its doubling; then the line's continuity; then the written melody.
10. **Balance.** Render the performance with both hands and nothing else, as played, then `balance TUNEDIR TAKE --write`, build again, render again and run it without `--write`: dynamics near x1.00, the left hand near 0 dB against the right.

## Transcribing a horn solo

A saxophone or trumpet is one voice, so its line comes from a pitch track, not the piano note models. Steps 2, 5 and 7
to 9 above stay the same; the others change:

1. **Stems.** Split the record into BS-Roformer-SW's six stems (bass, drums, guitar, piano, vocals, other); a horn lands
   in "other" (or "vocals"), with some of the guitar's or piano's bleed. Check by the stems' levels over time which one
   holds it.
2. **Pitch.** `line-pitch HORN.wav T0 T1 --low Ab2 --high C6` (the instrument's sounding range) and
   `basic-pitch-notes HORN.wav` into each section's folder (both may cover the whole record).
3. **The line.** `horn-line` writes `line.json`: slurred notes from the pitch's moves, tongued ones from attacks
   basic-pitch hears too, scoops and vibrato smoothed out, octave errors and bleed checked against each semitone's level.
4. **Grids out of time.** A rubato intro or a free ending gets `rubato-grid STEMS LAYOUT T_START T_END` (the chords
   aligned to the guitar, piano and bass; `--pin` where a chord's attack is clear), with `"smooth": false`. Sections
   either side share beats with `--pickup-from` and `--after-from`.
5. **Build.** `"soloist": "horn"` on each section in `transcription.json`: the build quantizes `line.json` (repeats
   within 0.12 beat are one note, not 0.3; `--precise 0.07`: each note written within 70 ms of where it was played on
   the simplest straight grid that does it, and ended where it stops sounding, with a rest after a breath of 0.2 s or
   more) and plays it with `perform-line`; no chord tones or left hand.

## Modules

| Module | What it does |
|---|---|
| `core` | Audio decoding, spectra, peak picking, pitches, beat grids, charts and spelling, the evidence folder, file formats |
| `separate` | Isolates the piano, bass and drums from a recording |
| `notes` | Note models on a stem, attacks, and the right-hand line out of their notes |
| `rhythm` | Tempo, beat tracking, finding beat 1, head grids, ritardando endings |
| `harmony` | Key estimates and chart transpositions |
| `notation` | The melody text format to MusicXML, quantizing a line, chord tones, the left-hand staff |
| `parts` | The record's bass and drums, the performance, the hands' balance |
| `analysis` | A track's profile, its bar-by-bar timeline, a band's structure from stems |
| `review` | Bar-by-bar evidence, transcription diffs, coverage, corrections |
| `transcription` | The transcription folder and its build |

## Development

```bash
.venv/bin/python -m unittest discover -s tests
```

The tests use made-up audio and charts only.
