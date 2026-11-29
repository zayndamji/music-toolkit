# musictoolkit

Command-line tools and a Python library for analyzing, transcribing and notating music from recordings.

musictoolkit takes a recording apart and writes down what was played. It separates the instruments, finds the beat grid, transcribes a soloist's line and the bass and drums, measures how a band plays bar by bar, and writes the result as MusicXML. Every tool takes the meter, form and key from a chart, so none is tied to one song or style.

This is an early version: the modules below are being filled in, and `musictoolkit --help` lists the commands available.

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

Model weights download on first use or by the command that needs them. They are never part of this repo.

## Use

```bash
musictoolkit --help
musictoolkit <command> --help
musictoolkit text-to-musicxml head.txt      # a typed melody to MusicXML
```

`python -m musictoolkit` works the same. Every command takes its inputs as arguments and writes its output to `-o`, by default next to the input. Settings are long flags with defaults, never environment variables. A problem with the input stops the command with a one-line message.

| Command | What it does |
|---|---|
| `analyze-profile` | Measures a track's average profile: tempo, swing, bar 1, onsets per band on 6 steps a beat, band balance, loudness per form bar, how busy, varied, loud and wide each band is |
| `analyze-timeline` | Follows a track bar by bar on a drift-corrected grid: variety, timing spread, swing and accents per chorus, cymbals, comping register, fills, crashes, and the per-bar energy arc |
| `analyze-stems` | Measures a band's structure from its stems: kick, snare, ride, piano and bass per bar, comping spells, how the ride and piano repeat, snare answering piano |
| `text-to-musicxml` | Writes a melody typed in a short text format (notes, chords, sections, triplets to 32nd triplets, two voices) as MusicXML |

As a library:

```python
from musictoolkit.core import audio, spectrum, peaks, grid

x = audio.decode("take.wav", 22050)
S, freqs = spectrum.stft_magnitude(x, 22050, 1024, 128)
env = spectrum.band_flux(S, freqs, 6000, 11000)      # cymbal onsets
hits = peaks.mean_std_peaks(env)
beat = grid.BeatGrid.read("beats.json").beat_of(12.5)
```

## Modules

| Module | What it does |
|---|---|
| `core` | Audio decoding, spectra and onsets, the layout chart, note spelling, file formats |
| `separate` | Isolates the piano, bass and drums from a recording |
| `notes` | Runs note models on a stem and picks one melodic line out of their notes |
| `rhythm` | Beat tracking, finding beat 1, re-anchoring grids, ritardando endings |
| `harmony` | Chord symbols, chord tones, key estimates, chord-tone fits against audio |
| `notation` | Quantizes a line to the beat grid, turns a short text format into MusicXML |
| `parts` | A bass line from pitch tracking, drum hits classified by sound |
| `analysis` | Tempo, swing, onset profiles, and how a performance changes bar by bar |
| `review` | Bar-by-bar evidence, transcription diffs, coverage of a stem's attacks |

## Development

```bash
.venv/bin/python -m unittest discover -s tests
```
