"""Shared building blocks for every tool, in numpy (librosa only for `audio.load`).

- audio: decode a file with ffmpeg, or load it through librosa
- spectrum: magnitude spectra, frame times, band onset envelopes
- peaks: local maxima, spacing peaks apart, refining them between frames, running statistics
- pitch: MIDI numbers, note names, frequencies, spectrum bins near a pitch
- grid: beat grids (beats.json), times to beats and back
- chart: chord charts and layout charts, chords per bar, note spelling by chord and key
- evidence: a section's evidence folder, the files a transcription is built from
- formats: the JSON files the tools pass between them
"""
