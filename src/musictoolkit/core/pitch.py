"""Pitches: MIDI numbers, note names and frequencies."""

import numpy as np

NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
NATURAL = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def name(midi):
    """A MIDI note as a name with flats and its octave: 60 is "C4", 63 "Eb4"."""
    midi = int(midi)
    return NAMES[midi % 12] + str(midi // 12 - 1)


def midi(note):
    """A note name as MIDI: a letter, any number of "b" or "#", and an octave ("C4" 60, "Bb2" 46, "F##3" 55)."""
    letter, rest = note[0], note[1:]
    alter = 0
    while rest and rest[0] in "b#":
        alter += -1 if rest[0] == "b" else 1
        rest = rest[1:]
    return 12 * (int(rest) + 1) + NATURAL[letter] + alter


def hz(midi, a4=440.0):
    """Frequency of a MIDI pitch (any real number)."""
    return a4 * 2 ** ((np.asarray(midi) - 69) / 12)


def midi_of_hz(f, a4=440.0):
    """MIDI pitch (real) of a frequency."""
    return 69 + 12 * np.log2(np.asarray(f) / a4)


def bins_near(freqs, f0, tol=0.03):
    """Mask of the spectrum bins within `tol` (a share of f0) of frequency f0; the nearest bin when none is."""
    b = (freqs > f0 * (1 - tol)) & (freqs < f0 * (1 + tol))
    if not b.any():
        d = np.abs(freqs - f0)
        b = d == d.min()
    return b
