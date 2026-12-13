"""Chord charts: meter, form and chords per bar, and spelling a note by its chord and key.

A chart is JSON:
  {"key": "F" or "Dm", "beatsPerBar": 4,
   "intro": {"bars": [...]}, "form": [{"label": "A", "bars": ["F7", "Bb7 / F7 /", "2/4 C7", ...]}, ...],
   "ending": [{"bars": [...]}]}
A bar is one chord for the bar, one token per beat ("/" holds the chord before), two chords splitting the bar
(3+2 in 5/4), "%" for the bar before, and may start with its own meter ("2/4 G7": two beats in a 4/4 tune).

A layout chart is a chart reduced to one pickup bar (`intro.bars[0]`) and one chorus of form sections: the frame a
section of a recording is measured in (`Layout`). `Sheet` reads a whole chart as printed bars.
"""

import json
import re

METER = re.compile(r"^([1-7])/4$")


def meter_of(text):
    """(beats, chord text) of a bar: its own meter's beats when its first token names one ("2/4 G7"), else None."""
    toks = text.split()
    m = METER.match(toks[0]) if toks else None
    return (int(m.group(1)), " ".join(toks[1:])) if m else (None, text)

NAT = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
LETTERS = "CDEFGAB"
FIFTHS = {"Cb": -7, "Gb": -6, "Db": -5, "Ab": -4, "Eb": -3, "Bb": -2, "F": -1, "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7}
MINOR = {"Ab": "Cb", "Eb": "Gb", "Bb": "Db", "F": "Ab", "C": "Eb", "G": "Bb", "D": "F", "A": "C", "E": "G", "B": "D", "F#": "A", "C#": "E", "G#": "B", "D#": "F#"}


def _repeats(bars, last=None):
    """Bar texts with each "%" replaced by the bar before it (`last` before the first)."""
    out = []
    for text in bars:
        text = last if text.strip() == "%" and last is not None else text
        out.append(text); last = text
    return out


def _chart(source):
    """A chart from a path or an already-parsed dict."""
    if isinstance(source, dict):
        return source
    with open(source) as f:
        return json.load(f)


class Layout:
    def __init__(self, source):
        """`source`: a layout chart's path, or the chart as a dict."""
        c = _chart(source)
        self.chart = c
        self.beats = int(c["beatsPerBar"])
        intro = c["intro"]["bars"][0] if c.get("intro") else None
        self.form = _repeats([b for s in c["form"] for b in s["bars"]], intro)    # "%" is the bar before
        self.form_len = len(self.form)
        self.pickup = intro if intro is not None else self.form[-1]
        key = c["key"]
        self.key = MINOR[key[:-1]] if key.endswith("m") else key      # the relative major names the signature
        self.fifths = FIFTHS[self.key]
        # each section's first bar within the chorus, for labels: [(bar from 1, label)]
        starts, n = [], 1
        for s in c["form"]:
            starts.append((n, s["label"])); n += len(s["bars"])
        self.section_starts = starts

    def bar_text(self, k):
        """Chord text of section bar k (with its own meter, if any): 0 is the pickup bar, 1 the form's first bar,
        wrapping each chorus."""
        return self.pickup if k <= 0 else self.form[(k - 1) % self.form_len]

    def bar_beats(self, k):
        """Beats in section bar k: its own meter, else the chart's."""
        return meter_of(self.bar_text(k))[0] or self.beats

    def downbeat(self, k):
        """Beats from bar 1's downbeat (the section's beat 0) to section bar k's: -bar_beats(0) for the pickup bar.
        In one meter, beats x (k - 1)."""
        if k <= 0: return -self.bar_beats(0)
        if not hasattr(self, "_starts"):
            self._starts = [0]
            for j in range(1, self.form_len + 1): self._starts.append(self._starts[-1] + self.bar_beats(j))
        c, r = divmod(k - 1, self.form_len)
        return c * self._starts[-1] + self._starts[r]

    def locate(self, b):
        """(section bar, beat in it) of section beat b (beat 0 = bar 1's downbeat); before the pickup bar is bar 0."""
        if b < 0: return 0, b + self.bar_beats(0)
        k = 1
        while self.downbeat(k + 1) <= b: k += 1
        return k, b - self.downbeat(k)

    def chords(self, k):
        """[(beat, symbol)] of section bar k, as a chart lays a bar out."""
        return bar_chords(self.bar_text(k), self.beats)

    def chord_at(self, k, beat):
        return [s for b, s in self.chords(k) if b <= beat + 1e-6][-1]

    def signature(self):
        """Letter -> alteration in the key signature (-1 flat, 1 sharp)."""
        order = "BEADGCF" if self.fifths < 0 else "FCGDAEB"
        return {l: (-1 if self.fifths < 0 else 1) for l in order[:abs(self.fifths)]}


def bar_chords(text, beats):
    """[(beat, symbol)] for a bar's text in the chart format: one chord for the bar, one token per beat ("/" holds
    the chord before), two chords split the bar (3+2 in 5/4), or "%" for the bar before (callers pass real text). A bar
    in its own meter ("2/4 G7") places its chords in its own beats."""
    own, text = meter_of(text)
    beats = own or beats
    toks = text.split()
    if len(toks) == 1: return [(0, toks[0])]
    if len(toks) == beats: return [(i, t) for i, t in enumerate(toks) if t != "/"]
    if len(toks) == 2: return [(0, toks[0]), ({4: 2, 5: 3, 3: 2, 6: 3}.get(beats, beats // 2), toks[1])]
    raise ValueError(f"can't place the chords of bar '{text}' in {beats}/4")


def root_of(symbol):
    s = symbol.split("/")[0]
    acc = 1 if s[1:2] == "#" else -1 if s[1:2] == "b" else 0
    return s[0], (NAT[s[0]] + acc) % 12, s[1 + (acc != 0):]


def degrees(symbol):
    """Interval (semitones from the root) -> degree (0 root ... 6 seventh) the note is spelled as over this chord:
    black-key intervals on the flat side (b9, b3, b6, b7), the tritone as #11 on major and dominant chords and b5 on
    half-diminished and diminished ones, the sixth of a diminished seventh as bb7."""
    _, _, q = root_of(symbol)
    d = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4, 8: 5, 9: 5, 10: 6, 11: 6}
    half_dim = q.startswith("m7b5") or "ø" in q
    dim = q.startswith("dim") or q.startswith("°") or q.startswith("o")
    minor = q.startswith("m") and not q.startswith("maj")
    if half_dim or dim or minor or "b5" in q: d[6] = 4
    if dim: d[9] = 6
    return d


def spelled_by_chord(symbol):
    """The intervals spelled as degrees of the chord: its own tones, the alterations its symbol names, and the usual
    tensions of its kind. Anything else is a passing note and follows the key."""
    _, _, q = root_of(symbol)
    half_dim = q.startswith("m7b5") or "ø" in q
    dim = q.startswith("dim") or q.startswith("°") or q.startswith("o")
    major = q.startswith("maj") or q.startswith("^") or q.startswith("Δ") or q.startswith("6") or q == ""
    minor = q.startswith("m") and not q.startswith("maj") and not half_dim
    if half_dim: ivs = {0, 3, 6, 10, 1, 2, 5, 8}
    elif dim: ivs = {0, 3, 6, 9}
    elif minor: ivs = {0, 3, 7, 10, 2, 5, 8, 9, 11 if "maj" in q else 10}
    elif major: ivs = {0, 4, 7, 11, 9, 2, 6}
    else: ivs = {0, 4, 7, 10, 1, 2, 3, 6, 9}          # dominant
    for alt, iv in {"b9": 1, "#9": 3, "#11": 6, "b13": 8, "#5": 8, "b5": 6}.items():
        if alt in q: ivs.add(iv)
    if re.search(r"(?<![b#])13", q): ivs.add(9)            # a natural 13 (not the 13 of b13)
    return ivs


def spell(midi, chord, layout):
    """(step, alter, octave) for a note, spelled as its degree over the chord (`degrees`: Cb as the b9 of Bb7 or the
    b5 of Fm7b5, F# as the third of D7, Ab as the b13 of C7(#5)) when it is one of the chord's own notes or tensions
    (`spelled_by_chord`); a passing note, or one that would need a double accidental, as a white key natural and a
    black key flat in a flat key, sharp in a sharp key; in C (or A minor) sharp over a sharp root (F#m7b5), else flat,
    as lead sheets in C write it (Db over Abmaj7, not C#)."""
    pc = midi % 12
    letter, rpc, _ = root_of(chord)
    iv = (pc - rpc) % 12
    if iv in spelled_by_chord(chord):
        st = LETTERS[(LETTERS.index(letter) + degrees(chord)[iv]) % 7]
        al = (pc - NAT[st] + 6) % 12 - 6
        if abs(al) <= 1:
            return st, al, (midi - NAT[st] - al) // 12 - 1
    if pc in (0, 2, 4, 5, 7, 9, 11):
        st, al = {0: "C", 2: "D", 4: "E", 5: "F", 7: "G", 9: "A", 11: "B"}[pc], 0
    elif layout.fifths < 0 or (layout.fifths == 0 and "#" not in chord.split("/")[0][1:2]):
        st, al = {1: "D", 3: "E", 6: "G", 8: "A", 10: "B"}[pc], -1
    else:
        st, al = {1: "C", 3: "D", 6: "F", 8: "G", 10: "A"}[pc], 1
    return st, al, (midi - NAT[st] - al) // 12 - 1


def printed_sections(c):
    """A chart's sections in the order the lead sheet prints them, as the site lays them out (`normalizeChart`): the
    intro, the form, then from `arrangement` the bars after the head, the solo sections (its own, or copies of the form
    when there is an out-head; form indexes without one print nothing new), the out-head; then the ending. A chart in the
    older shape keeps `intro`, `form` and `ending` at the top."""
    a = c.get("arrangement") or {}
    intro = a.get("intro") or c.get("intro")
    out = ([intro] if intro else []) + list(c["form"]) + list(a.get("afterHead", []))
    solos = a.get("solos")
    out_head = a.get("outHead") or []
    if solos is None and out_head: solos = list(range(len(c["form"])))
    for item in solos or []:
        if not isinstance(item, int): out.append(item)
        elif out_head: out.append(c["form"][item])
    out += list(out_head)
    return out + list(a.get("ending") or c.get("ending") or [])


class Sheet:
    """The tune's chart.json as printed bars, in playing order (intro, form sections, ending; a section with
    `sheetBar` reuses earlier bars and prints none of its own), with its meter and key: chords for any printed bar."""

    def __init__(self, source):
        """`source`: a chart's path, or the chart as a dict."""
        c = _chart(source)
        self.beats = int(c["beatsPerBar"])
        key = c["key"]
        self.key = MINOR[key[:-1]] if key.endswith("m") else key
        self.fifths = FIFTHS[self.key]
        self.bars = []
        for s in printed_sections(c):
            if s.get("sheetBar"): continue
            self.bars += _repeats(s["bars"], self.bars[-1] if self.bars else None)

    def chord_at(self, bar, beat):
        """The chord sounding at a beat of a printed bar (from 1)."""
        return [s for b, s in bar_chords(self.bars[bar - 1], self.beats) if b <= beat + 1e-6][-1]

    def bar_beats(self, bar):
        """Beats in a printed bar (from 1): its own meter, else the chart's."""
        return meter_of(self.bars[bar - 1])[0] or self.beats

    def start(self, bar):
        """Beats from printed bar 1's downbeat to this printed bar's (from 1), each bar by its own length."""
        return sum(self.bar_beats(b) for b in range(1, bar))
