"""A melody typed in a short text format, written as MusicXML (a lead sheet: notes, chord symbols, sections).

  musictoolkit text-to-musicxml head.txt                 writes head.musicxml next to it
  musictoolkit text-to-musicxml tune.head.txt -o out.musicxml

The text format, one directive or bar per line (a line starting with "#" is a comment):

  key: D           key signature of what you're typing, as a major key
  transpose: -M2   optional: interval to the output (-M2 turns a B-flat part into concert)
  per-line: 4      bars per printed line (default 4)
  time: 3/4        optional: beats per bar, in quarter notes (default 4/4)
  title: Name      optional: the work title (default: the folder of head.txt, or the file's name)
  @Intro [C/G] r/2 [Ab7(#5)/Gb] r/2     one bar: "@Label" starts a section,
  [Dmaj7] A4/1~                          "[Chord]" sits on the next note or rest

Notes are a letter and octave read against the key signature, like reading the sheet: in D, "F5" means F-sharp.
Add "!n", "!s", "!b" or "!x" for a natural, sharp, flat or double sharp; it lasts to the end of the bar for that
note, as in printed music. "r" is a rest. Durations: 1 whole, 2 half, 4 quarter, 8 eighth, 16 sixteenth, 32
thirty-second, a "." after any of them for dotted, and "t4", "t8", "t16" or "t32" for triplets. "~" ties into the
next note. "A4+C5+E5/4" is a chord: notes struck together, lowest first.

Each bar must add up to the time signature. A bar of another length starts with its meter ("@Vamp 2/4 [G7] r/2",
or "2/4 [G7] r/2"): that bar alone, its time signature printed, and the meter's again on the bar after. A bar in two
voices puts "&&" between them: the first voice (stems up, with the chord symbols) then the second (stems down), each
adding up to a full bar; accidentals carry within a voice only. Triplets get one bracket per beat's run (to the beat
line or the first note that isn't a triplet); a quarter-note triplet's bracket spans its two beats. Accidentals in
the output are worked out again for the output key, so transposed parts read correctly.
"""

import re
from pathlib import Path

from ..errors import InputError

COMMAND = "text-to-musicxml"
HELP = "Write a melody typed in a short text format as MusicXML"

STEPS = "CDEFGAB"
STEP_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
FIFTHS = {"Cb": -7, "Gb": -6, "Db": -5, "Ab": -4, "Eb": -3, "Bb": -2, "F": -1, "C": 0, "G": 1, "D": 2, "A": 3,
          "E": 4, "B": 5, "F#": 6, "C#": 7}
ORDER_SHARPS = "FCGDAEB"
INTERVALS = {"P1": (0, 0), "m2": (1, 1), "M2": (1, 2), "m3": (2, 3), "M3": (2, 4), "P4": (3, 5), "A4": (3, 6),
             "d5": (4, 6), "P5": (4, 7), "m6": (5, 8), "M6": (5, 9), "m7": (6, 10), "M7": (6, 11), "P8": (7, 12)}
# Durations in divisions at 12 a quarter note: eighths, sixteenths and every triplet fit. A melody with 32nds uses
# 24 a quarter (`_durations`), so other melodies' MusicXML stays as it was.
DUR = {"1": (48, "whole"), "2": (24, "half"), "4": (12, "quarter"), "8": (6, "eighth"), "16": (3, "16th"),
       "t4": (8, "quarter"), "t8": (4, "eighth"), "t16": (2, "16th"), "t32": (1, "32nd")}
# Chord quality as typed: (MusicXML kind, degrees as (value, alter, type))
KINDS = {
    "": ("major", []), "m": ("minor", []), "7": ("dominant", []), "m7": ("minor-seventh", []),
    "maj7": ("major-seventh", []), "6": ("major-sixth", []), "m6": ("minor-sixth", []), "9": ("dominant-ninth", []),
    "m9": ("minor-ninth", []), "maj9": ("major-ninth", []), "13": ("dominant-13th", []),
    "69": ("major-sixth", [(9, 0, "add")]), "6/9": ("major-sixth", [(9, 0, "add")]),
    "7(#5)": ("augmented-seventh", []), "7(b9)": ("dominant", [(9, -1, "add")]), "7(#9)": ("dominant", [(9, 1, "add")]),
    "7(#11)": ("dominant", [(11, 1, "add")]), "9(#11)": ("dominant-ninth", [(11, 1, "add")]),
    "m7b5": ("half-diminished", []), "dim7": ("diminished-seventh", []), "dim": ("diminished", []),
    "sus4": ("suspended-fourth", []), "7sus4": ("dominant", [(4, 0, "add"), (3, 0, "subtract")]),
    "7(b13)": ("dominant", [(13, -1, "add")]), "7(b9b13)": ("dominant", [(9, -1, "add"), (13, -1, "add")]),
    "7(#5#9)": ("augmented-seventh", [(9, 1, "add")]), "7(b5)": ("dominant", [(5, -1, "alter")]),
    "7(#9#5)": ("augmented-seventh", [(9, 1, "add")]), "7(b9#5)": ("augmented-seventh", [(9, -1, "add")]),
    "13(b9)": ("dominant-13th", [(9, -1, "add")]), "maj7(#11)": ("major-seventh", [(11, 1, "add")]),
    "mMaj7": ("major-minor", []), "m(maj7)": ("major-minor", []), "m11": ("minor-11th", []),
    "7alt": ("augmented-seventh", [(9, 1, "add")]),
    "m69": ("minor-sixth", [(9, 0, "add")]), "m6/9": ("minor-sixth", [(9, 0, "add")]),
    "13(#11)": ("dominant-13th", [(11, 1, "add")]), "7(#9#11)": ("dominant", [(9, 1, "add"), (11, 1, "add")]),
    "9sus4": ("dominant-ninth", [(4, 0, "add"), (3, 0, "subtract")]),
    # The b5 added, not altered: a lead sheet shows "(alt b5)" for an altered degree.
    "7(b9b5)": ("dominant", [(9, -1, "add"), (5, -1, "add")]),
}
# The same qualities typed without parentheses, as charts write them ("G7b9").
KINDS.update({q.replace("(", "").replace(")", ""): v for q, v in list(KINDS.items()) if "(" in q})
ACCIDENTAL = {-2: "flat-flat", -1: "flat", 0: "natural", 1: "sharp", 2: "double-sharp"}


def fifths_alters(fifths):
    """The key signature's alteration per letter, from MusicXML <fifths> (-3: B, E and A flat)."""
    alters = dict.fromkeys("CDEFGAB", 0)
    for step in ("FCGDAEB" if fifths > 0 else "BEADGCF")[:abs(fifths)]:
        alters[step] = 1 if fifths > 0 else -1
    return alters


def respell_accidentals(notes_xml, fifths):
    """One voice's notes of a measure (MusicXML, in order) with every <accidental> worked out again, by the rules
    `to_musicxml` writes: a sign where a note's alteration differs from the key or from the last one shown on its
    letter and octave in the bar; none on a note a tie ends on, after which that letter shows its sign again.
    For notes added to a written measure (chord tones), so each gets its own sign and not a copy of its line note's."""
    key, shown = fifths_alters(fifths), {}

    def one(m):
        n = re.sub(r"<accidental>[^<]*</accidental>", "", m.group(0))
        p = re.search(r"<step>([A-G])</step>(?:\s*<alter>(-?\d+)</alter>)?\s*<octave>(\d)</octave>", n)
        if not p:
            return n
        step, alter, at = p.group(1), int(p.group(2) or 0), (p.group(1), p.group(3))
        if '<tie type="stop"/>' in n:
            shown[at] = None if alter != key[step] else alter
            return n
        if alter != shown.get(at, key[step]):
            n = re.sub(r"(</type>(?:\s*<dot/>)*)", lambda d: d.group(1) + f"<accidental>{ACCIDENTAL[alter]}</accidental>", n, count=1)
        shown[at] = alter
        return n

    return re.sub(r"<note\b[^>]*>.*?</note>", one, notes_xml, flags=re.S)


def _durations(text):
    """(divisions per quarter, duration table) for a melody: doubled when it has 32nds."""
    if not re.search(r"/32\b", text):
        return 12, DUR
    dur = {k: (2 * d, t) for k, (d, t) in DUR.items()}
    dur["32"] = (3, "32nd")
    return 24, dur


def key_alters(key):
    """Alteration of each step in a major key's signature."""
    f = FIFTHS[key]
    alters = {s: 0 for s in STEPS}
    for s in (ORDER_SHARPS[:f] if f > 0 else ORDER_SHARPS[::-1][:-f]):
        alters[s] = 1 if f > 0 else -1
    return alters


def transpose_pitch(step, alter, octave, interval):
    """Move (step, alter, octave) by an interval given as (diatonic steps, semitones), either direction."""
    if not interval:
        return step, alter, octave
    steps, semis = interval
    i = STEPS.index(step) + steps
    new_step, new_octave = STEPS[i % 7], octave + i // 7
    old = octave * 12 + STEP_PC[step] + alter
    new_alter = old + semis - (new_octave * 12 + STEP_PC[new_step])
    return new_step, new_alter, new_octave


def parse_interval(text):
    """An interval such as "-M2" or "+m3" as (diatonic steps, semitones)."""
    m = re.fullmatch(r"([+-]?)([PMmAd]\d)", text.strip())
    if not m or m.group(2) not in INTERVALS:
        raise InputError(f"bad transpose interval {text!r}; use e.g. -M2 or +m3")
    steps, semis = INTERVALS[m.group(2)]
    return (-steps, -semis) if m.group(1) == "-" else (steps, semis)


def name_of(step, alter):
    return step + ("#" * alter if alter > 0 else "b" * -alter)


def harmony(symbol, interval):
    """A chord symbol ("Ab7(#5)/Gb") as a MusicXML <harmony>."""
    m = re.fullmatch(r"([A-G])([#b]?)(.*?)(?:/([A-G])([#b]?))?", symbol)
    if not m:
        raise InputError(f"can't read chord {symbol!r}")
    root, racc, quality, bass, bacc = m.groups()
    quality = quality.replace(",", "")  # "7(#5,#9)" as charts write it
    if quality not in KINDS:
        raise InputError(f"unknown chord quality {quality!r} in {symbol!r}")
    kind, degrees = KINDS[quality]
    acc = lambda a: {"#": 1, "b": -1}.get(a, 0)
    rs, ra, _ = transpose_pitch(root, acc(racc), 4, interval)
    out = f"<harmony><root><root-step>{rs}</root-step>" + (f"<root-alter>{ra}</root-alter>" if ra else "") + "</root>"
    out += f'<kind text="{quality}">{kind}</kind>'
    if bass:
        bs, ba, _ = transpose_pitch(bass, acc(bacc), 4, interval)
        out += f"<bass><bass-step>{bs}</bass-step>" + (f"<bass-alter>{ba}</bass-alter>" if ba else "") + "</bass>"
    for value, alter, typ in degrees:
        out += (f"<degree><degree-value>{value}</degree-value><degree-alter>{alter}</degree-alter>"
                f"<degree-type>{typ}</degree-type></degree>")
    return out + "</harmony>"


def _voice(text, num, v, stem, interval, in_alters, out_alters, tied, div, dur_table):
    """One voice of a bar: MusicXML notes (and chord symbols) and its length in divisions. Accidentals last to the
    end of the bar within the voice. `tied` carries each voice's open tie into the next bar: the (step, octave,
    alter) it ties from, so a note tied over a barline keeps its accidental, as in printed music."""
    notes, total, read, shown = [], 0, {}, {}
    group, group_end, last_t = 0, 0, None  # an open triplet bracket, where it must end (divisions), its last note

    def close(i):
        """End the open bracket on note i (already written)."""
        n = notes[i]
        notes[i] = (n.replace("</notations>", '<tuplet type="stop"/></notations>') if "<notations>" in n
                    else n.replace("</note>", '<notations><tuplet type="stop"/></notations></note>'))

    toks = []
    for tok in re.findall(r"\[[^\]]+\]|\S+", text):
        # A chord: "A4+C5+E5+G5/2." is four notes struck together (MusicXML <chord/>), lowest first.
        if "+" in tok and not tok.startswith("["):
            pitches, d = tok.rsplit("/", 1)
            toks += [("&" if i else "") + f"{q}/{d}" for i, q in enumerate(pitches.split("+"))]
        else:
            toks.append(tok)
    for tok in toks:
        member = tok.startswith("&")
        tok = tok.lstrip("&")
        if tok.startswith("["):
            notes.append(harmony(tok[1:-1], interval))
            continue
        tie = tok.endswith("~")
        tok = tok.rstrip("~")
        m = re.fullmatch(r"(r|[A-G]\d)(?:!([nsbx]))?/(t32|t16|t4|t8|32|16|8|4|2|1)(\.?)", tok)
        if not m or m.group(3) not in dur_table:
            raise InputError(f"bar {num}: can't read {tok!r}")
        pitch, mark, d, dot = m.groups()
        dur, typ = dur_table[d]
        if dot:
            dur = dur * 3 // 2
        if not member:
            total += dur
        x = "<note>" + ("<chord/>" if member else "")
        if pitch == "r":
            x += "<rest/>"
        else:
            step, octave = pitch[0], int(pitch[1])
            if mark:
                read[(step, octave)] = {"n": 0, "s": 1, "b": -1, "x": 2}[mark]
            alter = read.get((step, octave), in_alters[step])
            # The note a tie ends on is the same pitch: the accidental carries over the barline (only this note).
            if tied[v] and not mark and tied[v][:2] == (step, octave):
                alter = tied[v][2]
            ostep, oalter, ooct = transpose_pitch(step, alter, octave, interval)
            x += (f"<pitch><step>{ostep}</step>" + (f"<alter>{oalter}</alter>" if oalter else "")
                  + f"<octave>{ooct}</octave></pitch>")
        x += f"<duration>{dur}</duration>"
        if pitch != "r" and tied[v]:
            x += '<tie type="stop"/>'
        if tie and pitch != "r":
            x += '<tie type="start"/>'
        x += f"<voice>{v}</voice><type>{typ}</type>" + ("<dot/>" if dot else "")
        if pitch != "r":
            current = shown.get((ostep, ooct), out_alters[ostep])
            if oalter != current and not tied[v]:
                x += f"<accidental>{ACCIDENTAL[oalter]}</accidental>"
            # A tied note's accidental isn't printed in this bar, so a later note of its letter shows its own:
            # the same flat or sharp again, or a courtesy natural.
            shown[(ostep, ooct)] = None if tied[v] and oalter != out_alters[ostep] else oalter
        if stem and pitch != "r":
            x += f"<stem>{stem}</stem>"
        notations = []
        if d.startswith("t") and not member:
            x += "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>"
            if not group:
                start = total - dur
                group, group_end = 1, start + (3 * dur if d == "t4" else div - start % div)
                notations.append('<tuplet type="start" bracket="yes"/>')
            last_t = len(notes)
            if total >= group_end:
                notations.append('<tuplet type="stop"/>')
                group = 0
        elif not member and group:
            close(last_t)
            group = 0
        if pitch != "r" and tied[v]:
            notations.append('<tied type="stop"/>')
        if tie and pitch != "r":
            notations.append('<tied type="start"/>')
        if notations:
            x += "<notations>" + "".join(notations) + "</notations>"
        notes.append(x + "</note>")
        if pitch != "r":
            tied[v] = (step, octave, alter) if tie else None
    if group:
        close(last_t)
    return notes, total


def to_musicxml(text, title=""):
    """MusicXML (a string) for a melody in the text format. A "title:" line in the text overrides `title`."""
    div, dur_table = _durations(text)
    key, interval, per_line, beats, bars = "C", None, 4, 4, []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.fullmatch(r"(key|transpose|per-line|time|title):\s*(.+)", line)
        if m:
            name, value = m.groups()
            if name == "key":
                key = value.strip()
            elif name == "transpose":
                interval = parse_interval(value)
            elif name == "per-line":
                per_line = int(value)
            elif name == "time":
                t = re.fullmatch(r"(\d+)/4", value.strip())
                if not t:
                    raise InputError(f"bad time {value!r}; use e.g. 3/4")
                beats = int(t.group(1))
            else:
                title = value.strip()
            continue
        bars.append(line)
    if key not in FIFTHS:
        raise InputError(f"unknown key {key!r}; use a major key such as Bb or F#")

    in_alters = key_alters(key)
    out_key = name_of(*transpose_pitch(key[0], {"#": 1, "b": -1}.get(key[1:2], 0), 4, interval)[:2])
    if out_key not in FIFTHS:
        raise InputError(f"output key {out_key} has no simple signature; transpose another way")
    out_alters = key_alters(out_key)

    measures, tied, prev_beats = [], {1: None, 2: None}, beats
    for num, text_bar in enumerate(bars, 1):
        section = None
        if text_bar.startswith("@"):
            section, _, text_bar = text_bar[1:].partition(" ")
        own = re.match(r"([1-7])/4\s+", text_bar)
        bar_beats = int(own.group(1)) if own else beats
        if own:
            text_bar = text_bar[own.end():]
        parts = [p.strip() for p in text_bar.split("&&")]
        if len(parts) > 2:
            raise InputError(f"bar {num}: at most two voices")
        notes = []
        for v, part in enumerate(parts, 1):
            if v == 2:
                notes.append(f"<backup><duration>{bar_beats * div}</duration></backup>")
            stem = ("up" if v == 1 else "down") if len(parts) == 2 else None
            xml, total = _voice(part, num, v, stem, interval, in_alters, out_alters, tied, div, dur_table)
            if total != bar_beats * div:
                raise InputError(f"bar {num} voice {v} adds up to {total / div} beats, not {bar_beats}: {part}")
            notes += xml
        head = '<print new-system="yes"/>' if num > 1 and (num - 1) % per_line == 0 else ""
        if num == 1:
            head += (f"<attributes><divisions>{div}</divisions><key><fifths>{FIFTHS[out_key]}</fifths></key>"
                     f"<time><beats>{bar_beats}</beats><beat-type>4</beat-type></time>"
                     "<clef><sign>G</sign><line>2</line></clef></attributes>")
        elif bar_beats != prev_beats:
            head += f"<attributes><time><beats>{bar_beats}</beats><beat-type>4</beat-type></time></attributes>"
        prev_beats = bar_beats
        if section:
            head += (f'<direction placement="above"><direction-type><rehearsal>{section}</rehearsal>'
                     "</direction-type></direction>")
        next_section = num < len(bars) and bars[num].lstrip().startswith("@")
        tail = ""
        if num == len(bars):
            tail = '<barline location="right"><bar-style>light-heavy</bar-style></barline>'
        elif next_section:
            tail = '<barline location="right"><bar-style>light-light</bar-style></barline>'
        measures.append(f'<measure number="{num}">{head}{"".join(notes)}{tail}</measure>')

    return ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE score-partwise PUBLIC '
            '"-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">\n'
            '<score-partwise version="4.0">'
            f"<work><work-title>{title}</work-title></work>"
            '<part-list><score-part id="P1"><part-name>Melody</part-name></score-part></part-list>'
            f'<part id="P1">{"".join(measures)}</part></score-partwise>\n')


def default_title(path):
    """The title for a file without a "title:" line: the folder of head.txt, else the name before .head.txt / .txt."""
    path = Path(path)
    if path.name == "head.txt":
        return path.resolve().parent.name
    return re.sub(r"(\.head)?\.txt$", "", path.name)


def default_out(path):
    """head.txt -> head.musicxml, tune.head.txt -> tune.musicxml, melody.txt -> melody.musicxml."""
    path = Path(path)
    if path.name == "head.txt":
        return path.with_name("head.musicxml")
    return path.with_name(re.sub(r"(\.head)?\.txt$", "", path.name) + ".musicxml")


def add_arguments(p):
    p.add_argument("text", help="the melody in the text format")
    p.add_argument("-o", "--out", help="MusicXML file to write (default: next to the input, .musicxml)")
    p.add_argument("--title", help="work title when the text has no title: line (default: from the file's name)")


def run(args):
    src = Path(args.text)
    try:
        text = src.read_text()
    except OSError as e:
        raise InputError(f"can't read {src}: {e.strerror}")
    out = Path(args.out) if args.out else default_out(src)
    out.write_text(to_musicxml(text, args.title if args.title is not None else default_title(src)))
    print(f"wrote {out}")
