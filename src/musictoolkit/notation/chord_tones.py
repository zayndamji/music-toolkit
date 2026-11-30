"""Add a pianist's right-hand chord tones to the printed line: the octaves and the notes voiced under the melody.

  musictoolkit chord-tones HEAD.musicxml FIRST BARS CHART.json [--skip-first] [--confirm-up] [-e EVIDENCE]

Run before `perform`.

For each printed right-hand note of measures FIRST (the section's pickup bar) to FIRST + BARS: its onset in the piano
model's notes (same pitch, near where the notation puts it plus the local timing offset), then the notes struck
with it (within 40 ms) an octave above it, or under it down to F4, that basic-pitch found too (within 60 ms) or the
piano model heard at least 0.8 as loud (an octave above: basic-pitch's only, with --confirm-up). They go into the measure as <chord/> notes of the same length (no ties), so
a player plays them with the line and `perform` gives each its own timing and velocity. For a chordal head (a
pianist stating the melody in octaves and voicings), and with --confirm-up for a solo line's chords (locked hands,
block chords, voicings under the line).
"""

import re

import numpy as np

from ..core.chart import Sheet, spell as spell_note
from ..core.evidence import Evidence, add_evidence_argument
from .melody_text import respell_accidentals

COMMAND = "chord-tones"
HELP = "Add a pianist's right-hand octaves and voicings under the line to a lead sheet"


def add_arguments(p):
    p.add_argument("musicxml", help="the lead sheet (rewritten)")
    p.add_argument("first", type=int, help="the printed measure of the section's pickup bar")
    p.add_argument("bars", type=int, help="bars after the pickup bar")
    p.add_argument("chart", help="the tune's chart (meter, key, chords per printed bar)")
    p.add_argument("--skip-first", action="store_true", help="leave the pickup bar out: it belongs to the section before")
    p.add_argument("--confirm-up", action="store_true", help="an octave above only when basic-pitch hears it too (a solo line's chords)")
    add_evidence_argument(p)


def run(args):
    ev = Evidence(args.evidence)
    XML, FIRST, NB, SHEET = args.musicxml, args.first, args.bars, Sheet(args.chart)
    STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    beat_of = ev.grid().beat_of
    pt = ev.read("notes-pt.json"); bp = ev.read("notes.json")
    for x in pt: x["b"] = beat_of(x["t"])
    rh = ev.read("rh-filled.json"); rb = np.array([beat_of(r["t"]) for r in rh]); dev = rb - np.round(rb)
    def local_offset(b):
        m = (np.abs(rb - b) < 12) & (np.abs(dev) < 0.2)
        return float(np.median(dev[m])) if m.sum() >= 5 else 0.0

    with open(XML) as f:
        xml = f.read()
    div = int(re.search(r"<divisions>(\d+)</divisions>", xml).group(1))
    fifths = int(re.search(r"<fifths>(-?\d+)</fifths>", xml).group(1))
    # --confirm-up (a solo line's "chordal": "voicings"): an octave above a line note only when basic-pitch hears it too. The
    # piano model doubles single lines an octave up, loudly; in a head stated in octaves its loud octaves are the pianist's.
    CONFIRM_UP = args.confirm_up
    heard_by_bp = lambda x: any(abs(y["t"] - x["t"]) < 0.06 and y["p"] == x["p"] for y in bp)
    added = 0
    def fix(m):
        nonlocal added
        num = int(m.group(1))
        if not FIRST <= num <= FIRST + NB: return m.group(0)
        if args.skip_first and num == FIRST: return m.group(0)   # the bar before belongs to another section
        body = m.group(3)
        staff2 = body.find("<backup>")
        head, tail = (body, "") if staff2 < 0 else (body[:staff2], body[staff2:])
        notes = list(re.finditer(r"<note\b[^>]*>.*?</note>", head, re.S))
        pos, out, last, before = 0.0, [], 0, added
        for k, nm in enumerate(notes):
            n = nm.group(0)
            d = int(re.search(r"<duration>(\d+)", n).group(1)) / div
            chord = "<chord/>" in n
            start = pos if not chord else start
            if not chord: pos += d
            p = re.search(r"<step>([A-G])</step>(?:\s*<alter>(-?\d+)</alter>)?\s*<octave>(\d)</octave>", n)
            out.append(head[last:nm.end()]); last = nm.end()
            if not p or chord or '<tie type="stop"/>' in n: continue
            # chord notes already written after this one stay; new ones go after them
            nxt = notes[k + 1].group(0) if k + 1 < len(notes) else ""
            if "<chord/>" in nxt: continue
            midi = 12 * (int(p.group(3)) + 1) + STEP[p.group(1)] + int(p.group(2) or 0)
            nb = SHEET.start(num) - SHEET.start(FIRST + 1) + start      # the section's beat (0 = its bar 1's downbeat)
            exp = nb + local_offset(nb)
            cand = [x for x in pt if x["p"] == midi and abs(x["b"] - exp) < 0.25]
            if not cand: continue
            main = min(cand, key=lambda x: abs(x["b"] - exp))
            partners = sorted({x["p"] for x in pt if abs(x["t"] - main["t"]) < 0.04 and x["p"] != midi
                               and (x["p"] == midi + 12 or 65 <= x["p"] < midi)
                               and (heard_by_bp(x) or (x["a"] >= 0.8 * main["a"] and not (CONFIRM_UP and x["p"] == midi + 12)))})
            for q in partners:
                st, al, oc = spell_note(q, SHEET.chord_at(num, min(start, SHEET.bar_beats(num) - 0.01)), SHEET)
                c = re.sub(r"<pitch>.*?</pitch>", f"<pitch><step>{st}</step>{f'<alter>{al}</alter>' if al else ''}<octave>{oc}</octave></pitch>", n, flags=re.S)
                c = re.sub(r'<tie type="(start|stop)"/>', "", c)
                c = re.sub(r"<notations>.*?</notations>", "", c, flags=re.S)
                c = c.replace("<note>", "<note><chord/>", 1) if c.startswith("<note>") else re.sub(r"^<note([^>]*)>", r"<note\1><chord/>", c)
                out.append(c); added += 1
        out.append(head[last:])
        # Each added note gets its own accidental (a copy would carry its line note's), and the line's after them.
        head = "".join(out) if added == before else respell_accidentals("".join(out), fifths)
        return f'<measure number="{num}"{m.group(2)}>{head}{tail}</measure>'
    xml = re.sub(r'<measure number="(\d+)"([^>]*)>(.*?)</measure>', fix, xml, flags=re.S)
    with open(XML, "w") as f:
        f.write(xml)
    print(f"right-hand chord tones added in measures {FIRST}-{FIRST + NB}: {added}")
