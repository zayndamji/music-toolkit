"""Print the record's bass and drums from a transcription's performance as parts of their own under the lead sheet,
so every transcribed part reads stacked like an arrangement.

  musictoolkit part-staves HEAD.musicxml PERFORMANCE.json CHART.json

Adds a part to HEAD.musicxml for each record part the performance holds ("bass", "drums"), bar for bar with the lead
sheet's first part (its key and meter changes copied): the bass on a bass staff, written an octave above its sound as
a bass part is (`<transpose>` says so), one voice (an eighth's quick ornament reads as its longest note), spelled by the
chord; the drums on a percussion staff, one line per kit piece
(kick, snare and brushes, hi-hat pedal, ride, crash), cymbals with x noteheads. A bar the part doesn't play has a bar
rest. Onsets and lengths read on the swung eighth grid (`notation.staff`): a player hears the performance, the page
only has to be readable and true to it. Rebuild the lead sheet before running it again.
CHART.json is the tune's chart (meter, key, and each printed bar's chords, for spelling).
"""

import json
import re

from ..core.chart import Sheet, spell as spell_note
from ..errors import InputError
from .staff import TYPES, bar_events, bar_groups, slot

COMMAND = "part-staves"
HELP = "Print the record's bass and drums from a performance as parts under the lead sheet"

# The record's parts in score order: part id, name, clef, transpose. Drum pieces: display step, octave, notehead.
PARTS = {
    "bass": ("P-bass", "Bass", "<clef><sign>F</sign><line>4</line></clef>",
             "<transpose><diatonic>0</diatonic><chromatic>0</chromatic><octave-change>-1</octave-change></transpose>"),
    "drums": ("P-drums", "Drums", "<clef><sign>percussion</sign></clef>", ""),
}
ABBREVIATIONS = {"Bass": "Bs.", "Drums": "Dr."}
KIT = {"kick": ("F", 4, None), "pedal": ("D", 4, "x"), "brushTap": ("C", 5, None), "brush": ("C", 5, "slash"),
       "snare": ("C", 5, None), "ride": ("F", 5, "x"), "crash": ("A", 5, "x"), "hihat": ("G", 5, "x")}


def add_arguments(p):
    p.add_argument("musicxml", help="the lead sheet (parts are added to it)")
    p.add_argument("performance", help="the performance (performance.json)")
    p.add_argument("chart", help="the tune's chart (meter, key, chords per printed bar)")


def run(args):
    with open(args.performance) as f:
        perf = json.load(f)
    SHEET = Sheet(args.chart)
    with open(args.musicxml) as f:
        xml = f.read()
    todo = [k for k in PARTS if perf.get(k)]
    if not todo:
        print("no record parts in the performance: nothing added"); return
    if any(f'<score-part id="{PARTS[k][0]}">' in xml for k in todo):
        raise InputError("the record's parts are on the lead sheet already: rebuild it first")
    DIV = int(re.search(r"<divisions>(\d+)</divisions>", xml).group(1)); E = DIV // 2
    first = re.search(r'<part id="P1">(.*?)</part>', xml, re.S)
    if not first: raise InputError("no part P1 in the lead sheet")
    measures = re.findall(r'<measure number="(\d+)"[^>]*>(.*?)</measure>', first.group(1), re.S)

    def changes(body):
        """The key and meter changes in a first-part measure, to copy."""
        return "".join(re.findall(r"<key>.*?</key>", body, re.S) + re.findall(r"<time>.*?</time>", body, re.S))

    def note(p, eighths, voice, tie_start, tie_stop, chord_first=True, drum=None, spelled=None):
        typ, dot = TYPES[eighths]
        dur = f"<duration>{eighths * E}</duration>"
        tail = f"<voice>{voice}</voice><type>{typ}</type>{'<dot/>' if dot else ''}"
        if p is None:
            return f"<note><rest/>{dur}{tail}</note>"
        tie = ('<tie type="stop"/>' if tie_stop else "") + ('<tie type="start"/>' if tie_start else "")
        tied = ('<tied type="stop"/>' if tie_stop else "") + ('<tied type="start"/>' if tie_start else "")
        if drum:
            step, octave, head = KIT.get(drum, ("C", 5, None))
            body = f"<unpitched><display-step>{step}</display-step><display-octave>{octave}</display-octave></unpitched>"
            extra = f"<notehead>{head}</notehead>" if head else ""
        else:
            st, al, oc = spelled
            body = f"<pitch><step>{st}</step>{f'<alter>{al}</alter>' if al else ''}<octave>{oc}</octave></pitch>"; extra = ""
        return (f"<note>{'' if chord_first else '<chord/>'}{body}{dur}{tie}{tail}{extra}"
                f"{f'<notations>{tied}</notations>' if tied else ''}</note>")

    def bar_xml(part, bar, notes):
        beats = SHEET.bar_beats(bar)
        if not notes:
            return f'<note><rest measure="yes"/><duration>{beats * DIV}</duration><voice>1</voice></note>'
        drums = part == "drums"
        out = []
        if not drums:                               # a bass line is one voice: each eighth keeps its longest note
            longest = {}
            for n in notes:
                k = slot(n["beat"], beats)
                if k not in longest or n["length"] > longest[k]["length"]: longest[k] = n
            notes = list(longest.values())
        if drums: notes = [{**n, "length": 0.5} for n in notes]   # a hit has no length; it reads to the next hit
        groups = bar_groups(notes, beats, pitch=(lambda n: n["drum"]) if drums else (lambda n: n["midi"]))
        if drums:                                   # a hit rings by itself: each lasts to the next, at most a quarter
            for s, g in groups.items(): g["end"] = s + 2
        for s, vals, ps in bar_events(groups, beats):
            if ps is None:
                out += [note(None, v, 1, False, False) for v in vals]; continue
            if drums:                               # no ties on drums: the first value, then rests
                vals_note, vals_rest = vals[:1], vals[1:]
                for i, d in enumerate(sorted(ps, key=lambda d: KIT.get(d, ("C", 5, None))[1] * 7 + "CDEFGAB".index(KIT.get(d, ("C", 5, None))[0]))):
                    out.append(note(1, vals_note[0], 1, False, False, i == 0, drum=d))
                out += [note(None, v, 1, False, False) for v in vals_rest]
                continue
            chord = SHEET.chord_at(bar, s / 2)
            for j, v in enumerate(vals):
                for i, p in enumerate(ps):
                    out.append(note(p, v, 1, j < len(vals) - 1, j > 0, i == 0, spelled=spell_note(p + 12, chord, SHEET)))
        return "".join(out)

    added = []
    for part in todo:
        pid, name, clef, transpose = PARTS[part]
        by_bar = {}
        for n in perf[part]: by_bar.setdefault(n["bar"], []).append(n)
        body = []
        for num, mbody in measures:
            num = int(num)
            attrs = changes(mbody)
            if num == int(measures[0][0]):
                attrs = f"<divisions>{DIV}</divisions>{attrs}{clef}{transpose}"
            body.append(f'<measure number="{num}">{f"<attributes>{attrs}</attributes>" if attrs else ""}{bar_xml(part, num, by_bar.get(num, []))}</measure>')
        xml = xml.replace("</part-list>", f'<score-part id="{pid}"><part-name>{name}</part-name><part-abbreviation>{ABBREVIATIONS[name]}</part-abbreviation></score-part></part-list>', 1)
        xml = xml.replace("</score-partwise>", f'<part id="{pid}">{"".join(body)}</part></score-partwise>', 1)
        added.append(f"{name} ({len(perf[part])} notes in {len(by_bar)} bars)")
    with open(args.musicxml, "w") as f:
        f.write(xml)
    print("parts added under the lead sheet: " + ", ".join(added))
