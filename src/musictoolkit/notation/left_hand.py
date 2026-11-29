"""Print a pianist's left hand on a second (bass) staff of the lead sheet, from the performance.

  musictoolkit left-hand-staff HEAD.musicxml PERFORMANCE.json CHART.json

Rewrites HEAD.musicxml as a grand staff: the right hand stays on staff 1 (voice 1, the melody),
the left hand goes on staff 2 in voice 5, quantized for reading. Every measure without left-hand notes gets a bar
rest there. CHART.json is the tune's chart (meter, key, and each printed bar's chords, for spelling).

Reading, not playing: a player plays the performance, so this only has to be readable and true to it. Onsets go to
the swung eighth grid (a note on 0.3 to 0.83 of the beat is on the "and"; later, the next beat; a note pushed ahead
of the barline on beat 1), notes struck together are one chord, a chord holds to the next one or to its own end
(on the eighth grid, never past the bar), and lengths are written with ties as needed.
"""

import json
import re

from ..core.chart import Sheet, spell as spell_note
from ..errors import InputError

COMMAND = "left-hand-staff"
HELP = "Print a pianist's left hand from a performance on a bass staff under the lead sheet"


def add_arguments(p):
    p.add_argument("musicxml", help="the lead sheet (rewritten as a grand staff)")
    p.add_argument("performance", help="the performance (performance.json from `perform`)")
    p.add_argument("chart", help="the tune's chart (meter, key, chords per printed bar)")


def run(args):
    XML, PERF, CHART = args.musicxml, args.performance, args.chart
    with open(PERF) as f:
        perf = json.load(f)
    SHEET = Sheet(CHART)
    with open(XML) as f:
        xml = f.read()
    if "<staves>" in xml: raise InputError("already a grand staff: rebuild the lead sheet first")
    DIV = int(re.search(r"<divisions>(\d+)</divisions>", xml).group(1))
    E = DIV // 2                      # an eighth in divisions

    chord_at = SHEET.chord_at                       # printed bar (from 1), beat -> chord symbol
    spell = lambda p, chord: spell_note(p, chord, SHEET)

    def slot(beat, beats):
        """The eighth (0 to 2 x beats - 1) a played onset reads as, in a bar of so many beats."""
        if beat < 0: return 0
        b = int(beat); f = beat - b
        e = 2 * b if f < 0.3 else 2 * b + 1 if f < 0.83 else 2 * b + 2
        return min(e, 2 * beats - 1)

    TYPES = {1: ("eighth", False), 2: ("quarter", False), 3: ("quarter", True), 4: ("half", False), 6: ("half", True)}
    def pieces(start, length):
        """Lengths in eighths as written note values: a dotted value only from a beat, the rest split at beats."""
        out, t = [], start
        while length > 0:
            for v in (6, 4, 3, 2, 1):
                if v > length: continue
                if v in (3, 6) and t % 2: continue          # dotted values start on a beat
                if v >= 2 and t % 2 and v != 1: continue      # off the beat: an eighth first
                out.append(v); t += v; length -= v; break
        return out

    def note_xml(p, chord, eighths, first_in_chord, tie_start, tie_stop):
        typ, dot = TYPES[eighths]
        tie = ('<tie type="stop"/>' if tie_stop else "") + ('<tie type="start"/>' if tie_start else "")
        tied = ('<tied type="stop"/>' if tie_stop else "") + ('<tied type="start"/>' if tie_start else "")
        if p is None:
            return f'<note><rest/><duration>{eighths * E}</duration><voice>5</voice><type>{typ}</type>{"<dot/>" if dot else ""}<staff>2</staff></note>'
        st, al, oc = spell(p, chord)
        alter = f"<alter>{al}</alter>" if al else ""
        return (f'<note>{"" if first_in_chord else "<chord/>"}<pitch><step>{st}</step>{alter}<octave>{oc}</octave></pitch>'
                f'<duration>{eighths * E}</duration>{tie}<voice>5</voice><type>{typ}</type>{"<dot/>" if dot else ""}<staff>2</staff>'
                f'{f"<notations>{tied}</notations>" if tied else ""}</note>')

    lh = {}
    for n in perf["notes"]:
        if n["hand"] == "lh": lh.setdefault(n["bar"], []).append(n)
    stats = {"bars": 0, "chords": 0, "notes": 0}
    def staff2(bar):
        notes = lh.get(bar)
        BEATS = SHEET.bar_beats(bar)                # a bar in its own meter ("2/4") has its own length
        if not notes:
            return f'<note><rest measure="yes"/><duration>{BEATS * DIV}</duration><voice>5</voice><staff>2</staff></note>'
        groups = {}
        for n in notes:
            s = slot(n["beat"], BEATS); end = min(2 * BEATS, max(s + 1, round(2 * (n["beat"] + n["length"]))))
            g = groups.setdefault(s, {"pitches": set(), "end": s + 1})
            g["pitches"].add(n["midi"]); g["end"] = max(g["end"], end)
        starts = sorted(groups)
        out, t = [], 0
        for k, s in enumerate(starts):
            if s > t: out += [note_xml(None, "", v, True, False, False) for v in pieces(t, s - t)]
            nxt = starts[k + 1] if k + 1 < len(starts) else 2 * BEATS
            end = min(groups[s]["end"], nxt)
            ps = sorted(groups[s]["pitches"]); chord = chord_at(bar, s / 2)
            vals = pieces(s, end - s)
            for j, v in enumerate(vals):
                for i, p in enumerate(ps):
                    out.append(note_xml(p, chord, v, i == 0, j < len(vals) - 1, j > 0))
            stats["chords"] += 1; stats["notes"] += len(ps)
            t = end
        if t < 2 * BEATS: out += [note_xml(None, "", v, True, False, False) for v in pieces(t, 2 * BEATS - t)]
        stats["bars"] += 1
        return "".join(out)

    def add(m):
        num, attrs, body = int(m.group(1)), m.group(2), m.group(3)
        if num == 1:
            body = body.replace("<clef>", '<staves>2</staves><clef number="1">', 1).replace("</clef>", '</clef><clef number="2"><sign>F</sign><line>4</line></clef>', 1)
        return f'<measure number="{num}"{attrs}>{body}<backup><duration>{SHEET.bar_beats(num) * DIV}</duration></backup>{staff2(num)}</measure>'
    xml = re.sub(r'<measure number="(\d+)"([^>]*)>(.*?)</measure>', add, xml, flags=re.S)
    xml = xml.replace("<part-name>Melody</part-name>", "<part-name>Piano</part-name>")
    with open(XML, "w") as f:
        f.write(xml)
    print(f"left hand on staff 2: {stats['bars']} bars, {stats['chords']} chords, {stats['notes']} notes")
