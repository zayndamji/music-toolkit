"""Writing a performance's notes as a readable staff: onsets on the swung eighth grid, notes struck together as one
chord holding to the next onset or their own end (never past the bar), lengths as note values with ties. Used by
`left-hand-staff` (a pianist's left hand) and `part-staves` (the record's bass and drums).

Reading, not playing: a player plays the performance, so a staff only has to be readable and true to it. A note on
0.3 to 0.83 of the beat is on the "and"; later, the next beat; a note pushed ahead of the barline goes on beat 1.
"""

TYPES = {1: ("eighth", False), 2: ("quarter", False), 3: ("quarter", True), 4: ("half", False), 6: ("half", True)}


def slot(beat, beats):
    """The eighth (0 to 2 x beats - 1) a played onset reads as, in a bar of so many beats."""
    if beat < 0: return 0
    b = int(beat); f = beat - b
    e = 2 * b if f < 0.3 else 2 * b + 1 if f < 0.83 else 2 * b + 2
    return min(e, 2 * beats - 1)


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


def bar_groups(notes, beats, pitch=lambda n: n["midi"]):
    """A bar's notes ({beat, length, ...}) as {eighth slot: {"pitches": set, "end": eighth}}: struck together, one chord."""
    groups = {}
    for n in notes:
        s = slot(n["beat"], beats); end = min(2 * beats, max(s + 1, round(2 * (n["beat"] + n["length"]))))
        g = groups.setdefault(s, {"pitches": set(), "end": s + 1})
        g["pitches"].add(pitch(n)); g["end"] = max(g["end"], end)
    return groups


def bar_events(groups, beats):
    """The bar laid out from its groups: [(start eighth, [note values in eighths], pitches or None for a rest)], each
    chord holding to the next one or to its own end, rests filling the gaps."""
    starts = sorted(groups)
    out, t = [], 0
    for k, s in enumerate(starts):
        if s > t: out.append((t, pieces(t, s - t), None))
        nxt = starts[k + 1] if k + 1 < len(starts) else 2 * beats
        end = min(groups[s]["end"], nxt)
        out.append((s, pieces(s, end - s), sorted(groups[s]["pitches"])))
        t = end
    if t < 2 * beats: out.append((t, pieces(t, 2 * beats - t), None))
    return out
