"""Build a transcription from its evidence: head.txt, head.musicxml and performance.json, for any tune.

  musictoolkit build-transcription TUNEDIR

Reads TUNEDIR/transcription.json:
  {
    "piano": "Song_piano.mp3",                       the piano stem (`balance` reads it)
    "reference": "solo",                             the section whose level calibration the performance uses
    "sections": {
      "<name>": {
        "evidence": "analysis/<section>",                      in the tune folder: notes-pt.json, notes.json, rh-filled.json, beats.json...
        "soloist": "horn",                                       a one-voice soloist (saxophone, trumpet): the line is the
                                                                 evidence's line.json (`horn-line`), played by `perform-line`;
                                                                 default "piano" (rh-filled.json, `perform`)
        "layout": "<layout chart in the tune folder>",          pickup bar and one chorus (core.chart.Layout)
        "corrections": "<file in the tune folder>",              bars written out by hand (created empty if missing)
        "choruses": 1,                                           choruses after the pickup bar
        "label": "Head",                                         first section's label for a one-chorus section
        "chordal": true,                                         add the right hand's octaves and voicings (`chord-tones`);
                                                                 "voicings" for a solo line: octaves above only both models'
        "smooth": false,                                         the grid is smooth already (`head-grid`'s)
        "bass": "<file in the tune folder>",                     the record's bass: `bass-line` with these bar corrections
        "drums": true,                                           the record's drums (`drum-hits`' drum-hits.json)
        "comps": ["piano", "guitar"]                             the record's comping (`comp-part`'s comp-PART.json)
      }, ...
    },
    "rests": {"drums": "stems/Song_drums.wav"},     optional: a band part the record has no transcription of, and its
                                                     stem: the bars where the stem is silent (REST_DB under its loudest
                                                     all bar) go into performance.json's "rests", where the band's
                                                     own part sits out too (a drummer who comes in later)
    "sheet": [                                       the printed bars in order, as head-text lines
      {"text": "@Intro [Fm7] r/2."},                 a line written as is
      {"section": "<name>", "bars": [0, 0], "unlabel": true},   a section's bars (0 = its pickup bar), labels dropped
      {"section": "<name>", "bars": [0, 0], "label": "Intro"},  ... or the first one's label set (the chart's section)
      ...
    ]
  }
Each section's bars must be printed in one run (several items in a row are one run); from where they land the build knows which printed bars each
section's performance covers. Then: `quantize-line` per section, the sheet stitched into head.txt, `text-to-musicxml`,
`chord-tones` on chordal sections, `bass-line` where a section names "bass", `perform` (`perform-line` for a horn) per section (merged, the
reference section's calibration, the tune's balance.json "hands" if present; the record's bass and drums where the
section asks for them: "bass", "drums"), the times sidecar analysis/performance-sources.json, `left-hand-staff` when there is a left hand, and `part-staves`
for the record's bass and drums.

performance.json: {source, level, dbPerVelocity, span, notes: [{bar, beat, length, midi, vel, hand}], hands?, bass?,
drums?}, bars numbered as the lead sheet's measures (`perform` has the details).
"""

import json
import os
import re
import tempfile

from .. import cli
import numpy as np

from ..core.audio import load
from ..core.chart import Layout
from ..core.evidence import Evidence
from ..core.formats import RECORD_PARTS
from ..errors import InputError

REST_DB = 40.0             # dB: a bar where a part's stem stays this far under its loudest is a rest for that part
PRECISE = 0.07             # seconds: a horn's notes are written this close to where they were played (quantize-line --precise)

COMMAND = "build-transcription"
HELP = "Build a transcription's lead sheet and performance from its evidence and transcription.json"


# Conventional abbreviations for a part's later systems; any other instrument takes each word's first three letters.
ABBREVIATIONS = {"piano": "Pno.", "tenor saxophone": "Ten. Sax.", "tenor sax": "Ten. Sax.", "alto saxophone": "Alto Sax.",
                 "alto sax": "Alto Sax.", "baritone saxophone": "Bar. Sax.", "soprano saxophone": "Sop. Sax.", "trumpet": "Tpt.",
                 "trombone": "Tbn.", "clarinet": "Cl.", "flute": "Fl.", "guitar": "Gtr.", "vibraphone": "Vib."}


def name_soloist(xml_path, chart_path):
    """Name the lead sheet's first part for the soloist (the chart's `transcription.instrument`), with its abbreviation,
    so a score of several parts says which staff is which."""
    with open(chart_path) as f:
        instrument = (json.load(f).get("transcription") or {}).get("instrument")
    if not instrument: return
    name = " ".join(w.capitalize() for w in instrument.replace("saxophone", "sax").split())     # "Tenor Sax", as parts are labelled
    abbr = ABBREVIATIONS.get(instrument.lower()) or " ".join(w[:3].capitalize() + "." for w in instrument.split())
    with open(xml_path) as f:
        xml = f.read()
    xml = re.sub(r'(<score-part id="P1">)<part-name>[^<]*</part-name>(?:<part-abbreviation>[^<]*</part-abbreviation>)?',
                 rf"\1<part-name>{name}</part-name><part-abbreviation>{abbr}</part-abbreviation>", xml, count=1)
    with open(xml_path, "w") as f:
        f.write(xml)


def silent_bars(stem, bars):
    """The printed bars (from `bars`: [(printed, start, end)] in seconds) where the stem stays REST_DB under its loudest:
    its level (RMS in 93 ms frames, 23 ms apart) at the bar's 95th percentile."""
    SR, HOP = 11025, 256
    y = load(stem, SR)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, (0, 1024)), 1024)[::HOP]
    db = 20 * np.log10(np.sqrt((frames.astype(np.float64) ** 2).mean(1)) + 1e-9)
    db -= db.max()
    t = np.arange(len(db)) * HOP / SR
    out = []
    for printed, a, b in bars:
        m = (t >= a) & (t < b)
        if m.any() and np.percentile(db[m], 95) < -REST_DB: out.append(printed)
    return out


def add_arguments(p):
    p.add_argument("tune", help="the transcription folder (transcription.json, charts, evidence)")


def run(args):
    TUNE = os.path.abspath(args.tune)
    with open(os.path.join(TUNE, "transcription.json")) as f:
        cfg = json.load(f)
    here = lambda f: os.path.join(TUNE, f)
    sections = cfg["sections"]

    def tool(*argv):
        if cli.main([str(a) for a in argv]):
            raise InputError(f"{argv[0]} failed")

    def horn(s):
        if s.get("soloist", "piano") not in ("piano", "horn"):
            raise InputError(f'"soloist" must be "piano" or "horn", not {s["soloist"]!r}')
        return s.get("soloist") == "horn"

    def lines_of(name):
        s = sections[name]
        with open(here(s["layout"])) as f:
            lay = json.load(f)
        nb = s.get("choruses", 1) * sum(len(x["bars"]) for x in lay["form"])
        if not os.path.exists(here(s["corrections"])):
            with open(here(s["corrections"]), "w") as f:
                json.dump({"bars": {}}, f)
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "s.txt")
            ev = here(s["evidence"])
            tool("quantize-line", os.path.join(ev, "line.json" if horn(s) else "rh-filled.json"), here(s["layout"]), "-o", out, "--corrections", here(s["corrections"]),
                 "--bars", nb, *(["--label", s["label"]] if "label" in s else []), *(["--twin", 0.12, "--precise", PRECISE] if horn(s) else []), "-e", ev)
            with open(out) as f:
                text = f.read()
            ls = [l for l in text.split("\n") if l and not l.startswith("#") and not l.startswith(("key:", "time:", "per-line:"))]
            hdr = [l for l in text.split("\n") if l.startswith(("key:", "time:"))]
        if len(ls) != nb + 1:
            raise InputError(f"{name}: {len(ls)} bars written, not {nb + 1}")
        return ls, hdr, nb

    made = {name: lines_of(name) for name in sections}
    # the sheet, and where each section's bars are printed
    out, placed, header = [], {}, None
    for item in cfg["sheet"]:
        if "text" in item:
            out.append(item["text"]); continue
        ls, hdr, nb = made[item["section"]]; header = header or hdr
        a, b = item["bars"]
        for k in range(a, b + 1):
            line = ls[k]
            if (item.get("unlabel") or item.get("label")) and line.startswith("@"): line = line.split(" ", 1)[1]
            if item.get("label") and k == a: line = f"@{item['label']} {line}"
            out.append(line)
            placed.setdefault(item["section"], []).append((k, len(out)))     # (section bar, printed bar)
    txt = here("head.txt")
    with open(txt, "w") as f:
        f.write("\n".join(["# Written by musictoolkit build-transcription from transcription.json; never edit by hand.",
                            *header, "per-line: 4", *out]) + "\n")
    tool("text-to-musicxml", txt)
    xml = here("head.musicxml")

    span = {}
    for name, pl in placed.items():
        ks = [k for k, _ in pl]; ps = [p for _, p in pl]
        first = ps[0] - ks[0]                                 # printed number of the section's bar 0
        if not (all(p - k == first for k, p in pl) and ks == list(range(ks[0], ks[-1] + 1))):
            raise InputError(f"{name}: its bars must print in one run")
        span[name] = (first, ks[0], ks[-1])

    for name, (first, a, b) in span.items():
        s = sections[name]
        if s.get("chordal") and not horn(s):
            tool("chord-tones", xml, first, b, here("chart.json"), "-e", here(s["evidence"]),
                 *(["--skip-first"] if a > 0 else []), *(["--confirm-up"] if s["chordal"] == "voicings" else []))

    parts = {}
    for name, (first, a, b) in span.items():
        s = sections[name]
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "p.json")
            print(f"--- {name}: printed bars {first + a} to {first + b}")
            if s.get("bass"):
                tool("bass-line", here(s["layout"]), here(s["bass"]), "--bars", b, *(["--skip-first"] if a > 0 else []), "-e", here(s["evidence"]))
            tool("perform-line" if horn(s) else "perform", xml, first, here(s["layout"]), "-o", p, "--bars", b, *(["--skip-first"] if a > 0 else []),
                 *([] if s.get("smooth", True) else ["--no-smooth"]), *(["--drums"] if s.get("drums") else []),
                 *(["--comps", ",".join(s["comps"])] if s.get("comps") else []), "-e", here(s["evidence"]))
            with open(p) as f:
                parts[name] = json.load(f)
    ref = parts[cfg.get("reference", next(iter(parts)))]
    merged = {**ref, "span": [min(p["span"][0] for p in parts.values()), max(p["span"][1] for p in parts.values())],
              "source": cfg.get("source", ref.get("source", "")),
              "notes": sorted((n for p in parts.values() for n in p["notes"]), key=lambda n: (n["bar"], n["beat"], n["midi"]))}
    if os.path.exists(here("balance.json")):
        with open(here("balance.json")) as f:
            merged["hands"] = json.load(f)["hands"]
    for part in RECORD_PARTS:                         # the record's parts, from every section that has them
        merged.pop(part, None)
        if any(part in p for p in parts.values()):
            merged[part] = sorted((n for p in parts.values() for n in p.get(part, [])), key=lambda n: (n["bar"], n["beat"]))
    merged.pop("rests", None)
    for part, stem in cfg.get("rests", {}).items():   # bars where a part the record has no transcription of is silent
        if part not in RECORD_PARTS:
            raise InputError(f'"rests" names {part!r}: one of {", ".join(RECORD_PARTS)}')
        bars = []
        for name, (first, a, b) in span.items():
            s = sections[name]; lay = Layout(here(s["layout"])); g = Evidence(here(s["evidence"])).grid()
            bars += [(first + k, float(g.time_of(lay.downbeat(k))), float(g.time_of(lay.downbeat(k + 1)))) for k in range(a, b + 1)]
        quiet = silent_bars(here(stem), bars)
        if quiet: merged.setdefault("rests", {})[part] = quiet
        print(f"{part}: silent in the record in {len(quiet)} of {len(bars)} printed bars ({', '.join(map(str, quiet))})")
    os.makedirs(here("analysis"), exist_ok=True)
    with open(here("analysis/performance-sources.json"), "w") as f:
        json.dump({"notes": merged["notes"]}, f, separators=(",", ":"))
    merged["notes"] = [{k: v for k, v in n.items() if k != "t"} for n in merged["notes"]]
    with open(here("performance.json"), "w") as f:
        json.dump(merged, f, separators=(",", ":"))
    print(f"performance.json: {len(merged['notes'])} notes, span {merged['span']}")
    if any(n["hand"] == "lh" for n in merged["notes"]):         # a horn has no left hand: the lead sheet stays one staff
        tool("left-hand-staff", xml, here("performance.json"), here("chart.json"))
    if any(merged.get(p) for p in RECORD_PARTS):     # the record's parts on staves of their own, stacked under it
        tool("part-staves", xml, here("performance.json"), here("chart.json"))
    name_soloist(xml, here("chart.json"))
