"""A beat grid for a passage played out of time (a rubato intro, a free ending): the layout's chords aligned to the
band's harmony, each chord stretched or squeezed to where the record plays it, its beats spread evenly over it.

  musictoolkit rubato-grid STEMS LAYOUT.json T_START T_END [--bars FIRST LAST] [--follow guitar,piano,bass] [--hop 0.05]
                           [--stretch 0.35 3.0] [--pin BAR[:BEAT]=SECONDS ...] [--pickup-from BEATS.json] [--after-from BEATS.json]
                           [-e EVIDENCE]

STEMS: the record's stems folder (one record's `*_guitar.wav`, `*_piano.wav`, `*_bass.wav`, or `guitar.wav`...).
T_START: the first bar's downbeat (seconds); T_END: the downbeat after the last bar (where the next section starts,
or where the last chord ends). --bars: the section's bars to lay out (default 1 to the form's length; 0 is the pickup
bar). --follow: the stems whose harmony is followed, leaving out the soloist's (default guitar,piano,bass: whichever
the folder holds). --stretch: how much shorter or longer than its share of the span a chord may run (default 0.35 to
3 times). --pin: where a chord is known to start (BAR=SECONDS for its downbeat, BAR:BEAT=SECONDS for a chord on a later
beat; the soloist and the band landing together, a strummed chord): the alignment keeps it. A pin must fall on a chord
change of the layout.

The alignment: chroma of the chosen stems every --hop seconds (the bass stem counted twice, its lowest octaves only),
each chord a template of its tones (root, third, fifth and seventh, its named alterations at half weight), scored
per frame by its cosine with the chroma less the chords' mean (they compete), in units of the spread; a left-to-right
alignment (each chord once, in order, between T_START and T_END) maximizes the score, with a price on each chord's length the further it strays from its share of the span (LENGTH_PRICE times
its share times the log ratio squared).
Then each bar's beats split its chords' spans evenly.

Writes beats.json (`musictoolkit.core.grid`): beats from bar FIRST's downbeat to the one after LAST, pickup (the six
beats of --pickup-from's grid before T_START if given, else six beats at the first bar's pace) and after (the six beats
of --after-from's grid after T_END, else six at the last bar's pace): the sections either side share their beats. Prints each chord's start and length and the fit. Run the section with "smooth": false: smoothing
would undo the stretching.
"""

import numpy as np

from ..core.audio import stem_path
from ..core.chart import Layout, root_of
from ..core.evidence import Evidence, add_evidence_argument
from ..core.formats import read_json
from ..errors import InputError

COMMAND = "rubato-grid"
LENGTH_PRICE = 0.3         # per frame of a chord's share, times its length's log ratio squared
HELP = "Beat grid for a passage out of time: the layout's chords aligned to the band's harmony"


def add_arguments(p):
    p.add_argument("stems", help="the record's stems folder")
    p.add_argument("layout", help="the section's layout chart")
    p.add_argument("t_start", type=float, help="the first bar's downbeat (seconds)")
    p.add_argument("t_end", type=float, help="the downbeat after the last bar (seconds)")
    p.add_argument("--bars", type=int, nargs=2, metavar=("FIRST", "LAST"), help="the bars to lay out (default 1 to the form's length)")
    p.add_argument("--follow", default="guitar,piano,bass", help="the stems whose harmony to follow (default guitar,piano,bass)")
    p.add_argument("--hop", type=float, default=0.05, help="seconds between chroma frames (default 0.05)")
    p.add_argument("--stretch", type=float, nargs=2, default=(0.35, 3.0), metavar=("MIN", "MAX"), help="a chord's length against its share (default 0.35 3)")
    p.add_argument("--pin", action="append", default=[], metavar="BAR[:BEAT]=SECONDS", help="where a chord is known to start (repeatable)")
    p.add_argument("--pickup-from", help="a grid whose beats before T_START become the pickup (the section before's)")
    p.add_argument("--after-from", help="a grid whose beats after T_END become the after beats (the section after's)")
    add_evidence_argument(p)


def template(symbol):
    """12 weights for a chord symbol: root, third, fifth and seventh at 1, its named alterations at 0.5."""
    _, root, q = root_of(symbol)
    q = q.replace("(", "").replace(")", "")
    half_dim = q.startswith("m7b5") or "ø" in q
    dim = q.startswith("dim") or q.startswith("o") or q.startswith("°")
    major = q == "" or q.startswith(("maj", "6", "^", "Δ", "add"))
    minor = q.startswith("m") and not q.startswith("maj") and not half_dim
    if half_dim: core = [0, 3, 6, 10]
    elif dim: core = [0, 3, 6, 9]
    elif minor: core = [0, 3, 7, 9 if q.startswith("m6") else 11 if "maj" in q else 10]
    elif major: core = [0, 4, 7, 9 if q.startswith("6") else 11 if q.startswith(("maj", "^", "Δ")) else 7]
    else: core = [0, 5 if "sus" in q else 4, 7, 10]          # dominant
    if "#5" in q or "+" in q or "b13" in q: core = [c for c in core if c != 7] + [8]
    if "b5" in q and not half_dim: core = [c for c in core if c != 7] + [6]
    w = np.zeros(12)
    for c in core: w[(root + c) % 12] = 1.0
    for alt, iv in {"b9": 1, "#9": 3, "#11": 6, "13": 9, "9": 2, "11": 5}.items():
        if alt in q and w[(root + iv) % 12] == 0: w[(root + iv) % 12] = 0.5
    w[root] = 1.5
    return w / w.sum()


def run(args):
    import librosa
    ev = Evidence(args.evidence); lay = Layout(args.layout)
    first, last = args.bars if args.bars else (1, lay.form_len)
    t0, t1 = args.t_start, args.t_end
    if t1 <= t0 + 1:
        raise InputError("T_END must come at least a second after T_START")
    sr, hop = 22050, max(64, int(round(args.hop * 22050 / 64)) * 64)
    names = [s for s in args.follow.split(",") if s]
    pad = 1.0
    chroma, bass = None, None
    for name in names:
        try: path = stem_path(args.stems, name)
        except InputError: continue
        y, _ = librosa.load(path, sr=sr, mono=True, offset=max(0.0, t0 - pad), duration=t1 - t0 + 2 * pad)
        if name == "bass":
            C = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("E1"), n_octaves=3)
            bass = C
        else:
            C = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C2"), n_octaves=5)
        chroma = C if chroma is None else chroma[:, :C.shape[1]] + C[:, :chroma.shape[1]]
    if chroma is None:
        raise InputError(f"none of the stems {args.follow} in {args.stems}")
    if bass is not None: chroma = chroma[:, :bass.shape[1]] + 2 * bass[:, :chroma.shape[1]]
    ft = max(0.0, t0 - pad) + librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=hop)
    k0, k1 = int(np.searchsorted(ft, t0)), int(np.searchsorted(ft, t1))
    X = chroma[:, k0:k1]; X = X / (np.linalg.norm(X, axis=0, keepdims=True) + 1e-9); T = X.shape[1]
    # the chords in order: (bar, beat in bar, beats long, symbol)
    events = []
    for bar in range(first, last + 1):
        cs = lay.chords(bar); n = lay.bar_beats(bar)
        for i, (b, s) in enumerate(cs):
            events.append((bar, b, (cs[i + 1][0] if i + 1 < len(cs) else n) - b, s))
    E = len(events); total = sum(e[2] for e in events)
    share = np.array([e[2] / total * T for e in events])                       # frames each chord would take evenly
    # each chord's evidence per frame: the cosine of its template with the chroma, against the other chords' (so the
    # chords compete frame by frame), in units of its spread
    tpl = np.array([template(e[3]) for e in events]); tpl /= np.linalg.norm(tpl, axis=1, keepdims=True)
    cos = tpl @ X
    fit = (cos - cos.mean(0, keepdims=True)) / (cos.std() + 1e-9)
    cum = np.concatenate([np.zeros((E, 1)), np.cumsum(fit, 1)], 1)
    lo, hi = args.stretch
    pins = {}                                # (bar, beat from 0) -> frame
    for p in args.pin:
        try:
            where, sec = p.split("="); bar, _, beat = where.partition(":")
            pins[(int(bar), int(beat) - 1 if beat else 0)] = int(np.searchsorted(ft[k0:k1], float(sec)))
        except ValueError:
            raise InputError(f"--pin {p}: write BAR=SECONDS or BAR:BEAT=SECONDS (beat from 1)")
    # D[e][t]: best score with chords 0..e-1 filling frames 0..t-1
    NEG = -1e18
    D = np.full((E + 1, T + 1), NEG); D[0, 0] = 0.0; back = np.zeros((E + 1, T + 1), dtype=int)
    for e in range(E):
        dmin, dmax = max(1, int(lo * share[e])), max(2, int(np.ceil(hi * share[e])))
        starts = np.nonzero(D[e] > NEG / 2)[0]
        pin = pins.get((events[e][0], events[e][1]))
        for s in starts:
            if pin is not None and s != pin: continue
            ends = np.arange(s + dmin, min(T, s + dmax) + 1)
            if not len(ends): continue
            d = ends - s
            score = D[e, s] + (cum[e, ends] - cum[e, s]) - LENGTH_PRICE * share[e] * np.log(d / share[e]) ** 2
            better = score > D[e + 1, ends]
            D[e + 1, ends[better]] = score[better]; back[e + 1, ends[better]] = s
    bad = [k for k in pins if k not in {(e[0], e[1]) for e in events}]
    if bad:
        raise InputError(f"--pin {bad[0][0]}:{bad[0][1] + 1} is not where a chord starts in the layout")
    if D[E, T] <= NEG / 2:
        raise InputError("no alignment fits: widen --stretch or check T_START, T_END and the pins")
    bounds = [T]
    for e in range(E, 0, -1): bounds.append(back[e, bounds[-1]])
    bounds = bounds[::-1]                                                       # E + 1 frame boundaries
    tb = [t0 + (t1 - t0) * b / T for b in bounds]
    # beats: each chord's span split evenly into its beats
    beats = []
    for e, (bar, b, n, s) in enumerate(events):
        beats += list(np.linspace(tb[e], tb[e + 1], n, endpoint=False))
    beats.append(t1)
    first_len = (tb[1] - tb[0]) / events[0][2]; last_len = (tb[-1] - tb[-2]) / events[-1][2]
    pickup = [t0 - first_len * k for k in range(6, 0, -1)]
    if args.pickup_from:
        g = read_json(args.pickup_from); before = [x for x in g["pickup"] + g["beats"] + g["after"] if x < t0 - 0.05]
        if len(before) >= 6: pickup = before[-6:]
    after = [t1 + last_len * k for k in range(1, 7)]
    if args.after_from:
        g = read_json(args.after_from); later = [x for x in g["pickup"] + g["beats"] + g["after"] if x > t1 + 0.05]
        if len(later) >= 6: after = later[:6]
    ev.write("beats.json", {"pickup": [round(x, 4) for x in pickup], "beats": [round(x, 4) for x in beats], "after": [round(x, 4) for x in after]})
    even = np.r_[0, np.cumsum(share)].astype(int)
    print(f"{E} chords from {t0:.2f} to {t1:.2f} s: score {D[E, T] / T:+.2f} a frame (the chords' fit {np.mean([fit[e, bounds[e]:bounds[e + 1]].mean() for e in range(E)]):+.2f}; "
          f"an even split's fit {np.mean([fit[e, even[e]:max(even[e] + 1, even[e + 1])].mean() for e in range(E)]):+.2f})")
    for e, (bar, b, n, s) in enumerate(events):
        print(f"  bar {bar:2d} beat {b + 1} {s:14s} {tb[e]:7.2f} s  {tb[e + 1] - tb[e]:5.2f} s ({(tb[e + 1] - tb[e]) / n:.2f} s a beat)")
    print(f"wrote {ev.path('beats.json')}: {len(beats)} beats")
