#!/usr/bin/env python3
"""Undervisited Radar v2: rank the Roblox games most likely to break out.

Reads one snapshot JSON (games with 14 daily visit counts) and writes a
ranked shortlist of at most 10 eligible game ids (total visits < 25,000)
predicted to pass 100,000 visits within the next 30 days.

Method: an ensemble of two logistic-regression scorers fitted offline on
the 12 public practice snapshots (their 30-day outcomes), with ridge
l2=1.0 and l2=2.0, sharing one standardisation (MU/SD over all training
rows).  The breakout probability is the average of the two models'
probabilities, p = (p1 + p2) / 2.  Features describe each game's recent
level, its log-linear growth slope, whether that growth is still at its
peak or already fading after a one-day spike, how noisy the series is
around its trend, and its staying power (favorites share and session
length).  A week-level gate detects "nothing broke out" weeks from the
platform drift of the established games and the share of eligible games
still growing, and answers with an empty list then.

Leave-one-snapshot-out cross-validation: 8.10/12 at the 0.4 bar, 10/12
passed.  In-sample score on the 12 practice snapshots: about 8.29/12.

Usage (as the grader runs it):  python3 main.py
  reads every /input/<id>.in and writes /output/<id>.out.
For local testing:  python3 main.py [input.json [output.json]]
  or:  python3 main.py --input in.json --output out.json

Deterministic, no network, pure standard library.
"""

import json
import math
import os
import sys

# Ensemble of two logistic-regression weight sets fitted offline on the
# 12 practice snapshots (full-batch gradient descent, 1500 iterations,
# intercept init -5.0, lr = 1.0 / (1.0 + it/200.0)).  Each feature is
# standardised with (x - MU) / SD before the dot product; MU/SD are
# shared by both models.
FEATURES = [
    "log_last3", "log_last7", "s14", "s7", "favr", "sess", "log_age",
    "nz", "spike", "accel", "cv", "log_spike", "f3", "growth7", "s3",
    "decay", "resid", "peak_pos", "recent_peak", "mono", "log_pre",
    "log_flat", "launch", "s14_decay", "s7_decay", "last3_over_last7",
    "spike_nz",
]
# Model 1: ridge l2=1.0
W1 = [
    0.5317032563572198, 0.4681097240584422, 0.1478291962257593,
    -0.5773520115539087, 0.4238372400134902, 0.29213809448078176,
    -0.2587498523059377, 0.20241460806245382, 0.5906032490035217,
    -0.2208627226803426, 0.7344268265965641, -0.05561845995233473,
    0.11148949936703882, -0.08017961485501895, -0.0978465183380642,
    0.28419636175228846, -1.0565189457028035, 0.22510560408050742,
    0.04217827033182048, 0.5694548519652106, 0.4347175041025169,
    0.5695830426301154, -0.0567100597613224, 0.7911447313702671,
    -0.2541479938364567, 0.27824539975728146, -0.1326319788933125,
]
B1 = -5.487120942029576
# Model 2: ridge l2=2.0
W2 = [
    0.5195170028739456, 0.46036731744137305, 0.14516189518787978,
    -0.5405475625703023, 0.41728401799105613, 0.2844926869523263,
    -0.2554702717688853, 0.19368814834537879, 0.5512715040706615,
    -0.2105391864177578, 0.6964700086326037, -0.049910264349183824,
    0.10579005424946146, -0.08058610713557664, -0.0877988305542861,
    0.27068912565290815, -1.005591372065529, 0.22668099785267526,
    0.060142612083105645, 0.5594817736126407, 0.410105764807603,
    0.5563086912888501, -0.05501384377288735, 0.7573961924891085,
    -0.22894147152779754, 0.25791991064732106, -0.12624287937650552,
]
B2 = -5.436424892599421
MU = [
    4.6817718366028735, 4.5932935808473845, 0.016293598712833913,
    0.015594170312875971, 0.05246721000601697, 13.898709677419355,
    3.5727746340272715, 11.931612903225806, 2.1037810775561807,
    1.6265342031333077, 0.3299680514461235, 0.6290816174082906,
    0.35174475606993394, 3.251901373870919, -0.00016163051114170438,
    0.6406094978947471, 0.2187363273862531, 0.5797849462365592,
    0.49827956989247313, 0.5523297491039427, 5.594226313641951,
    -3.2002271791600005, 0.12731182795698925, 0.014216611532981063,
    0.020242761950903215, 1.147054798038481, 1.842643022565586,
]
SD = [
    1.5891628910820608, 1.5462284176221912, 0.10113394735029563,
    0.15212091515647652, 0.029846974926636682, 7.74813570720197,
    1.581743115502804, 4.027759934096771, 1.2280099086405531,
    1.4407977574620041, 0.27155467491644864, 0.4395426480156665,
    0.2664281523962446, 3.553167949445158, 0.24854052204138455,
    0.21763157057743904, 0.2122107710631054, 0.36247623772139903,
    0.44334656861781546, 0.22509245940249836, 3.627605850661278,
    1.211507897745936, 0.3333219561013634, 0.06315932393499962,
    0.08037800516006935, 0.41224651124795947, 1.0616394091105303,
]

PICK_THRESHOLD = 0.25
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000


def _log(x):
    return math.log(x) if x > 0 else 0.0


def _ols_slope_resid(pts):
    """Slope and residual sd of log(count) on day index (plain OLS)."""
    if len(pts) < 2:
        return 0.0, 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den <= 0:
        return 0.0, 0.0
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den
    icept = my - slope * mx
    resid = math.sqrt(
        sum((p[1] - (icept + slope * p[0])) ** 2 for p in pts) / n
    )
    return slope, resid


def game_features(g):
    """Per-game features; mirrors the offline fitting code exactly."""
    d = list(g["daily_visits"])
    n = len(d)
    nz_pts = [(i, _log(v)) for i, v in enumerate(d) if v > 0]
    nz_vals = [v for _, v in ((i, v) for i, v in enumerate(d) if v > 0)]
    s14, resid = _ols_slope_resid(nz_pts)
    s7, _ = _ols_slope_resid(nz_pts[-7:])
    s3, _ = _ols_slope_resid(nz_pts[-3:])
    s3 = max(-1.0, min(1.0, s3))
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    first7 = sum(d[:7]) / 7.0
    total = sum(d)
    visits = g["visits"]
    favr = g["favorites"] / max(1, visits)
    spike = max(d) / max(1.0, last7) if d else 1.0
    spike_nz = 1.0
    if nz_vals:
        spike_nz = min(5.0, max(nz_vals) / max(1.0, sum(nz_vals) / len(nz_vals)))
    prev3 = sum(d[-6:-3]) / 3.0 if n >= 6 else last3
    accel = min(5.0, last3 / max(1.0, prev3))
    logs = [_log(v) for v in nz_vals]
    if len(logs) > 1:
        m = sum(logs) / len(logs)
        cv = math.sqrt(sum((x - m) ** 2 for x in logs) / len(logs))
    else:
        cv = 0.0
    f3 = sum(d[-3:]) / max(1, total)
    decay = last3 / max(1.0, max(d)) if d else 0.0
    peak_idx = max(range(n), key=lambda i: d[i]) if n else 0
    recent_peak = 1.0 if peak_idx >= 11 else (0.5 if peak_idx >= 7 else 0.0)
    if n >= 7:
        seg = d[-7:]
        mono = sum(1 for a, b in zip(seg, seg[1:]) if b >= a) / 6.0
    else:
        mono = 0.0
    pre = max(0, visits - total)
    need = BREAKOUT_VISITS - visits
    flat_ratio = (last7 * 30.0) / max(1, need)
    return {
        "log_last3": _log(max(1.0, last3)),
        "log_last7": _log(max(1.0, last7)),
        "log_last1": _log(max(1.0, d[-1])) if d else 0.0,
        "s14": s14,
        "s7": s7,
        "s3": s3,
        "log_visits": _log(max(1, visits)),
        "favr": favr,
        "sess": float(g["avg_session_min"]),
        "log_age": _log(max(1, g["days_since_release"])),
        "nz": float(len(nz_pts)),
        "spike": spike,
        "spike_nz": spike_nz,
        "accel": accel,
        "cv": cv,
        "f3": f3,
        "growth7": min(10.0, last7 / max(1.0, first7)),
        "log_spike": _log(spike),
        "decay": decay,
        "resid": resid,
        "peak_pos": peak_idx / 13.0,
        "recent_peak": recent_peak,
        "mono": mono,
        "log_pre": _log(max(1, pre)),
        "log_flat": _log(max(0.01, flat_ratio)),
        "launch": 1.0 if len(nz_pts) <= 4 else 0.0,
        "s14_decay": s14 * decay,
        "s7_decay": s7 * decay,
        "last3_over_last7": min(2.0, last3 / max(1.0, last7)),
    }


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def breakout_prob(feat):
    """Average of the two logistic models' probabilities."""
    z1 = B1
    z2 = B2
    for name, w1, w2, mu, sd in zip(FEATURES, W1, W2, MU, SD):
        x = (feat[name] - mu) / sd
        z1 += w1 * x
        z2 += w2 * x
    return (_sigmoid(z1) + _sigmoid(z2)) / 2.0


def week_stats(games):
    """Week-level signals used by the no-breakout gate."""
    elig = [g for g in games if g["visits"] < ELIGIBLE_VISITS]
    inelig = [g for g in games if g["visits"] >= ELIGIBLE_VISITS]

    def drift(gs):
        if not gs:
            return 1.0
        ndays = min(len(g["daily_visits"]) for g in gs)
        if ndays < 2:
            return 1.0
        half = ndays // 2
        tot = [sum(g["daily_visits"][t] for g in gs) for t in range(ndays)]
        first = sum(tot[:half])
        return sum(tot[half:]) / first if first > 0 else 1.0

    s14s = [game_features(g)["s14"] for g in elig]
    frac10 = (
        sum(1 for s in s14s if s > 0.1) / len(s14s) if s14s else 0.0
    )
    mean_s14 = sum(s14s) / len(s14s) if s14s else 0.0
    return {
        "drift_inelig": drift(inelig),
        "frac10": frac10,
        "mean_s14": mean_s14,
    }


def rank_snapshot(snapshot):
    games = snapshot["games"]
    ws = week_stats(games)
    # No-breakout weeks are slower and weaker still: the established
    # games drift down, few eligible games are still growing, and the
    # average eligible slope is negative.  Answer empty then.
    if (
        ws["drift_inelig"] < 1.0
        and ws["frac10"] < 0.11
        and ws["mean_s14"] < 0.0
    ):
        return []
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_VISITS:
            continue
        p = breakout_prob(game_features(g))
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for p, gid in scored if p >= PICK_THRESHOLD][:MAX_PICKS]


def run_case(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank_snapshot(snapshot)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")


def find_cases():
    """Locate (input, output) pairs, honouring argv / env / /input."""
    args = sys.argv[1:]
    inp = outp = None
    i = 0
    while i < len(args):
        if args[i] == "--input" and i + 1 < len(args):
            inp = args[i + 1]
            i += 2
        elif args[i] == "--output" and i + 1 < len(args):
            outp = args[i + 1]
            i += 2
        elif args[i].startswith("--input="):
            inp = args[i][8:]
            i += 1
        elif args[i].startswith("--output="):
            outp = args[i][9:]
            i += 1
        else:
            if inp is None:
                inp = args[i]
            elif outp is None:
                outp = args[i]
            i += 1
    if inp is None:
        inp = os.environ.get("MAKEFUN_INPUT") or os.environ.get("INPUT_FILE")
    if outp is None:
        outp = os.environ.get("MAKEFUN_OUTPUT") or os.environ.get("OUTPUT_FILE")
    if inp and outp and os.path.isfile(inp):
        return [(inp, outp)]
    in_dir = inp if inp and os.path.isdir(inp) else "/input"
    out_dir = outp if outp and os.path.isdir(outp) else "/output"
    pairs = []
    if os.path.isdir(in_dir):
        os.makedirs(out_dir, exist_ok=True)
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                stem = name[:-3]
                pairs.append(
                    (os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))
                )
    if not pairs and inp and os.path.isfile(inp):
        pairs = [(inp, outp or "output.json")]
    return pairs


def main():
    pairs = find_cases()
    if not pairs:
        sys.stderr.write("usage: main.py [input.json [output.json]]\n")
        return 2
    for in_path, out_path in pairs:
        run_case(in_path, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
