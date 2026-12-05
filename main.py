#!/usr/bin/env python3
"""Undervisited Radar: Rank the Next Roblox Breakout.

Logistic-regression ranker P(breakout) over 13 features, fitted on the 12
practice snapshots (2,325 eligible games, 68 breakouts). Reads one JSON
snapshot from /input/<id>.in, writes {"ranked": [...]} to /output/<id>.out.

Model
-----
Breakout = an eligible game (<25,000 visits) that reaches >= 100,000 visits
within the 30 days after the snapshot. The model scores each eligible game
and keeps the top 10 with P >= 0.30. If fewer than 2 games reach P >= 0.25
the week reads as dead and the list is empty: a no-breakout week is only
passed by an empty list. The gate does not apply when the snapshot has
fewer than 10 eligible games.

The trap is the one-day spike: high-volume non-breakouts have one giant day
in the last 2-3 days and then collapse, while real breakouts rise smoothly
and steadily. The features are built to separate those two shapes:

* level     -- median daily visits over the last 5 days (winsorized at 3x
               the median of the 14-day window), so a single spike day
               cannot lift the level by itself.
* slope     -- OLS slope of log(winsorized daily visits) over the last 7
               days, shrunk toward 0 for young games by nz / (nz + 6),
               where nz is the number of nonzero days. Games whose median
               daily is 0 get a zeroed series (slope 0).
* trend     -- the same slope scaled by 10 (10x the daily log-slope is the
               10-day growth the model was fitted on).
* mono      -- fraction of day-to-day moves over the full 14 days that go
               DOWN (smooth growers rarely fall; spiky games yo-yo).
* maxjump   -- largest |log ratio| between consecutive nonzero days
               (breakouts stay <= ~0.73; spike games jump by 3+).
* margin    -- slope minus the geometric daily growth the game still needs
               to reach 100,000 visits in 30 days from its current level.

All other features are direct snapshot fields: favorites ratio, session
length, age, visits, first nonzero day and the median daily level.

Usage
-----
    python3 main.py                       # /input -> /output (env overridable)
    python3 main.py in.json out.json     # explicit file pair

Environment: MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR (defaults /input,
/output). Python 3.13 standard library only; deterministic (ties broken by
game id).
"""

import json
import math
import os
import sys
from statistics import median

# --- fitted model (logistic regression on the 12 practice snapshots) ---
FEATURES = [
    "log_last5", "slope_s", "log_trend", "fav", "sess", "log_age", "mono",
    "maxjump", "log_visits", "log_med", "log_gapdays", "margin", "log_first",
]
COEF = [
    0.34397720166908496, 0.7137168257994652, 0.7867896462209695,
    0.44123277159566626, 0.28044228314815056, -0.19313433814812322,
    -0.26974149380210477, -1.2160615788264175, 0.26336138631047407,
    0.31245034005442784, -0.29766514913233677, 0.6036945919212523,
    0.12193642106595753,
]
MU = [
    4.655554740567974, 0.008320297459326807, 0.11058713309396197,
    0.052467210006016916, 0.6949354838709673, 3.5727746340272803,
    0.5022293286164273, 0.725211017510922, 8.06029058782559,
    4.576187485413601, 6.82514419924173, -0.17846306840824636,
    4.54970371674445,
]
SD = [
    1.4869322029779206, 0.06104377508583502, 0.580556615755438,
    0.02984697592663667, 0.38740678636009845, 1.5817431165028097,
    0.20034664046146303, 0.8054200769201172, 1.3149902108839395,
    1.4690936435816468, 1.5578229343922765, 0.10388730811831878,
    1.5545259891178265,
]
BIAS = -5.958126734706933

THRESH = 0.30        # minimum P to be ranked
CAND_THRESH = 0.25   # minimum P to count as a live candidate
MIN_CANDIDATES = 2   # below this, the week reads as dead -> empty list
TOPN = 10
ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000
TREND_SCALE = 10.0   # trend = daily log-slope scaled to a 10-day horizon


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _ols_slope(y):
    """OLS slope of y against 0..n-1 (0.0 for fewer than 2 points)."""
    n = len(y)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(y) / n
    den = sum((x - mx) ** 2 for x in range(n))
    if den == 0:
        return 0.0
    return sum((x - mx) * (v - my) for x, v in enumerate(y)) / den


def _required_growth(level, need):
    """Daily growth r with level * ((1+r)^30 - 1) / r == need (bisection)."""
    if level <= 0:
        return 5.0
    if need <= 0:
        return 0.0
    lo, hi = 0.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if mid < 1e-12:
            val = 30.0 * level
        else:
            val = level * ((1.0 + mid) ** 30 - 1.0) / mid
        if val < need:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def features(game):
    """Return the 13 model features (in FEATURES order) for one game."""
    d = [float(v) for v in game["daily_visits"]]
    visits = float(game["visits"])
    nz = [v for v in d if v > 0]

    # Winsorized series: cap each day at 3x the median of the 14 days.
    # Median-0 games get a zeroed series (slope/trend 0) by construction.
    med14 = median(d)
    w = [min(v, 3.0 * med14) for v in d]
    last5 = d[-5:]
    wlast7 = w[-7:]

    # Smooth-growth slope over the last 7 winsorized days (log scale),
    # shrunk toward 0 for young games.
    slope = _ols_slope([math.log(max(v, 1.0)) for v in wlast7])
    slope *= len(nz) / (len(nz) + 6.0)

    # Current level: mean of the last 5 days (spike-resistant enough that
    # one giant day cannot carry it alone).
    level = _mean(last5)

    # Monotonicity: fraction of day-to-day moves over the full 14 days
    # that go down.
    ups = downs = 0
    for a, b in zip(d, d[1:]):
        if b > a:
            ups += 1
        elif b < a:
            downs += 1
    mono = downs / (ups + downs) if (ups + downs) else 0.5

    # Largest single-day log jump between consecutive nonzero days.
    maxjump = 0.0
    for a, b in zip(d, d[1:]):
        if a > 0 and b > 0:
            maxjump = max(maxjump, abs(math.log(b / a)))

    vals = {
        "log_last5": math.log(level + 1.0),
        "slope_s": slope,
        "log_trend": slope * TREND_SCALE,
        "fav": (game["favorites"] / visits) if visits else 0.0,
        "sess": game["avg_session_min"] / 20.0,
        "log_age": math.log(game["days_since_release"]),
        "mono": mono,
        "maxjump": maxjump,
        "log_visits": math.log(visits),
        "log_med": math.log(median(nz) + 1.0) if nz else math.log(1.0),
        "log_gapdays": math.log((TARGET_VISITS - visits) / (level + 1.0)),
        "margin": slope - _required_growth(level, TARGET_VISITS - visits),
        "log_first": math.log(nz[0] + 1.0) if nz else math.log(1.0),
    }
    return [vals[name] for name in FEATURES]


def score(game):
    """P(breakout) for one eligible game."""
    feats = features(game)
    z = BIAS
    for f, c, mu, sd in zip(feats, COEF, MU, SD):
        z += c * (f - mu) / sd
    return _sigmoid(z)


def rank(snapshot):
    """Ranked shortlist of game ids (at most TOPN) for one snapshot."""
    games = [g for g in snapshot.get("games", []) if g["visits"] < ELIGIBLE_VISITS]
    scored = sorted(
        ((score(g), g["id"]) for g in games),
        key=lambda t: (-t[0], t[1]),
    )
    if len(games) >= 10:
        candidates = [gid for p, gid in scored if p >= CAND_THRESH]
        if len(candidates) < MIN_CANDIDATES:
            return []
    return [gid for p, gid in scored if p >= THRESH][:TOPN]


def _run_one(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    ranked = rank(snapshot)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"ranked": ranked}, f)
        f.write("\n")


def main(argv):
    if len(argv) >= 3:
        _run_one(argv[1], argv[2])
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for in_name in names:
        _run_one(
            os.path.join(in_dir, in_name),
            os.path.join(out_dir, in_name[:-3] + ".out"),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
