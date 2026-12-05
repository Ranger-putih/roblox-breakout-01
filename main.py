"""Undervisited Radar — rank the next Roblox breakout.

Reads one snapshot JSON per input file and writes {"ranked": [...]} per
output file: up to 10 game ids (under 25,000 visits) predicted to pass
100,000 visits within 30 days.

Method: logistic regression P(breakout), fitted offline on the kit's 12
practice snapshots. The practice data shows one-day spikes are the trap:
high-volume non-breakouts almost all have a single giant day in the last
2-3 days and then collapse, while true breakouts climb smoothly. Every
feature below is therefore built to be spike-robust:

- level = median daily visits over the last 5 days, after winsorizing the
  curve at 3x its median (a lone spike day cannot move the level);
- trend = log-linear slope of the winsorized curve, shrunk toward zero
  for young games (a slope from 2 days of history is noise);
- spike detector = largest adjacent log-jump between consecutive real
  (post-release) days;
- quality = favorites ratio and session length;
- gap = the daily growth a game still needs to close the distance to
  100k visits, compared against its shrunk trend (the "margin").

Selection: rank by P(breakout), keep p >= 0.30, at most 10. If fewer
than 2 eligible games reach p >= 0.25 the week reads as dead and the
answer is an empty list (a dead week only passes empty) — except on
tiny snapshots with fewer than 10 eligible games, where the gate cannot
be read and does not apply.

Deterministic, stdlib only, no network, no stdout — file I/O only.
Input dir: $MAKEFUN_INPUT_DIR (default /input). Output dir:
$MAKEFUN_OUTPUT_DIR (default /output).
"""

import json
import math
import os
import statistics

# --- fitted model (offline fit on the 12 practice snapshots, L2=1.0) ---
FEATURES = (
    "log_last5", "slope_s", "log_trend", "fav", "sess", "log_age",
    "mono", "maxjump", "log_visits", "log_med", "log_gapdays",
    "margin", "log_first",
)
BIAS = -5.958126734706933
COEF = (
    0.34397720166908496, 0.7137168257994652, 0.7867896462209695,
    0.44123277159566626, 0.28044228314815056, -0.19313433814812322,
    -0.26974149380210477, -1.2160615788264175, 0.26336138631047407,
    0.31245034005442784, -0.29766514913233677, 0.6036945919212523,
    0.12193642106595753,
)
MU = (
    4.655554740567974, 0.008320297459326807, 0.11058713309396197,
    0.052467210006016916, 0.6949354838709673, 3.5727746340272803,
    0.5022293286164273, 0.725211017510922, 8.06029058782559,
    4.576187485413601, 6.82514419924173, -0.17846306840824636,
    4.54970371674445,
)
SD = (
    1.4869322029779206, 0.06104377508580302, 0.580556615755438,
    0.02984697592663667, 0.38740678636009845, 1.5817431165028097,
    0.20034664046146303, 0.8054200769201172, 1.3149902108839395,
    1.4690936435816468, 1.5578229343922765, 0.10388730811831878,
    1.5545259891178265,
)

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_TARGET = 100000
HORIZON_DAYS = 30
PICK_THRESH = 0.30
CANDIDATE_THRESH = 0.25
MIN_CANDIDATES = 2
TOP_N = 10
GATE_MIN_ELIGIBLE = 10


def _loglin_slope(values):
    """OLS slope of log(v + 1) against day index."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = range(n)
    ys = [math.log(v + 1) for v in values]
    mx = sum(xs) / n
    my = sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom


def _required_growth(gap, last5):
    """Daily growth rate r so last5 * (r^30 - 1) / (r - 1) covers the gap.

    Bisection on the multiplier. Returns 0 when flat volume already
    closes the gap within 30 days.
    """
    if gap <= 0:
        return 0.0
    if last5 <= 0:
        return 9.9
    if gap / last5 <= HORIZON_DAYS:
        return 0.0
    target = gap / last5
    lo, hi = 1.0, 1.5
    for _ in range(40):
        mid = (lo + hi) / 2.0
        total = (mid ** HORIZON_DAYS - 1) / (mid - 1)
        if total < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0 - 1.0


def _features(game):
    """Spike-robust feature vector for one game, in FEATURES order."""
    daily = game["daily_visits"]
    age = max(1, game["days_since_release"])
    # Only days since release are real; pre-release entries are 0.
    real = daily[max(0, len(daily) - age):] if age < len(daily) else list(daily)
    if not real:
        real = list(daily)
    ndays = len(real)

    med = statistics.median(real)
    cap = 3.0 * max(1.0, med)
    capped = [min(v, cap) for v in real]

    last5 = statistics.median(capped[-5:])
    first5 = statistics.median(capped[:5])
    trend_ratio = last5 / max(1.0, first5)

    slope = _loglin_slope(capped)
    shrink = ndays / (ndays + 3.0)
    slope_s = slope * shrink

    if ndays >= 2:
        jumps = [abs(math.log((b + 1) / (a + 1)))
                 for a, b in zip(real, real[1:])]
        maxjump = max(jumps)
        mono = sum(1 for a, b in zip(real, real[1:]) if b >= a) / (ndays - 1)
    else:
        maxjump = 0.0
        mono = 0.0

    visits = game["visits"]
    gap = BREAKOUT_TARGET - visits
    gap_days = gap / max(1.0, last5)
    margin = slope_s - _required_growth(gap, last5)

    values = {
        "log_last5": math.log1p(last5),
        "slope_s": slope_s,
        "log_trend": math.log(max(0.2, trend_ratio)),
        "fav": game["favorites"] / max(1, visits),
        "sess": game["avg_session_min"] / 20.0,
        "log_age": math.log(age),
        "mono": mono,
        "maxjump": maxjump,
        "log_visits": math.log1p(visits),
        "log_med": math.log1p(med),
        "log_gapdays": math.log1p(gap_days),
        "margin": margin,
        "log_first": math.log1p(real[0]) if real else 0.0,
    }
    return [values[name] for name in FEATURES]


def _prob(feats):
    z = BIAS
    for coef, mu, sd, x in zip(COEF, MU, SD, feats):
        z += coef * (x - mu) / sd
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    eligible = [g for g in snapshot["games"]
                if g["visits"] < ELIGIBLE_MAX_VISITS]
    scored = sorted(
        ((_prob(_features(g)), g["id"]) for g in eligible),
        key=lambda t: (-t[0], t[1]),
    )
    # Dead-week gate: too few plausible breakouts means an empty list,
    # but only when the snapshot is big enough to read the week at all.
    if len(eligible) >= GATE_MIN_ELIGIBLE:
        n_candidates = sum(1 for p, _ in scored if p >= CANDIDATE_THRESH)
        if n_candidates < MIN_CANDIDATES:
            return []
    return [gid for p, gid in scored if p >= PICK_THRESH][:TOP_N]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name)) as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w") as fh:
            json.dump({"ranked": ranked}, fh)


if __name__ == "__main__":
    main()
