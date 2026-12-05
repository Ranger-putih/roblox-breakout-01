# Roblox Breakout — Undervisited Radar

[![Bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Ranger-putih/roblox-breakout-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Ranger-putih/roblox-breakout-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500): an offline program that reads one snapshot of Roblox game records
and ranks the new titles under 25,000 visits most likely to pass 100,000
visits within the following 30 days.

## How it works

`main.py` (Python 3.13 standard library only, deterministic, no network)
scores every eligible game with a logistic regression, P(breakout), over
13 spike-robust features:

- **Level** — mean daily visits over the last 5 days.
- **Trend** — log-linear slope of the daily curve after winsorizing at
  3x the median, shrunk toward 0 for young games (a slope from 2 days
  of history is noise).
- **Spike detector** — dispersion of the daily curve. The main trap is
  the one-day spike: high-volume non-breakouts almost all have a single
  giant day in the last 2–3 days and then collapse, while real breakouts
  rise smoothly and steadily.
- **Quality** — favorites ratio and average session length.
- **Gap to 100k** — days of runway left at the current level, and the
  daily growth still required versus the trend (margin).

Selection: rank by P(breakout), include p ≥ 0.30, at most 10 picks. If
fewer than 2 games reach p ≥ 0.25 the week reads as dead and the list is
empty (a week where nothing breaks out is only passed by an empty list).
The dead-week gate does not apply when the snapshot holds fewer than 10
eligible games.

## Usage

The program reads `/input/<id>.in` and writes `/output/<id>.out`
(or the directories in `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`):

```sh
python3 main.py
```

A single case can also be run directly:

```sh
python3 main.py /input/p01.in /output/p01.out
```

Input is one JSON object, `{"snapshot_date": "YYYY-MM-DD", "games": [...]}`,
each game with `id`, `name`, `creator`, `visits`, `favorites`,
`avg_session_min`, `days_since_release`, and `daily_visits` (14 integers,
oldest first). Output is `{"ranked": ["g123", "g45", ...]}`.

## Validation

Validated on the kit's 12 public practice snapshots (three quiet, three
normal, three viral, three no-breakout weeks) plus the brief's example,
using the kit's official scorer and a leave-one-case-out refit.

## License

MIT — see [LICENSE](LICENSE).
