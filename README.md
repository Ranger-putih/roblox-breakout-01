[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Ranger-putih/roblox-breakout-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Ranger-putih/roblox-breakout-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

Entry for make.fun's ["Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) bounty ($500, 15 paid places).

`main.py` (Python 3.13, stdlib only) reads one snapshot JSON from
`<input>/<id>.in` and writes `{"ranked": [...]}` to `<output>/<id>.out`:
up to 10 game ids under 25,000 visits predicted to pass 100,000 visits
within 30 days.

## How it works

A logistic-regression model P(breakout) fitted on the kit's 12 practice
snapshots (leave-one-case-out: avg nDCG 0.553, 9/12 pass at bar 0.4,
2/3 dead weeks answered with an empty list). The key insight from the
practice data: one-day spikes are the trap — they inflate last-day volume
and then collapse. So the features are spike-robust:

- **Robust level**: median daily visits over the last 5 days (winsorized
  at 3x the window median), not the mean or the last day.
- **Winsorized trend**: log-linear slope on the spike-capped curve,
  shrunk toward zero for young games (a slope fit on 2 days is noise).
- **Spike detector**: the biggest adjacent log-jump inside the real
  (post-release) days — breakouts stay under ~0.7, spike games reach 3+.
- **Quality**: favorites ratio and session length (breakouts run
  6–8.5% favorites vs 4–5% for the rest).
- **Gap to 100k**: the daily growth the game still needs to close the
  gap, compared against its shrunk trend (the "margin").

Selection: rank by P(breakout), include p >= 0.30 (max 10). If fewer
than 2 games reach p >= 0.25 the week reads as dead and the answer is
an empty list (a dead week only passes with an empty list). The dead-week
gate does not apply to tiny snapshots with fewer than 10 eligible games.

Deterministic (no randomness, fixed tie-break by game id), ~0.1s per
snapshot, no network, no stdout output — file I/O only.

## License

MIT — see [LICENSE](LICENSE).
