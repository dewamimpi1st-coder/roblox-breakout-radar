# Roblox Breakout Radar

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dewamimpi1st-coder/roblox-breakout-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Ranks the next Roblox breakout among undervisited games: given a snapshot of
game records, it lists the (at most 10) games under 25,000 total visits most
likely to pass 100,000 visits within the next 30 days, likeliest first.

Built for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## Model

An L2 logistic regression (lambda = 2.0, fitted by IRLS) for P(breakout)
among eligible games, using 17 features per game:

- scale and momentum: log10 visits, log-linear slope of ln(daily+1),
  log of the last-3-day mean, log of the last-day count, second-half /
  first-half ratio, share of up days, R² of the log-linear fit and the
  R²-shrunk slope;
- staying power: log favorite rate, average session length, log age;
- shape: log spike ratio (max / second-max daily), log recency
  (last-3 mean / first-7 mean), projected 30-day total vs the 100k bar
  (exponential continuation of the last-3-day level at the clamped slope),
  share of nonzero days, coefficient of variation of daily visits;
- platform context: log drift of established games' (visits ≥ 25,000)
  daily visits, last 3 days vs first 3 days — so viral weeks, where the
  whole platform drifts up, are scored differently from quiet weeks.

Features are standardized with the training mean/SD; the fitted intercept
and weights are embedded as constants in `main.ts`. Selection rule: rank
eligible games by predicted probability (ties by id ascending); if the top
probability is below 0.20 answer `[]`, otherwise take probabilities ≥ 0.10,
at most 10.

Validation on the 12 public practice snapshots — leave-one-snapshot-out
cross-validation: 9/12 score ≥ 0.4 (total DCG 6.39). The shipped model,
fitted on all 12, scores 10/12 ≥ 0.4 in-sample and answers `[]` on all
three no-breakout weeks; the brief example scores 1.0.

## Run

Requires Node.js ≥ 22 (standard library only, no dependencies).

```sh
# Grader mode: read every *.in in the input dir, write <id>.out per case.
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts

# Single-file mode (local testing):
node main.ts --input examples/input/p01.in --output /tmp/p01.out
```

The program is deterministic (no clock, no randomness, no network) and
exits 0 even on malformed input, writing `{"ranked":[]}` for that case.
Output files are written mode 0644.

## Files

- `main.ts` — the whole entry: feature extraction, fitted weights, ranking.
- `package.json` — package metadata (Node ≥ 22, private module).
- `.makefun/owner.json` — claim file naming the payout wallet.

## License

MIT — see [LICENSE](LICENSE).

---

Built on [make.fun](https://make.fun/?ref=a23jzwmt&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) — run bounties, ship entries, win USDC.
