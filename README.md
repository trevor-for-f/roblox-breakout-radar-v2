# Roblox Breakout Radar v2

Ranks the undervisited Roblox games most likely to break out: given one
snapshot of game records, it outputs a ranked shortlist of at most 10
eligible games (total visits under 25,000) predicted to pass 100,000
visits within the next 30 days.

Built for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## How it works

`main.py` scores every eligible game with an ensemble of two
logistic-regression models fitted offline on the 12 public practice
snapshots and their known 30-day outcomes. The two models use ridge
l2=1.0 and l2=2.0 and share one standardisation; the breakout
probability is the average of the two models' probabilities.
The features describe each game's recent visit level, its log-linear
growth slope, whether that growth is still at its peak or already
fading after a one-day spike, how noisy the series is around its
trend, and its staying power (favorites share and session length).
A week-level gate detects "nothing broke out" weeks from the platform
drift of the established games and the share of eligible games still
growing, and answers with an empty list in that case.

On the 13 public examples the entry passes 11 (the worked example at a
score of 1.0, and 10 of the 12 practice snapshots at the 0.4 bar), for
a practice total of 8.29/12. The two practice misses are p01 (0.2463)
and p02 (0.2346). Leave-one-snapshot-out cross-validation gives
8.10/12, 10/12 passed.

## Usage

As the grader runs it (reads `/input/<id>.in`, writes `/output/<id>.out`):

```sh
python3 main.py
```

For local testing on a single snapshot:

```sh
python3 main.py snapshot.json answer.json
```

Deterministic, no network access, pure Python standard library.
A single snapshot runs in about 0.06 seconds, far below the 2-second
per-case cap.
