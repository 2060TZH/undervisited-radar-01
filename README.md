# Undervisited Radar

Offline forecaster for make.fun's **Undervisited Radar: Rank the Next Roblox
Breakout**: given one JSON snapshot of Roblox games, rank the games under
25,000 visits most likely to pass 100,000 visits within the next 30 days.

Run: `node main.ts` (Node 22). It reads `/input/<id>.in` and writes
`{"ranked": [...]}` to `/output/<id>.out` (override the directories with
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` for local runs).

The ranking is a gradient-boosted stump model (`main.ts` + fitted weights in
`weights.json`) trained on the kit's 12 public practice snapshots. It trusts a
game's sustained daily rate (median of the last 5 days) over its last day —
one-day spikes fade and never break out — and weighs steady growth, favorites
share and session length. In a week where nothing is really growing it answers
`[]`: any pick scores 0 there, an empty list scores 1.

Local dev score (kit checker, 13 public examples): 88/100 — 11 of 12 practice
snapshots pass at the 0.4 bar, all three no-breakout weeks answer [] and score
1.0; the brief's toy example fails (its one game rates below the list
threshold) and quiet week p01 scores 0.17. Leave-one-snapshot-out
cross-validation estimates about 60/100 on hidden-style tests. Two runs write
byte-identical outputs; all 13 cases run in ~0.3 s total (cap 2 s each).
