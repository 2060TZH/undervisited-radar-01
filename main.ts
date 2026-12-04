// Undervisited Radar — offline Roblox breakout forecaster.
//
// Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
// /output/<id>.out: the eligible games (under 25,000 visits) most likely to
// pass 100,000 visits within the 30 days after the snapshot, likeliest first.
//
// The ranking comes from a gradient-boosted stump model fitted on the kit's 12
// public practice snapshots (fitted weights in weights.json). What the model
// learned, in plain terms:
//   - trust a game's *sustained* daily rate (median of the last 5 days), not
//     its last day: one-day spikes fade within days and never break out;
//   - steady growers aged about two to six weeks with rising daily visits,
//     a good share of favorites and long sessions are the reliable breakouts;
//   - brand-new launches look explosive but usually plateau, and flat games
//     that only start rising after the snapshot cannot be seen at all;
//   - in a week where nothing is really growing, answer []: any pick scores 0
//     there, while an empty list scores 1.
//
// Only games the model rates at least 15% likely are listed (at most 10), and
// a list must hold at least one pick with a week of history — otherwise the
// answer is empty. No network, no randomness: two runs write the same bytes.
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// Fitted weights: { base, lr, trees }; each tree is
// [feature index, threshold, value when feature <= threshold, value otherwise].
const { base: BASE, lr: LR, trees: TREES } = JSON.parse(
  readFileSync(new URL("./weights.json", import.meta.url), "utf8"),
) as { base: number; lr: number; trees: Array<[number, number, number, number]> };

const THRESH = 0.15; // minimum breakout probability to list a game
const MAXLEN = 10; // at most 10 picks, per the rules
const MIN_AGE = 7; // a list needs one pick with a week of history, else []

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0;
  return n % 2 === 1 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

function features(g: Game, plat: number, platEst: number): number[] {
  const d = g.daily_visits;
  const l5 = median(d.slice(-5));
  const l3 = median(d.slice(-3));
  const lf = median(d.slice(0, 7));
  const need = (100000 - g.visits) / 30;
  const nz = d.filter((x) => x > 0).length;
  const last = d.length ? d[d.length - 1] : 0;
  const r3 = d.slice(-3).reduce((a, b) => a + b, 0) / 3;
  const mx = d.length ? Math.max(...d) : 0;
  const total = d.reduce((a, b) => a + b, 0);
  return [
    Math.log10(l5 + 1),
    Math.log((l5 + 1) / (lf + 1)),
    Math.log(mx / Math.max(l5, 1)),
    g.favorites / Math.max(g.visits, 1),
    g.avg_session_min,
    Math.log(Math.max(g.days_since_release, 1)),
    Math.log(Math.max(g.visits, 1)),
    Math.log(Math.max(l5, 1) / need),
    Math.log((l3 + 1) / (l5 + 1)),
    nz,
    plat,
    Math.log10(last + 1),
    Math.log10(r3 + 1),
    platEst,
    Math.log(Math.max(g.visits, 1) / Math.max(total, 1)),
  ];
}

function breakoutProbability(x: number[]): number {
  let f = BASE;
  for (const [j, t, wl, wr] of TREES) f += LR * (x[j] <= t ? wl : wr);
  const z = Math.max(-30, Math.min(30, f));
  return 1 / (1 + Math.exp(-z));
}

function rank(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games;
  // Platform drift: whole-platform daily visits, recent week vs the week
  // before, over all games and over established games (25k+ visits) alone.
  // A viral week drifts up, a quiet week down, a dead week weaker still.
  const sumWindow = (gs: Game[], from: number, to?: number) =>
    gs.reduce((a, g) => a + g.daily_visits.slice(from, to).reduce((x, y) => x + y, 0), 0);
  const plat = Math.log(sumWindow(games, -7) / Math.max(sumWindow(games, 0, 7), 1));
  const established = games.filter((g) => g.visits >= 25000);
  const platEst = Math.log(sumWindow(established, -7) / Math.max(sumWindow(established, 0, 7), 1));

  const scored = games
    .filter((g) => g.visits < 25000)
    .map((g) => ({ id: g.id, age: g.days_since_release, p: breakoutProbability(features(g, plat, platEst)) }));
  scored.sort((a, b) => b.p - a.p); // stable: ties keep snapshot order
  const picks = scored.filter((c) => c.p >= THRESH).slice(0, MAXLEN);
  if (picks.length > 0 && !picks.some((c) => c.age >= MIN_AGE)) return [];
  return picks.map((c) => c.id);
}

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const inputs = readdirSync(inDir).filter((f) => f.endsWith(".in"));
  for (const file of inputs) {
    const snapshot = JSON.parse(readFileSync(join(inDir, file), "utf8")) as { games: Game[] };
    const id = file.slice(0, -".in".length);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, `${id}.out`), JSON.stringify({ ranked: rank(snapshot) }));
  }
}

main();
