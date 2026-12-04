// roblox-breakout-radar — rank undervisited Roblox games by breakout likelihood.
//
// Reads one snapshot per case from MAKEFUN_INPUT_DIR (default /input),
// a JSON object {"snapshot_date": ..., "games": [...]} where each game has
// id, name, creator, visits, favorites, avg_session_min, days_since_release
// and daily_visits (14 integers, oldest first). Writes {"ranked": [...]} to
// MAKEFUN_OUTPUT_DIR/<id>.out for every <id>.in found: at most 10 ids of
// eligible games (visits < 25,000) expected to pass 100,000 visits within the
// 30 days after the snapshot, likeliest first; an empty list when no game
// clears the bar (a week where nothing breaks out scores 1 only on []).
//
// Model: L2 logistic regression fitted on the kit's 12 public practice
// snapshots (2,325 eligible games, 68 breakouts), leave-one-snapshot-out
// 9/12 cases at the 0.4 bar, total DCG 6.96. Features are per-game growth,
// level, quality and spike statistics plus the platform-wide drift; the
// weights below are the fitted values (standardized), not hand-picked.
// The program is deterministic: no clock, no randomness, no network, no
// input-order dependence beyond the stated tie-break (probability desc,
// then id asc). Node 22 standard library only; erasable TypeScript only
// (runs under Node 22 type-stripping as `node main.ts`).

import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync, chmodSync } from "node:fs";
import { basename, join } from "node:path";

// --- fitted model (logistic regression, l2=0.3, on the 12 practice snapshots) ---
const INTERCEPT = -5.999552;
// [weight, mean, sd] per feature, in this order.
const MODEL = [
  [-0.004809, 3.50054, 0.571093], // log_visits: log10(visits + 1)
  [-1.305161, 0.123526, 0.204319], // slope: per-day log growth of daily visits
  [0.223329, 2.046495, 0.671468], // log_last3: log10(mean of last 3 daily + 1)
  [0.033694, 1.196778, 2.163822], // log_half_ratio: ln(2nd-half mean / 1st-half mean)
  [0.89368, 0.409529, 0.173186], // up_share: fraction of days up vs previous day
  [0.652546, -3.091336, 0.583122], // log_fav_rate: ln(fav+1) - ln(visits+1)
  [0.195753, 13.89871, 7.748136], // session: avg_session_min
  [-0.46918, 1.585907, 0.64315], // log_age: log10(days_since_release + 1)
  [-0.726362, 0.219192, 0.399736], // log_spike: ln(max daily / 2nd-max daily), floored at 1
  [0.035052, 0.245623, 0.8027], // log_recency: ln(last-3 mean / first-7 mean)
  [0.572074, -0.428045, 1.129078], // log_proj_gap: log10(projected 30-day total / 100000)
  [0.206381, 0.409214, 0.299962], // r2_logfit: R^2 of the log-linear daily fit
  [0.582272, 0.070452, 0.134488], // slope_shrunk: slope * max(r2, 0)
  [-0.623766, 0.852258, 0.287697], // nonzero_days: share of days with visits > 0
  [1.406322, 2.053134, 0.68228], // log_last1: log10(last daily + 1)
  [0.233303, 0.721317, 0.765757], // cv_daily: population std / (mean + 1) of daily visits
  [0.661927, 0.073852, 0.195658], // log_plat_drift: ln(platform last-3 / first-3 daily)
];

// Selection thresholds, tuned by leave-one-snapshot-out on the 12 practice
// snapshots (p_min 0.10 / t_empty 0.20 won 8/12 at the 0.4 bar with the base
// features and 9/12 with the extended set; total DCG 6.96).
const P_MIN = 0.1;
const T_EMPTY = 0.2;
const MAX_PICKS = 10;

function mean(xs) {
  let s = 0;
  for (const x of xs) s += x;
  return xs.length === 0 ? 0 : s / xs.length;
}

function stdPop(xs, m) {
  let s = 0;
  for (const x of xs) s += (x - m) * (x - m);
  return xs.length === 0 ? 0 : Math.sqrt(s / xs.length);
}

// Per-game features, in MODEL order. `daily` is the raw daily_visits array.
function gameFeatures(g, platDriftLog) {
  const daily = g.daily_visits.map((v) => Number(v) || 0);
  const n = daily.length;
  const visits = Number(g.visits) || 0;
  const fav = Number(g.favorites) || 0;
  const sess = Number(g.avg_session_min) || 0;
  const age = Number(g.days_since_release) || 1;

  // Log-linear fit of ln(daily + 1) against day index.
  const y = daily.map((d) => Math.log(d + 1));
  const tMean = (n - 1) / 2;
  let num = 0;
  let den = 0;
  let yMean = 0;
  for (const v of y) yMean += v;
  yMean = n === 0 ? 0 : yMean / n;
  for (let i = 0; i < n; i++) {
    const tc = i - tMean;
    num += tc * (y[i] - yMean);
    den += tc * tc;
  }
  const slope = den === 0 ? 0 : num / den;
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < n; i++) {
    const yHat = yMean + slope * (i - tMean);
    ssRes += (y[i] - yHat) * (y[i] - yHat);
    ssTot += (y[i] - yMean) * (y[i] - yMean);
  }
  const r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;

  const last3 = mean(daily.slice(-3));
  const first7 = mean(daily.slice(0, 7));
  const half = Math.floor(n / 2);
  const second = mean(daily.slice(half));
  const first = mean(daily.slice(0, half));
  let ups = 0;
  for (let i = 1; i < n; i++) if (daily[i] > daily[i - 1]) ups++;
  const upShare = n > 1 ? ups / (n - 1) : 0;
  const sorted = daily.slice().sort((a, b) => b - a);
  const spike = sorted.length > 1 && sorted[1] > 0 ? sorted[0] / sorted[1] : 1;
  const recency = first7 > 0 ? last3 / first7 : 1;

  // 30-day projection: exponential continuation from the last level,
  // daily growth clamped to [0.90, 1.25] so a noisy slope cannot explode.
  const gRate = Math.min(Math.max(Math.exp(slope), 0.9), 1.25);
  const level = Math.max(last3, 1);
  let projDaily = 0;
  let pow = gRate;
  for (let k = 1; k <= 30; k++) {
    projDaily += level * pow;
    pow *= gRate;
  }
  const projTotal = visits + projDaily;

  const dMean = mean(daily);
  return [
    Math.log10(visits + 1),
    slope,
    Math.log10(last3 + 1),
    Math.log(Math.max(second, 0.5) / Math.max(first, 0.5)),
    upShare,
    Math.log(fav + 1) - Math.log(visits + 1),
    sess,
    Math.log10(age + 1),
    Math.log(Math.max(spike, 1)),
    Math.log(Math.max(recency, 0.05)),
    Math.log10(Math.max(projTotal, 1) / 100000),
    r2,
    slope * Math.max(r2, 0),
    n === 0 ? 0 : daily.filter((d) => d > 0).length / n,
    Math.log10((n === 0 ? 0 : daily[n - 1]) + 1),
    stdPop(daily, dMean) / (dMean + 1),
    platDriftLog,
  ];
}

function breakoutProbability(feats) {
  let z = INTERCEPT;
  for (let i = 0; i < MODEL.length; i++) {
    const w = MODEL[i][0];
    const mu = MODEL[i][1];
    const sd = MODEL[i][2];
    z += w * ((feats[i] - mu) / sd);
  }
  const c = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-c));
}

// Platform drift: total daily visits of established games (visits >= 25,000),
// last-3-days sum over first-3-days sum, as a log. In a viral week the whole
// platform drifts up; in a quiet or no-breakout week it drifts down.
function platformDriftLog(games) {
  let firstSum = 0;
  let lastSum = 0;
  let any = false;
  for (const g of games) {
    if (!Array.isArray(g.daily_visits)) continue;
    if (!(Number(g.visits) >= 25000)) continue;
    const d = g.daily_visits.map((v) => Number(v) || 0);
    if (d.length === 0) continue;
    any = true;
    const k = Math.min(3, d.length);
    for (let i = 0; i < k; i++) firstSum += d[i];
    for (let i = d.length - k; i < d.length; i++) lastSum += d[i];
  }
  if (!any || firstSum <= 0) return 0;
  return Math.log(Math.max(lastSum / firstSum, 0.05));
}

function rankSnapshot(snapshot) {
  const rawGames = Array.isArray(snapshot) ? snapshot : snapshot.games;
  if (!Array.isArray(rawGames)) return [];
  const games = [];
  for (const g of rawGames) {
    if (!g || typeof g !== "object") continue;
    if (typeof g.id !== "string" || g.id === "") continue;
    if (!Array.isArray(g.daily_visits)) continue;
    games.push(g);
  }
  const drift = platformDriftLog(games);
  const scored = [];
  for (const g of games) {
    if (!(Number(g.visits) < 25000)) continue; // eligible only
    const feats = gameFeatures(g, drift);
    scored.push({ id: g.id, p: breakoutProbability(feats) });
  }
  scored.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  if (scored.length === 0 || scored[0].p < T_EMPTY) return [];
  const out = [];
  for (const s of scored) {
    if (s.p < P_MIN) break;
    out.push(s.id);
    if (out.length >= MAX_PICKS) break;
  }
  return out;
}

function main() {
  const args = process.argv.slice(2);
  let inputDir = process.env.MAKEFUN_INPUT_DIR || "/input";
  let outputDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
  let singleInput = null;
  let singleOutput = null;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--input" && i + 1 < args.length) singleInput = args[++i];
    else if (args[i] === "--output" && i + 1 < args.length) singleOutput = args[++i];
    else if (args[i].endsWith(".in") || args[i].endsWith(".json")) singleInput = args[i];
  }

  const jobs = [];
  if (singleInput) {
    const id = basename(singleInput).replace(/\.in$/, "").replace(/\.json$/, "");
    jobs.push({ inPath: singleInput, outPath: singleOutput || join(outputDir, id + ".out") });
  } else {
    if (!existsSync(inputDir)) {
      process.stderr.write("input dir not found: " + inputDir + "\n");
      return;
    }
    for (const name of readdirSync(inputDir).sort()) {
      if (!name.endsWith(".in")) continue;
      const id = name.slice(0, -3);
      jobs.push({ inPath: join(inputDir, name), outPath: join(outputDir, id + ".out") });
    }
  }

  mkdirSync(outputDir, { recursive: true, mode: 0o755 });
  for (const job of jobs) {
    let ranked = [];
    try {
      const text = readFileSync(job.inPath, "utf8").replace(/^\uFEFF/, "");
      const snapshot = JSON.parse(text);
      ranked = rankSnapshot(snapshot);
    } catch (e) {
      process.stderr.write("failed " + job.inPath + ": " + String(e) + "\n");
      ranked = [];
    }
    writeFileSync(job.outPath, JSON.stringify({ ranked }) + "\n", { mode: 0o644 });
    try {
      chmodSync(job.outPath, 0o644);
    } catch (e) {
      // best effort; the file was already created mode 0644
    }
  }
}

main();
