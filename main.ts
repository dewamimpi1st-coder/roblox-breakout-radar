// Roblox breakout radar: fitted L2 logistic forecaster.
//
// Reads a snapshot {"snapshot_date": ..., "games": [...]} and writes
// {"ranked": [...]} with at most 10 eligible games (visits < 25000)
// predicted to pass 100,000 visits within 30 days, likeliest first.
//
// Model: L2 logistic regression (lambda = 2.0, IRLS fit) on 17 features,
// fitted on the 12 public practice snapshots. Leave-one-snapshot-out
// cross-validation: 9/12 snapshots score >= 0.4 (total DCG 6.39);
// in-sample 10/12 pass 0.4 and all three no-breakout weeks answer [].
//
// Usage: node main.ts [--input <file> --output <file>]
//   Without flags it reads every *.in in $MAKEFUN_INPUT_DIR (default
//   /input) and writes <id>.out per case to $MAKEFUN_OUTPUT_DIR
//   (default /output). Deterministic, no network, no clock, stdlib only.
//   Exits 0 even on malformed input (writes {"ranked":[]} for that case).
//   Output files are written mode 0644.

import * as fs from "node:fs";
import * as path from "node:path";

// --- Fitted weights (L2 = 2.0, fit on all 12 practice snapshots) ---
const INTERCEPT = -5.963868302002813;
const WEIGHTS = [
  -0.06371845967358006, -1.420061076624323, 0.48664825148300167,
  0.152454589403221, 0.8123414481220291, 0.6577182638158876,
  0.23524865257483224, -0.5760193009533191, 0.3866097722925052,
  -0.0766825876774583, 1.1034801486926398, 0.3733089467268619,
  0.4629231219574986, -1.0059199012002888, 0.830554999044899,
  -0.8355351350499527, 0.6498129201443882,
];
const MEANS = [
  3.5005397248293693, 0.12352616154429856, 2.0464949409374382,
  1.1967777175934446, 0.40952853598014827, -3.0913357826221515,
  13.898709677419369, 1.58590664322298, 0.3456392775012208,
  -0.24915579935967022, -0.4280454912423454, 0.4092143978787521,
  0.07045214804273008, 0.8522580645161282, 2.0531341411552986,
  0.7213169190102686, 0.07385245996629468,
];
const SDS = [
  0.5710929919093934, 0.20431918363770768, 0.6714680958773309,
  2.163821617488456, 0.17318579545169843, 0.5831218744007018,
  7.748135707201991, 0.6431495192298601, 0.9106856430272546,
  1.4576709676505715, 1.1290775874971186, 0.29996163407803605,
  0.13448750977805266, 0.2876971381497669, 0.6822803567168756,
  0.7657566295032386, 0.19565826739779546,
];

// Selection thresholds.
const TOP_MIN = 0.2; // top probability below this -> empty list
const PICK_MIN = 0.1; // only probabilities at or above this are picked
const MAX_PICKS = 10;
const ELIGIBLE_VISITS = 25000;

function mean(xs) {
  if (xs.length === 0) return 0;
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

function log10(x) {
  return Math.log(x) / Math.LN10;
}

// The 17 features, in the same order as the fit. `platDrift` is null when
// the snapshot has no game with visits >= 25000 (or their first-3 sum is 0).
function features(g, platDrift) {
  const d = g.daily_visits;
  const n = d.length;
  const visits = g.visits;
  const fav = g.favorites;

  // Least-squares fit of ln(daily+1) vs day index.
  let slope = 0;
  let r2 = 0;
  if (n > 0) {
    const y = d.map((v) => Math.log(v + 1));
    const xm = (n - 1) / 2;
    const ym = mean(y);
    let denom = 0;
    let numer = 0;
    for (let i = 0; i < n; i++) {
      const dx = i - xm;
      denom += dx * dx;
      numer += dx * (y[i] - ym);
    }
    if (denom > 0) slope = numer / denom;
    const intercept = ym - slope * xm;
    let ssRes = 0;
    let ssTot = 0;
    for (let i = 0; i < n; i++) {
      const yh = intercept + slope * i;
      ssRes += (y[i] - yh) * (y[i] - yh);
      ssTot += (y[i] - ym) * (y[i] - ym);
    }
    r2 = ssTot > 0 ? 1 - ssRes / ssTot : 0;
  }

  const w = Math.min(3, n);
  const last3 = w > 0 ? mean(d.slice(n - w)) : 0;
  const first7 = n >= 14 ? mean(d.slice(0, 7)) : w > 0 ? mean(d.slice(0, w)) : 0;

  const half = Math.floor(n / 2);
  const firstHalf = half > 0 ? mean(d.slice(0, half)) : 0;
  const secondHalf = n - half > 0 ? mean(d.slice(half)) : 0;
  const logHalfRatio = Math.log(
    Math.max(secondHalf, 0.5) / Math.max(firstHalf, 0.5),
  );

  let up = 0;
  if (n > 1) {
    let c = 0;
    for (let i = 1; i < n; i++) if (d[i] > d[i - 1]) c++;
    up = c / (n - 1);
  }

  let logSpike = 0;
  if (n > 0) {
    let mx = -Infinity;
    let second = -Infinity;
    for (const v of d) {
      if (v > mx) {
        second = mx;
        mx = v;
      } else if (v > second) {
        second = v;
      }
    }
    if (second > 0) logSpike = Math.log(Math.max(mx / second, 1));
    else if (mx > 0) logSpike = Math.log(mx);
  }

  const logRecency =
    first7 > 0 ? Math.log(Math.max(last3 / first7, 0.05)) : Math.log(0.05);

  const level = Math.max(last3, 1);
  const gg = Math.min(Math.max(Math.exp(slope), 0.9), 1.25);
  const proj =
    gg !== 1
      ? visits + (level * gg * (Math.pow(gg, 30) - 1)) / (gg - 1)
      : visits + level * 30;
  const logProjGap = log10(Math.max(proj, 1) / 100000);

  let nonzero = 0;
  if (n > 0) {
    let c = 0;
    for (const v of d) if (v > 0) c++;
    nonzero = c / n;
  }

  const meanD = mean(d);
  let cv = 0;
  if (n > 0) {
    let ss = 0;
    for (const v of d) ss += (v - meanD) * (v - meanD);
    cv = Math.sqrt(ss / n) / (meanD + 1);
  }

  const logPlat = platDrift === null ? 0 : Math.log(Math.max(platDrift, 0.05));

  return [
    log10(visits + 1), // 1  log_visits
    slope, // 2  slope
    log10(last3 + 1), // 3  log_last3
    logHalfRatio, // 4  log_half_ratio
    up, // 5  up_share
    Math.log(fav + 1) - Math.log(visits + 1), // 6  log_fav_rate
    g.avg_session_min, // 7  session
    log10(g.days_since_release + 1), // 8  log_age
    logSpike, // 9  log_spike
    logRecency, // 10 log_recency
    logProjGap, // 11 log_proj_gap
    r2, // 12 r2_logfit
    slope * Math.max(r2, 0), // 13 slope_shrunk
    nonzero, // 14 nonzero_days
    n > 0 ? log10(d[n - 1] + 1) : 0, // 15 log_last1
    cv, // 16 cv_daily
    logPlat, // 17 log_plat_drift
  ];
}

function predictProb(f) {
  let z = INTERCEPT;
  for (let i = 0; i < 17; i++) {
    z += WEIGHTS[i] * ((f[i] - MEANS[i]) / SDS[i]);
  }
  if (z > 30) z = 30;
  if (z < -30) z = -30;
  return 1 / (1 + Math.exp(-z));
}

function isFiniteNumber(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function validGame(g) {
  return (
    g !== null &&
    typeof g === "object" &&
    typeof g.id === "string" &&
    isFiniteNumber(g.visits) &&
    g.visits >= 0 &&
    isFiniteNumber(g.favorites) &&
    g.favorites >= 0 &&
    isFiniteNumber(g.avg_session_min) &&
    isFiniteNumber(g.days_since_release) &&
    Array.isArray(g.daily_visits) &&
    g.daily_visits.every((v) => isFiniteNumber(v) && v >= 0)
  );
}

// Rank one parsed snapshot; returns the answer object.
function rankSnapshot(snap) {
  const empty = { ranked: [] };
  if (!snap || typeof snap !== "object" || !Array.isArray(snap.games)) {
    return empty;
  }
  const games = snap.games.filter(validGame);

  // Platform drift from established games (visits >= 25000).
  let platDrift = null;
  let sumLast = 0;
  let sumFirst = 0;
  let hasBig = false;
  for (const g of games) {
    if (g.visits >= ELIGIBLE_VISITS) {
      hasBig = true;
      sumLast += g.daily_visits.slice(-3).reduce((a, b) => a + b, 0);
      sumFirst += g.daily_visits.slice(0, 3).reduce((a, b) => a + b, 0);
    }
  }
  if (hasBig && sumFirst > 0) platDrift = sumLast / Math.max(sumFirst, 1);

  const scored = [];
  const seen = new Set();
  for (const g of games) {
    if (g.visits >= ELIGIBLE_VISITS) continue;
    if (seen.has(g.id)) continue; // ids are unique per spec; never emit one twice
    seen.add(g.id);
    scored.push({ id: g.id, p: predictProb(features(g, platDrift)) });
  }
  if (scored.length === 0) return empty;
  scored.sort((a, b) => {
    if (b.p !== a.p) return b.p - a.p;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });
  if (scored[0].p < TOP_MIN) return empty;
  const ranked = [];
  for (const s of scored) {
    if (s.p < PICK_MIN) break;
    ranked.push(s.id);
    if (ranked.length >= MAX_PICKS) break;
  }
  return { ranked };
}

function writeAnswer(outPath, answer) {
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(answer) + "\n", { mode: 0o644 });
  try {
    fs.chmodSync(outPath, 0o644);
  } catch {
    // Filesystem may not support chmod; the write mode already applied.
  }
}

// Process one input file's text into an answer object; never throws.
function processText(text) {
  try {
    const clean = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
    return rankSnapshot(JSON.parse(clean));
  } catch {
    return { ranked: [] };
  }
}

function parseArgs(argv) {
  let input = null;
  let output = null;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--input" && i + 1 < argv.length) input = argv[++i];
    else if (argv[i] === "--output" && i + 1 < argv.length) output = argv[++i];
  }
  return { input, output };
}

function main() {
  const { input, output } = parseArgs(process.argv.slice(2));
  if (input !== null && output !== null) {
    let text = "";
    try {
      text = fs.readFileSync(input, "utf8");
    } catch {
      text = "";
    }
    writeAnswer(output, processText(text));
    return;
  }
  const inDir = process.env.MAKEFUN_INPUT_DIR || "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
  let files = [];
  try {
    files = fs
      .readdirSync(inDir)
      .filter((f) => f.endsWith(".in"))
      .sort();
  } catch {
    return;
  }
  for (const f of files) {
    const id = f.slice(0, -3);
    let text = "";
    try {
      text = fs.readFileSync(path.join(inDir, f), "utf8");
    } catch {
      text = "";
    }
    writeAnswer(path.join(outDir, id + ".out"), processText(text));
  }
}

main();
