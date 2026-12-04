// Undervisited Radar: rank the Roblox games under 25,000 visits most likely to
// pass 100,000 visits within the 30 days after the snapshot.
//
// Method (fitted on the 12 public practice snapshots, leave-one-case-out
// validated at 11/12 passing the 0.4 dev bar):
//  1. For each eligible game, fit a log-linear trend to its 14 daily visits
//     (spike-capped at 3x the median positive day) and take the fitted level
//     at the snapshot day, the recent (last-7-day) log-growth slope, and the
//     residual scatter around the trend.
//  2. Compute the sustained log-growth rate the game would need (sReq) for its
//     visits + 30 days of growth at that rate to reach 100,000, and the
//     margin between its observed recent slope and sReq. A breakout needs
//     both a high enough level and a slope that clears sReq.
//  3. A logistic model (weights fitted on the practice data) turns the
//     margin, level, favourites ratio, session length, residual noise,
//     spike ratio, new-launch shape and week drift into a breakout
//     probability per game. Very new games (<=3 days of history) whose last
//     day is over 1,500 visits are demoted: in the practice data none of the
//     13 such games broke out.
//  4. The week type is inferred from the established games (visits >= 25k):
//     when their median log-slope is below -0.014/day and their total daily
//     visits drift down, the week is a no-breakout week and the answer is
//     the empty list (any pick scores 0 on such a week).
//  5. Otherwise list, likeliest first, every game whose probability is at
//     least 0.20, at most 10. If none clears 0.20 but the best is at least
//     0.30, list just that one.
//
// Deterministic, no network, no dependencies. Runs in well under a second
// on a 340-game snapshot.

import * as fs from "node:fs";
import * as path from "node:path";

// Logistic weights, fitted by gradient descent (L2 = 1.0, 500 passes) on the
// 2,325 eligible games of the 12 practice snapshots (68 breakouts).
// Feature order (see features() and scoreGame()):
//   1, margin*10, marginAll*10, sLast*10, sAll*10, fav*10-0.5,
//   log(sess)-2.5, margin*10*(fav*10), margin*10*(log(sess)-2.5),
//   resid*3, log(maxR), logLvl-7, newL, newL*(logLast3-7),
//   newL*ramp*10, logDays-3, medSlopeEst*10, (driftEst-1)*3
const WEIGHTS: number[] = [
  -0.989589, 0.57185, 0.973769, -0.331728, 0.070191, 0.390806, 0.669605,
  0.138966, -0.122754, -0.653732, -0.336293, 0.870828, -0.324136, -0.316086,
  -0.800953, 0.285423, 0.429108, 0.444527,
];

const PICK_THRESHOLD = 0.2;
const TOP1_FALLBACK = 0.3;
const GATE_SLOPE = -0.014;
const GATE_DRIFT = 1.0;
const MAX_PICKS = 10;

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

type Features = {
  logLvl: number;
  logLast3: number;
  sAll: number;
  sLast: number;
  resid: number;
  fav: number;
  sess: number;
  newL: number;
  maxR: number;
  sReq: number;
  margin: number;
  marginAll: number;
  ramp: number;
  logDays: number;
  last: number;
  nPos: number;
};

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// OLS slope of log(daily visits) over [i0, i1], each day capped at `cap`.
function logSlope(d: number[], i0: number, i1: number, cap: number): number {
  let n = 0;
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  for (let i = i0; i <= i1; i++) {
    const v = Math.min(d[i], cap);
    if (v > 0) {
      const y = Math.log(v);
      n++;
      sx += i;
      sy += y;
      sxx += i * i;
      sxy += i * y;
    }
  }
  if (n < 2) return 0;
  const den = n * sxx - sx * sx;
  return den === 0 ? 0 : (n * sxy - sx * sy) / den;
}

function features(g: Game): Features {
  const d = g.daily_visits;
  const n = d.length;
  // Defensive: a game with no daily history at all carries no signal.
  if (n === 0) {
    return {
      logLvl: 0, logLast3: 0, sAll: 0, sLast: 0, resid: 0, fav: 0,
      sess: g.avg_session_min, newL: g.days_since_release <= 5 ? 1 : 0,
      maxR: 0, sReq: 0.2, margin: -0.2, marginAll: -0.2, ramp: 0,
      logDays: Math.log(Math.max(1, g.days_since_release)), last: 0, nPos: 0,
    };
  }
  const pos = d.filter((v) => v > 0);
  const med = median(pos);
  const cap = 3 * med;
  const sAll = logSlope(d, 0, n - 1, cap);
  const sLast = logSlope(d, Math.max(0, n - 7), n - 1, cap);

  // Log-linear fit over all capped positive days: fitted level at the last
  // day, and the residual scatter around the trend (spiky games scatter).
  let cnt = 0;
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  d.forEach((v, i) => {
    const cv = Math.min(v, cap);
    if (cv > 0) {
      const y = Math.log(cv);
      cnt++;
      sx += i;
      sy += y;
      sxx += i * i;
      sxy += i * y;
    }
  });
  const slope = cnt > 1 && cnt * sxx - sx * sx !== 0
    ? (cnt * sxy - sx * sy) / (cnt * sxx - sx * sx)
    : 0;
  const intercept = cnt > 0 ? (sy - slope * sx) / cnt : 0;
  let ss = 0;
  d.forEach((v, i) => {
    const cv = Math.min(v, cap);
    if (cv > 0) {
      const r = Math.log(cv) - (intercept + slope * i);
      ss += r * r;
    }
  });
  const resid = cnt > 2 ? Math.sqrt(ss / (cnt - 2)) : 0;
  const lvl = cnt > 0 ? Math.exp(intercept + slope * (n - 1)) : 0;

  const last3m = median(d.slice(-3));
  const last = d[n - 1];
  const need = (100000 - g.visits) / 30;
  const fav = g.visits > 0 ? g.favorites / g.visits : 0;

  // Sustained log-growth rate sReq that would carry the game to 100,000:
  // lvl * (exp(30*s) - 1) / s = need * 30. Solved by bisection.
  const target = (need * 30) / Math.max(1, lvl);
  let sReq = 0.2;
  if (target <= 30) {
    sReq = 0;
  } else {
    let lo = 0;
    let hi = 0.5;
    for (let i = 0; i < 40; i++) {
      const mid = (lo + hi) / 2;
      const ratio = (Math.exp(30 * mid) - 1) / mid;
      if (ratio < target) lo = mid;
      else hi = mid;
    }
    sReq = (lo + hi) / 2;
  }

  // Launch ramp: log-growth from the first nonzero day to the last day.
  const nz: [number, number][] = [];
  d.forEach((v, i) => {
    if (v > 0) nz.push([i, v]);
  });
  let ramp = 0;
  if (nz.length >= 2) {
    const [i0, v0] = nz[0];
    const [i1, v1] = nz[nz.length - 1];
    ramp = (Math.log(v1) - Math.log(v0)) / Math.max(1, i1 - i0);
  }

  return {
    logLvl: Math.log(Math.max(1, lvl)),
    logLast3: Math.log(Math.max(1, last3m)),
    sAll,
    sLast,
    resid,
    fav,
    sess: g.avg_session_min,
    newL: g.days_since_release <= 5 ? 1 : 0,
    maxR: med > 0 ? Math.min(Math.max(...d) / med, 8) : 0,
    sReq,
    margin: sLast - sReq,
    marginAll: sAll - sReq,
    ramp,
    logDays: Math.log(Math.max(1, g.days_since_release)),
    last,
    nPos: pos.length,
  };
}

function scoreGame(f: Features, medSlopeEst: number, driftEst: number): number {
  const ls = Math.log(Math.max(1, f.sess)) - 2.5;
  const x: number[] = [
    1,
    f.margin * 10,
    f.marginAll * 10,
    f.sLast * 10,
    f.sAll * 10,
    f.fav * 10 - 0.5,
    ls,
    f.margin * 10 * (f.fav * 10),
    f.margin * 10 * ls,
    f.resid * 3,
    // maxR is >= 1 whenever any day is positive (max >= median); clamp the
    // all-zero case to log(1) = 0 so a dead game gets no spurious boost.
    Math.log(Math.max(1, f.maxR)),
    f.logLvl - 7,
    f.newL,
    f.newL * (f.logLast3 - 7),
    f.newL * f.ramp * 10,
    f.logDays - 3,
    medSlopeEst * 10,
    (driftEst - 1) * 3,
  ];
  let z = 0;
  for (let j = 0; j < WEIGHTS.length; j++) z += WEIGHTS[j] * x[j];
  const p = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  // Brand-new games whose last day is over 1,500 visits essentially never
  // broke out in the practice data (0 of 13 with <=3 days of history), so
  // demote them hard; they are launch flashes, not sustained growers.
  if (f.nPos <= 3 && f.last > 1500) return p * 0.25;
  return p;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR;
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR;
  if (!inputDir || !outputDir) {
    throw new Error("MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR must be set");
  }
  const inFiles = fs
    .readdirSync(inputDir)
    .filter((f) => f.endsWith(".in"))
    .sort();
  if (inFiles.length === 0) {
    throw new Error(`no .in file in ${inputDir}`);
  }
  const inFile = inFiles[0];
  const id = inFile.slice(0, -3);
  const raw = fs.readFileSync(path.join(inputDir, inFile), "utf8");
  const snap = JSON.parse(raw) as { games: Game[] };
  const games: Game[] = snap.games ?? [];

  // Week drift from the established games only (visits >= 25,000): their
  // median log-slope and the drift of their total daily visits.
  const established = games.filter((g) => g.visits >= 25000);
  const medSlopeEst = median(established.map((g) => features(g).sAll));
  const driftOf = (gs: Game[]): number => {
    const tot = new Array(14).fill(0);
    for (const g of gs) {
      g.daily_visits.forEach((v, i) => {
        if (i < 14) tot[i] += v;
      });
    }
    const first = tot.slice(0, 7).reduce((a, b) => a + b, 0) / 7;
    const lastW = tot.slice(7).reduce((a, b) => a + b, 0) / 7;
    return first > 0 ? lastW / first : 1;
  };
  const driftEst = driftOf(established);

  let ranked: string[] = [];
  const noBreakoutWeek = medSlopeEst < GATE_SLOPE && driftEst < GATE_DRIFT;
  if (!noBreakoutWeek) {
    const scored = games
      .filter((g) => g.visits < 25000)
      .map((g) => {
        const f = features(g);
        return { id: g.id, p: scoreGame(f, medSlopeEst, driftEst) };
      })
      .sort((a, b) => b.p - a.p);
    const picks = scored.filter((s) => s.p >= PICK_THRESHOLD);
    if (picks.length > 0) {
      ranked = picks.slice(0, MAX_PICKS).map((s) => s.id);
    } else if (scored.length > 0 && scored[0].p >= TOP1_FALLBACK) {
      ranked = [scored[0].id];
    }
  }

  fs.mkdirSync(outputDir, { recursive: true });
  fs.writeFileSync(
    path.join(outputDir, `${id}.out`),
    JSON.stringify({ ranked }) + "\n",
    "utf8",
  );
}

main();
