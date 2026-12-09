/**
 * Stage M2 (pre-movement) calibration and held-out evaluator
 * (wiki/research/egress-calibration-plan-2026-12-06.md, Addendum 1):
 *   - Calibration: Lovreglio, Kuligowski, Gwynne and Boyce (2019) tabulated
 *     Weibull clusters (doi:10.1016/j.firesaf.2018.12.009), already encoded
 *     in src/core/rsetPresets.js (MEASURED_PRE) beside PD 7974-6 / ABCB
 *     design log-normal presets (RSET_PRESETS).
 *   - Held-out rule (Addendum 1): model median within 20 % of measured median
 *     and model 90th percentile within 30 % of measured 90th percentile; when
 *     N is small (e.g. N = 34 in Geoerg, de Schot and Lovreglio 2025,
 *     doi:10.1007/s10694-025-01731-z, CC BY 4.0), state beside the verdict
 *     that the 90th percentile rests on about 0.1 * N people (~3 for N = 34).
 *
 * Pure computation (zero fire solver steps, ~0.1 s):
 *   node tools/validation/m2-premovement.mjs [--heldout-csv path.csv] [--cluster business-1] [--draws 50000]
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { drawPreMovement } from "../../topologicpy-web-frontend/src/core/crowd.js";
import { lognormalFromPercentiles } from "../../topologicpy-web-frontend/src/core/performanceCheck.js";
import { MEASURED_PRE, RSET_PRESETS, measuredOf, presetOf } from "../../topologicpy-web-frontend/src/core/rsetPresets.js";

/** Pre-registered Stage M2 acceptance bands (Addendum 1, 2026-12-06). */
export const M2_RULE = Object.freeze({ medianRelTol: 0.2, p90RelTol: 0.3 });

/** Deterministic Mulberry32 PRNG for reproducible Monte Carlo verification. */
export function mulberry32(seed = 20261208) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Empirical quantile (linear interpolation, R/NumPy type 7) on a numeric array. */
export function quantile(values, p) {
  const s = values.filter(Number.isFinite).slice().sort((a, b) => a - b);
  if (!s.length) return NaN;
  const idx = p * (s.length - 1);
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  return lo === hi ? s[lo] : s[lo] + (idx - lo) * (s[hi] - s[lo]);
}

/** Exact analytic quantiles (p50, p90, p99) of a Weibull or log-normal distribution. */
export function analyticQuantiles(dist) {
  if (dist.scale !== undefined && dist.shape !== undefined) {
    const q = (p) => dist.scale * (-Math.log(1 - p)) ** (1 / dist.shape);
    return { p50: q(0.5), p90: q(0.9), p99: q(0.99) };
  }
  if (dist.p1 !== undefined || dist.sigma !== undefined) {
    const { mu, sigma } = dist.p1 !== undefined ? lognormalFromPercentiles(dist.p1, dist.p99) : { mu: dist.mu ?? Math.log(dist.median), sigma: dist.sigma };
    const Z90 = 1.2815515655446004;
    const Z99 = 2.3263478740408408;
    return { p50: Math.exp(mu), p90: Math.exp(mu + Z90 * sigma), p99: Math.exp(mu + Z99 * sigma) };
  }
  throw new Error("analyticQuantiles: unsupported distribution form");
}

/** Draw N pre-movement times through crowd.js drawPreMovement and summarise. */
export function sampleModel(dist, { draws = 50000, seed = 20261208 } = {}) {
  const rand = mulberry32(seed);
  const xs = new Array(draws);
  let sum = 0;
  for (let i = 0; i < draws; i += 1) {
    const x = drawPreMovement(dist, rand);
    xs[i] = x;
    sum += x;
  }
  const mean = sum / draws;
  let v = 0;
  for (let i = 0; i < draws; i += 1) v += (xs[i] - mean) ** 2;
  return {
    draws,
    mean: +mean.toFixed(2),
    sd: +Math.sqrt(v / Math.max(1, draws - 1)).toFixed(2),
    p50: +quantile(xs, 0.5).toFixed(2),
    p90: +quantile(xs, 0.9).toFixed(2),
    p99: +quantile(xs, 0.99).toFixed(2),
  };
}

/** Score a model's p50 and p90 against measured p50 and p90 under Addendum 1. */
export function scoreBand(modelP50, modelP90, measP50, measP90, { n = null } = {}) {
  const err50 = (modelP50 - measP50) / measP50;
  const err90 = (modelP90 - measP90) / measP90;
  const pass50 = Math.abs(err50) <= M2_RULE.medianRelTol;
  const pass90 = Math.abs(err90) <= M2_RULE.p90RelTol;
  const pass = pass50 && pass90;
  const note = n != null && n <= 40 ? `With N=${n} people, the held-out 90th percentile rests on about ${Math.max(1, Math.round(0.1 * n))} people.` : null;
  return {
    modelP50: +modelP50.toFixed(2),
    modelP90: +modelP90.toFixed(2),
    measP50: +measP50.toFixed(2),
    measP90: +measP90.toFixed(2),
    err50Pct: +(100 * err50).toFixed(1),
    err90Pct: +(100 * err90).toFixed(1),
    pass50,
    pass90,
    verdict: pass ? "pass" : "fail",
    ...(note ? { note } : {}),
  };
}

/** Score a model distribution against per-person measured pre-movement times (seconds). */
export function evaluatePerPerson(dist, measuredSeconds, { draws = 50000, seed = 20261208 } = {}) {
  const clean = measuredSeconds.filter((x) => Number.isFinite(x) && x >= 0);
  if (clean.length < 5) throw new Error(`evaluatePerPerson: need at least 5 observations, got ${clean.length}`);
  const mc = sampleModel(dist, { draws, seed });
  const measP50 = quantile(clean, 0.5);
  const measP90 = quantile(clean, 0.9);
  const mean = clean.reduce((a, b) => a + b, 0) / clean.length;
  const sd = Math.sqrt(clean.reduce((a, b) => a + (b - mean) ** 2, 0) / (clean.length - 1));
  return {
    n: clean.length,
    measured: { mean: +mean.toFixed(2), sd: +sd.toFixed(2), p50: +measP50.toFixed(2), p90: +measP90.toFixed(2), min: Math.min(...clean), max: Math.max(...clean) },
    modelMC: mc,
    modelAnalytic: analyticQuantiles(dist),
    score: scoreBand(mc.p50, mc.p90, measP50, measP90, { n: clean.length }),
  };
}

/**
 * Calibration audit: compare every RSET_PRESETS design log-normal against its
 * paired Lovreglio et al. (2019) Weibull cluster (MEASURED_PRE), and verify
 * crowd.js drawPreMovement reproduces every MEASURED_PRE Weibull cluster.
 */
export function runCalibrationAudit({ draws = 50000, seed = 20261208 } = {}) {
  const designVsLovreglio = [];
  for (const p of RSET_PRESETS) {
    if (!p.values) continue;
    const m = measuredOf(p.values.perfMeasured);
    if (!m) continue;
    const designDist = { p1: p.values.perfPre1, p99: p.values.perfPre99 };
    const designQ = analyticQuantiles(designDist);
    const designMC = sampleModel(designDist, { draws, seed });
    const lovQ = analyticQuantiles({ scale: m.scale, shape: m.shape });
    const lovMC = sampleModel({ scale: m.scale, shape: m.shape }, { draws, seed: seed + 1 });
    designVsLovreglio.push({
      preset: p.id,
      cluster: m.id,
      design: { p1: p.values.perfPre1, p99: p.values.perfPre99, p50: +designQ.p50.toFixed(1), p90: +designQ.p90.toFixed(1), mcP50: designMC.p50, mcP90: designMC.p90 },
      lovreglio2019: { scale: m.scale, shape: m.shape, p50: +lovQ.p50.toFixed(1), p90: +lovQ.p90.toFixed(1), mcP50: lovMC.p50, mcP90: lovMC.p90 },
      designScoreVsLovreglio: scoreBand(designMC.p50, designMC.p90, lovQ.p50, lovQ.p90),
      weibullSamplerScore: scoreBand(lovMC.p50, lovMC.p90, lovQ.p50, lovQ.p90),
    });
  }
  // Cross-check on Lovreglio and Kuligowski (2022) library data (already in MEASURED_PRE)
  // using Lovreglio et al. (2019) educational cluster 3 ("library") as calibration.
  const libCal = measuredOf("library");
  const libCalMC = sampleModel({ scale: libCal.scale, shape: libCal.shape }, { draws, seed: seed + 2 });
  const libraryCrossChecks = ["library-false-alarm", "library-drill"].map((id) => {
    const target = measuredOf(id);
    const tQ = analyticQuantiles({ scale: target.scale, shape: target.shape });
    return {
      calibration: libCal.id,
      target: id,
      score: scoreBand(libCalMC.p50, libCalMC.p90, tQ.p50, tQ.p90),
    };
  });
  // Open CC BY 4.0 hospital outpatient cross-check: Rahouti, Lovreglio, Jackson and Datoussaid (2020),
  // Collective Dynamics 5:142-149 (doi:10.17815/CD.2020.44), North Shore Hospital unannounced drill
  // (N=30: 14 staff mean 47.1 s SD 27.7 s; 16 patients mean 33.9 s SD 15.3 s; pooled mean 40.1 s SD 22.6 s, range 7-95 s).
  const rahouti2020Summary = {
    doi: "10.17815/CD.2020.44",
    license: "CC BY 4.0",
    setting: "North Shore Hospital outpatient ground floor, unannounced drill (May 2017)",
    n: 30,
    meanS: 40.1,
    sdS: 22.6,
    rangeS: [7.0, 95.0],
    note: "Published as group means/SDs and 15 s histogram bins (Figs. 6a and 7a), not per-person rows; reported as an open healthcare diagnostic beside the blocked Geoerg et al. (2025) held-out table.",
  };
  return { designVsLovreglio, libraryCrossChecks, rahouti2020Summary };
}

/** Read a local CSV/text file of per-person pre-movement times (seconds), ignoring # comment lines and empty cells. */
export function readHeldOutCsv(filePath) {
  const lines = readFileSync(filePath, "utf8")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith("#"));
  const out = [];
  if (!lines.length) return out;
  const head = lines[0].split(",").map((s) => s.trim().toLowerCase());
  const namedCol = head.findIndex((h) => /^(pre_?movement|pre_?evacuation|t_?pre|seconds|time)/.test(h));
  const start = namedCol >= 0 || Number.isNaN(Number(head[0])) ? 1 : 0;
  const col = namedCol >= 0 ? namedCol : 0;
  for (let i = start; i < lines.length; i += 1) {
    const parts = lines[i].split(",").map((s) => s.trim());
    const raw = parts[col];
    if (raw === undefined || raw === "" || raw === "-") continue;
    const v = Number(raw);
    if (Number.isFinite(v) && v >= 0) out.push(v);
  }
  return out;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const flag = (n, fb = null) => { const i = args.indexOf(n); return i >= 0 ? args[i + 1] : fb; };
  const draws = Number(flag("--draws", 50000));
  const res = runCalibrationAudit({ draws });
  console.log("=== M2 Calibration Audit: RSET_PRESETS (design log-normal) vs Lovreglio et al. (2019) Weibull ===");
  for (const r of res.designVsLovreglio) {
    console.log(
      `  ${r.preset.padEnd(17)} vs ${r.cluster.padEnd(14)} | design p50=${String(r.design.p50).padStart(6)} p90=${String(r.design.p90).padStart(6)} | Lov19 p50=${String(r.lovreglio2019.p50).padStart(5)} p90=${String(r.lovreglio2019.p90).padStart(6)} | err50=${String(r.designScoreVsLovreglio.err50Pct).padStart(6)}% err90=${String(r.designScoreVsLovreglio.err90Pct).padStart(6)}% -> ${r.designScoreVsLovreglio.verdict.toUpperCase()} (Weibull MC err50=${r.weibullSamplerScore.err50Pct}%, err90=${r.weibullSamplerScore.err90Pct}%)`
    );
  }
  console.log("\n=== M2 Cross-check: Lovreglio 2019 'library' vs Lovreglio & Kuligowski 2022 ===");
  for (const c of res.libraryCrossChecks) {
    console.log(`  ${c.calibration} -> ${c.target.padEnd(20)}: mod p50=${c.score.modelP50} p90=${c.score.modelP90} vs meas p50=${c.score.measP50} p90=${c.score.measP90} (err50=${c.score.err50Pct}%, err90=${c.score.err90Pct}%) -> ${c.score.verdict.toUpperCase()}`);
  }
  const heldPath = flag("--heldout-csv");
  if (heldPath) {
    const clusterId = flag("--cluster", "residential-1");
    const m = measuredOf(clusterId);
    const p = presetOf(clusterId);
    const dist = m ? { scale: m.scale, shape: m.shape } : p?.values ? { p1: p.values.perfPre1, p99: p.values.perfPre99 } : null;
    if (!dist) throw new Error(`unknown cluster/preset: ${clusterId}`);
    const vals = readHeldOutCsv(heldPath);
    const ev = evaluatePerPerson(dist, vals, { draws });
    console.log(`\n=== M2 Held-out (${clusterId} vs ${heldPath}) ===`);
    console.log(JSON.stringify(ev, null, 2));
  }
}
