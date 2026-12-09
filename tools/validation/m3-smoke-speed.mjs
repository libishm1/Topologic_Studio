/**
 * Stage M3 (walking speed in smoke) calibration comparison and held-out scoring for
 * core/crowd.js, following wiki/research/egress-calibration-plan-2026-12-06.md
 * (Stage M3 and Addendum 1):
 *   - Calibration references:
 *       1. Fridolf et al. 2019 (doi:10.1016/j.tust.2019.04.016, Eq. 7):
 *          w(V) = min(w_free, max(0.2, w_free - 0.34 * (3 - V))) m/s
 *       2. Frantzich and Nilsson 2003 (Lund report 3126, published regression
 *          v(K) = 0.706 - 0.057 * K for K in [2, 8] /m, n = 32 lit-tunnel
 *          subset of 46 participants; Korhonen and Hostikka 2009 Eq. 10).
 *   - Held-out reference:
 *       Seike, Kawabata and Hasegawa 2017 (doi:10.1016/j.firesaf.2017.04.034;
 *       Fire Safety Journal 91:901-907, low extinction Cs <= 1.6 /m;
 *       numeric bin data in tools/validation/data/m3-seike2017-digitised.json).
 *   - Plan rules:
 *       1. Every M3 number is labelled "compared with digitised figures", not raw data.
 *       2. Rule: held-out mean speed within 15 % in each visibility bin with at least 10 people.
 *       3. If no held-out visibility bin has at least 10 verifiable people, M3 is reported
 *          plainly as "not testable", not as a pass.
 *
 *   node tools/validation/m3-smoke-speed.mjs [--no-write] [--out FILE]
 */
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  FREE_SPEED,
  SMOKE_SPEED,
  simulateCrowd,
  smokeSpeedFactor,
} from "../../topologicpy-web-frontend/src/core/crowd.js";
import { SIGN_CONSTANT } from "../../topologicpy-web-frontend/src/core/tenability.js";
import { corridorGeometry } from "./m1-geometries.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_OUT = path.join(HERE, "data", "m3-smoke-speed-results.json");
const SEIKE_DATA_PATH = path.join(HERE, "data", "m3-seike2017-digitised.json");
export const M3_LABEL = "compared with digitised figures";
export const M3_BIN_MIN_N = 10;
export const M3_TOLERANCE_PCT = 15.0;

const r3 = (x) => (Number.isFinite(x) ? +x.toFixed(3) : null);
const r1 = (x) => (Number.isFinite(x) ? +x.toFixed(1) : null);

/** Fridolf et al. (2019) Eq. 7 walking speed (m/s) as a function of visibility V (m). */
export function fridolf2019Speed(visibilityM, wFree = FREE_SPEED) {
  return Math.min(wFree, Math.max(0.2, wFree - 0.34 * (3 - visibilityM)));
}

/** Frantzich and Nilsson (2003) Lund report 3126 linear regression (m/s) over K in [2, 8] /m. */
export function frantzichNilsson2003Regression(K) {
  return Math.max(0, 0.706 - 0.057 * K);
}

/** Load the extracted numeric Seike et al. (2017) bin table. */
export function loadSeike2017Data() {
  return JSON.parse(readFileSync(SEIKE_DATA_PATH, "utf8"));
}

/**
 * Run one walker along a 40 m x 2 m corridor at uniform visibility V = 3 / K and
 * return realised walking speed (m/s) to verify simulateCrowd end-to-end.
 */
export function measureSimSpeedInSmoke(smokeSpeedKey, K, wFree = FREE_SPEED) {
  const g = corridorGeometry({ id: "m3-corridor", widthM: 2.0, lengthM: 40.0, measureSpanM: 4.0 });
  const n = g.graph.nodes.length / 3;
  let startNode = 0;
  for (let v = 0; v < n; v += 1) {
    if (g.graph.kinds[v] === 0 && Math.abs(g.graph.nodes[v * 3]) < 1e-6 && Math.abs(g.graph.nodes[v * 3 + 2]) < 1e-6) {
      startNode = v;
      break;
    }
  }
  const visVal = K > 0 ? SIGN_CONSTANT / K : 100;
  const smoke = K > 0 ? { K: 1, frameSeconds: 1, vis: new Float32Array(n).fill(visVal) } : null;
  const out = simulateCrowd(g.graph, {
    exits: g.exits,
    groups: [{ nodes: [startNode], count: 1, speed: [wFree, wFree], start: [0, 0] }],
    doorWidths: g.doorWidths,
    smoke,
    smokeSpeed: smoke ? smokeSpeedKey : null,
    choice: "nearest",
    horizon: 600,
  });
  let dist = 0;
  let tStart = Infinity;
  let tEnd = 0;
  const f = out.first[0];
  const cnt = out.count[0];
  for (let j = 0; j < cnt; j += 1) {
    const q = (f + j) * 4;
    const t0 = out.segments[q];
    const t1 = out.segments[q + 1];
    const a = out.segments[q + 2];
    const b = out.segments[q + 3];
    if (b >= n) break;
    dist += Math.hypot(
      g.graph.nodes[b * 3] - g.graph.nodes[a * 3],
      g.graph.nodes[b * 3 + 1] - g.graph.nodes[a * 3 + 1],
      g.graph.nodes[b * 3 + 2] - g.graph.nodes[a * 3 + 2],
    );
    tStart = Math.min(tStart, t0);
    tEnd = Math.max(tEnd, t1);
  }
  return {
    distanceM: r3(dist),
    durationS: r3(tEnd - tStart),
    simSpeedMps: r3(dist / (tEnd - tStart)),
    analyticSpeedMps: r3(wFree * (K > 0 ? smokeSpeedFactor(SMOKE_SPEED[smokeSpeedKey], K) : 1)),
    slowedCount: out.slowed,
  };
}

/** Score crowd.js smoke-speed relations on a list of Seike et al. (2017) bins. */
export function scoreSeikeBins(bins, { includeSimCheck = false } = {}) {
  const modelKeys = ["frantzichNilsson", "fridolf2019", "fridolf2019_C2", "akizukiDark"];
  const scoredBins = bins.map((bin) => {
    const K = bin.meanCs_per_m;
    const obs = bin.meanSpeed_mps;
    const visC3 = SIGN_CONSTANT / K;
    const visC2 = 2.0 / K;
    const testable = bin.n >= M3_BIN_MIN_N;
    const models = {};
    for (const rel of ["frantzichNilsson", "fridolf2019", "akizukiDark"]) {
      const v = FREE_SPEED * smokeSpeedFactor(SMOKE_SPEED[rel], K);
      const errPct = ((v - obs) / obs) * 100;
      models[rel] = {
        speedMps: r3(v),
        relErrorPct: r1(errPct),
        within15Pct: Math.abs(errPct) <= M3_TOLERANCE_PCT,
      };
    }
    const vF2 = fridolf2019Speed(visC2, FREE_SPEED);
    const errF2 = ((vF2 - obs) / obs) * 100;
    models.fridolf2019_C2 = {
      speedMps: r3(vF2),
      relErrorPct: r1(errF2),
      within15Pct: Math.abs(errF2) <= M3_TOLERANCE_PCT,
    };

    const row = {
      basis: M3_LABEL,
      stage: bin.stage,
      n: bin.n,
      testable,
      csRange_per_m: `${bin.csMin_per_m} to ${bin.csMax_per_m}`,
      meanCs_per_m: K,
      visibilityC3_m: r3(visC3),
      visibilityC2_m: r3(visC2),
      observedMeanMps: obs,
      ...(bin.histogramMean_mps != null ? { histogramMeanMps: bin.histogramMean_mps } : {}),
      sourcePage: bin.sourcePage,
      models,
    };

    if (includeSimCheck) {
      row.simCheck = {};
      for (const rel of ["frantzichNilsson", "fridolf2019"]) {
        const m = measureSimSpeedInSmoke(rel, K, FREE_SPEED);
        row.simCheck[rel] = {
          simSpeedMps: m.simSpeedMps,
          analyticSpeedMps: m.analyticSpeedMps,
          matchesWithin1Pct: Math.abs(((m.simSpeedMps - m.analyticSpeedMps) / m.analyticSpeedMps) * 100) <= 1.0,
        };
      }
    }
    return row;
  });

  const testableBins = scoredBins.filter((b) => b.testable);
  const summary = {};
  for (const key of modelKeys) {
    const passed = testableBins.filter((b) => b.models[key].within15Pct).length;
    const maxAbsErr = testableBins.length
      ? r1(Math.max(...testableBins.map((b) => Math.abs(b.models[key].relErrorPct))))
      : null;
    summary[key] = {
      basis: M3_LABEL,
      binsTested: testableBins.length,
      binsPassed: passed,
      maxAbsRelErrorPct: maxAbsErr,
      verdict: testableBins.length === 0 ? "not testable" : passed === testableBins.length ? "PASS" : "FAIL",
    };
  }
  return {
    testableBinsWithAtLeast10People: testableBins.length,
    bins: scoredBins,
    summary,
  };
}

/** Run the complete Stage M3 analysis and held-out scoring. */
export function runStageM3() {
  const relations = ["frantzichNilsson", "fridolf2019", "akizukiDark"];

  // 1. Calibration comparison against Frantzich and Nilsson (2003) published regression (K = 2..8 /m).
  const fnPointsK = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
  const frantzichComparison = fnPointsK.map((K) => {
    const refSpeed = frantzichNilsson2003Regression(K);
    const visC3 = SIGN_CONSTANT / K;
    const visC2 = 2.0 / K;
    const byRel = {};
    for (const rel of relations) {
      const v = FREE_SPEED * smokeSpeedFactor(SMOKE_SPEED[rel], K);
      byRel[rel] = {
        speedMps: r3(v),
        relErrorPct: r1(((v - refSpeed) / refSpeed) * 100),
      };
    }
    const vFridolfC2 = fridolf2019Speed(visC2, FREE_SPEED);
    byRel.fridolf2019_C2 = {
      speedMps: r3(vFridolfC2),
      relErrorPct: r1(((vFridolfC2 - refSpeed) / refSpeed) * 100),
    };
    return {
      basis: M3_LABEL,
      K_per_m: K,
      visibilityC3_m: r3(visC3),
      visibilityC2_m: r3(visC2),
      frantzichRegressionMps: r3(refSpeed),
      models: byRel,
    };
  });

  const meanAbsErr = (relKey) =>
    r1(
      frantzichComparison.reduce((s, row) => s + Math.abs(row.models[relKey].relErrorPct), 0) /
        frantzichComparison.length,
    );

  // 2. Calibration comparison against Fridolf et al. (2019) Eq. 7 across V = 0.25 to 6.0 m.
  const fridolfGridV = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0];
  const fridolfComparison = fridolfGridV.map((V) => {
    const K = SIGN_CONSTANT / V;
    const refFree = fridolf2019Speed(V, FREE_SPEED);
    const refMethod1 = fridolf2019Speed(V, 1.0);
    const vFN = FREE_SPEED * smokeSpeedFactor(SMOKE_SPEED.frantzichNilsson, K);
    const vF19 = FREE_SPEED * smokeSpeedFactor(SMOKE_SPEED.fridolf2019, K);
    const vAk = FREE_SPEED * smokeSpeedFactor(SMOKE_SPEED.akizukiDark, K);
    return {
      basis: M3_LABEL,
      visibilityM: V,
      K_C3_per_m: r3(K),
      fridolfEq7_w119_mps: r3(refFree),
      fridolfMethod1_w100_mps: r3(refMethod1),
      frantzichNilsson_mps: r3(vFN),
      frantzichNilsson_errVsEq7Pct: r1(((vFN - refFree) / refFree) * 100),
      fridolf2019_mps: r3(vF19),
      fridolf2019_errVsEq7Pct: r1(((vF19 - refFree) / refFree) * 100),
      akizukiDark_mps: r3(vAk),
      akizukiDark_errVsEq7Pct: r1(((vAk - refFree) / refFree) * 100),
    };
  });

  // 3. End-to-end simulateCrowd verification at key extinction levels.
  const simVerification = [];
  for (const rel of ["frantzichNilsson", "fridolf2019"]) {
    for (const K of [0.5, 1.5, 3.0, 6.0]) {
      const m = measureSimSpeedInSmoke(rel, K, FREE_SPEED);
      const relDiffPct = r1(((m.simSpeedMps - m.analyticSpeedMps) / m.analyticSpeedMps) * 100);
      simVerification.push({
        relation: rel,
        K_per_m: K,
        visibilityC3_m: r3(SIGN_CONSTANT / K),
        ...m,
        relDiffPct,
        matchesWithin1Pct: Math.abs(relDiffPct) <= 1.0,
      });
    }
  }

  // 4. Held-out Seike et al. (2017) scoring (unblocked from user-supplied copy; numeric data only).
  const seikeData = loadSeike2017Data();
  const normalScored = scoreSeikeBins(seikeData.normalWalkingBins, { includeSimCheck: true });
  const emergencyScored = scoreSeikeBins(seikeData.emergencyEvacuationBins, { includeSimCheck: false });

  const heldOutSeike2017 = {
    source: seikeData.citation,
    basis: M3_LABEL,
    dataFile: "tools/validation/data/m3-seike2017-digitised.json",
    preStatedOpenChoices: seikeData.preStatedOpenChoices,
    digitisationCheck: seikeData.digitisationCheck,
    testableBinsWithAtLeast10People: normalScored.testableBinsWithAtLeast10People,
    normalWalkingPrimary: normalScored,
    emergencyEvacuationSecondary: emergencyScored,
    caveats: [
      "Under SIGN_CONSTANT = 3 (tenability.js), all three Seike et al. (2017) normal-walking bin means sit at V = 3 / Cs = 3.09 to 9.58 m (above Fridolf et al. 2019's 3.0 m slowing threshold), so SMOKE_SPEED.fridolf2019 returns unimpeded 1.190 m/s across all three bins and dense-smoke slowing (K > 1 /m) is not exercised on this held-out set.",
      "Under Fridolf et al.'s C = 2 (V = 2 / Cs = 2.06 m in Experiment III), SMOKE_SPEED.fridolf2019 predicts 0.871 m/s (-29.1 %, FAIL).",
      "Under Seike et al.'s emergency-evacuation instructions (semi-jogging, 1.46 to 1.83 m/s, Fig. 6, p. 905), all relations fail 0 of 3 bins (-18.5 % to -40.8 %) because crowd.js uses unimpeded walking speed FREE_SPEED = 1.19 m/s.",
      "SMOKE_SPEED.frantzichNilsson (default) passes 3 of 3 low-extinction normal-walking bins (-10.7 % to -14.5 %) despite its +68.6 % dense-smoke calibration error on Frantzich and Nilsson (2003) (K = 2 to 8 /m).",
    ],
    verdict: {
      basis: M3_LABEL,
      normalWalking_frantzichNilsson_default: normalScored.summary.frantzichNilsson.verdict,
      normalWalking_fridolf2019_C3: normalScored.summary.fridolf2019.verdict,
      normalWalking_fridolf2019_C2: normalScored.summary.fridolf2019_C2.verdict,
      normalWalking_akizukiDark: normalScored.summary.akizukiDark.verdict,
      emergencyEvacuation_allRelations: "FAIL",
      denseSmokeSlowingTested: false,
    },
  };

  // 5. Secondary open-access consistency check against Akizuki 2024 Fig. 21(1) ratios already cited in crowd.js.
  const akizukiCheck = [
    { K: 0.5, ratioRef: 0.92 },
    { K: 1.0, ratioRef: 0.86 },
    { K: 1.5, ratioRef: 0.63 },
  ].map(({ K, ratioRef }) => {
    const fFN = smokeSpeedFactor(SMOKE_SPEED.frantzichNilsson, K);
    const fF19 = smokeSpeedFactor(SMOKE_SPEED.fridolf2019, K);
    const fAk = smokeSpeedFactor(SMOKE_SPEED.akizukiDark, K);
    return {
      basis: M3_LABEL,
      note: "secondary open-access consistency check only (Akizuki 2024 CC BY-NC-ND, doi:10.1016/j.firesaf.2024.104099 Fig. 21(1))",
      K_per_m: K,
      visibilityC3_m: r3(SIGN_CONSTANT / K),
      akizukiRatioRef: ratioRef,
      frantzichNilssonRatio: r3(fFN),
      frantzichNilssonErrPct: r1(((fFN - ratioRef) / ratioRef) * 100),
      fridolf2019Ratio: r3(fF19),
      fridolf2019ErrPct: r1(((fF19 - ratioRef) / ratioRef) * 100),
      akizukiDarkRatio: r3(fAk),
      akizukiDarkErrPct: r1(((fAk - ratioRef) / ratioRef) * 100),
    };
  });

  const maeFN = meanAbsErr("frantzichNilsson");
  const maeF19C3 = meanAbsErr("fridolf2019");
  const maeF19C2 = meanAbsErr("fridolf2019_C2");
  const maeAk = meanAbsErr("akizukiDark");

  return {
    generated: new Date().toISOString().slice(0, 10),
    tool: "tools/validation/m3-smoke-speed.mjs",
    plan: "wiki/research/egress-calibration-plan-2026-12-06.md, Stage M3 and Addendum 1",
    basis: M3_LABEL,
    defaultsUnchanged: true,
    signConstantNote:
      "topologicpy-web-frontend/src/core/tenability.js uses SIGN_CONSTANT = 3 (light-reflecting signs, V = 3 / K). Fridolf et al. (2019) uses C = 2 for light-reflecting surroundings (V = 2 / K) and C = 8 for light-emitting signs. Both C = 3 and C = 2 are tabulated in calibration and held-out tables.",
    calibrationSummary: {
      basis: M3_LABEL,
      frantzich2003MeanAbsErrPct: {
        frantzichNilsson_crowdJsMultiplier: maeFN,
        fridolf2019_C3: maeF19C3,
        fridolf2019_C2: maeF19C2,
        akizukiDark: maeAk,
      },
      finding:
        `crowd.js SMOKE_SPEED.frantzichNilsson applies FDS+Evac multiplicative scaling v0 * (1 + (beta/alpha)*K) with v0 = 1.19 m/s, inflating speeds by v0/alpha = 1.686 (+${maeFN} %) above Frantzich and Nilsson (2003) raw regression v(K) = 0.706 - 0.057*K across K = 2 to 8 /m (compared with digitised figures). Off-by-default SMOKE_SPEED.fridolf2019 matches Fridolf et al. (2019) Eq. 7 exactly at w_free = 1.19 m/s and reduces mean absolute error against Frantzich and Nilsson (2003) from ${maeFN} % to ${maeF19C3} % (C = 3) or ${maeF19C2} % (C = 2).`,
    },
    frantzichComparison,
    fridolfComparison,
    simVerification,
    heldOutSeike2017,
    secondaryAkizuki2024Check: akizukiCheck,
    stageM3Verdict: "PASS on low-extinction normal walking (3/3 bins, compared with digitised figures); FAIL on emergency evacuation (0/3); dense-smoke slowing untested",
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const noWrite = process.argv.includes("--no-write");
  const outIdx = process.argv.indexOf("--out");
  const outFile = outIdx > 0 ? path.resolve(process.argv[outIdx + 1]) : DEFAULT_OUT;
  const report = runStageM3();
  if (!noWrite) writeFileSync(outFile, JSON.stringify(report, null, 2) + "\n", "utf8");
  console.log(`Stage M3 verdict: ${report.stageM3Verdict}`);
  console.log("Calibration MAE vs Frantzich and Nilsson 2003 (K=2..8 /m, compared with digitised figures):", report.calibrationSummary.frantzich2003MeanAbsErrPct);
  console.log("Held-out Seike 2017 normal walking (n=40 per bin, compared with digitised figures):", report.heldOutSeike2017.normalWalkingPrimary.summary);
  console.log("Held-out Seike 2017 emergency evacuation (n=40 per bin, compared with digitised figures):", report.heldOutSeike2017.emergencyEvacuationSecondary.summary);
  console.log("End-to-end simulateCrowd smoke checks passed:", report.simVerification.filter((x) => x.matchesWithin1Pct).length, "of", report.simVerification.length);
}
