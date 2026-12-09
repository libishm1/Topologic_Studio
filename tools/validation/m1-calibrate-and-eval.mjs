/**
 * Stage M1 (bottlenecks and corridors) calibration and held-out evaluation for
 * core/crowd.js, following wiki/research/egress-calibration-plan-2026-12-06.md
 * (Stage M1 and Addendum 1):
 *   - Calibration set ONLY: Bottleneck, Caserne 2006 (doi:10.34735/ped.2006.2;
 *     10 widths 0.9 to 2.5 m + 3 lengths 0.06, 2.0, 4.0 m).
 *   - What may be tuned (on Caserne 2006 only): passage flow capacity
 *     (corridorFlow, corridorBoundary) and densityReading, nothing else.
 *     crowd.js defaults remain unchanged (PASSAGE_FLOW_CALIBRATED is off by default).
 *   - Held-out sets (evaluated once with zero tuning):
 *       1. HERMES 2009 wide bottleneck (doi:10.34735/ped.2009.6; 5 widths 2.4 to 5.0 m).
 *          Rule: model specific flow Js within the 10 to 90 % band at every width.
 *       2. Unidirectional corridor 2009 (doi:10.34735/ped.2009.13 closed and .14 open).
 *          Rule: model density-speed relation within 15 % of measured median up to 3 persons/m^2.
 *
 *   node tools/validation/m1-calibrate-and-eval.mjs [--quick] [--no-write] [--out FILE]
 */
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  DENSITY_READING_DEFAULT,
  PASSAGE_FLOW_CALIBRATED,
  simulateCrowd,
} from "../../topologicpy-web-frontend/src/core/crowd.js";
import { buildM1Suite, corridorGeometry } from "./m1-geometries.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const BANDS_FILE = path.join(HERE, "data", "m1-juelich-bands.json");
const DEFAULT_OUT = path.join(HERE, "data", "m1-calibration-results.json");

const r3 = (x) => (Number.isFinite(x) ? +x.toFixed(3) : null);
const r4 = (x) => (Number.isFinite(x) ? +x.toFixed(4) : null);

/**
 * Measure steady-state bottleneck flow J (persons/s) and specific flow Js = J / widthM
 * across x = g.measurementPlaneX using the middle 80 % crossing core (matching
 * tools/validation/m1-juelich-reduce.mjs).
 */
export function measureBottleneckCrossing(g, out) {
  const n = g.graph.nodes.length / 3;
  const xPlane = g.measurementPlaneX;
  const crossings = [];
  for (let i = 0; i < out.people; i += 1) {
    const f = out.first[i];
    const cnt = out.count[i];
    for (let j = 0; j < cnt; j += 1) {
      const q = (f + j) * 4;
      const t0 = out.segments[q];
      const t1 = out.segments[q + 1];
      const a = out.segments[q + 2];
      const b = out.segments[q + 3];
      if (a >= n || b >= n) continue;
      const xa = g.graph.nodes[a * 3];
      const xb = g.graph.nodes[b * 3];
      if (xa < xPlane && xb >= xPlane) {
        const frac = (xPlane - xa) / (xb - xa);
        crossings.push(t0 + frac * (t1 - t0));
        break;
      }
    }
  }
  crossings.sort((a, b) => a - b);
  const N = crossings.length;
  if (N < 20) return { crossings: N, J: NaN, Js: NaN, durationS: NaN };
  const lo = Math.floor(0.1 * N);
  const hi = Math.ceil(0.9 * N) - 1;
  const dur = crossings[hi] - crossings[lo];
  const J = (hi - lo) / dur;
  return { crossings: N, J, Js: J / g.widthM, durationS: dur };
}

/** Interpolated longitudinal coordinate x(t) for person i; null once exited. */
function posXAt(graph, out, i, t, n) {
  if (t >= out.outAt[i]) return null;
  const f = out.first[i];
  const cnt = out.count[i];
  let last = cnt ? out.segments[f * 4 + 2] : -1;
  for (let j = 0; j < cnt; j += 1) {
    const q = (f + j) * 4;
    const t0 = out.segments[q];
    const t1 = out.segments[q + 1];
    const a = out.segments[q + 2];
    const b = out.segments[q + 3];
    if (b >= n) break;
    if (t < t0) break;
    if (t <= t1) {
      const frac = t1 > t0 ? (t - t0) / (t1 - t0) : 1;
      return graph.nodes[a * 3] + frac * (graph.nodes[b * 3] - graph.nodes[a * 3]);
    }
    last = b;
  }
  return last >= 0 && last < n ? graph.nodes[last * 3] : null;
}

/** Evaluate a bottleneck series (Caserne 2006 or HERMES 2009) against its reduced bands. */
export function evaluateBottleneckSeries(geometries, refRuns, crowdOpts, { seeds = [1, 2, 3], horizon = 600 } = {}) {
  const refMap = new Map(refRuns.map((r) => [r.run, r]));
  const rows = [];
  let inBand = 0;
  let inBandWidths = 0;
  let widthCount = 0;
  let sumJ = 0;
  let sumSqRel = 0;

  for (const g of geometries) {
    const ref = refMap.get(g.id);
    const jsList = [];
    for (const seed of seeds) {
      const out = simulateCrowd(g.graph, {
        exits: g.exits,
        groups: [{ nodes: g.startNodes, count: g.people, start: [0, 0] }],
        doorWidths: g.doorWidths,
        passageWidths: g.passageWidths,
        choice: "nearest",
        seed,
        horizon,
        ...crowdOpts,
      });
      jsList.push(measureBottleneckCrossing(g, out).Js);
    }
    const Js = jsList.reduce((a, b) => a + b, 0) / jsList.length;
    const [p10, p90] = ref.band10to90;
    const ok = Js >= p10 && Js <= p90;
    const h = (p90 - p10) / 2;
    const jTerm = ((Js - ref.specificFlow) / h) ** 2;
    const rel = (Js - ref.specificFlow) / ref.specificFlow;
    if (ok) inBand += 1;
    if (ref.series === "width") {
      widthCount += 1;
      if (ok) inBandWidths += 1;
    }
    sumJ += jTerm;
    sumSqRel += rel * rel;
    rows.push({
      run: g.id,
      series: ref.series,
      widthM: g.widthM,
      lengthM: g.lengthM,
      latticeWidthM: g.latticeWidthM,
      modelJs: r3(Js),
      measuredJs: ref.specificFlow,
      band10to90: ref.band10to90,
      relErrorPct: +(rel * 100).toFixed(1),
      insideBand: ok,
    });
  }

  return {
    inBand,
    total: rows.length,
    inBandWidths,
    widthCount,
    pass: inBand === rows.length,
    objectiveJ: r4(sumJ / rows.length),
    rmsRelErrorPct: +(Math.sqrt(sumSqRel / rows.length) * 100).toFixed(2),
    runs: rows,
  };
}

/**
 * Calibrate passage flow capacity and density reading strictly on Caserne 2006
 * (never inspecting HERMES 2009 or Corridor 2009). Selection mirrors
 * tools/validation/crowd-calibrate.mjs: maximize runs inside the 10 to 90 % band,
 * minimize objective J, and break ties within 5 % of best J toward default reading.
 */
export function calibrateOnCaserne2006(suite, bands, { quick = false } = {}) {
  const refRuns = bands.bottlenecks.caserne2006.runs;
  const flows = quick ? [1.9, 2.1, 2.3, 2.4] : [1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5];
  const boundaries = quick ? [0.0, 0.05, 0.10, 0.15] : [0.0, 0.05, 0.10, 0.15, 0.20];

  const passageGrid = [];
  for (const corridorFlow of flows) {
    for (const corridorBoundary of boundaries) {
      const ev = evaluateBottleneckSeries(
        suite.caserne2006,
        refRuns,
        { passageFlow: { corridorFlow, corridorBoundary }, densityReading: null },
        { seeds: [1] },
      );
      passageGrid.push({
        corridorFlow,
        corridorBoundary,
        inBand: ev.inBand,
        inBandWidths: ev.inBandWidths,
        objectiveJ: ev.objectiveJ,
        rmsRelErrorPct: ev.rmsRelErrorPct,
      });
    }
  }
  passageGrid.sort((a, b) => b.inBand - a.inBand || a.objectiveJ - b.objectiveJ);
  const chosenPassage = passageGrid[0];

  // Density reading sensitivity at chosen passage capacity (Caserne 2006 only).
  const centres = ["ahead", "own"];
  const radii = quick ? [1.0, 2.0] : [1.0, 1.5, 2.0];
  const areas = ["all", "standing"];
  const floors = quick ? [0.15, 0.10] : [0.15, 0.10, 0.05];
  const densityGrid = [];
  for (const centre of centres) {
    for (const radius of radii) {
      for (const area of areas) {
        for (const floor of floors) {
          const reading = { centre, radius, area, floor };
          const ev = evaluateBottleneckSeries(
            suite.caserne2006,
            refRuns,
            {
              passageFlow: {
                corridorFlow: chosenPassage.corridorFlow,
                corridorBoundary: chosenPassage.corridorBoundary,
              },
              densityReading: reading,
            },
            { seeds: [1] },
          );
          const changed = Object.keys(DENSITY_READING_DEFAULT).filter((k) => reading[k] !== DENSITY_READING_DEFAULT[k]).length;
          densityGrid.push({
            ...reading,
            changed,
            inBand: ev.inBand,
            objectiveJ: ev.objectiveJ,
            rmsRelErrorPct: ev.rmsRelErrorPct,
          });
        }
      }
    }
  }
  const maxIn = Math.max(...densityGrid.map((d) => d.inBand));
  const top = densityGrid.filter((d) => d.inBand === maxIn);
  const bestJ = Math.min(...top.map((d) => d.objectiveJ));
  const tied = top.filter((d) => d.objectiveJ <= bestJ * 1.05);
  tied.sort((a, b) => a.changed - b.changed || a.radius - b.radius || b.floor - a.floor || a.objectiveJ - b.objectiveJ);
  const chosenReading = tied[0];

  return {
    chosenPassage: {
      corridorFlow: chosenPassage.corridorFlow,
      corridorBoundary: chosenPassage.corridorBoundary,
    },
    chosenReading: {
      centre: chosenReading.centre,
      radius: chosenReading.radius,
      area: chosenReading.area,
      floor: chosenReading.floor,
      changedFromDefault: chosenReading.changed,
      tiedCountWithin5PctJ: tied.length,
    },
    passageGridTop5: passageGrid.slice(0, 5),
    densityGridCount: densityGrid.length,
  };
}

/**
 * Evaluate unidirectional corridor density-speed relation on held-out Corridor 2009
 * (open, closed, and combined bins up to 3.0 persons/m^2; 15 % median error rule).
 */
export function evaluateCorridor2009(bands, crowdOpts, {
  widths = [1.0, 1.4, 1.8, 2.4, 3.0],
  lengthM = 60.0,
  tStart = 4.0,
  tEnd = 16.0,
  tStep = 2.0,
  seeds = [1, 2],
  densities = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.3, 3.6],
} = {}) {
  const pairs = [];
  for (const widthM of widths) {
    const g = corridorGeometry({ id: `corridor-${Math.round(widthM * 100)}`, widthM, lengthM, measureSpanM: 4.0 });
    const [x0, x1] = g.measurementZoneX;
    const areaLat = g.latticeWidthM * (x1 - x0);
    const n = g.graph.nodes.length / 3;
    const floorNodes = [];
    for (let v = 0; v < n; v += 1) if (g.graph.kinds[v] === 0) floorNodes.push(v);

    for (const rhoTarget of densities) {
      const count = Math.max(2, Math.min(floorNodes.length, Math.round(rhoTarget * g.latticeWidthM * lengthM)));
      for (const seed of seeds) {
        const out = simulateCrowd(g.graph, {
          exits: g.exits,
          groups: [{ nodes: floorNodes, count, start: [0, 0] }],
          doorWidths: g.doorWidths,
          passageWidths: g.passageWidths,
          choice: "nearest",
          seed,
          horizon: tEnd + 3,
          ...crowdOpts,
        });
        for (let t = tStart; t <= tEnd; t += tStep) {
          let inZone = 0;
          let vSum = 0;
          let vCnt = 0;
          for (let i = 0; i < out.people; i += 1) {
            const xm = posXAt(g.graph, out, i, t, n);
            if (xm === null || xm < x0 || xm > x1) continue;
            inZone += 1;
            const xp = posXAt(g.graph, out, i, t - 0.5, n);
            const xn = posXAt(g.graph, out, i, t + 0.5, n);
            if (xp !== null && xn !== null) {
              vSum += (xn - xp) / 1.0;
              vCnt += 1;
            }
          }
          if (vCnt > 0) pairs.push([inZone / areaLat, vSum / vCnt]);
        }
      }
    }
  }

  const byDataset = {};
  for (const dsName of ["open2009", "closed2009", "combined"]) {
    const refBins = bands.corridors[dsName].bins.filter(
      (b) => b.densityRange[0] >= 0.25 - 1e-9 && b.densityRange[1] <= 3.0 + 1e-9,
    );
    const bins = [];
    let passBins = 0;
    let maxAbsErrPct = 0;
    for (const b of refBins) {
      const [lo, hi] = b.densityRange;
      const vs = pairs.filter(([r]) => r >= lo && r < hi).map(([, v]) => v);
      const vMean = vs.length ? vs.reduce((a, c) => a + c, 0) / vs.length : NaN;
      const errPct = Number.isFinite(vMean) ? ((vMean - b.median) / b.median) * 100 : NaN;
      const ok = Number.isFinite(errPct) && Math.abs(errPct) <= 15;
      if (ok) passBins += 1;
      if (Number.isFinite(errPct)) maxAbsErrPct = Math.max(maxAbsErrPct, Math.abs(errPct));
      bins.push({
        densityRange: b.densityRange,
        samples: vs.length,
        modelMeanSpeed: r3(vMean),
        measuredMedianSpeed: b.median,
        relErrorPct: Number.isFinite(errPct) ? +errPct.toFixed(1) : null,
        within15Pct: ok,
      });
    }
    byDataset[dsName] = {
      passBins,
      totalBins: bins.length,
      pass: passBins === bins.length,
      maxAbsErrPct: +maxAbsErrPct.toFixed(1),
      bins,
    };
  }

  return { lengthM, totalSamples: pairs.length, byDataset };
}

/** Run the complete Stage M1 calibration and held-out evaluation suite. */
export function runStageM1({ quick = false } = {}) {
  const bands = JSON.parse(readFileSync(BANDS_FILE, "utf8"));
  const suite = buildM1Suite();
  const seeds = quick ? [1] : [1, 2, 3];
  const corrSeeds = quick ? [1] : [1, 2];

  const calibration = calibrateOnCaserne2006(suite, bands, { quick });

  const configs = {
    default: { passageFlow: false, densityReading: null },
    sfpePassage: { passageFlow: true, densityReading: null },
    m1Calibrated: { passageFlow: "calibrated", densityReading: null },
    m1CalibratedWithRimea16Density: { passageFlow: "calibrated", densityReading: "calibrated" },
  };

  const results = {};
  for (const [name, cfg] of Object.entries(configs)) {
    const caserne2006 = evaluateBottleneckSeries(suite.caserne2006, bands.bottlenecks.caserne2006.runs, cfg, { seeds });
    const hermes2009 = evaluateBottleneckSeries(suite.hermes2009, bands.bottlenecks.hermes2009.runs, cfg, { seeds });
    const corridor2009 = evaluateCorridor2009(bands, cfg, { seeds: corrSeeds });
    results[name] = {
      options: cfg,
      caserne2006,
      hermes2009,
      corridor2009,
      heldOutPass:
        hermes2009.pass &&
        corridor2009.byDataset.open2009.pass &&
        corridor2009.byDataset.closed2009.pass,
    };
  }

  // Short-corridor (14 m) consistency check for the Caserne-calibrated setting.
  const corridor14mCheck = evaluateCorridor2009(bands, configs.m1Calibrated, {
    lengthM: 14.0,
    tStart: 1.5,
    tEnd: 3.5,
    tStep: 0.5,
    seeds: corrSeeds,
  });

  return {
    generated: new Date().toISOString().slice(0, 10),
    tool: "tools/validation/m1-calibrate-and-eval.mjs",
    plan: "wiki/research/egress-calibration-plan-2026-12-06.md, Stage M1 and Addendum 1",
    defaultsUnchanged: true,
    calibratedPreset: PASSAGE_FLOW_CALIBRATED,
    calibration,
    results,
    corridor14mCheck,
    stageM1Verdict: results.m1Calibrated.heldOutPass ? "PASS" : "FAIL",
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const quick = process.argv.includes("--quick");
  const noWrite = process.argv.includes("--no-write");
  const outIdx = process.argv.indexOf("--out");
  const outFile = outIdx > 0 ? path.resolve(process.argv[outIdx + 1]) : DEFAULT_OUT;
  const report = runStageM1({ quick });
  if (!noWrite) writeFileSync(outFile, JSON.stringify(report, null, 2) + "\n", "utf8");
  console.log(`Stage M1 verdict: ${report.stageM1Verdict}`);
  console.log(`Calibration (Caserne 2006 only): F=${report.calibration.chosenPassage.corridorFlow}, b=${report.calibration.chosenPassage.corridorBoundary}, reading=${JSON.stringify(report.calibration.chosenReading)}`);
  for (const [name, r] of Object.entries(report.results)) {
    console.log(
      `  ${name.padEnd(32)} | Caserne ${r.caserne2006.inBand}/${r.caserne2006.total} (rms ${r.caserne2006.rmsRelErrorPct}%) | HERMES ${r.hermes2009.inBand}/${r.hermes2009.total} | Corr open ${r.corridor2009.byDataset.open2009.passBins}/${r.corridor2009.byDataset.open2009.totalBins}, closed ${r.corridor2009.byDataset.closed2009.passBins}/${r.corridor2009.byDataset.closed2009.totalBins} | heldOut=${r.heldOutPass ? "PASS" : "FAIL"}`,
    );
  }
}
