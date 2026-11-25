/**
 * Item 1 of plan 16.61 (the pressure step, far field): the rule applied to
 * two arms' results. It reads, per cell, each arm's suite results file
 * (validation-suite.mjs --pressure-stats) and the rows that
 * tenability-times.mjs wrote for the same files (--rows), and prints what
 * the rule asks for. No solver runs. The choices where the plan is silent
 * are in benchmark/results/2026-11-25-pstep-choices.md, written before any
 * result.
 *
 *   node tools/calibration/pstep-read.mjs --dir RESULTS_DIR --rows rows.json
 *        0.34=A-label:a.json,B-label:b.json [0.27=...] [--json out.json]
 *
 * A label is the key the rows file holds for that results file.
 */
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";

/** The far trees (16.61): NBS's corridor (3, 4, 5) and target room (8) trees; ATF's trees beyond the first (A). */
export const FAR = Object.freeze({ nbs: ["3", "4", "5", "8"], atf: ["B", "C", "F", "G"] });
/** The share of its distance to 1, in the logarithm, that the median must cover (16.61). */
export const SHARE = 0.2;

export const isFar = (row) => (FAR[row.dataset] || []).includes(row.device.split("/")[0]);

/** The median: the middle value, or the mean of the two middle ones. */
export function median(xs) {
  const v = xs.filter(Number.isFinite).sort((a, b) => a - b);
  if (!v.length) return null;
  return v.length % 2 ? v[v.length >> 1] : 0.5 * (v[v.length / 2 - 1] + v[v.length / 2]);
}

/** One arm's rows on one cell: the time to 60 C's outcomes by series and the far trees' ratios. */
export function readArm(rows) {
  const ok = rows.filter((r) => r.status === "ok");
  const count = (list) => {
    const c = { devices: list.length, pair: 0, unresolved: 0, early: 0, miss: 0, neither: 0 };
    for (const r of list) c[r.headCrossing60.outcome] += 1;
    return c;
  };
  const series = {};
  for (const d of [...new Set(ok.map((r) => r.dataset))]) series[d] = count(ok.filter((r) => r.dataset === d));
  const far = ok.filter(isFar);
  const ratios = far.filter((r) => r.headCrossing60.outcome === "pair").map((r) => ({ id: `${r.dataset}/${r.test}/${r.device}`, dataset: r.dataset, ratio: r.headCrossing60.model / r.headCrossing60.measured, model: r.headCrossing60.model, measured: r.headCrossing60.measured }));
  const farSeries = {};
  for (const d of Object.keys(FAR)) farSeries[d] = { ...count(far.filter((r) => r.dataset === d)), median: median(ratios.filter((x) => x.dataset === d).map((x) => x.ratio)) };
  return { all: count(ok), series, far: { ...count(far), median: median(ratios.map((x) => x.ratio)), series: farSeries, ratios } };
}

/** The rule of 16.61, item 1, on one cell. a, b: readArm of each arm; wordA, wordB: the layer depth's words. */
export function judge(a, b, wordA, wordB) {
  const dA = a.far.median != null ? Math.abs(Math.log(a.far.median)) : null;
  const dB = b.far.median != null ? Math.abs(Math.log(b.far.median)) : null;
  const missesDoNotRise = b.all.miss <= a.all.miss;
  const moved = dA != null && dB != null && dA > 0 ? dB <= (1 - SHARE) * dA : false;
  const crossed = dA != null && dB != null && Math.sign(Math.log(a.far.median)) * Math.sign(Math.log(b.far.median)) < 0;
  const wordUnchanged = wordA === wordB;
  return { missesA: a.all.miss, missesB: b.all.miss, missesDoNotRise, medianA: a.far.median, medianB: b.far.median, logDistanceA: dA, logDistanceB: dB, shareCovered: dA ? 1 - dB / dA : null, moved, crossedOne: crossed, depthWordA: wordA, depthWordB: wordB, wordUnchanged, passes: missesDoNotRise && moved && wordUnchanged };
}

/** A results file's pressure statistics and the suite's own words for the quantities read. */
export function readFile(report) {
  const runs = report.runs;
  const P = runs.map((r) => r.pressure).filter(Boolean);
  const steps = P.reduce((s, p) => s + p.steps, 0);
  const worst = P.reduce((m, p) => (p.divergenceLeftMax != null && (m == null || p.divergenceLeftMax > m.divergenceLeftMax) ? p : m), null);
  const pressure = P.length
    ? {
        runs: P.length,
        projection: [...new Set(P.map((p) => p.projection))],
        projectionTolerance: [...new Set(P.map((p) => p.projectionTolerance))],
        steps,
        sweepsMean: +(P.reduce((s, p) => s + p.sweepsMean * p.steps, 0) / steps).toFixed(2),
        sweepsMax: Math.max(...P.map((p) => p.sweepsMax)),
        stepsAtCapShare: +(P.reduce((s, p) => s + p.stepsAtCap, 0) / steps).toFixed(4),
        divergenceLeftMax: worst ? worst.divergenceLeftMax : null,
        divergenceLeftMaxMedianOverRuns: median(P.map((p) => p.divergenceLeftMax)),
        divergenceLeftMeanOfStepMax: +(P.reduce((s, p) => s + p.divergenceLeftMeanOfStepMax * p.steps, 0) / steps).toPrecision(4),
      }
    : null;
  const words = {};
  for (const q of ["headTemperature", "hglDepth", "hglTemperature"]) {
    const cell = Object.values(report.stats.byQuantity[q] || {})[0];
    words[q] = cell
      ? { pooled: { n: cell.pooled.n, delta: cell.pooled.delta, sigmaM: cell.pooled.sigmaM, tier: cell.pooled.tier }, final: cell.final, series: Object.fromEntries(Object.entries(report.stats.byDataset).filter(([, v]) => v[q]).map(([d, v]) => [d, (({ n, delta, sigmaM, tier }) => ({ n, delta, sigmaM, tier }))(Object.values(v[q])[0])])) }
      : null;
  }
  return { wallSeconds: Math.round(report.wallSeconds), jobs: report.jobs, runs: runs.length, stopped: runs.filter((r) => !r.health.ok).map((r) => r.id), runSeconds: Math.round(runs.reduce((s, r) => s + r.wallSeconds, 0)), solverRev: report.git?.solverRev, overrides: report.solver?.overrides, pressure, words };
}

const isMain = process.argv[1] && path.resolve(process.argv[1]).toLowerCase() === path.resolve(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1")).toLowerCase();
if (isMain) {
  const args = process.argv.slice(2);
  const flag = (name) => {
    const i = args.indexOf(name);
    return i >= 0 ? args[i + 1] : null;
  };
  const dir = flag("--dir") || ".";
  const rows = JSON.parse(readFileSync(flag("--rows"), "utf8"));
  const out = { tool: "tools/calibration/pstep-read.mjs", plan: "wiki/research/fire-calibration-plan-2026-11-11.md, section 16.61, item 1", far: FAR, share: SHARE, cells: {} };
  const f = (x, d = 3) => (x == null || !Number.isFinite(x) ? "n/a" : x.toFixed(d));
  for (const spec of args.filter((a) => /^[0-9.]+=/.test(a))) {
    const cell = spec.slice(0, spec.indexOf("="));
    const [A, B] = spec.slice(spec.indexOf("=") + 1).split(",").map((s) => {
      const [label, file] = s.split(":");
      if (!rows[label]) throw new Error(`the rows file has no ${label}`);
      return { label, file, ...readFile(JSON.parse(readFileSync(path.join(dir, file), "utf8"))), times: readArm(rows[label]) };
    });
    const verdict = judge(A.times, B.times, A.words.hglDepth?.final, B.words.hglDepth?.final);
    out.cells[cell] = { A, B, verdict };
    console.log(`\n=== ${cell} m`);
    for (const X of [A, B]) {
      const p = X.pressure;
      console.log(`${X.label}: ${X.runs} runs, ${X.wallSeconds} s wall (${X.jobs} jobs), stopped ${X.stopped.length}; projection ${p?.projection}, tolerance ${p?.projectionTolerance}; sweeps mean ${p?.sweepsMean}, max ${p?.sweepsMax}, steps at the limit ${f(100 * p?.stepsAtCapShare, 1)} %; divergence left: largest ${p?.divergenceLeftMax} 1/s, mean of each step's largest ${p?.divergenceLeftMeanOfStepMax} 1/s`);
      for (const [d, c] of Object.entries(X.times.series)) console.log(`  time to 60 C, ${d}: devices ${c.devices}, pairs ${c.pair}, unresolved ${c.unresolved}, early ${c.early}, misses ${c.miss}, neither ${c.neither}`);
      console.log(`  far trees: devices ${X.times.far.devices}, pairs ${X.times.far.pair}, misses ${X.times.far.miss}, median ratio ${f(X.times.far.median)} (${Object.entries(X.times.far.series).map(([d, s]) => `${d} ${f(s.median)}, ${s.pair} pairs`).join("; ")})`);
      for (const q of ["headTemperature", "hglDepth"]) console.log(`  ${q}: pooled ${X.words[q].pooled.n}: ${f(X.words[q].pooled.delta, 2)} / ${f(X.words[q].pooled.sigmaM, 2)}, word ${X.words[q].final}; ${Object.entries(X.words[q].series).map(([d, s]) => `${d} ${s.n}: ${f(s.delta, 2)} / ${f(s.sigmaM, 2)} (${s.tier})`).join("; ")}`);
    }
    console.log(`rule: misses ${verdict.missesA} -> ${verdict.missesB} (${verdict.missesDoNotRise ? "do not rise" : "RISE"}); far median ${f(verdict.medianA)} -> ${f(verdict.medianB)}, log distance ${f(verdict.logDistanceA)} -> ${f(verdict.logDistanceB)}, share covered ${f(verdict.shareCovered)} (${verdict.moved ? "at least" : "under"} ${SHARE})${verdict.crossedOne ? ", crossed 1" : ""}; depth word ${verdict.depthWordA} -> ${verdict.depthWordB}; this cell ${verdict.passes ? "passes" : "fails"}`);
  }
  const cells = Object.values(out.cells);
  out.supports = cells.length >= 2 && cells.every((c) => c.verdict.passes);
  out.cellsRead = Object.keys(out.cells);
  console.log(`\n${cells.length >= 2 ? (out.supports ? "supports the cause" : "does not support the cause") : `one cell only (${out.cellsRead.join(", ")}): ${cells.every((c) => c.verdict.passes) ? "passes there; the rule asks for both cells" : "does not support the cause (it fails on a cell)"}`}`);
  const j = flag("--json");
  if (j) {
    mkdirSync(path.dirname(path.resolve(j)), { recursive: true });
    writeFileSync(path.resolve(j), JSON.stringify(out, null, 1) + "\n");
    console.log(`wrote ${j}`);
  }
}
