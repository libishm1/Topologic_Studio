/**
 * Temperatures read as a thermocouple bead (fire-calibration-plan-2026-11-11.md,
 * section 16.61, item 3): a second reading beside the present one, made from a
 * run of the validation suite that stored what it needs (validation-suite.mjs
 * --store-bead). Post-processing only: no solver runs here.
 *
 * The rule (fixed in 16.61 before this file was written): the steady bead of
 * lib/bead.mjs (1 mm, emissivity 0.85, Ranz and Marshall with the model's own
 * speed at the cell), applied to each cell's gas temperature each second,
 * before the suite's own reductions (the time means, Janssens and Tran's layer,
 * the peak over the window). The measured side is untouched. Readings:
 *
 *   gas      the surroundings at the gas's own temperature: no correction.
 *            This must give the suite's pairs back to the last digit, and is
 *            the check of this file's reductions (it stops if it does not);
 *   wall     the surroundings at the nearest wall surface's temperature, as
 *            stored; ambient where a device has no wall (16.61's bead reading);
 *   ambient  the surroundings at ambient everywhere: the largest correction a
 *            bead in this gas at this speed can have (the outer bound).
 *
 * Compared: the layer temperature (hglTemperature), the ceiling jet and the
 * head-height temperature, by series and pooled, with the suite's own
 * statistics and word rule (validation-suite.mjs summarise) for each reading.
 * The words of record stay the present reading's (16.61).
 *
 *   node tools/calibration/bead-reading.mjs --stored RUN.json [--against SAVED.json] [--json OUT.json]
 *
 * --against first compares every pair of the stored run with a saved results
 * file's (same run, quantity and device) and stops if any differs, before
 * anything else is read from the stored run.
 */
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { PLAN, summarise } from "./validation-suite.mjs";
import * as S from "./lib/stats.mjs";
import * as HD from "./lib/head.mjs";
import { BEAD, beadCoefficient, beadTemperature, solveBead } from "./lib/bead.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const QUANTITIES = ["hglTemperature", "ceilingJet", "headTemperature"];
const READINGS = ["gas", "wall", "ambient"];
const BANDS = [
  { name: "under 100 C", lo: -Infinity, hi: 100 },
  { name: "100 to 300 C", lo: 100, hi: 300 },
  { name: "over 300 C", lo: 300, hi: Infinity },
];
const KELVIN = 273.15;

const args = process.argv.slice(2);
const flag = (name, fallback = null) => {
  const i = args.indexOf(name);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
};
const decode = (s) => {
  const b = Buffer.from(s, "base64");
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
};
const key = (p) => `${p.dataset}/${p.test}@${p.cell}|${p.quantity}|${p.device}`;
const median = (list) => {
  if (!list.length) return null;
  const a = list.slice().sort((x, y) => x - y);
  return a.length % 2 ? a[a.length >> 1] : 0.5 * (a[a.length / 2 - 1] + a[a.length / 2]);
};

/** The pairs of two results files compared: same run, quantity and device, model and measured equal. */
export function comparePairs(mine, saved) {
  const theirs = new Map(saved.runs.flatMap((r) => r.pairs).map((p) => [key(p), p]));
  const out = { pairs: 0, equal: 0, differing: [], missingInSaved: [], missingInStored: [], stopped: { stored: mine.runs.filter((r) => !r.health.ok).map((r) => r.id), saved: saved.runs.filter((r) => !r.health.ok).map((r) => r.id) } };
  const seen = new Set();
  for (const p of mine.runs.flatMap((r) => r.pairs)) {
    out.pairs += 1;
    seen.add(key(p));
    const q = theirs.get(key(p));
    if (!q) out.missingInSaved.push(key(p));
    else if (q.model === p.model && q.measured === p.measured) out.equal += 1;
    else out.differing.push({ pair: key(p), stored: [p.model, p.measured], saved: [q.model, q.measured] });
  }
  for (const k of theirs.keys()) if (!seen.has(k)) out.missingInStored.push(k);
  out.same = out.equal === out.pairs && !out.missingInStored.length;
  return out;
}

/**
 * One run's pairs of the three quantities under a reading: the suite's own
 * reductions (validation-suite.mjs runCase; lib/head.mjs headPairs) on each
 * cell's bead temperature. `surround(Tg, wall)` gives the surroundings'
 * temperature for a cell-second.
 */
export function readingPairs(run, T, surround, tally = null) {
  const B = run.series.bead;
  const Ta = T.ambientC + KELVIN;
  const h = run.cell, horizon = run.horizon, dataset = run.dataset;
  const from = run.series.from ?? 1;
  const bead = (dev) => {
    // Per cell, its series of bead temperatures.
    const Tg = dev.T.map(decode), U = dev.speed.map(decode), W = dev.wall.map(decode);
    return Tg.map((col, c) =>
      Float64Array.from(col, (t, q) => {
        const Ts = surround(t, W[c][q], Ta);
        const Tb = beadTemperature(t, U[c][q], Ts);
        if (tally) tally(t, U[c][q], Ts, Tb, W[c][q]);
        return Tb;
      }),
    );
  };
  const trees = (T.trees || []).filter((tr) => B.trees[tr.id]).map((tr) => {
    const s = B.trees[tr.id];
    const cols = bead(s);
    const n = cols.length ? cols[0].length : 0;
    // The suite's rows: one profile a second.
    const rows = Array.from({ length: n }, (_, q) => Float64Array.from(cols, (col) => col[q]));
    return { id: tr.id, z: s.z, modelH: s.modelH, end: s.end, rows, cols };
  });
  const points = (T.points || []).filter((p) => B.points[p.id]).map((p) => ({ id: p.id, quantity: B.points[p.id].quantity, series: bead(B.points[p.id])[0] }));
  const seconds = Array.from({ length: trees[0]?.rows.length ?? points[0]?.series.length ?? 0 }, (_, q) => from + q);

  const pairs = [];
  const push = (quantity, device, model, measured) => pairs.push({ dataset, test: T.id, cell: h, quantity, device, model: Number.isFinite(model) ? +model.toFixed(4) : null, measured: Number.isFinite(measured) ? +measured.toFixed(4) : null });
  const mean = (rows) => {
    const out = new Float64Array(rows[0].length);
    for (const r of rows) for (let q = 0; q < r.length; q += 1) out[q] += r[q] / rows.length;
    return out;
  };
  if (run.health.ok) {
    if (T.steady) {
      const steadyFrom = PLAN[dataset].steadyFrom;
      const pick = seconds.map((s, q) => (s > steadyFrom ? q : -1)).filter((q) => q >= 0);
      for (const tr of trees) {
        const jt = S.janssensTran(tr.z, Array.from(mean(pick.map((p) => tr.rows[p]))), tr.modelH);
        push("hglTemperature", tr.id, jt.upper - Ta, T.measured.trees[tr.id].Tu - T.ambientC);
      }
    } else {
      const M = T.measured;
      const dts = M.times.slice(1).map((t, q) => t - M.times[q]).sort((a, b) => a - b);
      const spacing = dts[dts.length >> 1] || 1;
      const at = (t, series) => {
        const lo = t - spacing / 2, hi = t + spacing / 2;
        const rows = [];
        for (let q = 0; q < seconds.length; q += 1) if (seconds[q] > lo && seconds[q] <= hi) rows.push(series[q]);
        return rows.length ? rows : null;
      };
      const inWindow = (w) => M.times.map((t, q) => [t, q]).filter(([t]) => t >= Math.max(1, w[0]) && t <= Math.min(w[1], horizon));
      for (const tr of trees) {
        const m = M.trees[tr.id];
        let best = null, bestM = null;
        for (const [t, iq] of inWindow(T.windows.hglTemperature)) {
          const rows = at(t, tr.rows);
          const meas = m.Tu[iq];
          if (!rows || meas == null) continue;
          const jt = S.janssensTran(tr.z, Array.from(mean(rows)), tr.modelH);
          const mv = jt.upper - Ta, ev = meas - T.ambientC;
          best = best == null ? mv : Math.max(best, mv);
          bestM = bestM == null ? ev : Math.max(bestM, ev);
        }
        push("hglTemperature", tr.id, best, bestM);
      }
      for (const p of points) {
        const series = M.points[p.id];
        if (!series) continue;
        const one = Array.from(p.series, (x) => [x]);
        let best = null, bestM = null;
        for (const [t, iq] of inWindow(T.windows[p.quantity])) {
          const rows = at(t, one);
          const meas = series[iq];
          if (!rows || meas == null) continue;
          const model = mean(rows)[0] - Ta, measured = meas - T.ambientC;
          best = best == null ? model : Math.max(best, model);
          bestM = bestM == null ? measured : Math.max(bestM, measured);
        }
        push(p.quantity, p.id, best, bestM);
      }
    }
  }
  // Head height: the suite's stored cells (centres 1.5 - h to 2.0 + h), their values to 0.01 K, through its own reducer.
  const head = {};
  for (const tr of trees) {
    const pick = tr.z.map((z, i) => (z >= 1.5 - h && z <= 2.0 + h ? i : -1)).filter((i) => i >= 0);
    if (!pick.length) continue;
    head[tr.id] = { z: pick.map((i) => +tr.z[i].toFixed(3)), T: pick.map((i) => Array.from(tr.cols[i], (x) => +x.toFixed(2))), ...(tr.end != null ? { end: +tr.end.toFixed(3) } : {}) };
  }
  const hp = HD.headPairs({ dataset, cell: h, horizon, health: run.health, series: { from, step: 1, head } }, T, PLAN[dataset].steadyFrom);
  for (const p of hp.pairs) pairs.push({ dataset: p.dataset, test: p.test, cell: p.cell, quantity: p.quantity, device: p.device, model: p.model, measured: p.measured });
  return pairs;
}

/** Ferrari's closed form of the bead's quartic (a second route to solveBead's root). */
function ferrari(Tg, Ts, h, eps) {
  const es = eps * 5.670374419e-8;
  const a = h / es, b = a * Tg + Ts ** 4;
  const d = Math.sqrt(a ** 4 / 4 + ((4 * b) / 3) ** 3);
  const y = Math.cbrt((a * a) / 2 + d) + Math.cbrt((a * a) / 2 - d);
  return (-Math.sqrt(y) + Math.sqrt((2 * a) / Math.sqrt(y) - y)) / 2;
}

function main() {
  const storedFile = flag("--stored");
  if (!storedFile) throw new Error("--stored RUN.json: a run of validation-suite.mjs --store-bead");
  const report = JSON.parse(readFileSync(storedFile, "utf8"));
  const out = { generated: new Date().toISOString(), tool: "tools/calibration/bead-reading.mjs", plan: "wiki/research/fire-calibration-plan-2026-11-11.md, section 16.61, item 3", stored: { file: path.basename(storedFile), generated: report.generated, solverRev: report.git?.solverRev ?? null, runs: report.runs.length, stopped: report.runs.filter((r) => !r.health.ok).map((r) => r.id), settings: { datasets: report.settings.datasets, cells: report.settings.cells, walls: report.settings.walls, storeBead: report.settings.storeBead } }, bead: { ...BEAD, balance: "h (Tg - Tb) = eps sigma (Tb^4 - Ts^4), steady; Nu = 2 + 0.6 Re^(1/2) Pr^(1/3), dry air at Tg (lib/bead.mjs)" } };

  // 1. The stored run's pairs against the saved file's, before anything else.
  const against = flag("--against");
  if (against) {
    const cmp = comparePairs(report, JSON.parse(readFileSync(against, "utf8")));
    out.against = { file: path.basename(against), ...cmp, differing: cmp.differing.slice(0, 50), nDiffering: cmp.differing.length };
    console.log(`Pairs against ${path.basename(against)}: ${cmp.equal} of ${cmp.pairs} equal; ${cmp.differing.length} differ; ${cmp.missingInSaved.length} not in the saved file; ${cmp.missingInStored.length} of the saved file's not in the stored run; stopped: stored ${cmp.stopped.stored.length}, saved ${cmp.stopped.saved.length}`);
    for (const d of cmp.differing.slice(0, 10)) console.log(`  differs: ${d.pair}: stored ${d.stored.join(" / ")}, saved ${d.saved.join(" / ")}`);
    if (!cmp.same && !args.includes("--allow-differing")) {
      console.log("stopped: the stored run's pairs are not the saved file's (--allow-differing to go on)");
      if (flag("--json")) writeFileSync(flag("--json"), JSON.stringify(out, null, 1) + "\n");
      process.exitCode = 1;
      return;
    }
  }

  // 2. The three readings' pairs.
  const tests = {};
  for (const d of new Set(report.runs.map((r) => r.dataset))) for (const T of JSON.parse(readFileSync(path.join(HERE, "data", `${d}.json`), "utf8")).tests) tests[`${d}/${T.id}`] = T;
  const surround = { gas: (Tg) => Tg, wall: (Tg, wall, Ta) => (Number.isFinite(wall) ? wall : Ta), ambient: (Tg, wall, Ta) => Ta };
  // Second route: every cell-second's root against Ferrari's closed form, and what the bead sees.
  const route = { samples: 0, largest: 0, noWall: 0, wallHotter: 0 };
  const speeds = [], hs = [];
  const tallyWall = (Tg, U, Ts, Tb, wall) => {
    route.samples += 1;
    if (!Number.isFinite(wall)) route.noWall += 1;
    if (Ts > Tg) route.wallHotter += 1;
    const hc = beadCoefficient(Tg, U, BEAD.diameter);
    if (Ts !== Tg) route.largest = Math.max(route.largest, Math.abs(Tb - ferrari(Tg, Ts, hc, BEAD.emissivity)), Math.abs(Tb - solveBead(Tg, Ts, hc, BEAD.emissivity)));
    if (route.samples % 97 === 0) (speeds.push(U), hs.push(hc));
  };
  const byReading = Object.fromEntries(READINGS.map((r) => [r, new Map()]));
  const stored = report.runs.filter((r) => r.series?.bead);
  for (const run of stored) {
    const T = tests[`${run.dataset}/${run.test}`];
    for (const r of READINGS) byReading[r].set(run.id, readingPairs(run, T, surround[r], r === "wall" ? tallyWall : null));
  }
  out.secondRoute = { what: "every cell-second of the wall reading: solveBead against Ferrari's closed form of the quartic", samples: route.samples, largestDifferenceK: +route.largest.toExponential(2), withNoWall: route.noWall, wallHotterThanGas: route.wallHotter, speedMedian: +median(speeds).toFixed(3), coefficientMedian: +median(hs).toFixed(1) };

  // 3. The check: the gas reading is the suite's own pairs, to the last digit.
  const check = { pairs: 0, equal: 0, differing: [] };
  for (const run of stored) {
    const mine = new Map(byReading.gas.get(run.id).map((p) => [key(p), p]));
    const own = run.pairs.filter((p) => QUANTITIES.includes(p.quantity));
    if (own.length !== mine.size) check.differing.push({ run: run.id, why: `${own.length} pairs in the run, ${mine.size} made here` });
    for (const p of own) {
      check.pairs += 1;
      const q = mine.get(key(p));
      if (q && q.model === p.model && q.measured === p.measured) check.equal += 1;
      else check.differing.push({ pair: key(p), run: [p.model, p.measured], here: q ? [q.model, q.measured] : null });
    }
  }
  out.check = { what: "the bead with its surroundings at the gas's temperature against the run's own pairs (model and measured, four decimals)", ...check, differing: check.differing.slice(0, 50), nDiffering: check.differing.length };
  console.log(`Check (Ts = Tg): ${check.equal} of ${check.pairs} pairs equal the run's own; ${check.differing.length} differ`);
  for (const d of check.differing.slice(0, 10)) console.log(`  ${JSON.stringify(d)}`);
  if (check.differing.length) {
    console.log("stopped: the reductions here are not the suite's");
    if (flag("--json")) writeFileSync(flag("--json"), JSON.stringify(out, null, 1) + "\n");
    process.exitCode = 1;
    return;
  }
  console.log(`Second route: ${route.samples} cell-seconds, solveBead against Ferrari's closed form: largest difference ${route.largest.toExponential(2)} K; ${route.noWall} with no wall; the wall hotter than the gas in ${route.wallHotter}; speed median ${median(speeds).toFixed(2)} m/s, h median ${median(hs).toFixed(0)} W/m2K`);

  // 4. The statistics and the words, each reading, both ways (every run; the runs that represent their test).
  const measures = Object.fromEntries(Object.entries(report.settings.measures).map(([d, qs]) => [d, new Set(qs)]));
  const stats = {}, statsRule = {};
  for (const r of READINGS) {
    const runs = report.runs.map((run) => {
      const made = byReading[r].get(run.id);
      return made ? { ...run, pairs: [...run.pairs.filter((p) => !QUANTITIES.includes(p.quantity)), ...made] } : run;
    });
    const pick = (s) => Object.fromEntries(QUANTITIES.map((q) => [q, { byDataset: Object.fromEntries(Object.entries(s.byDataset).filter(([, v]) => v[q]).map(([d, v]) => [d, Object.values(v[q])[0]])), ...Object.values(s.byQuantity[q] || {})[0] }]));
    stats[r] = pick(summarise(runs, S, measures));
    statsRule[r] = pick(summarise(runs.filter((run) => run.representation?.represented !== false), S, measures));
  }
  out.stats = stats;
  out.statsRule = statsRule;
  out.notRepresented = report.notRepresented;

  const f = (x, d = 3) => (x == null || !Number.isFinite(x) ? "-" : x.toFixed(d));
  const word = (t) => (t === "within the calibrated band" ? "in band" : t ?? "-");
  for (const [title, st] of [["with the 2026-11-12 rule (runs that do not represent their test left out)", statsRule], ["as pre-registered (every run)", stats]]) {
    console.log(`\n=== ${title}`);
    for (const q of QUANTITIES) {
      console.log(`\n${q}`);
      console.log("series      n   | gas (present): delta sigmaM tier        | bead, wall: delta sigmaM tier           | bead, ambient: delta sigmaM tier");
      const ds = Object.keys(st.gas[q].byDataset);
      const line = (name, get) => console.log(`${name.padEnd(10)} ${String(get("gas").n).padStart(4)} | ${READINGS.map((r) => `${f(get(r).delta).padStart(6)} ${f(get(r).sigmaM).padStart(6)}  ${word(get(r).tier).padEnd(22)}`).join(" | ")}`);
      for (const d of ds) line(d, (r) => st[r][q].byDataset[d]);
      line("pooled", (r) => st[r][q].pooled);
      for (const r of READINGS) console.log(`  ${r.padEnd(8)} series in band ${st[r][q].datasetsInBand.length}/${st[r][q].datasets.length}; plan 12.6: ${st[r][q].verdict}; protocol 4: ${st[r][q].claim}; weighted: ${st[r][q].weighted.verdict} / ${st[r][q].weighted.claim}; final (the strictest): ${st[r][q].final}`);
    }
  }

  // 5. The correction by temperature band: per pair, the bead's model value less the gas's (K), by the gas reading's temperature (C).
  out.bands = {};
  out.pairs = [];
  const gasAll = new Map(), per = { wall: new Map(), ambient: new Map() };
  for (const run of stored) {
    const T = tests[`${run.dataset}/${run.test}`];
    for (const p of byReading.gas.get(run.id)) gasAll.set(key(p), { ...p, ambientC: T.ambientC, represented: run.representation?.represented !== false });
    for (const r of ["wall", "ambient"]) for (const p of byReading[r].get(run.id)) per[r].set(key(p), p.model);
  }
  for (const [k, p] of gasAll) out.pairs.push({ dataset: p.dataset, test: p.test, quantity: p.quantity, device: p.device, represented: p.represented, ambientC: p.ambientC, measured: p.measured, gas: p.model, wall: per.wall.get(k) ?? null, ambient: per.ambient.get(k) ?? null });
  console.log("\n=== The correction by band: the bead's model rise less the gas's, K (median; the band by the gas reading's temperature), every pair");
  console.log("quantity         band           n   | wall: median  (as % of rise) | ambient: median  (as % of rise)");
  for (const q of [...QUANTITIES, "all three"]) {
    out.bands[q] = {};
    for (const band of [...BANDS, { name: "all", lo: -Infinity, hi: Infinity }]) {
      const rows = out.pairs.filter((p) => (q === "all three" || p.quantity === q) && p.gas != null && p.wall != null && p.ambient != null && p.gas + p.ambientC >= band.lo && p.gas + p.ambientC < band.hi);
      const m = (r) => median(rows.map((p) => p[r] - p.gas));
      const pc = (r) => median(rows.filter((p) => p.gas > 0).map((p) => (100 * (p[r] - p.gas)) / p.gas));
      out.bands[q][band.name] = { n: rows.length, wallK: m("wall") != null ? +m("wall").toFixed(2) : null, wallPercent: pc("wall") != null ? +pc("wall").toFixed(2) : null, ambientK: m("ambient") != null ? +m("ambient").toFixed(2) : null, ambientPercent: pc("ambient") != null ? +pc("ambient").toFixed(2) : null };
      const b = out.bands[q][band.name];
      console.log(`${q.padEnd(16)} ${band.name.padEnd(13)} ${String(b.n).padStart(4)} | ${f(b.wallK, 1).padStart(12)}  ${f(b.wallPercent, 1).padStart(13)} % | ${f(b.ambientK, 1).padStart(15)}  ${f(b.ambientPercent, 1).padStart(13)} %`);
    }
  }
  const jsonOut = flag("--json");
  if (jsonOut) {
    writeFileSync(jsonOut, JSON.stringify(out, null, 1) + "\n");
    console.log(`\nwrote ${path.basename(jsonOut)}`);
  }
}

if (process.argv[1] && path.resolve(process.argv[1]).toLowerCase() === fileURLToPath(import.meta.url).toLowerCase()) main();
