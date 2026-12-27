/**
 * The reducers of plan section 16.55 (fire-calibration-plan-2026-11-11.md):
 * CO, the split of O2 by height, the asphyxiant dose, the time to a
 * visibility of 10 m, the model-only report at each tree's 1.8 m cell, and
 * the check of a storing run's pairs against the saved file of its arm.
 * Written on 2026-11-24 before any stored series of a full run was read; the
 * choices where 16.55 is silent are in
 * benchmark/results/2026-11-24-species-choices.md, and every function here is
 * checked on made-up series in the frontend unit test
 * src/core/calibration.tenabilitySpecies.test.mjs.
 *
 * Nothing is retyped that the app or the suite already has: the dose is
 * tenability.js asphyxiantRate, the closure rule is forecast.js
 * forecastFromFrames, the visibility is flamescapesRun.js visibility, the
 * statistics are lib/stats.mjs through the suite's own summarise(), the
 * crossing and the rule for times are lib/crossing.mjs (plan 16.54), and the
 * stored series are read by lib/species.mjs.
 */
import * as S from "./stats.mjs";
import { MISS_LIMIT, SIGMA_E_TIME, UNRESOLVED_INTERVALS, firstCrossing, readQuantity, seriesAlikeStatistics, strictest } from "./crossing.mjs";
import { MOLAR_KG, decode, dryFraction, volumeFraction } from "./species.mjs";
import { MIN_LABS, summarise } from "../validation-suite.mjs";
import { FED_CRIT, SIGN_CONSTANT, asphyxiantRate } from "../../../topologicpy-web-frontend/src/core/tenability.js";
import { forecastFromFrames } from "../../../topologicpy-web-frontend/src/core/forecast.js";
import { KELVIN, SOOT_EXTINCTION, visibility } from "../../../topologicpy-web-frontend/src/core/flamescapesRun.js";

// ------------------------------------------------------------ constants

/** sigma_E of each new quantity (choices 1 to 4 of the choices file). */
export const SIGMA_E = Object.freeze({ co: 0.19, o2: S.SIGMA_E.o2, dose: 0.19, time: SIGMA_E_TIME });
/** CO's three readings (plan 16.55): the measured peak at or above each floor, by volume fraction. */
export const CO_FLOORS = Object.freeze([["all pairs", 0], ["at or above 0.0001", 0.0001], ["at or above 0.0002", 0.0002]]);
/** The dose's limit and the least measured dose at the run's end for a ratio (a tenth of the limit). */
export const DOSE_LIMIT = FED_CRIT;
export const DOSE_RATIO_FLOOR = FED_CRIT / 10;
/** The app's visibility limit, and what it is as an extinction coefficient and as an obscuration over a metre. */
export const VISIBILITY_LIMIT = 10;
export const K_LIMIT = SIGN_CONSTANT / VISIBILITY_LIMIT;
export const OBSCURATION_LIMIT = 100 * (1 - Math.exp(-K_LIMIT));
/** The red light of Mulholland and Croarkin's 8700 m2/kg, and the band inside which it stands (plan 16.55, decision 3). */
export const KM_WAVELENGTH = 632.8;
export const KM_BAND = Object.freeze([553, 713]);
/** The mass extinction coefficient for an instrument at a wavelength in nm (plan 16.55, decision 3). */
export const massExtinction = (nm) => (nm >= KM_BAND[0] && nm <= KM_BAND[1] ? SOOT_EXTINCTION : (SOOT_EXTINCTION * KM_WAVELENGTH) / nm);
/** Each smoke instrument's wavelength, nm: NIST/NRC's He-Ne laser (NIST SP 1013-1, section 5.2). */
export const WAVELENGTH = Object.freeze({ nistnrc: 632.8 });
/** Heights that count as head height, m over the floor (plan 13.2 item 1). */
export const HEAD_BAND = Object.freeze([1.5, 2.0]);
/** The CO2 level at which the app's dose starts to count it, % by volume (tenability.js hyperventilation). */
export const CO2_LEVEL = 2;
/** A point with more than this share of its measured samples missing is left out of the dose. */
export const MISSING_SHARE = 0.2;
/** The app's frame, s (flamescapesRun.js runScene's default frameSeconds). */
export const FRAME_SECONDS = 5;
/** Dry air for the density of the gas at FSE's soot probes: Pa, kg/mol, J/(mol K). */
const AIR = Object.freeze({ p: 101325, M: 0.02896, R: 8.314462 });

// ------------------------------------------------------------ series

/** The median spacing of the measured times, as the suite takes it. */
export function spacingOf(times) {
  const d = times.slice(1).map((t, q) => t - times[q]).sort((a, b) => a - b);
  return d[d.length >> 1] || 1;
}

/**
 * The model at the measured times, as the suite reads a point device: each
 * value the mean of the model's readings (one every `step` s from `from`)
 * within half the measured interval of the time; NaN where there is none.
 */
export function modelAt(times, series, spacing, from = 1, step = 1) {
  return times.map((t) => {
    const lo = t - spacing / 2, hi = t + spacing / 2;
    let sum = 0, n = 0;
    for (let q = 0; q < series.length; q += 1) {
      const ts = from + q * step;
      if (ts > lo && ts <= hi && Number.isFinite(series[q])) (sum += series[q]), (n += 1);
    }
    return n ? sum / n : NaN;
  });
}

/** The indices of the measured times that are compared: from 1 s to the run's end, inside the window. */
export function comparedIndices(times, horizon, window = [0, Infinity]) {
  return times.map((t, i) => (t >= Math.max(1, window[0]) && t <= Math.min(window[1], horizon) ? i : -1)).filter((i) => i >= 0);
}

/** A series with its missing samples (null, NaN) bridged by a straight line between neighbours; ends held. */
export function bridge(values) {
  const out = values.map((v) => (v == null || !Number.isFinite(v) ? null : v));
  const known = out.map((v, i) => (v == null ? -1 : i)).filter((i) => i >= 0);
  const missing = out.length - known.length;
  if (!known.length) return { values: out, missing, share: 1 };
  for (let i = 0; i < out.length; i += 1) {
    if (out[i] != null) continue;
    const b = known.find((k) => k > i), a = [...known].reverse().find((k) => k < i);
    out[i] = a == null ? out[b] : b == null ? out[a] : out[a] + ((out[b] - out[a]) * (i - a)) / (b - a);
  }
  return { values: out, missing, share: missing / out.length };
}

/**
 * The model's gas at one stored cell: wet volume fractions of CO, CO2, O2 and
 * water, and the dry ones (the wet over one less water's), each second.
 */
export function gasAt(species, at) {
  const mol = decode(species.mol[at]);
  const wet = {}, dry = {};
  const water = volumeFraction(decode(species.h2o[at]), mol, MOLAR_KG.h2o);
  for (const g of ["co", "co2", "o2"]) {
    wet[g] = volumeFraction(decode(species[g][at]), mol, MOLAR_KG[g]);
    dry[g] = dryFraction(wet[g], water);
  }
  return { wet, dry, water, T: decode(species.T[at]), soot: decode(species.soot[at]) };
}

/** The asphyxiant dose by the app's rate (tenability.js), trapezium rule, zero at the first time; CO in ppm, CO2 and O2 in %. */
export function asphyxiantDose(times, coPpm, co2Pct, o2Pct) {
  const rate = times.map((_, i) => asphyxiantRate(coPpm[i], co2Pct[i], o2Pct[i]));
  const dose = new Array(times.length).fill(0);
  for (let i = 1; i < times.length; i += 1) dose[i] = dose[i - 1] + (0.5 * (rate[i - 1] + rate[i]) * (times[i] - times[i - 1])) / 60;
  return dose;
}

/**
 * Two series against a level, in the form lib/crossing.mjs outcomeOf gives
 * (so that its readQuantity reads it): "pair", "unresolved" (both cross, the
 * measured one within three measured intervals of the first time), "early"
 * (the model alone), "miss" (the measurement alone) or "neither".
 */
export function timeOutcome(times, model, measured, level, spacing) {
  const cm = firstCrossing(times, model, level), ce = firstCrossing(times, measured, level);
  const early = ce != null && ce.time <= times[0] + UNRESOLVED_INTERVALS * spacing;
  const outcome = cm && ce ? (early ? "unresolved" : "pair") : cm ? "early" : ce ? "miss" : "neither";
  return { outcome, model: cm ? +cm.time.toFixed(3) : null, measured: ce ? +ce.time.toFixed(3) : null, measuredEarly: early, modelAtFirst: cm ? cm.index === 0 : false };
}

// ------------------------------------------------------------ words

const IN_BAND = "within the calibrated band";
const represented = (run) => !run.representation || run.representation.represented !== false;

/**
 * A value quantity (pairs of model and measured) read as 16.56 read its own:
 * the suite's summarise() on the pairs (unweighted and with the guide's 10
 * bins, plan 12.6 and the protocol's rule, every run and with the 2026-11-12
 * rule), and each series weighted alike; the strictest word decides.
 *   rows: [{run (the run's id), dataset, test, cell, device, model, measured}]
 *   runs: the file's runs (id, dataset, cell, health, representation).
 * Returns, by cell, {every, rule, seriesAlike, strictest}.
 */
export function readValues(rows, runs, sigmaE) {
  // The suite's summarise takes sigma_E by the quantity's name: the rows go in under "smoke" with this quantity's own figure.
  const Sx = { ...S, SIGMA_E: { ...S.SIGMA_E, smoke: sigmaE } };
  const measures = {};
  for (const r of rows) measures[r.dataset] = new Set(["smoke"]);
  const byRun = new Map();
  for (const r of rows) (byRun.get(r.run) || byRun.set(r.run, []).get(r.run)).push({ dataset: r.dataset, test: r.test, cell: r.cell, quantity: "smoke", device: r.device, model: r.model, measured: r.measured });
  const pseudo = (list) => list.filter((run) => measures[run.dataset]).map((run) => ({ id: run.id, dataset: run.dataset, cell: run.cell, health: run.health, pairs: byRun.get(run.id) || [] }));
  const every = summarise(pseudo(runs), Sx, measures), rule = summarise(pseudo(runs.filter(represented)), Sx, measures);
  const out = {};
  for (const [h, v] of Object.entries(every.byQuantity.smoke || {})) {
    const vr = rule.byQuantity.smoke?.[h];
    const mine = rows.filter((r) => String(r.cell) === String(h));
    const alike = seriesAlikeStatistics(mine.map((r) => [r.model, r.measured, r.dataset]), sigmaE);
    const tier = S.tier(alike);
    const alikeWord = v.datasetsInBand.length >= 3 && (v.labsInBand?.length ?? 0) >= MIN_LABS && tier === IN_BAND ? "calibrated" : tier === IN_BAND || tier === "indicative" ? "indicative" : "not calibrated";
    const series = Object.fromEntries(v.datasets.map((d) => [d, every.byDataset[d].smoke[h]]));
    out[h] = {
      pairs: mine.length, series, seriesInBand: v.datasetsInBand,
      every: { pooled: v.pooled, weighted: v.weighted.pooled, word: v.final },
      rule: vr ? { pooled: vr.pooled, weighted: vr.weighted.pooled, word: vr.final } : null,
      seriesAlike: { ...alike, tier, word: alikeWord },
      strictest: strictest([v.final, ...(vr ? [vr.final] : []), alikeWord]),
    };
  }
  return out;
}

/**
 * A time quantity read by 16.54's rule (lib/crossing.mjs readQuantity): the
 * four outcomes, the misses' share, the three weightings, every run and with
 * the 2026-11-12 rule; the strictest of the six words decides.
 *   rows: [{dataset, test, cell, device, represented, status: "ok", [quantity]: timeOutcome(...)}]
 */
export function readTimes(rows, quantity, runs) {
  const stoppedBy = (list) => {
    const o = {};
    for (const r of list) if (!r.health?.ok) o[r.dataset] = (o[r.dataset] || 0) + 1;
    return o;
  };
  const out = {};
  for (const h of [...new Set(rows.map((r) => r.cell))]) {
    const mine = rows.filter((r) => r.cell === h), cellRuns = runs.filter((r) => r.cell === h);
    const every = readQuantity(mine, quantity, stoppedBy(cellRuns));
    const rule = readQuantity(mine.filter((r) => r.represented), quantity, stoppedBy(cellRuns.filter(represented)));
    out[h] = { every, rule, missLimit: MISS_LIMIT, strictest: strictest([every.unweighted.word, every.binWeighted.word, every.seriesAlike.word, rule.unweighted.word, rule.binWeighted.word, rule.seriesAlike.word]) };
  }
  return out;
}

/** Of two readings' words by cell (the model wet and dry), the stricter for each cell. */
export function stricterOf(a, b) {
  const out = {};
  for (const h of new Set([...Object.keys(a), ...Object.keys(b)])) out[h] = a[h] && b[h] ? strictest([a[h].strictest, b[h].strictest]) : (a[h] || b[h]).strictest;
  return out;
}

// ------------------------------------------------------------ CO

const base = (run, T) => ({ run: run.id, dataset: run.dataset, test: T.id, cell: run.cell, represented: represented(run) });
const storedPoint = (run, id) => run.series?.species?.sites?.points?.[id] || null;

/**
 * CO at each analyser the data file lists under `species`: the largest
 * measured volume fraction and the model's, wet and dry, over the window the
 * test's CO2 takes. Rows carry status "ok", "stopped", "not stored" or "no
 * measurement".
 */
export function coRows(run, T) {
  const rows = [];
  const M = T.measured;
  for (const p of (T.species || []).filter((q) => q.quantity === "co")) {
    const row = { ...base(run, T), device: p.id, z: p.z };
    const meas = M.species?.[p.id];
    const site = storedPoint(run, p.id);
    if (!run.health?.ok) rows.push({ ...row, status: "stopped" });
    else if (!site) rows.push({ ...row, status: "not stored" });
    else if (!meas) rows.push({ ...row, status: "no measurement" });
    else {
      const spacing = spacingOf(M.times);
      const idx = comparedIndices(M.times, run.horizon, T.windows?.co2).filter((i) => meas[i] != null);
      const times = idx.map((i) => M.times[i]);
      const gas = gasAt(run.series.species, site.at[0]);
      const from = run.series.from ?? 1, step = run.series.step ?? 1;
      const peak = (series) => Math.max(...modelAt(times, series, spacing, from, step).filter(Number.isFinite));
      if (!times.length) rows.push({ ...row, status: "no measurement" });
      else rows.push({ ...row, status: "ok", samples: times.length, measured: Math.max(...idx.map((i) => meas[i])), wet: peak(gas.wet.co), dry: peak(gas.dry.co) });
    }
  }
  return rows;
}

/**
 * CO read the three ways of 16.55, the model wet and dry. A measured peak of
 * zero or less has no ratio: it is counted (`zero`) and is in no reading.
 */
export function readCO(rows, runs) {
  const ok = rows.filter((r) => r.status === "ok");
  const out = { devices: ok.length, zero: ok.filter((r) => !(r.measured > 0)).length, status: {}, readings: {} };
  for (const r of rows) out.status[r.status] = (out.status[r.status] || 0) + 1;
  const words = [];
  for (const [name, floor] of CO_FLOORS) {
    const kept = ok.filter((r) => r.measured > 0 && r.measured >= floor);
    const as = (k) => readValues(kept.map((r) => ({ ...r, model: r[k] })), runs, SIGMA_E.co);
    const wet = as("wet"), dry = as("dry");
    out.readings[name] = { floor, pairs: kept.length, below: ok.length - kept.length, wet, dry, stricter: stricterOf(wet, dry) };
    words.push(out.readings[name].stricter);
  }
  out.decides = {};
  for (const w of words) for (const [h, word] of Object.entries(w)) out.decides[h] = out.decides[h] ? strictest([out.decides[h], word]) : word;
  return out;
}

// ------------------------------------------------------------ O2 by height

/** "head" for an analyser 1.5 to 2.0 m over the floor, "low" below it, "high" above. */
export const heightClass = (z) => (z >= HEAD_BAND[0] && z <= HEAD_BAND[1] ? "head" : z < HEAD_BAND[0] ? "low" : "high");

/**
 * The suite's own O2 pairs of a results file, split by the analyser's height
 * in the data file. Returns rows for readValues, each with its class.
 *   testOf(dataset, test) gives the data file's test.
 */
export function o2Rows(runs, testOf) {
  const rows = [];
  for (const run of runs) {
    const T = testOf(run.dataset, run.test);
    if (!T) continue;
    const z = Object.fromEntries((T.points || []).filter((p) => p.quantity === "o2").map((p) => [p.id, p.z]));
    for (const p of run.pairs || []) {
      if (p.quantity !== "o2" || z[p.device] == null) continue;
      rows.push({ run: run.id, dataset: run.dataset, test: run.test, cell: run.cell, device: p.device, z: z[p.device], height: heightClass(z[p.device]), model: p.model, measured: p.measured });
    }
  }
  return rows;
}

/** Twice the stated uncertainty at a pair's own reading, or the floor if larger (plan 14.8; UL FSRI's 12 %). */
const O2_FLOOR = 0.005, O2_AMBIENT = 0.2095;
const O2_STATED = Object.freeze({ nistnrc: { abs: 0.01 }, wtc: { rel: 0.05 }, fse: { rel: 0.12 }, fsri: { rel: 0.12 }, "fsri-chairs": { rel: 0.12 } });
export const o2Threshold = (row) => {
  const u = O2_STATED[row.dataset];
  return u ? Math.max(O2_FLOOR, 2 * (u.abs ?? u.rel * (O2_AMBIENT - row.measured))) : O2_FLOOR;
};
export const O2_READINGS = Object.freeze([["all pairs", () => 0], ["floor 0.005", () => O2_FLOOR], ["series' own figure", o2Threshold]]);

/** One height class of O2 read the three ways of 14.8; the strictest decides. */
export function readO2(rows, runs, height, datasets = null) {
  const mine = rows.filter((r) => r.height === height && (!datasets || datasets.includes(r.dataset)));
  const out = { pairs: mine.length, readings: {}, decides: {} };
  for (const [name, threshold] of O2_READINGS) {
    const kept = mine.filter((r) => !Number.isFinite(r.measured) || !(r.measured < threshold(r)));
    const read = readValues(kept, runs, SIGMA_E.o2);
    out.readings[name] = { pairs: kept.length, below: mine.length - kept.length, read };
    for (const [h, v] of Object.entries(read)) out.decides[h] = out.decides[h] ? strictest([out.decides[h], v.strictest]) : v.strictest;
  }
  return out;
}

// ------------------------------------------------------------ asphyxiant dose

/** The places of a test where O2, CO2 and CO were measured at one point: the same x, y, z in the data file. */
export function sharedPoints(T) {
  const key = (p) => `${p.x},${p.y},${p.z}`;
  const out = [];
  for (const o2 of (T.points || []).filter((p) => p.quantity === "o2")) {
    const co2 = (T.points || []).find((p) => p.quantity === "co2" && key(p) === key(o2));
    const co = (T.species || []).find((p) => p.quantity === "co" && key(p) === key(o2));
    if (co2 && co) out.push({ id: `${o2.id}+${co2.id}+${co.id}`, o2, co2, co });
  }
  return out;
}

/**
 * The asphyxiant dose at each shared point: measured and model (wet and dry)
 * at the compared times, the dose at the run's end and the time to 0.3.
 */
export function doseRows(run, T) {
  const rows = [];
  const M = T.measured;
  for (const sp of sharedPoints(T)) {
    const row = { ...base(run, T), device: sp.id, z: sp.o2.z };
    const sites = [storedPoint(run, sp.o2.id), storedPoint(run, sp.co2.id), storedPoint(run, sp.co.id)];
    if (!run.health?.ok) {
      rows.push({ ...row, status: "stopped" });
      continue;
    }
    if (sites.some((s) => !s)) {
      rows.push({ ...row, status: "not stored" });
      continue;
    }
    if (new Set(sites.map((s) => s.at[0])).size !== 1) {
      rows.push({ ...row, status: "cells differ", why: `the three analysers were read in cells ${sites.map((s) => s.at[0]).join(", ")}` });
      continue;
    }
    const spacing = spacingOf(M.times);
    const idx = comparedIndices(M.times, run.horizon);
    const times = idx.map((i) => M.times[i]);
    // A measured O2 under 0.01 is the suite's sign of a dead channel; it counts as missing.
    const o2 = bridge(idx.map((i) => (M.points[sp.o2.id][i] != null && M.points[sp.o2.id][i] >= 0.01 ? M.points[sp.o2.id][i] : null)));
    const co2 = bridge(idx.map((i) => M.points[sp.co2.id][i]));
    const co = bridge(idx.map((i) => M.species[sp.co.id][i]));
    const worst = Math.max(o2.share, co2.share, co.share);
    if (!times.length || worst > MISSING_SHARE) {
      rows.push({ ...row, status: "too few samples", why: `${(100 * worst).toFixed(0)} % of one analyser's samples are missing` });
      continue;
    }
    const pos = (v) => v.map((x) => Math.max(0, x));
    const dMeasured = asphyxiantDose(times, pos(co.values).map((x) => x * 1e6), pos(co2.values).map((x) => x * 100), o2.values.map((x) => x * 100));
    const gas = gasAt(run.series.species, sites[0].at[0]);
    const from = run.series.from ?? 1, step = run.series.step ?? 1;
    const at = (series) => modelAt(times, series, spacing, from, step);
    const dose = (g) => asphyxiantDose(times, at(g.co).map((x) => x * 1e6), at(g.co2).map((x) => x * 100), at(g.o2).map((x) => x * 100));
    const dWet = dose(gas.wet), dDry = dose(gas.dry);
    const end = (d) => d[d.length - 1];
    rows.push({
      ...row, status: "ok", samples: times.length, spacing, bridged: { o2: o2.missing, co2: co2.missing, co: co.missing },
      coZero: !co.values.some((x) => x > 0),
      end: { measured: end(dMeasured), wet: end(dWet), dry: end(dDry) },
      wet: timeOutcome(times, dWet, dMeasured, DOSE_LIMIT, spacing),
      dry: timeOutcome(times, dDry, dMeasured, DOSE_LIMIT, spacing),
    });
  }
  return rows;
}

/**
 * The dose read both ways: the ratio at the run's end (points whose measured
 * dose there is at least a tenth of the limit) and the time to 0.3, each with
 * the model wet and dry, and each with and without the points whose measured
 * CO never rises above zero (choice 9).
 */
export function readDose(rows, runs) {
  const ok = rows.filter((r) => r.status === "ok");
  const out = { points: ok.length, coZero: ok.filter((r) => r.coZero).length, status: {}, ratio: {}, time: {} };
  for (const r of rows) out.status[r.status] = (out.status[r.status] || 0) + 1;
  const ratioWords = [], timeWords = [];
  for (const [name, keep] of [["all points", () => true], ["without the points whose measured CO is zero throughout", (r) => !r.coZero]]) {
    const mine = ok.filter(keep);
    const above = mine.filter((r) => r.end.measured >= DOSE_RATIO_FLOOR);
    const as = (k) => readValues(above.map((r) => ({ ...r, model: r.end[k], measured: r.end.measured })), runs, SIGMA_E.dose);
    const wet = as("wet"), dry = as("dry");
    out.ratio[name] = { points: above.length, below: mine.length - above.length, wet, dry, stricter: stricterOf(wet, dry) };
    ratioWords.push(out.ratio[name].stricter);
    const tw = readTimes(mine, "wet", runs), td = readTimes(mine, "dry", runs);
    out.time[name] = { points: mine.length, wet: tw, dry: td, stricter: stricterOf(tw, td) };
    timeWords.push(out.time[name].stricter);
  }
  const fold = (list) => {
    const o = {};
    for (const w of list) for (const [h, word] of Object.entries(w)) o[h] = o[h] ? strictest([o[h], word]) : word;
    return o;
  };
  out.decides = { ratio: fold(ratioWords), time: fold(timeWords) };
  return out;
}

// ------------------------------------------------------------ visibility of 10 m

/** The density of air at a temperature in C, kg/m3 (for FSE's measured soot mass fraction). */
export const airDensity = (tC) => (AIR.p * AIR.M) / (AIR.R * (tC + KELVIN));

/**
 * The time to a visibility of 10 m at each smoke instrument:
 *   - a laser path (quantity "smoke"): the measured obscuration over a metre
 *     against OBSCURATION_LIMIT; the model's is 100 (1 - exp(-K)) with K the
 *     instrument's K_m times the mean soot density of the path's cells;
 *   - a soot probe (quantity "soot"): the measured soot mass fraction times
 *     the density of air at the probe's own measured temperature, times K_m,
 *     against K_LIMIT; the model's K is K_m times its soot density there.
 * Soot is not a gas fraction: there is no dry reading of it.
 */
export function visibilityRows(run, T) {
  const rows = [];
  const M = T.measured;
  const Km = massExtinction(WAVELENGTH[run.dataset] ?? KM_WAVELENGTH);
  const from = run.series?.from ?? 1, step = run.series?.step ?? 1;
  for (const p of (T.points || []).filter((q) => q.quantity === "smoke" || q.quantity === "soot")) {
    const row = { ...base(run, T), device: p.id, z: p.z, kind: p.quantity, Km };
    const site = storedPoint(run, p.id);
    const meas = M.points?.[p.id];
    if (!run.health?.ok) rows.push({ ...row, status: "stopped" });
    else if (!site) rows.push({ ...row, status: "not stored" });
    else if (!meas) rows.push({ ...row, status: "no measurement" });
    else {
      const spacing = spacingOf(M.times);
      let idx = comparedIndices(M.times, run.horizon).filter((i) => meas[i] != null);
      let measured, level;
      if (p.quantity === "smoke") {
        measured = idx.map((i) => meas[i]);
        level = OBSCURATION_LIMIT;
      } else {
        // The probe's own thermocouple: the ceiling-jet point at the same place.
        const tc = (T.points || []).find((q) => q.quantity === "ceilingJet" && q.x === p.x && q.y === p.y && q.z === p.z);
        const temp = tc ? M.points[tc.id] : null;
        if (!temp) {
          rows.push({ ...row, status: "no measurement", why: "no measured temperature at the probe for the gas's density" });
          continue;
        }
        idx = idx.filter((i) => temp[i] != null);
        measured = idx.map((i) => Km * meas[i] * airDensity(temp[i]));
        level = K_LIMIT;
      }
      const times = idx.map((i) => M.times[i]);
      if (!times.length) {
        rows.push({ ...row, status: "no measurement" });
        continue;
      }
      // A measurement that begins later than three intervals after the first compared time cannot give a time (choice 12).
      const first = comparedIndices(M.times, run.horizon)[0];
      if (times[0] > M.times[first] + UNRESOLVED_INTERVALS * spacing) {
        rows.push({ ...row, status: "measurement begins late", why: `its first sample is at ${times[0]} s` });
        continue;
      }
      const cells = site.at.map((a) => decode(run.series.species.soot[a]));
      const mean = cells[0].map((_, q) => cells.reduce((s, c) => s + c[q], 0) / cells.length);
      const K = modelAt(times, mean, spacing, from, step).map((x) => Km * x);
      const model = p.quantity === "smoke" ? K.map((k) => 100 * (1 - Math.exp(-k))) : K;
      rows.push({ ...row, status: "ok", samples: times.length, spacing, level, time: timeOutcome(times, model, measured, level, spacing) });
    }
  }
  return rows;
}

// ------------------------------------------------------------ the model alone, at 1.8 m

/**
 * At each tree's 1.8 m cell, from the stored series alone: the app's frames
 * (one every FRAME_SECONDS, read as flamescapesRun.js readNodes reads a cell)
 * given to the app's own closure rule (forecast.js forecastFromFrames), once
 * as the app runs it and once with each criterion alone; and the first time
 * the model's CO2 is at or above 2 %. Times are the app's: the start of the
 * frame at which the criterion is first met; null if never in the run.
 */
export function modelOnly(run, T) {
  const out = [];
  const sp = run.series?.species;
  if (!sp) return out;
  const from = run.series.from ?? 1, step = run.series.step ?? 1;
  for (const [id, tree] of Object.entries(sp.sites.trees)) {
    if (!tree.app) continue;
    const gas = gasAt(sp, tree.app.at);
    const seconds = gas.T.map((_, q) => from + q * step);
    const pick = seconds.map((s, q) => (s % FRAME_SECONDS === 0 ? q : -1)).filter((q) => q >= 0);
    const n = pick.length;
    if (!n) continue;
    const f = (g) => Float32Array.from(pick, g);
    const full = { n: 1, K: n, frameSeconds: FRAME_SECONDS, T: f((q) => gas.T[q] - KELVIN), vis: f((q) => visibility(gas.soot[q])), co: f((q) => gas.wet.co[q] * 1e6), co2: f((q) => gas.wet.co2[q] * 100), o2: f((q) => gas.wet.o2[q] * 100) };
    const never = { threshold: Infinity, smoke: false, doses: false };
    const zero = new Float32Array(n);
    const when = (frames, opts) => {
      const t = forecastFromFrames(frames, opts).untenable[0];
      return Number.isFinite(t) ? t : null;
    };
    const closes = when(full, {});
    const alone = {
      temperature: when(full, { ...never, threshold: 60 }),
      visibility: when(full, { ...never, smoke: true, visibilityLimit: VISIBILITY_LIMIT }),
      asphyxiantDose: when({ ...full, T: zero }, { ...never, doses: true }),
      heatDose: when({ ...full, co: zero, co2: null, o2: null }, { ...never, doses: true }),
    };
    const first = closes == null ? [] : Object.entries(alone).filter(([, t]) => t === closes).map(([k]) => k);
    const co2 = firstCrossing(seconds, gas.wet.co2.map((x) => x * 100), CO2_LEVEL);
    out.push({ run: run.id, dataset: run.dataset, test: T?.id ?? run.test, cell: run.cell, tree: id, z: tree.app.z, moved: tree.app.moved, stopped: !run.health?.ok, frames: n, closes, first, ...alone, co2TwoPercent: co2 ? +co2.time.toFixed(1) : null, peakCO2Percent: +(100 * Math.max(...gas.wet.co2)).toFixed(3) });
  }
  return out;
}

// ------------------------------------------------------------ the pairs check

/**
 * A storing run's pairs beside the saved file of its arm and cell (plan
 * 16.55): every run of the stored file must be in the saved one with the
 * same pairs, to the digits stored, and the same health. Returns
 * {agree, runs, pairs, differences: [...]}; only if `agree` is anything
 * stored read.
 */
export function comparePairs(stored, saved) {
  const key = (p) => `${p.quantity} | ${p.device}`;
  const savedById = new Map(saved.runs.map((r) => [r.id, r]));
  const differences = [];
  let pairs = 0;
  for (const run of stored.runs) {
    const was = savedById.get(run.id);
    if (!was) {
      differences.push({ run: run.id, what: "not in the saved file" });
      continue;
    }
    if (!!run.health?.ok !== !!was.health?.ok || (run.health?.time ?? null) !== (was.health?.time ?? null)) differences.push({ run: run.id, what: "health", stored: run.health, saved: was.health });
    const a = new Map(run.pairs.map((p) => [key(p), p])), b = new Map(was.pairs.map((p) => [key(p), p]));
    if (a.size !== run.pairs.length || b.size !== was.pairs.length) differences.push({ run: run.id, what: "a pair's quantity and device repeat" });
    for (const [k, p] of a) {
      pairs += 1;
      const q = b.get(k);
      if (!q) differences.push({ run: run.id, what: "pair not in the saved file", pair: k });
      else if (!Object.is(p.model, q.model) || !Object.is(p.measured, q.measured)) differences.push({ run: run.id, what: "pair differs", pair: k, stored: [p.model, p.measured], saved: [q.model, q.measured] });
    }
    for (const k of b.keys()) if (!a.has(k)) differences.push({ run: run.id, what: "pair only in the saved file", pair: k });
  }
  const ids = new Set(stored.runs.map((r) => r.id));
  const cells = new Set(stored.runs.map((r) => r.cell)), sets = new Set(stored.runs.map((r) => r.dataset));
  for (const r of saved.runs) if (!ids.has(r.id) && cells.has(r.cell) && sets.has(r.dataset)) differences.push({ run: r.id, what: "only in the saved file" });
  return { agree: differences.length === 0 && stored.runs.length > 0, runs: stored.runs.length, pairs, differences };
}
