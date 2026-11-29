/**
 * The check of plan 16.55's reducers (lib/tenability-species.mjs) on made-up
 * series with known answers, before they read any stored series:
 *   node --test src/core/calibration.tenabilitySpecies.test.mjs (or npm test)
 * No solver, no measured data and no results file is read here.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { encode } from "../../../tools/calibration/lib/species.mjs";
import * as R from "../../../tools/calibration/lib/tenability-species.mjs";

const near = (a, b, tol, what = "") => assert.ok(Math.abs(a - b) <= tol, `${what} ${a} is not ${b} within ${tol}`);
const range = (a, b, d) => Array.from({ length: Math.round((b - a) / d) + 1 }, (_, i) => a + i * d);

// A made-up gas: 35 mol/kg; a mass fraction for a wanted wet volume fraction.
const MOL = 35;
const Y = { co: (x) => x * 0.028 * MOL, co2: (x) => x * 0.044 * MOL, o2: (x) => x * 0.032 * MOL, h2o: (x) => x * 0.018 * MOL };
/** A stored cell from functions of the second (wet volume fractions, K, kg/m3). */
function cell(seconds, { co = () => 0, co2 = () => 0, o2 = () => 0.209, h2o = () => 0, T = () => 293.15, soot = () => 0 } = {}) {
  const s = range(1, seconds, 1);
  return { T: s.map(T), soot: s.map(soot), co: s.map((t) => Y.co(co(t))), co2: s.map((t) => Y.co2(co2(t))), o2: s.map((t) => Y.o2(o2(t))), h2o: s.map((t) => Y.h2o(h2o(t))), mol: s.map(() => MOL) };
}
/** series.species from cells and sites. */
function stored(cells, sites) {
  const out = { cells: cells.map((_, i) => i), sites: { trees: {}, points: {}, ...sites } };
  for (const f of ["T", "soot", "co", "co2", "o2", "h2o", "mol"]) out[f] = cells.map((c) => encode(c[f], f));
  return out;
}
const run = (dataset, id, horizon, species, extra = {}) => ({ id: `${dataset}/${id}@0.34`, dataset, test: id, cell: 0.34, horizon, health: { ok: true }, pairs: [], series: { from: 1, step: 1, species }, ...extra });
const TIMES = range(-30, 600, 10);

test("the constants: 10 m is K = 0.3 per metre and 25.92 % over a metre; K_m by wavelength", () => {
  near(R.K_LIMIT, 0.3, 1e-12);
  near(R.OBSCURATION_LIMIT, 25.918, 0.001);
  assert.equal(R.massExtinction(632.8), 8700);
  assert.equal(R.massExtinction(670), 8700);
  assert.equal(R.massExtinction(553), 8700);
  near(R.massExtinction(880), 6256.09, 0.01);
  near(R.massExtinction(552), (8700 * 632.8) / 552, 1e-9);
  assert.equal(R.DOSE_LIMIT, 0.3);
  near(R.DOSE_RATIO_FLOOR, 0.03, 1e-12);
});

test("the model at measured times is the mean of its 1 s readings within half an interval", () => {
  const series = range(1, 100, 1);
  assert.equal(R.spacingOf([0, 10, 20, 35]), 10);
  // (5, 15] holds 6 to 15: mean 10.5; (95, 105] holds 96 to 100: mean 98; nothing round 200.
  const m = R.modelAt([10, 100, 200], series, 10);
  assert.equal(m[0], 10.5);
  assert.equal(m[1], 98);
  assert.ok(Number.isNaN(m[2]));
  assert.deepEqual(R.comparedIndices([-10, 0, 1, 10, 600, 610], 600), [2, 3, 4]);
  assert.deepEqual(R.comparedIndices([0, 100, 520, 580, 590], 580, [520, 580]), [2, 3]);
});

test("missing samples are bridged by a straight line, and counted", () => {
  const b = R.bridge([null, 1, null, null, 4, NaN]);
  assert.deepEqual(b.values, [1, 1, 2, 3, 4, 4]);
  assert.equal(b.missing, 4);
  near(b.share, 4 / 6, 1e-12);
  assert.equal(R.bridge([null, null]).share, 1);
});

test("a time: ramps cross where they should; a step; never; the four outcomes; unresolved", () => {
  const t = range(10, 600, 10);
  // Ramps through 60 at 300 s (measured) and at 150 s (model): a pair, 0.5.
  const o = R.timeOutcome(t, t.map((x) => (60 * x) / 150), t.map((x) => (60 * x) / 300), 60, 10);
  assert.equal(o.outcome, "pair");
  near(o.model, 150, 1e-6);
  near(o.measured, 300, 1e-6);
  // A step between 200 and 210: the straight line puts it at 205.
  const step = R.timeOutcome(t, t.map((x) => (x >= 210 ? 100 : 20)), t.map((x) => (x >= 210 ? 100 : 20)), 60, 10);
  near(step.measured, 205, 1e-6);
  const flat = t.map(() => 20), up = t.map((x) => x);
  assert.equal(R.timeOutcome(t, flat, flat, 60, 10).outcome, "neither");
  assert.equal(R.timeOutcome(t, up, flat, 60, 10).outcome, "early");
  assert.equal(R.timeOutcome(t, flat, up, 60, 10).outcome, "miss");
  // The measurement crosses 35 s in, within three intervals of the first time (10 + 30): unresolved.
  assert.equal(R.timeOutcome(t, up, t.map((x) => x * 2), 70, 10).outcome, "unresolved");
  assert.equal(R.timeOutcome(t, up, t.map((x) => x * 2), 90, 10).outcome, "pair");
});

test("the asphyxiant dose: constant CO, CO2's factor above 2 %, low oxygen, and zero CO", () => {
  const t = range(0, 180, 10), n = t.length;
  const c = (x) => new Array(n).fill(x);
  const lowO2 = (o2) => 1 / Math.exp(8.13 - 0.54 * (20.9 - o2));
  // 3500 ppm in air: 0.1 a minute and the oxygen term at 20.9 %; 3 minutes.
  near(R.asphyxiantDose(t, c(3500), c(0), c(20.9))[n - 1], 3 * (0.1 + lowO2(20.9)), 1e-9);
  // CO2 at 2 % does not count; at 5 % it multiplies CO by e.
  near(R.asphyxiantDose(t, c(3500), c(2), c(20.9))[n - 1], 3 * (0.1 + lowO2(20.9)), 1e-9);
  near(R.asphyxiantDose(t, c(3500), c(5), c(20.9))[n - 1], 3 * (0.1 * Math.E + lowO2(20.9)), 1e-9);
  // No CO, 12 % oxygen: the oxygen term alone.
  near(R.asphyxiantDose(t, c(0), c(0), c(12))[n - 1], 3 * lowO2(12), 1e-9);
  // A ramp of CO from 0 to 7000 ppm: the trapezium rule gives the mean rate.
  const ramp = R.asphyxiantDose(t, t.map((x) => (7000 * x) / 180), c(0), c(20.9));
  near(ramp[n - 1], 3 * (0.1 + lowO2(20.9)), 1e-9);
  assert.equal(ramp[0], 0);
});

test("wet against dry with a known water fraction", () => {
  const sp = stored([cell(20, { co: () => 0.001, co2: () => 0.05, o2: () => 0.15, h2o: () => 0.1 })]);
  const g = R.gasAt(sp, 0);
  near(g.water[0], 0.1, 1e-5);
  near(g.wet.co[0], 0.001, 1e-7);
  near(g.dry.co[0], 0.001 / 0.9, 1e-7);
  near(g.dry.o2[5], 0.15 / 0.9, 1e-5);
  near(g.dry.co2[19], 0.05 / 0.9, 1e-5);
  assert.equal(g.T.length, 20);
});

// Made-up tests and runs for CO: three series, the model 1.2 times the measured wet, water 10 %.
function coCase(dataset, id, measuredPeak, ratio = 1.2, water = 0.1) {
  const meas = TIMES.map((t) => (t < 0 ? 0 : (measuredPeak * Math.min(t, 300)) / 300));
  const T = { id, windows: { co2: [0, 10000] }, points: [], species: [{ id: "CO", x: 1, y: 1, z: 3.2, quantity: "co" }], measured: { times: TIMES, points: {}, species: { CO: meas } } };
  const c = cell(600, { co: (t) => (ratio * measuredPeak * Math.min(t, 300)) / 300, h2o: () => water });
  return { T, run: run(dataset, id, 600, stored([c], { points: { CO: { quantity: "co", at: [0] } } })) };
}

test("CO: the peaks, the three floors, a measured zero, and the stricter of wet and dry", () => {
  const cases = [];
  for (const d of ["a", "b", "c"]) for (const [id, peak] of [["1", 0.00005], ["2", 0.00015], ["3", 0.0004], ["4", 0.001], ["5", 0]]) cases.push(coCase(d, id, peak));
  const rows = cases.flatMap((c) => R.coRows(c.run, c.T));
  assert.equal(rows.length, 15);
  const one = rows.find((r) => r.dataset === "a" && r.test === "3");
  near(one.measured, 0.0004, 1e-12);
  near(one.wet, 1.2 * 0.0004, 1e-8);
  near(one.dry, (1.2 * 0.0004) / 0.9, 1e-8);
  const read = R.readCO(rows, cases.map((c) => c.run));
  assert.equal(read.devices, 15);
  assert.equal(read.zero, 3);
  assert.deepEqual(Object.values(read.readings).map((r) => r.pairs), [12, 9, 6]);
  assert.deepEqual(Object.values(read.readings).map((r) => r.below), [3, 6, 9]);
  const all = read.readings["all pairs"];
  // Wet: every ratio 1.2, so the bias is 1.2 and the scatter the experiment's: three series in band, calibrated.
  near(all.wet[0.34].every.pooled.delta, 1.2, 0.001);
  assert.equal(all.wet[0.34].every.word, "calibrated");
  assert.equal(all.wet[0.34].strictest, "calibrated");
  // Dry: 1.2 / 0.9 = 1.333, outside the band and inside the indicative one. The stricter decides.
  near(all.dry[0.34].every.pooled.delta, 1.333, 0.001);
  assert.equal(all.dry[0.34].strictest, "indicative");
  assert.equal(all.stricter[0.34], "indicative");
  assert.equal(read.decides[0.34], "indicative");
});

test("CO: a stopped run and an analyser that was not stored are set aside", () => {
  const a = coCase("a", "1", 0.001), b = coCase("a", "2", 0.001);
  a.run.health = { ok: false, reason: "temperature", time: 300 };
  b.run.series.species.sites.points = {};
  assert.equal(R.coRows(a.run, a.T)[0].status, "stopped");
  assert.equal(R.coRows(b.run, b.T)[0].status, "not stored");
});

test("O2 by height: the classes, and the split of the suite's own pairs", () => {
  assert.equal(R.heightClass(1.84), "head");
  assert.equal(R.heightClass(1.5), "head");
  assert.equal(R.heightClass(2.0), "head");
  assert.equal(R.heightClass(0.64), "low");
  assert.equal(R.heightClass(3.22), "high");
  const T = { id: "t", points: [{ id: "up", quantity: "o2", x: 0, y: 0, z: 1.84 }, { id: "down", quantity: "o2", x: 0, y: 0, z: 0.64 }, { id: "tc", quantity: "ceilingJet", x: 0, y: 0, z: 2.4 }] };
  const runs = [];
  for (const d of ["a", "b", "c"]) for (const k of [1, 2, 3, 4]) {
    const drop = 0.02 * k;
    runs.push({ id: `${d}/${k}@0.34`, dataset: d, test: "t", cell: 0.34, health: { ok: true }, pairs: [
      { dataset: d, test: "t", cell: 0.34, quantity: "o2", device: "up", model: 1.1 * drop, measured: drop },
      { dataset: d, test: "t", cell: 0.34, quantity: "o2", device: "down", model: 2 * drop * 0.1, measured: drop * 0.1 },
      { dataset: d, test: "t", cell: 0.34, quantity: "ceilingJet", device: "tc", model: 100, measured: 90 },
    ] });
  }
  const rows = R.o2Rows(runs, () => T);
  assert.equal(rows.length, 24);
  assert.equal(rows.filter((r) => r.height === "head").length, 12);
  const head = R.readO2(rows, runs, "head");
  near(head.readings["all pairs"].read[0.34].every.pooled.delta, 1.1, 0.001);
  assert.equal(head.readings["all pairs"].read[0.34].strictest, "calibrated");
  assert.equal(head.decides[0.34], "calibrated");
  // Low: drops of 0.002 to 0.008; the 0.005 floor leaves out k = 1 and 2 in each series.
  const low = R.readO2(rows, runs, "low");
  assert.equal(low.readings["floor 0.005"].below, 6);
  near(low.readings["all pairs"].read[0.34].every.pooled.delta, 2, 0.001);
  assert.equal(low.decides[0.34], "not calibrated");
  // One series alone can never be calibrated.
  const alone = R.readO2(rows, runs, "head", ["a"]);
  assert.notEqual(alone.decides[0.34], "calibrated");
});

// A made-up test with O2, CO2 and CO at one point.
function doseCase(dataset, id, { measuredCO = 0.0035, modelCO = 0.0035, water = 0, coAt = [3, 3, 3.2] } = {}) {
  const c = (x) => TIMES.map(() => x);
  const T = {
    id, points: [{ id: "O2", quantity: "o2", x: 3, y: 3, z: 3.2 }, { id: "CO2", quantity: "co2", x: 3, y: 3, z: 3.2 }, { id: "O2low", quantity: "o2", x: 3, y: 3, z: 0.5 }],
    species: [{ id: "CO", quantity: "co", x: coAt[0], y: coAt[1], z: coAt[2] }],
    measured: { times: TIMES, points: { O2: c(0.209), CO2: c(0.01), O2low: c(0.209) }, species: { CO: c(measuredCO) } },
  };
  const g = cell(600, { co: () => modelCO, co2: () => 0.01, o2: () => 0.209, h2o: () => water });
  return { T, run: run(dataset, id, 600, stored([g], { points: { O2: { quantity: "o2", at: [0] }, CO2: { quantity: "co2", at: [0] }, CO: { quantity: "co", at: [0] }, O2low: { quantity: "o2", at: [0] } } })) };
}

test("the dose: where three gases share a point; equal series give 1; twice the CO halves the time", () => {
  const same = doseCase("a", "1");
  assert.deepEqual(R.sharedPoints(same.T).map((p) => p.id), ["O2+CO2+CO"]);
  assert.equal(R.sharedPoints(doseCase("a", "x", { coAt: [9, 9, 9] }).T).length, 0);
  const rate = 0.1 + 1 / Math.exp(8.13);
  const row = R.doseRows(same.run, same.T)[0];
  assert.equal(row.status, "ok");
  assert.equal(row.samples, 60);
  // From 10 s to 600 s: 590 s at the rate.
  near(row.end.measured, (rate * 590) / 60, 1e-6);
  near(row.end.wet, row.end.measured, 1e-5);
  assert.equal(row.wet.outcome, "pair");
  near(row.wet.measured, 10 + (0.3 / rate) * 60, 0.01);
  near(row.wet.model, row.wet.measured, 0.05);
  assert.equal(row.coZero, false);
  const twice = doseCase("a", "2", { modelCO: 0.007 });
  const r2 = R.doseRows(twice.run, twice.T)[0];
  near(r2.wet.model - 10, (0.3 / (0.2 + 1 / Math.exp(8.13))) * 60, 0.05);
  near(r2.end.wet / r2.end.measured, (0.2 + 1 / Math.exp(8.13)) / rate, 1e-4);
});

test("the dose: zero CO in the model is a miss; zero measured CO is flagged; dry raises the model's", () => {
  const none = doseCase("a", "1", { modelCO: 0 });
  assert.equal(R.doseRows(none.run, none.T)[0].wet.outcome, "miss");
  const idle = doseCase("a", "2", { measuredCO: 0 });
  const r = R.doseRows(idle.run, idle.T)[0];
  assert.equal(r.coZero, true);
  assert.equal(r.wet.outcome, "early");
  // The oxygen term alone at 20.9 %: under a tenth of the limit, so no ratio is formed.
  assert.ok(r.end.measured < R.DOSE_RATIO_FLOOR);
  const wetter = doseCase("a", "3", { water: 0.1 });
  const w = R.doseRows(wetter.run, wetter.T)[0];
  assert.ok(w.end.dry > w.end.wet);
  // Dry: CO is 3500 / 0.9 ppm; the oxygen, 23.2 % dry, is above air's 20.9 %, where the app's term stays at its floor.
  near(w.end.dry / w.end.wet, (0.1 / 0.9 + 1 / Math.exp(8.13)) / (0.1 + 1 / Math.exp(8.13)), 0.001);
});

test("the dose: analysers read in different cells, a dead channel, and the reading as a whole", () => {
  const apart = doseCase("a", "1");
  apart.run.series.species.sites.points.CO.at = [1];
  assert.equal(R.doseRows(apart.run, apart.T)[0].status, "cells differ");
  const dead = doseCase("a", "2");
  dead.T.measured.species.CO = TIMES.map((t) => (t > 300 ? null : 0.0035));
  assert.equal(R.doseRows(dead.run, dead.T)[0].status, "too few samples");
  const cases = [];
  for (const d of ["a", "b", "c"]) for (const k of [1, 2, 3]) cases.push(doseCase(d, String(k), { measuredCO: 0.002 * k, modelCO: 0.002 * k * 1.1 }));
  cases.push(doseCase("a", "idle", { measuredCO: 0 }));
  const rows = cases.flatMap((c) => R.doseRows(c.run, c.T));
  const read = R.readDose(rows, cases.map((c) => c.run));
  assert.equal(read.points, 10);
  assert.equal(read.coZero, 1);
  const all = read.ratio["all points"];
  assert.equal(all.points, 9);
  assert.equal(all.below, 1);
  near(all.wet[0.34].every.pooled.delta, 1.1, 0.01);
  assert.equal(all.wet[0.34].strictest, "calibrated");
  // The idle point's model alone crosses: an early closure, which is not a miss.
  const time = read.time["all points"].wet[0.34].every;
  assert.equal(time.counts.early, 1);
  assert.equal(time.counts.miss, 0);
  assert.equal(read.time["without the points whose measured CO is zero throughout"].wet[0.34].every.counts.early, 0);
  assert.ok(["calibrated", "indicative", "not calibrated"].includes(read.decides.time[0.34]));
});

test("visibility of 10 m at a laser: the measured obscuration and the model's soot cross where they should", () => {
  // Measured: 0 to 60 %/m over 600 s, so 25.918 %/m at 259.18 s. Model: K = 0.3 at 300 s on both path cells' mean.
  const T = { id: "t", points: [{ id: "smoke", quantity: "smoke", x: 1, y: 1, z: 3.6, path: [[0, 1, 3.6], [1, 1, 3.6]] }], measured: { times: TIMES, points: { smoke: TIMES.map((t) => (t < 0 ? 0 : t / 10)) } } };
  const a = cell(600, { soot: (t) => (0.5 * 0.3 * t) / 300 / 8700 }), b = cell(600, { soot: (t) => (1.5 * 0.3 * t) / 300 / 8700 });
  const r = run("nistnrc", "t", 600, stored([a, b], { points: { smoke: { quantity: "smoke", at: [0, 1] } } }));
  const row = R.visibilityRows(r, T)[0];
  assert.equal(row.status, "ok");
  assert.equal(row.Km, 8700);
  near(row.level, 25.918, 0.001);
  assert.equal(row.time.outcome, "pair");
  near(row.time.measured, 259.18, 0.01);
  near(row.time.model, 300, 1);
  // No smoke in the model: a miss. No smoke measured: neither, or early.
  const clear = run("nistnrc", "t", 600, stored([cell(600), cell(600)], { points: { smoke: { quantity: "smoke", at: [0, 1] } } }));
  assert.equal(R.visibilityRows(clear, T)[0].time.outcome, "miss");
});

test("visibility of 10 m at a soot probe: the density from the probe's temperature; a late measurement gives no time", () => {
  near(R.airDensity(20), 1.204, 0.001);
  const rho = R.airDensity(200);
  // Measured Y so that K = 0.3 at 400 s at 200 C; the model's K = 0.3 at 200 s.
  const mk = (from) => ({ id: "t", points: [{ id: "Ys", quantity: "soot", x: 1, y: 1, z: 2 }, { id: "TC", quantity: "ceilingJet", x: 1, y: 1, z: 2 }], measured: { times: TIMES, points: { Ys: TIMES.map((t) => (t < from ? null : (0.3 * t) / 400 / 8700 / rho)), TC: TIMES.map(() => 200) } } });
  const r = run("fse", "t", 600, stored([cell(600, { soot: (t) => (0.3 * t) / 200 / 8700 })], { points: { Ys: { quantity: "soot", at: [0] } } }));
  const row = R.visibilityRows(r, mk(0))[0];
  assert.equal(row.status, "ok");
  near(row.level, 0.3, 1e-12);
  near(row.time.measured, 400, 0.01);
  near(row.time.model, 200, 1);
  assert.equal(R.visibilityRows(r, mk(470))[0].status, "measurement begins late");
  const noTC = mk(0);
  noTC.points.pop();
  assert.equal(R.visibilityRows(r, noTC)[0].status, "no measurement");
});

test("a time quantity as a whole: in band with no miss is calibrated; misses over 5 % are not", () => {
  const rows = [], runs = [];
  for (const d of ["a", "b", "c"]) for (let k = 0; k < 10; k += 1) {
    runs.push({ id: `${d}/${k}`, dataset: d, cell: 0.34, health: { ok: true } });
    rows.push({ dataset: d, test: String(k), cell: 0.34, device: "x", represented: true, status: "ok", time: { outcome: "pair", model: 110 + k, measured: 100 + k, measuredEarly: false, modelAtFirst: false } });
  }
  assert.equal(R.readTimes(rows, "time", runs)[0.34].strictest, "calibrated");
  const withMisses = rows.map((r, i) => (i % 5 === 0 ? { ...r, time: { outcome: "miss", model: null, measured: 100, measuredEarly: false, modelAtFirst: false } } : r));
  const read = R.readTimes(withMisses, "time", runs)[0.34];
  near(read.every.missShare, 0.2, 1e-9);
  assert.equal(read.strictest, "not calibrated");
});

test("the model alone at 1.8 m: each closure alone, which comes first, and CO2's 2 %", () => {
  // Temperature reaches 60 C at second 100: the frame read then starts at 95 s.
  const hot = cell(300, { T: (t) => 293.15 + (40 * t) / 100 });
  // Soot steps to 1e-4 kg/m3 (3.4 m) at second 50: the frame read then starts at 45 s. CO2 is 3 % from second 200.
  const smoky = cell(300, { soot: (t) => (t >= 50 ? 1e-4 : 0), co2: (t) => (t >= 200 ? 0.03 : 0) });
  // CO at 2.1 % by volume: 0.6 a minute, so 0.3 after 30 s: six frames of 5 s, the sixth starting at 25 s.
  const toxic = cell(300, { co: () => 0.021, o2: () => 0.209 });
  const sp = stored([hot, smoky, toxic, cell(300)], { trees: { hot: { z: [1.87], at: [0], app: { height: 1.8, z: 1.87, at: 0, moved: 0 } }, smoky: { z: [1.87], at: [1], app: { height: 1.8, z: 1.87, at: 1, moved: 0 } }, toxic: { z: [1.87], at: [2], app: { height: 1.8, z: 1.87, at: 2, moved: 0 } }, calm: { z: [1.87], at: [3], app: { height: 1.8, z: 1.87, at: 3, moved: 0 } }, short: { z: [1.19], at: [3], app: null } } });
  const out = R.modelOnly(run("a", "t", 300, sp), { id: "t" });
  assert.equal(out.length, 4);
  const by = Object.fromEntries(out.map((o) => [o.tree, o]));
  assert.equal(by.hot.temperature, 95);
  assert.equal(by.hot.closes, 95);
  assert.deepEqual(by.hot.first, ["temperature"]);
  assert.equal(by.hot.visibility, null);
  assert.equal(by.smoky.visibility, 45);
  assert.deepEqual(by.smoky.first, ["visibility"]);
  near(by.smoky.co2TwoPercent, 199.7, 0.11);
  near(by.smoky.peakCO2Percent, 3, 0.01);
  assert.equal(by.toxic.asphyxiantDose, 25);
  assert.deepEqual(by.toxic.first, ["asphyxiantDose"]);
  assert.equal(by.toxic.heatDose, null);
  assert.equal(by.calm.closes, null);
  assert.deepEqual(by.calm.first, []);
  assert.equal(by.calm.co2TwoPercent, null);
});

test("the pairs check: equal files agree; a changed digit, a missing pair and a missing run are found", () => {
  const mk = () => ({ runs: [
    { id: "a/1@0.34", dataset: "a", cell: 0.34, health: { ok: true }, pairs: [{ quantity: "o2", device: "x", model: 0.0512, measured: 0.05 }, { quantity: "co2", device: "y", model: null, measured: 0.03 }] },
    { id: "a/2@0.34", dataset: "a", cell: 0.34, health: { ok: false, reason: "t", time: 300 }, pairs: [] },
  ] });
  const same = R.comparePairs(mk(), mk());
  assert.equal(same.agree, true);
  assert.equal(same.pairs, 2);
  const digit = mk();
  digit.runs[0].pairs[0].model = 0.0513;
  assert.deepEqual(R.comparePairs(digit, mk()).differences.map((d) => d.what), ["pair differs"]);
  const fewer = mk();
  fewer.runs[0].pairs.pop();
  assert.deepEqual(R.comparePairs(fewer, mk()).differences.map((d) => d.what), ["pair only in the saved file"]);
  assert.deepEqual(R.comparePairs(mk(), fewer).differences.map((d) => d.what), ["pair not in the saved file"]);
  const health = mk();
  health.runs[1].health = { ok: true };
  assert.deepEqual(R.comparePairs(health, mk()).differences.map((d) => d.what), ["health"]);
  const gone = mk();
  gone.runs.pop();
  assert.deepEqual(R.comparePairs(mk(), gone).differences.map((d) => d.what), ["not in the saved file"]);
  assert.deepEqual(R.comparePairs(gone, mk()).differences.map((d) => d.what), ["only in the saved file"]);
  assert.equal(R.comparePairs({ runs: [] }, mk()).agree, false);
});

test("the stricter of two readings, cell by cell", () => {
  assert.deepEqual(R.stricterOf({ 0.34: { strictest: "calibrated" }, 0.27: { strictest: "indicative" } }, { 0.34: { strictest: "indicative" }, 0.27: { strictest: "indicative" } }), { 0.34: "indicative", 0.27: "indicative" });
});
