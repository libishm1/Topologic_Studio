/**
 * Item 1 of plan 16.61, the pressure step (far field): what the suite's
 * --pressure-stats records (tools/calibration/lib/pressure.mjs) and the rule
 * its reader applies (tools/calibration/pstep-read.mjs). Off is unchanged:
 * reading the pressure step after every step leaves the solver's state as it
 * was, bit for bit, and a results file without the switch gives the reader
 * no pressure figures. On is its effect: the sweeps and the divergence left
 * are recorded, and the tight setting the item compares (500 sweeps, 1e-5
 * m/s) leaves less divergence than the solver's default.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import * as F from "./flamescapes.js";
import { MATERIALS } from "./voxelize.js";
import { pressureRecorder } from "../../../tools/calibration/lib/pressure.mjs";
import { FAR, SHARE, judge, median, readArm, readFile } from "../../../tools/calibration/pstep-read.mjs";

const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };

/**
 * A 2 m cube of 0.2 m cells inside a one-cell solid shell, open on one side
 * at the top, with a block in the middle and 16 kW from the solver's pilot in
 * four floor cells beside it: the pressure step has a plume, a block and an
 * opening to work round. No porous cell, so the divergence left is defined.
 */
function solver(options = {}) {
  const nx = 12, ny = 12, nz = 12, h = 0.2, N = nx * ny * nz;
  const at = (i, j, k) => i + nx * (j + ny * k);
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * MATERIALS);
  const solid = new Uint8Array(N);
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    const shell = i === 0 || k === 0 || j === 0 || i === nx - 1 || k === nz - 1 || (j === ny - 1 && !(i >= 4 && i <= 7 && k >= 4 && k <= 7));
    const block = i >= 7 && i <= 8 && k >= 5 && k <= 6 && j >= 3 && j <= 6;
    if (!shell && !block) continue;
    solid[at(i, j, k)] = 1;
    fraction[at(i, j, k) * MATERIALS] = 1;
  }
  const cells = [];
  for (const i of [4, 5]) for (const k of [5, 6]) cells.push(at(i, 1, k));
  const scene = { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: { cells, power: 16e3, duration: 30 } };
  return F.createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, seed: 1, ...options });
}

const digest = (sim) => {
  const h = createHash("sha256");
  for (const a of [sim.T, sim.Y, sim.u, sim.v, sim.w, sim.rho, sim.p]) h.update(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
  h.update(JSON.stringify([sim.time, sim.stats.released, sim.stats.sweeps]));
  return h.digest("hex");
};

const STEPS = 40;
function run(options, record) {
  const sim = solver(options);
  const rec = record ? pressureRecorder(sim, sim.grid, sim.grid.h, F) : null;
  for (let s = 0; s < STEPS; s += 1) {
    F.step(sim, sim.P.dt);
    if (rec) rec.read();
  }
  return { sim, pressure: rec ? rec.result() : null };
}

test("item 1 off: reading the pressure step after every step changes nothing in the solver", () => {
  const plain = run({}, false);
  const read = run({}, true);
  assert.equal(digest(read.sim), digest(plain.sim));
  assert.equal(plain.pressure, null);
});

test("item 1 on: the sweeps and the divergence left are recorded, and the tight step leaves less", () => {
  const loose = run({}, true).pressure;
  const tight = run({ projection: 500, projectionTolerance: 1e-5 }, true).pressure;
  assert.equal(loose.steps, STEPS);
  assert.equal(loose.projection, F.DEFAULTS.projection);
  assert.equal(loose.projectionTolerance, F.DEFAULTS.projectionTolerance);
  assert.equal(tight.projection, 500);
  assert.equal(tight.projectionTolerance, 1e-5);
  assert.equal(loose.unit, "1/s");
  assert.equal(loose.porous, false);
  for (const p of [loose, tight]) {
    assert.ok(p.sweepsMean > 0 && p.sweepsMean <= p.projection, `sweeps mean ${p.sweepsMean}`);
    assert.ok(p.sweepsMax <= p.projection);
    assert.ok(p.stepsAtCap >= 0 && p.stepsAtCap <= p.steps);
    assert.ok(Number.isFinite(p.divergenceLeftMax) && p.divergenceLeftMax > 0, `divergence left ${p.divergenceLeftMax}`);
    assert.ok(p.divergenceLeftMeanOfStepMax <= p.divergenceLeftMax);
  }
  assert.ok(tight.sweepsMean > loose.sweepsMean, `sweeps: tight ${tight.sweepsMean}, default ${loose.sweepsMean}`);
  assert.ok(tight.divergenceLeftMax < loose.divergenceLeftMax, `divergence left: tight ${tight.divergenceLeftMax}, default ${loose.divergenceLeftMax}`);
});

test("item 1's reader: no pressure figures without the switch; the rule of 16.61 on made-up arms", () => {
  const words = { headTemperature: { "0.34": { pooled: { n: 4, delta: 1.2, sigmaM: 0.3, tier: "calibrated" }, final: "indicative" } }, hglDepth: { "0.34": { pooled: { n: 4, delta: 1, sigmaM: 0.2, tier: "calibrated" }, final: "calibrated" } }, hglTemperature: { "0.34": { pooled: { n: 4, delta: 1.4, sigmaM: 0.3, tier: "indicative" }, final: "indicative" } } };
  const report = (pressure) => ({ wallSeconds: 10, jobs: 1, runs: [{ id: "atf/050@0.34", health: { ok: true }, wallSeconds: 10, ...(pressure ? { pressure } : {}) }], stats: { byQuantity: words, byDataset: {} } });
  assert.equal(readFile(report(null)).pressure, null);
  const p = { projection: 30, projectionTolerance: 0.001, steps: 10, sweepsMean: 12, sweepsMax: 30, stepsAtCap: 2, divergenceLeftMax: 0.03, divergenceLeftMeanOfStepMax: 0.01 };
  const on = readFile(report(p)).pressure;
  assert.deepEqual([on.runs, on.steps, on.sweepsMean, on.sweepsMax, on.stepsAtCapShare, on.divergenceLeftMax], [1, 10, 12, 30, 0.2, 0.03]);
  // Two arms: the far trees' median of model over measured time moves from 2 to 1.5 (a share of 0.415 of its
  // distance in the logarithm, over the 0.2 asked), the misses do not rise and the depth's word stays.
  const row = (dataset, tree, model, measured, outcome = "pair") => ({ status: "ok", dataset, test: "t", device: `${tree}/1`, headCrossing60: { outcome, model, measured } });
  const A = readArm([row("atf", "B", 200, 100), row("atf", "A", 50, 100), row("nbs", "3", 200, 100), row("nbs", "8", 0, 0, "miss")]);
  const B = readArm([row("atf", "B", 150, 100), row("atf", "A", 50, 100), row("nbs", "3", 150, 100), row("nbs", "8", 0, 0, "miss")]);
  assert.equal(A.far.median, 2);
  assert.equal(B.far.median, 1.5);
  const v = judge(A, B, "calibrated", "calibrated");
  assert.equal(v.missesDoNotRise, true);
  assert.equal(v.moved, true);
  assert.ok(Math.abs(v.shareCovered - (1 - Math.log(1.5) / Math.log(2))) < 1e-12);
  assert.equal(v.passes, true);
  assert.equal(judge(A, B, "calibrated", "indicative").passes, false);
  assert.equal(judge(B, A, "calibrated", "calibrated").passes, false);
  assert.equal(SHARE, 0.2);
  assert.deepEqual(FAR.atf, ["B", "C", "F", "G"]);
  assert.equal(median([3, 1, 2, 4]), 2.5);
});
