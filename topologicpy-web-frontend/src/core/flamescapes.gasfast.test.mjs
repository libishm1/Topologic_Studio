/**
 * Gas radiation at less cost (calibration plan 16.61, item 6): the two
 * switches of flamescapes.js, gasRadiationEvery and gasRadiationGray, both
 * off by default and acting only with gasRadiation 1.
 *
 *   1. Off is off: with the switches at their defaults, and with them set to
 *      1 and 0, a burner run with gasRadiation 1 leaves the state the solver
 *      at 98ca598 leaves, bit for bit (BASE_STATE below was made by that
 *      commit's own modules on this file's scene).
 *   2. gasRadiationEvery n: the stage is solved every n-th step; the held
 *      steps take the solve's net powers for their own time (the solve with
 *      the summed time); every step's losses equal its gains with what left
 *      the grid, through the stage's tallies and through the stored fields;
 *      a loser never gives more than half its heat above ambient, and what
 *      that holds back is taken from every gain alike.
 *   3. gasRadiationGray: the table gives the band model's own emissivity at
 *      its path length; between its points it is within the tolerance
 *      stated below; its emissivity on the 48 columns of the plan's 16.43,
 *      check (b), is reported case by case beside the band model's for path
 *      lengths of 0.1, 0.5 and 1.0 m (the plan asks 25 %); with soot alone
 *      the gray stage moves what the band stage moves; and every step
 *      closes.
 *
 *   4. gasBandReuse (beside the plan's two switches, off by default): a
 *      cell's gray gases are used again only while its temperature and its
 *      two mole fractions are within the stated tolerances of the state
 *      they were worked at, and worked anew otherwise; with 0, nothing is
 *      kept; what the reuse costs in emissivity at the tolerances' edge is
 *      measured; and every step closes.
 *
 * No measured datum enters any of these.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as F from "./flamescapes.js";
import * as G from "./gasRadiation.js";
import { MATERIALS } from "./voxelize.js";
import { itemBurner } from "./flamescapesRun.js";

const TABLES = fileURLToPath(new URL("../../public/gas-radiation/gas-radiation-tables.f32", import.meta.url));
const MODEL = G.gasTablesFrom(readFileSync(TABLES));
const MOLAR_K = F.P_AMBIENT / F.R_GAS;
const { NS, SPECIES: S, MOLAR } = F;
const MOLAR_N2 = 0.028; // as the solver takes nitrogen
const TA = F.DEFAULTS.ambient;
const INERT_FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
const BLACK = { name: "black", rho: 2700, c: 800, k: 2.5, eps: 1 };
const BOARD = { thickness: 0.016, rho: 1440, c: 840, k: 0.48 };
const gypsum = (h) => ({ name: "gypsum", rho: (BOARD.rho * BOARD.thickness) / h, c: BOARD.c, k: BOARD.k, eps: 1, layers: [BOARD] });

/** The state of the solver at 98ca598 after the burner run below (burnerRun, 3 s), SHA-256 of T, Ts, Y, u, v, w and rho, first 16 hex digits: lumped walls, then one-dimensional walls. */
const BASE_STATE = { lumped: "7af6b87cabd81a00", layered: "b7d76f44d2e77291" };

/** A box of open cells (y up) in walls one cell thick, with `beyond` open cells past its x+ wall and a door through it. */
function boxScene({ inner, h, material = null, beyond = 0, door = null }) {
  const [ni, nj, nk] = inner;
  const nx = ni + 2 + beyond, ny = nj + 2, nz = nk + 2;
  const N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * MATERIALS);
  const solid = new Uint8Array(N);
  const k0 = door ? 1 + Math.floor((nk - door[0]) / 2) : 0;
  for (let c = 0; c < N; c += 1) {
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    if (i > ni + 1) continue;
    if (!(i === 0 || j === 0 || k === 0 || i === ni + 1 || j === ny - 1 || k === nz - 1)) continue;
    if (door && i === ni + 1 && j >= 1 && j <= door[1] && k >= k0 && k < k0 + door[0]) continue;
    solid[c] = 1;
    fraction[c * MATERIALS] = 1;
  }
  return { grid, fraction, solid, material, contents: { cells: [], masses: [] }, ignition: null, pilot: null };
}

function solver(scene, options) {
  const inert = scene.material ? { inert: [scene.material, scene.material, scene.material] } : {};
  return F.createSolver(scene, { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, seed: 1, surfaceRayStart: 1, gasRadiation: 1, gasTables: MODEL, ...inert, ...options });
}

/** A 2.4 m room on 0.3 m cells with a door to 0.9 m of open cells and a 60 kW burner of the class of fuel that makes soot, radiant fraction 0.2. */
function burnerScene(material = null) {
  const sc = boxScene({ inner: [8, 8, 8], h: 0.3, material, beyond: 3, door: [2, 6] });
  const { nx, ny } = sc.grid;
  const spec = itemBurner(sc.grid, sc.solid, 4 + nx * (1 + ny * 4), { alpha: 0.0117, item: { area: 0.09, mass: 1 }, fuel: INERT_FUEL });
  spec.hrr = [[0, 60e3]];
  spec.design = null;
  spec.radiantFraction = 0.2;
  spec.rays = 16;
  return { ...sc, burner: spec, fuels: { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL } };
}

/** The stage's tallies of the call just made, J: emitted, and taken with what left the grid. */
function stageTallies(sim) {
  const w = sim.work;
  let taken = w.bandOut[0];
  for (let c = 0; c < sim.N; c += 1) taken += w.bandGas[c] + w.bandSolid[c];
  if (w.bandWallLo) for (let q = 0; q < w.bandWallLo.length; q += 1) taken += w.bandWallLo[q] + w.bandWallHi[q];
  return { emitted: w.bandEmit[0] + w.bandEmit[1], taken };
}

/** The stored fields the radiation moves, and their change since a snapshot, J (tools/gas-radiation-check.mjs, check (k) 1). */
function fieldsSnapshot(sim) {
  const rr = sim.stats.radRoundoff;
  return { T: sim.T.slice(), Ts: sim.Ts.slice(), W: sim.wall ? sim.wall.T.slice() : null, last: sim.wall ? sim.wall.last.slice() : null, out: sim.stats.radiatedOut, round: rr.own + rr.deposits + rr.burner };
}
function fieldsChange(sim, before) {
  let total = 0;
  const W = sim.wall;
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] !== F.SOLID && sim.T[c] !== before.T[c]) total += sim.rho[c] * F.mixtureCp(sim.Y, c * NS) * sim.V * (sim.T[c] - before.T[c]);
    if (sim.kind[c] !== F.GAS && !(W && W.index[c] >= 0) && sim.Ts[c] !== before.Ts[c]) total += Math.max(F.solidCapacity(sim, c), 1e-6) * (sim.Ts[c] - before.Ts[c]);
  }
  if (W) {
    const A = sim.grid.h ** 2, n = W.n;
    for (let q = 0; q < W.cells.length; q += 1) {
      const s = W.meta[q] >> 2, c = W.cells[q];
      for (let p = 0; p < n; p += 1) total += W.C[s * n + p] * A * (W.T[q * n + p] - before.W[q * n + p]);
      total += W.heat[s] * A * (sim.Ts[c] - W.last[q] - (before.Ts[c] - before.last[q]));
    }
  }
  const now = fieldsSnapshot(sim);
  return { total: total + now.out - before.out, round: now.round - before.round };
}

/**
 * The burner run, `seconds` with the flow on and the validation suite's
 * substeps. Returns the solver, the state's hash, and over the radiation
 * stage's calls: the worst |emitted - taken| / emitted from the tallies, the
 * worst |change of the stored fields - counted round-off| / emitted, and how
 * many cells the burner burnt in gave anything.
 */
function burnerRun(options, seconds = 3, material = null) {
  const scene = burnerScene(material);
  const sim = solver(scene, { flameRadiantOnce: 1, surfaceEmitFloor: 1, ...options });
  let snap = null, worstTally = 0, worstFields = 0, stampedGave = 0, calls = 0;
  sim.probe = (tag, phase) => {
    if (tag !== "radiation") return;
    if (phase === 0) {
      snap = fieldsSnapshot(sim);
      return;
    }
    calls += 1;
    const { emitted, taken } = stageTallies(sim);
    const d = fieldsChange(sim, snap);
    if (emitted > 0) {
      worstTally = Math.max(worstTally, Math.abs(emitted - taken) / emitted);
      worstFields = Math.max(worstFields, Math.abs(d.total - d.round) / emitted);
    } else if (taken !== 0 || d.total !== 0) worstTally = Infinity;
    const rec = sim.burner.flame;
    if (rec && rec.step === sim.steps) for (let c = 0; c < sim.N; c += 1) if (rec.stamp[c] === rec.mark && sim.work.bandCellEmit[c] !== 0) stampedGave += 1;
  };
  let speed = 0;
  const dt = sim.P.dt;
  for (let k = 0; k < seconds; k += 1) {
    const substeps = F.substepsFor(sim.P, scene.grid.h, speed, dt);
    while (sim.time < k + 1 - 1e-9) F.step(sim, Math.min(dt / substeps, k + 1 - sim.time));
    speed = F.healthReadings(sim, sim.grid, sim.P, sim.V).maxSpeed;
  }
  const hash = createHash("sha256");
  for (const a of [sim.T, sim.Ts, sim.Y, sim.u, sim.v, sim.w, sim.rho]) hash.update(Buffer.from(a.buffer, a.byteOffset, a.byteLength));
  let minT = Infinity;
  for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] === F.GAS) minT = Math.min(minT, sim.T[c]);
  return { sim, state: hash.digest("hex").slice(0, 16), worstTally, worstFields, stampedGave, calls, minT };
}

/** Mass fractions for mole fractions of CO2 and H2O, soot's mass fraction ys, and air the rest. */
function mixture({ xc = 0, xw = 0, ys = 0 }) {
  const airO2 = 0.232 / 0.032 / (0.232 / 0.032 + 0.768 / MOLAR_N2);
  const rest = 1 - xc - xw;
  const xo = rest * airO2, xn = rest - xo;
  const m = xc * MOLAR[S.CO2] + xw * MOLAR[S.H2O] + xo * MOLAR[S.O2] + xn * MOLAR_N2;
  const Y = new Float64Array(NS);
  Y[S.CO2] = ((xc * MOLAR[S.CO2]) / m) * (1 - ys);
  Y[S.H2O] = ((xw * MOLAR[S.H2O]) / m) * (1 - ys);
  Y[S.O2] = ((xo * MOLAR[S.O2]) / m) * (1 - ys);
  Y[S.SOOT] = ys;
  return Y;
}

/** A closed 1.8 m cube on 0.3 m cells, black walls at ambient, its gas at T with the mixture Y. */
function cube(T, Y, options = {}, material = BLACK) {
  const sim = solver(boxScene({ inner: [6, 6, 6], h: 0.3, material }), options);
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === F.SOLID) continue;
    for (let s = 0; s < NS; s += 1) sim.Y[c * NS + s] = Y[s];
    sim.T[c] = T;
    sim.rho[c] = F.gasDensity(T, sim.Y, c * NS);
  }
  return sim;
}

// ------------------------------------------------------------------ 1. off is off

test("item 6 off: gasRadiation 1 leaves the state of the solver at 98ca598, bit for bit", () => {
  assert.equal(F.DEFAULTS.gasRadiationEvery, 1);
  assert.equal(F.DEFAULTS.gasRadiationGray, 0);
  assert.equal(F.DEFAULTS.gasGrayPath, 0.1);
  for (const [name, material] of [["lumped", null], ["layered", gypsum(0.3)]]) {
    const byDefault = burnerRun({}, 3, material);
    const setOff = burnerRun({ gasRadiationEvery: 1, gasRadiationGray: 0 }, 3, material);
    assert.equal(byDefault.state, BASE_STATE[name], `${name} walls, the defaults`);
    assert.equal(setOff.state, BASE_STATE[name], `${name} walls, the switches set to 1 and 0`);
    // Nothing of the item is made with it off.
    assert.equal(byDefault.sim.radHold, undefined);
    assert.equal(byDefault.sim.gasGray, null);
    assert.equal(byDefault.sim.bands.gray, null);
    assert.equal(byDefault.sim.bands.kept, null);
    assert.equal("gasBandsReused" in byDefault.sim.stats, false);
    assert.equal("radSolves" in byDefault.sim.stats, false);
  }
});

test("item 6's switches are refused where they would do nothing or mean nothing", () => {
  const scene = boxScene({ inner: [3, 3, 3], h: 0.3 });
  const make = (options) => F.createSolver(scene, { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, ...options });
  assert.throws(() => make({ gasRadiationEvery: 3 }), /only with gasRadiation 1/);
  assert.throws(() => make({ gasRadiationGray: 1 }), /only with gasRadiation 1/);
  const on = { surfaceRayStart: 1, gasRadiation: 1, gasTables: MODEL };
  assert.throws(() => make({ ...on, gasRadiationEvery: 0 }), /whole number of steps/);
  assert.throws(() => make({ ...on, gasRadiationEvery: 2.5 }), /whole number of steps/);
  assert.throws(() => make({ ...on, gasRadiationGray: 1, gasGrayPath: 0 }), /positive length/);
  assert.doesNotThrow(() => make({ ...on, gasRadiationEvery: 3, gasRadiationGray: 1, gasGrayPath: 0.5 }));
  assert.throws(() => make({ gasBandReuse: 2 }), /only with gasRadiation 1/);
  assert.throws(() => make({ ...on, gasBandReuse: -1 }), /0 or more/);
});

// ------------------------------------------------------------------ 2. every n-th step

test("gasRadiationEvery: the stage is solved every n-th step and each step closes, lumped and one-dimensional walls", () => {
  for (const n of [3, 5]) {
    for (const [name, material] of [["lumped", null], ["layered", gypsum(0.3)]]) {
      const r = burnerRun({ gasRadiationEvery: n }, 3, material);
      const st = r.sim.stats;
      assert.equal(st.radSolves + st.radHeldSteps, r.calls);
      assert.equal(st.radSolves, Math.ceil(r.calls / n), `every ${n}, ${name}: the solves`);
      // What was emitted is what was taken, with what left the grid: within 1e-9 of the emission (the plan's 16.43 (f)).
      assert.ok(r.worstTally <= 1e-9, `every ${n}, ${name}: tallies ${r.worstTally}`);
      // And through the stored fields, beyond the float32 round-off the stage counts (16.43 (k) 1).
      assert.ok(r.worstFields <= 1e-9, `every ${n}, ${name}: stored fields ${r.worstFields}`);
      // A cell the burner burnt in gives nothing, on a solve or a held step (item 14).
      assert.equal(r.stampedGave, 0);
      // No held loss takes gas below ambient (the float32 temperatures round within 1e-3 K).
      assert.ok(r.minT >= r.sim.P.ambient - 1e-3, `every ${n}, ${name}: coldest gas ${r.minT} K`);
    }
  }
});

test("gasRadiationEvery: the held steps take the solve's net powers for their own time", () => {
  // A hot cube of products; the caps do not act (the loss of 0.1 s is far below half the heat).
  const sim = cube(600, mixture({ xc: 0.05, xw: 0.1, ys: 1e-4 }), { gasRadiationEvery: 3 });
  const times = [0.05, 0.03, 0.02];
  const calls = [];
  for (const dt of times) {
    F.radiationStage(sim, dt);
    calls.push({ gas: sim.work.bandGas.slice(), solid: sim.work.bandSolid.slice(), emit: sim.work.bandCellEmit.slice(), out: sim.work.bandOut[0], ...stageTallies(sim) });
    sim.steps += 1;
    sim.time += dt;
  }
  assert.equal(sim.stats.radSolves, 1);
  assert.equal(sim.stats.radHeldSteps, 2);
  assert.equal(sim.stats.radCapped, 0);
  const solve = calls[0];
  assert.ok(solve.emitted > 0);
  for (let k = 1; k < 3; k += 1) {
    const ratio = times[k] / times[0];
    assert.ok(Math.abs(calls[k].emitted - calls[k].taken) <= 1e-12 * calls[k].emitted);
    for (let c = 0; c < sim.N; c += 1) {
      // The solve's net for the cell, times the ratio of the times: a gain in the gains' array, a loss in the losses'.
      const net = solve.gas[c] - solve.emit[c] + solve.solid[c];
      const held = calls[k].gas[c] - calls[k].emit[c] + calls[k].solid[c];
      assert.ok(Math.abs(held - net * ratio) <= 1e-9 * Math.abs(net * ratio) + 1e-12, `cell ${c}, held step ${k}: ${held} against ${net * ratio}`);
    }
  }
  // The fourth call solves again.
  F.radiationStage(sim, 0.05);
  assert.equal(sim.stats.radSolves, 2);
});

test("gasRadiationEvery: a loser gives no more than half its heat above ambient, and the gains fall alike", () => {
  const sim = cube(600, mixture({ xc: 0.05, xw: 0.1, ys: 1e-4 }), { gasRadiationEvery: 2 });
  F.radiationStage(sim, 0.05);
  sim.steps += 1;
  const solve = { gas: sim.work.bandGas.slice(), solid: sim.work.bandSolid.slice(), emit: sim.work.bandCellEmit.slice() };
  // The hot gas moves on: half the gas cells are at ambient when the held step comes, and one is barely above it.
  const gasCells = [];
  for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] === F.GAS) gasCells.push(c);
  const cold = gasCells.filter((_, q) => q % 2 === 0), barely = gasCells[1];
  for (const c of cold) sim.T[c] = TA;
  sim.T[barely] = TA + 1e-3;
  const before = sim.T.slice(), cappedBefore = sim.stats.radCapped;
  F.radiationStage(sim, 0.05);
  assert.equal(sim.stats.radHeldSteps, 1);
  const { emitted, taken } = stageTallies(sim);
  assert.ok(Math.abs(emitted - taken) <= 1e-12 * emitted, "the held step closes under the caps");
  let wanted = 0, held = 0, gainsHeld = 0, gainsTaken = 0;
  for (let c = 0; c < sim.N; c += 1) {
    const net = solve.gas[c] - solve.emit[c] + solve.solid[c];
    if (net < 0) wanted -= net;
    else gainsHeld += net;
    held += sim.work.bandCellEmit[c];
    gainsTaken += sim.work.bandGas[c] + sim.work.bandSolid[c];
  }
  for (const c of cold) {
    assert.equal(sim.work.bandCellEmit[c], 0, "gas at ambient gives nothing");
    assert.ok(sim.T[c] >= before[c], "and is not cooled below ambient");
  }
  const Cg = sim.rho[barely] * F.mixtureCp(sim.Y, barely * NS) * sim.V;
  assert.ok(sim.work.bandCellEmit[barely] <= 0.5 * Cg * (before[barely] - TA) * (1 + 1e-12), "a loser gives at most half its heat above ambient");
  assert.ok(held < wanted);
  // What the caps held back is counted, and every gain is scaled alike.
  assert.ok(Math.abs(sim.stats.radCapped - cappedBefore - (wanted - held)) <= 1e-9 * wanted);
  assert.ok(Math.abs(gainsTaken / gainsHeld - held / wanted) <= 1e-9);
});

// ------------------------------------------------------------------ 3. the gray coefficient

/** The interpolation's tolerance between the table's points, on the states drawn below (measured: see the test's diagnostic). */
const GRAY_BETWEEN = 0.02;

test("gasRadiationGray: the table is the band model's own emissivity at its path length", (t) => {
  for (const L of [0.1, 0.5, 1.0]) {
    const table = G.gasGrayTable(MODEL, L, MOLAR_K);
    assert.equal(G.gasGrayTable(MODEL, L, MOLAR_K), table, "built once for a set of tables and a path length");
    const { Tmin, Tstep, temperatures, fractions } = G.GRAY_AXES;
    // At its points: exactly the definition.
    let worstAt = 0;
    for (const ti of [0, 1, 3, 7, 19, temperatures - 1]) {
      for (const ci of [0, 1, 5, 12, fractions - 1]) {
        for (const wi of [0, 2, 9, 12, fractions - 1]) {
          const T = Tmin + ti * Tstep, xc = table.x[ci], xw = table.x[wi];
          const e = G.gasEmissivity(MODEL, T, xc, xw, L, MOLAR_K);
          const gray = -Math.expm1(-G.gasGrayKappa(table, T, xc, xw) * L);
          worstAt = Math.max(worstAt, Math.abs(gray - e));
        }
      }
    }
    assert.ok(worstAt <= 1e-12, `L ${L}: at the table's points ${worstAt}`);
    // Between them, at 2000 states drawn with a fixed seed over what a room's gas holds.
    let seed = 12345, worst = 0, sum = 0, n = 0;
    const draw = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    for (let q = 0; q < 2000; q += 1) {
      const T = 293.15 + draw() * 1700, xc = 0.001 + draw() * 0.149, xw = 0.001 + draw() * 0.249;
      const e = G.gasEmissivity(MODEL, T, xc, xw, L, MOLAR_K);
      const gray = -Math.expm1(-G.gasGrayKappa(table, T, xc, xw) * L);
      const off = Math.abs(gray / e - 1);
      worst = Math.max(worst, off);
      sum += off;
      n += 1;
    }
    t.diagnostic(`L ${L} m: between the table's points, emissivity at L off by at most ${(100 * worst).toFixed(2)} % (mean ${((100 * sum) / n).toFixed(2)} %) over ${n} states`);
    assert.ok(worst <= GRAY_BETWEEN, `L ${L}: between the table's points ${worst}`);
  }
  // No gas, no coefficient; outside its axes the table is held at its edge.
  const table = G.gasGrayTable(MODEL, 0.1, MOLAR_K);
  assert.equal(G.gasGrayKappa(table, 800, 0, 0), 0);
  assert.equal(G.gasGrayKappa(table, 5000, 0.05, 0.1), G.gasGrayKappa(table, 3000, 0.05, 0.1));
  assert.equal(G.gasGrayKappa(table, 800, 0.9, 0.1), G.gasGrayKappa(table, 800, 0.4, 0.1));
  assert.throws(() => G.gasGrayTable(MODEL, 0, MOLAR_K), /positive number of metres/);
});

/** The 48 emissivity columns of the plan's 16.43, check (b): T, X = x_CO2 + x_H2O, Mr = x_H2O / x_CO2, and the column's length. */
function columns() {
  const out = [];
  for (const T of [400, 600, 900, 1200]) for (const X of [0.03, 0.15]) for (const Mr of [1.25, 1.9]) for (const L of [0.3, 1, 3]) out.push({ T, X, Mr, L, xc: X / (1 + Mr), xw: X - X / (1 + Mr) });
  return out;
}

/** The gray table's emissivity over the band model's on the 48 columns, for a table made at the path length `path`. */
function columnRatios(path) {
  const table = G.gasGrayTable(MODEL, path, MOLAR_K);
  return columns().map((c) => {
    const band = G.gasEmissivity(MODEL, c.T, c.xc, c.xw, c.L, MOLAR_K);
    const gray = -Math.expm1(-G.gasGrayKappa(table, c.T, c.xc, c.xw) * c.L);
    return { ...c, band, gray, ratio: gray / band, within: Math.abs(gray - band) <= Math.max(0.25 * band, 0.01) };
  });
}

test("gasRadiationGray: the gray emissivity on 16.43's 48 columns beside the band model's, reported for 0.1, 0.5 and 1.0 m", (t) => {
  const paths = [0.1, 0.5, 1.0];
  const rows = paths.map(columnRatios);
  t.diagnostic("T K, X, Mr, L m: band model; gray at 0.1, 0.5, 1.0 m (ratio to the band model; * outside 25 % or 0.01)");
  rows[0].forEach((c, q) => {
    t.diagnostic(`${String(c.T).padStart(5)} ${c.X.toFixed(2)} ${c.Mr.toFixed(2)} ${c.L.toFixed(1)}: ${c.band.toFixed(4)}; ${rows.map((r) => `${r[q].gray.toFixed(4)} (${r[q].ratio.toFixed(2)}${r[q].within ? "" : "*"})`).join(", ")}`);
  });
  rows.forEach((r, p) => {
    const ratios = r.map((c) => c.ratio);
    t.diagnostic(`a table at ${paths[p]} m: ${r.filter((c) => c.within).length} of 48 within 25 % or 0.01; ratio ${Math.min(...ratios).toFixed(2)} to ${Math.max(...ratios).toFixed(2)}`);
  });
  // What must hold whatever the path: a gray gas matched at a short path reads high on a longer column, and low on a shorter one.
  for (const [p, r] of rows.entries()) for (const c of r) {
    if (c.L > paths[p] * 1.001) assert.ok(c.ratio >= 1 - GRAY_BETWEEN, `a table at ${paths[p]} m on a ${c.L} m column: ${c.ratio}`);
    if (c.L < paths[p] * 0.999) assert.ok(c.ratio <= 1 + GRAY_BETWEEN, `a table at ${paths[p]} m on a ${c.L} m column: ${c.ratio}`);
  }
  // On a column of the table's own length the two agree within the interpolation.
  for (const c of rows[2].filter((x) => x.L === 1)) assert.ok(Math.abs(c.ratio - 1) <= GRAY_BETWEEN);
});

test("gasRadiationGray: the plan's 25 % on 16.43's 48 columns at the default path length of 0.1 m", { todo: "judged as reported: one gray coefficient cannot hold over path lengths from 0.3 to 3 m (plan 16.43, point 5)" }, () => {
  const outside = columnRatios(F.DEFAULTS.gasGrayPath).filter((c) => !c.within);
  assert.equal(outside.length, 0, `${outside.length} of 48 columns outside 25 % or 0.01`);
});

test("gasRadiationGray: with soot alone the gray stage moves what the band stage moves", () => {
  const Y = mixture({ ys: 2e-3 });
  const band = cube(900, Y), gray = cube(900, Y, { gasRadiationGray: 1 });
  for (let k = 0; k < 5; k += 1) {
    F.radiationStage(band, 0.05);
    F.radiationStage(gray, 0.05);
    const a = stageTallies(band), b = stageTallies(gray);
    assert.ok(a.emitted > 0);
    // The same rays and the same coefficient; only the order of the sums differs.
    assert.ok(Math.abs(a.emitted - b.emitted) <= 1e-9 * a.emitted, `emitted ${a.emitted} against ${b.emitted}`);
    for (let c = 0; c < band.N; c += 1) {
      const x = band.work.bandGas[c] + band.work.bandSolid[c], y = gray.work.bandGas[c] + gray.work.bandSolid[c];
      assert.ok(Math.abs(x - y) <= 1e-9 * Math.abs(x) + 1e-12 * a.emitted, `cell ${c}: ${x} against ${y}`);
    }
    band.steps += 1;
    gray.steps += 1;
  }
});

test("gasRadiationGray: the gas's gray coefficient moves what soot of the same coefficient moves in the band stage", () => {
  // The band stage with soot alone is the plan's check (c) of 16.43, the exact gray cube; the gray gas is carried the same way.
  const gray = cube(900, mixture({ xc: 0.05, xw: 0.1 }), { gasRadiationGray: 1 });
  const { nx, ny } = gray.grid;
  const c0 = 3 + nx * (3 + ny * 3);
  F.radiationStage(gray, 1e-3);
  const kappa = gray.bands.kg[c0];
  assert.ok(kappa > 0.1 && kappa < 10, `the gray coefficient at 900 K: ${kappa} 1/m`);
  const band = cube(900, mixture({ ys: kappa / gray.P.sootAbsorption }));
  F.radiationStage(band, 1e-3);
  const a = stageTallies(band), b = stageTallies(gray);
  // The soot's mass fraction is stored in float32, so the two coefficients agree to about 1e-7.
  assert.ok(Math.abs(a.emitted - b.emitted) <= 1e-6 * a.emitted, `emitted ${a.emitted} against ${b.emitted}`);
  for (let c = 0; c < band.N; c += 1) {
    const x = band.work.bandGas[c] + band.work.bandSolid[c], y = gray.work.bandGas[c] + gray.work.bandSolid[c];
    assert.ok(Math.abs(x - y) <= 1e-6 * Math.abs(x) + 1e-9 * a.emitted, `cell ${c}: ${x} against ${y}`);
  }
});

test("gasRadiationGray: a gas cell emits its coefficient against sigma (T^4 - T_a^4), net of its own absorption", () => {
  // One hot cell of products in a cube of clean air: what it loses is what its rays carry.
  const sim = cube(TA, mixture({}), { gasRadiationGray: 1, gasRays: 4096 });
  const { nx, ny } = sim.grid;
  const c = 3 + nx * (3 + ny * 3);
  const Y = mixture({ xc: 0.05, xw: 0.1 });
  for (let s = 0; s < NS; s += 1) sim.Y[c * NS + s] = Y[s];
  sim.T[c] = 900;
  sim.rho[c] = F.gasDensity(900, sim.Y, c * NS);
  const dt = 1e-4;
  F.radiationStage(sim, dt);
  const kappa = G.gasGrayKappa(sim.gasGray, 900, 0.05, 0.1);
  // The solver works the mole fractions from its float32 mass fractions.
  assert.ok(Math.abs(sim.bands.kg[c] - kappa) <= 1e-5 * kappa);
  // A cube of side h: the thin limit 4 kappa V, less the cell's own absorption, bounded by the black face's 6 h^2.
  const h = sim.grid.h, source = F.SIGMA * (900 ** 4 - TA ** 4) * dt;
  const lost = sim.work.bandCellEmit[c];
  assert.ok(lost < 4 * kappa * h ** 3 * source);
  assert.ok(lost > 4 * kappa * h ** 3 * source * Math.exp(-kappa * h * Math.sqrt(3)));
  assert.ok(lost < 6 * h * h * source);
  const { emitted, taken } = stageTallies(sim);
  assert.ok(Math.abs(emitted - taken) <= 1e-9 * emitted);
});

test("gasRadiationGray, alone and with gasRadiationEvery 3: every step closes", () => {
  for (const options of [{ gasRadiationGray: 1 }, { gasRadiationGray: 1, gasRadiationEvery: 3 }, { gasRadiationGray: 1, gasGrayPath: 1.0 }]) {
    for (const material of [null, gypsum(0.3)]) {
      const r = burnerRun(options, 3, material);
      assert.ok(r.worstTally <= 1e-9, `${JSON.stringify(options)}: tallies ${r.worstTally}`);
      assert.ok(r.worstFields <= 1e-9, `${JSON.stringify(options)}: stored fields ${r.worstFields}`);
      assert.equal(r.stampedGave, 0);
      assert.ok(r.minT >= r.sim.P.ambient - 1e-3);
    }
  }
});

// ------------------------------------------------------------------ 4. a cell's gray gases used again

test("gasBandReuse: a cell's gray gases are used again only within the stated tolerances", () => {
  const sim = cube(600, mixture({ xc: 0.05, xw: 0.1 }), { gasBandReuse: 2, gasBandReuseFraction: 0.02 });
  const gasCells = [];
  for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] === F.GAS) gasCells.push(c);
  F.radiationStage(sim, 0.05);
  sim.steps += 1;
  assert.equal(sim.stats.gasBandsWorked, gasCells.length);
  assert.equal(sim.stats.gasBandsReused, 0);
  const B = sim.bands, NB = G.GAS_BANDS;
  const kept = { C: B.kept.C.slice(), Ct: B.Ct.slice() };
  // Every temperature back (the stage cooled the gas a little), then four cells moved.
  for (const c of gasCells) sim.T[c] = 600;
  const [warm, hot, richer, rich] = gasCells;
  sim.T[warm] = 601.5; // within 2 K
  sim.T[hot] = 602.5; // outside
  const scale = (c, f) => {
    sim.Y[c * NS + S.CO2] *= f;
    sim.Y[c * NS + S.H2O] *= f;
  };
  scale(richer, 1.01); // within 2 %
  scale(rich, 1.05); // outside
  // The temperatures the stage reads (it cools the gas after).
  const read = sim.T.slice();
  F.radiationStage(sim, 0.05);
  assert.equal(sim.stats.gasBandsWorked, gasCells.length + 2);
  assert.equal(sim.stats.gasBandsReused, gasCells.length - 2);
  const C = new Float64Array(NB), Ct = new Float64Array(NB);
  for (const c of [warm, richer, hot, rich, gasCells[7]]) {
    const q = c * NB, T = read[c], molar = F.P_AMBIENT / (F.R_GAS * T);
    const reused = c !== hot && c !== rich;
    G.gasCellBands(MODEL, T, B.xc[c], B.xw[c], C, 0, Ct, 0);
    for (let j = 0; j < NB; j += 1) {
      if (reused) {
        // The cross-sections of the first call, at the present molar density.
        assert.equal(B.kept.C[q + j], kept.C[q + j]);
        assert.equal(B.Ct[q + j], kept.Ct[q + j]);
        assert.equal(B.kappa[q + j], molar * kept.C[q + j]);
      } else {
        // Worked anew, exactly as without the switch.
        assert.equal(B.kappa[q + j], molar * C[j]);
        assert.equal(B.Ct[q + j], Ct[j]);
      }
    }
  }
  // The kept state is the one the gases were worked at, so a slow drift is not followed: 1.5 K more leaves the tolerance.
  sim.steps += 1;
  for (const c of gasCells) sim.T[c] = c === warm ? 603 : 600;
  const worked = sim.stats.gasBandsWorked;
  F.radiationStage(sim, 0.05);
  assert.ok(Math.abs(B.kept.T[warm] - 603) < 1e-3);
  assert.ok(sim.stats.gasBandsWorked > worked);
});

/** The band model's emissivity of a column with the cross-sections worked at another state (T0, x0) used at (T, x): what gasBandReuse does. */
function reusedEmissivity(T, xc, xw, L, T0, xc0, xw0) {
  const NB = G.GAS_BANDS;
  const C = new Float64Array(NB), Ct = new Float64Array(NB), a = new Float64Array(NB + 1);
  G.gasCellBands(MODEL, T0, xc0, xw0, C, 0, Ct, 0);
  G.gasWeights(MODEL, Ct, 0, T, T, xc, xw, a);
  const molar = MOLAR_K / T;
  let e = 0;
  for (let j = 0; j < NB; j += 1) e += a[j + 1] * -Math.expm1(-molar * C[j] * L);
  return e;
}

/** What the reuse may cost in a column's emissivity at the edge of the default tolerances (measured: see the diagnostic). */
const REUSE_COSTS = 0.03;

test("gasBandReuse: the emissivity with gray gases worked at the tolerances' edge, on 16.43's 48 columns", (t) => {
  for (const [dT, f] of [[1, 0.02], [2, 0.02], [5, 0.02], [2, 0.05]]) {
    let worst = 0, sum = 0, n = 0;
    for (const c of columns()) {
      const exact = G.gasEmissivity(MODEL, c.T, c.xc, c.xw, c.L, MOLAR_K);
      for (const sT of [-1, 1]) for (const sx of [-1, 1]) {
        const e = reusedEmissivity(c.T, c.xc, c.xw, c.L, c.T + sT * dT, c.xc * (1 + sx * f), c.xw * (1 + sx * f));
        const off = Math.abs(e / exact - 1);
        worst = Math.max(worst, off);
        sum += off;
        n += 1;
      }
    }
    t.diagnostic(`gray gases worked ${dT} K and ${100 * f} % of each mole fraction away: emissivity off by at most ${(100 * worst).toFixed(2)} % (mean ${((100 * sum) / n).toFixed(2)} %) over ${n} cases`);
    if (dT === 2 && f === 0.02) assert.ok(worst <= REUSE_COSTS, `at 2 K and 2 %: ${worst}`);
  }
});

test("gasBandReuse: every step closes, and most cells' gray gases are used again", (t) => {
  for (const material of [null, gypsum(0.3)]) {
    const r = burnerRun({ gasBandReuse: 2 }, 3, material);
    assert.ok(r.worstTally <= 1e-9, `tallies ${r.worstTally}`);
    assert.ok(r.worstFields <= 1e-9, `stored fields ${r.worstFields}`);
    assert.equal(r.stampedGave, 0);
    const st = r.sim.stats;
    assert.ok(st.gasBandsReused > 0);
    t.diagnostic(`a 3 s burner run, ${material ? "one-dimensional" : "lumped"} walls: ${st.gasBandsWorked} worked, ${st.gasBandsReused} used again (${((100 * st.gasBandsReused) / (st.gasBandsWorked + st.gasBandsReused)).toFixed(0)} %)`);
  }
});
