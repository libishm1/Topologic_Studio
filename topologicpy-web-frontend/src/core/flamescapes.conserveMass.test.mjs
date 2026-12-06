/**
 * Conservative low-Mach mass and species transport (DEFAULTS.conserveMass,
 * TASK-005 proposal): off by default (leaves solver bit-for-bit unchanged);
 * on, sim.rho is kept conserved across transport, diffusion and pressure zones
 * and project's divergence relaxes sim.rho toward the EOS target rho* so
 * species mass is neither created nor destroyed in place.
 * Run with npm test, or alone: node --test src/core/flamescapes.conserveMass.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULTS, NS, P_AMBIENT, SOLID, SPECIES, STAGES,
  changeGas, createSolver, gasDensity, step, substepsFor, zoneState,
} from "./flamescapes.js";
import { MATERIAL, MATERIALS, gridFor, occupancy, raysFor, volumeFractions } from "./voxelize.js";

const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
const HEPTANE = { heatOfCombustion: 44.6e6, yields: { co2: 2.9, co: 0.008, soot: 0.0149 }, embers: false, ignitionTemperature: 300 };

function box(x0, y0, z0, x1, y1, z1) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: MATERIAL.STONE };
}

function makeBoxSim(n, h, solidOf, options = {}, extra = {}) {
  const [nx, ny, nz] = n, N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * MATERIALS), solid = new Uint8Array(N);
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    const m = solidOf(i, j, k);
    if (!m) continue;
    const c = i + nx * (j + ny * k);
    solid[c] = 1;
    fraction[c * MATERIALS + (m - 1)] = 1;
  }
  return createSolver(
    { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: extra.pilot ?? null },
    { contentsFuel: FUEL, ignitionFuel: FUEL, seed: 1, ...options }
  );
}

function speciesMass(sim, species, keep = null) {
  let m = 0;
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === SOLID || (keep && !keep(c))) continue;
    const o = c * NS;
    if (species < NS) m += sim.rho[c] * sim.V * sim.Y[o + species];
    else {
      let rest = 1;
      for (let q = 0; q < NS; q += 1) rest -= sim.Y[o + q];
      m += sim.rho[c] * sim.V * rest;
    }
  }
  return m;
}

function openRoom() {
  const [W, H, D, h, t] = [2, 1.6, 2, 0.4, 0.4];
  const meshes = [box(-t, -t, -t, W + t, 0, D + t), box(-t, H, -t, W + t, H + t, D + t), box(-t, 0, -t, W + t, H, 0), box(-t, 0, 0, 0, H, D), box(W, 0, 0, W + t, H, D)];
  const grid = gridFor(meshes, { upAxis: "y", cell: h, margin: 1, headroom: 0, maxCells: 1e6 });
  const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) });
  const solid = occupancy(grid, fraction);
  const at = (a, b, c) => Math.floor((a - grid.origin[0]) / h) + grid.nx * (Math.floor((b - grid.origin[1]) / h) + grid.ny * Math.floor((c - grid.origin[2]) / h));
  const cells = [at(W / 2 - 0.1, 0.2, D / 2 - 0.1), at(W / 2 + 0.1, 0.2, D / 2 - 0.1)];
  const burner = { cells, hrr: [[0, 1e6], [600, 1e6]], radiantFraction: 0, fuel: HEPTANE };
  return { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner, fuels: { contentsFuel: FUEL, ignitionFuel: FUEL } };
}

test("off by default, and off is identical to conserveMass 0", () => {
  assert.equal(DEFAULTS.conserveMass, 0);
  const a = createSolver(openRoom(), { contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], burnerVapour: 1 });
  const b = createSolver(openRoom(), { contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], burnerVapour: 1, conserveMass: 0 });
  for (let q = 0; q < 20; q += 1) { step(a, 0.1); step(b, 0.1); }
  assert.ok(a.T.every((v, i) => v === b.T[i]) && a.rho.every((v, i) => v === b.rho[i]));
});

test("on: a hot CO2 tracer in a sealed adiabatic box conserves CO2 mass with zero creation", () => {
  const sim = makeBoxSim([12, 12, 12], 0.2, (i, j, k) => (i === 0 || j === 0 || k === 0 || i === 11 || j === 11 || k === 11 ? 1 : 0), {
    wallConvection: 0, emitAbove: 1e9, leakage: [], conserveMass: 1,
  });
  for (let k = 4; k <= 7; k += 1) for (let j = 4; j <= 7; j += 1) for (let i = 4; i <= 7; i += 1) {
    const c = i + 12 * (j + 12 * k);
    sim.T[c] = 800;
    sim.Y[c * NS + SPECIES.CO2] = 0.2;
    sim.Y[c * NS + SPECIES.O2] = 0.232 * 0.8;
    sim.rho[c] = gasDensity(sim.T[c], sim.Y, c * NS);
  }
  zoneState(sim);
  const co2Start = speciesMass(sim, SPECIES.CO2);
  for (let q = 0; q < 100; q += 1) step(sim, 0.1);
  const co2End = speciesMass(sim, SPECIES.CO2);
  assert.ok(Math.abs(co2End - co2Start) < 1e-5 * co2Start, `CO2 drifted from ${co2Start} to ${co2End} kg`);
});

test("on: 1 kg of CO2 injected into a sealed chamber is 1 kg found without fabricating O2 or N2", () => {
  const nx = 23, ny = 12, nz = 12, h = 0.1;
  const sim = makeBoxSim([nx, ny, nz], h, (i, j, k) => (i === 0 || i === 11 || i === nx - 1 || j === 0 || j === ny - 1 || k === 0 || k === nz - 1 ? 1 : 0), {
    wallConvection: 0, emitAbove: 1e9, leakage: [], conserveMass: 1,
  });
  zoneState(sim);
  const inA = (c) => c % nx < 11, inB = (c) => c % nx > 11;
  const cells = [];
  for (const j of [5, 6]) for (const k of [5, 6]) cells.push(1 + nx * (j + ny * k));
  const co2Start = speciesMass(sim, SPECIES.CO2, inA);
  const o2Start = speciesMass(sim, SPECIES.O2, inA);
  const n2Start = speciesMass(sim, NS, inA);
  const delta = new Float64Array(NS);
  let injected = 0, excess = 0, lowest = 0;
  for (let st = 0; st < 260; st += 1) {
    const dt = 0.1;
    const dm = Math.min(0.04 * dt, 1 - injected) / cells.length;
    for (const [name, fn] of STAGES) {
      fn(sim, dt);
      if (name === "expansionStart" && dm > 0) {
        for (const c of cells) { delta.fill(0); delta[SPECIES.CO2] = dm; changeGas(sim, c, delta); injected += dm; }
      }
    }
    sim.time += dt;
    sim.steps += 1;
    for (let c = 0; c < sim.N; c += 1) {
      if (sim.kind[c] === SOLID) continue;
      let sum = 0;
      for (let q = 0; q < NS; q += 1) {
        const y = sim.Y[c * NS + q];
        sum += y;
        if (y < lowest) lowest = y;
      }
      if (sum - 1 > excess) excess = sum - 1;
    }
  }
  const found = speciesMass(sim, SPECIES.CO2, inA) - co2Start;
  assert.ok(Math.abs(found - injected) < 1e-4, `expected ${injected} kg CO2, found ${found} kg`);
  assert.ok(Math.abs(speciesMass(sim, SPECIES.O2, inA) - o2Start) < 1e-4, "O2 mass must stay constant");
  assert.ok(Math.abs(speciesMass(sim, NS, inA) - n2Start) < 1e-4, "N2 mass must stay constant");
  assert.equal(speciesMass(sim, SPECIES.CO2, inB), 0);
  assert.ok(excess <= 1e-6 && lowest >= -1e-6, `fractions excess ${excess}, lowest ${lowest}`);
});

test("on: open-room burnerVapour creates no fuel in density or advect and never burns more fuel than injected", () => {
  const sim = createSolver(openRoom(), { contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], burnerVapour: 1, conserveMass: 1 });
  let nonSourceFuel = 0;
  for (let q = 0; q < 100; q += 1) {
    let prev = speciesMass(sim, SPECIES.FUEL);
    for (const [name, fn] of STAGES) {
      fn(sim, 0.1);
      const cur = speciesMass(sim, SPECIES.FUEL);
      if (name === "advect" || name === "density" || name === "density2" || name === "diffuse") nonSourceFuel += cur - prev;
      prev = cur;
    }
    sim.time += 0.1;
    sim.steps += 1;
  }
  assert.ok(Math.abs(nonSourceFuel) < 1e-4, `non-source stages changed fuel mass by ${nonSourceFuel} kg`);
  assert.ok(sim.stats.released <= 10e6 + 1e4, `released ${sim.stats.released} J exceeded 10 MJ burner table`);
});

test("on: 16 kW for 30 s into a sealed adiabatic 8 m^3 box matches 24 kPa within 1 %", () => {
  const cells = [];
  for (const i of [5, 6]) for (const k of [5, 6]) cells.push(i + 12 * (1 + 12 * k));
  const sim = makeBoxSim([12, 12, 12], 0.2, (i, j, k) => (i === 0 || j === 0 || k === 0 || i === 11 || j === 11 || k === 11 ? 1 : 0), {
    wallConvection: 0, emitAbove: 1e9, leakage: [], conserveMass: 1,
  }, { pilot: { cells, power: 16e3, duration: 30 } });
  const maxSpeed = () => Math.max(...sim.u.map(Math.abs), ...sim.v.map(Math.abs), ...sim.w.map(Math.abs));
  while (sim.time < 30 - 1e-9) {
    const end = Math.min(30, (Math.floor(sim.time / 0.1 + 1e-6) + 1) * 0.1);
    const sub = substepsFor(sim.P, 0.2, maxSpeed(), 0.1);
    while (sim.time < end - 1e-9) step(sim, Math.min(0.1 / sub, end - sim.time));
  }
  const rise = (sim.zones.pi[0] - 1) * P_AMBIENT;
  assert.ok(Math.abs(rise / 24000 - 1) < 0.01, `pressure rise ${rise} Pa against 24000 Pa`);
});
