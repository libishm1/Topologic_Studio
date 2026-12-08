/**
 * The corridor switches (2026-12-02): confinementWallFree (no confinement
 * force in a gas cell beside a solid) and wallConvectionFds (FDS's natural
 * convection, h = C |dT|^(1/3), for the walls). Both on by default since
 * 2026-12-06; each changes the run against the other.
 * Run with npm test, or alone: node --test src/core/flamescapes.corridorSwitches.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, INERT, SOLID, STAGES, createSolver, step, walls } from "./flamescapes.js";
import { MATERIAL, MATERIALS, gridFor, occupancy, raysFor, volumeFractions } from "./voxelize.js";

function box(x0, y0, z0, x1, y1, z1) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: MATERIAL.STONE };
}
const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };

/** A 6 x 2.4 x 1.6 m corridor open at its x = 6 end, a 50 kW burner near x = 1. */
function corridor() {
  const [L, H, W, h, t] = [6, 2.4, 1.6, 0.4, 0.4];
  const meshes = [box(-t, -t, -t, L, 0, W + t), box(-t, H, -t, L, H + t, W + t), box(-t, 0, -t, L, H, 0), box(-t, 0, W, L, H, W + t), box(-t, 0, 0, 0, H, W)];
  const grid = gridFor(meshes, { upAxis: "y", cell: h, margin: 1, headroom: 0, maxCells: 1e6 });
  const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) });
  const solid = occupancy(grid, fraction);
  const at = (a, b, c) => Math.floor((a - grid.origin[0]) / h) + grid.nx * (Math.floor((b - grid.origin[1]) / h) + grid.ny * Math.floor((c - grid.origin[2]) / h));
  const burner = { cells: [at(1, 0.2, W / 2)], hrr: [[0, 5e4], [600, 5e4]], radiantFraction: 0, fuel: FUEL };
  return { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner, fuels: { contentsFuel: FUEL, ignitionFuel: FUEL } };
}
function run(options, seconds = 20) {
  const sim = createSolver(corridor(), { contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], ...options });
  while (sim.time < seconds - 1e-9) step(sim, Math.min(sim.P.dt, seconds - sim.time));
  return sim;
}
const same = (a, b) => a.T.every((v, i) => v === b.T[i]) && a.Ts.every((v, i) => v === b.Ts[i]);

test("both on by default (2026-12-06)", () => {
  assert.equal(DEFAULTS.confinementWallFree, 1);
  assert.equal(DEFAULTS.wallConvectionFds, 1);
});

test("off changes nothing; each on changes the run", () => {
  const base = run({ confinementWallFree: 0, wallConvectionFds: 0 }), again = run({ confinementWallFree: 1, wallConvectionFds: 1 });
  assert.ok(same(run({}), again), "the default is both on, number for number");
  assert.ok(!same(base, run({ confinementWallFree: 1, wallConvectionFds: 0 })), "wall-free confinement changes the flow");
  assert.ok(!same(base, run({ confinementWallFree: 0, wallConvectionFds: 1 })), "FDS's wall convection changes the walls' heat");
});

test("FDS's wall convection takes less heat into the walls than the fixed 10 W/(m2 K) here (dT under about 300 K)", () => {
  const wallHeat = (sim) => sim.Ts.reduce((a, T, c) => a + (sim.kind[c] === SOLID ? T - sim.P.ambient : 0), 0);
  const fixed = run({ wallConvectionFds: 0 }), fds = run({ wallConvectionFds: 1 });
  assert.ok(wallHeat(fds) < wallHeat(fixed), `${wallHeat(fds)} against ${wallHeat(fixed)}`);
});

test("hFds gives horizontal faces 1.52 and vertical faces 1.31; explicit wallConvection turns FDS convection off unless also named", () => {
  const conduct = STAGES.find(([name]) => name === "conduct")[1];
  const grid = { nx: 5, ny: 5, nz: 5, h: 0.4, origin: [0, 0, 0], axes: [0, 1, 2], cells: 125 };
  const N = 125;
  const fraction = new Float32Array(N * MATERIALS);
  const solid = new Uint8Array(N);
  const idx = (i, j, k) => i + 5 * (j + 5 * k);
  // Two separated solid cells: sH sits directly above gas gH (horizontal face), sV sits beside gas gV (vertical face).
  const gH = idx(1, 1, 2), sH = idx(1, 2, 2);
  const gV = idx(3, 3, 2), sV = idx(4, 3, 2);
  for (const s of [sH, sV]) { solid[s] = 1; fraction[s * MATERIALS + MATERIAL.STONE] = 1; }
  const scene = { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner: null };
  const sim = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], wallConvectionFds: 1 });
  sim.T[gH] = 400;
  sim.T[gV] = 400;
  conduct(sim, 1);
  // Compare the gas cooling (large compared to float32 ULP): horizontal face (1.52) cools faster than vertical (1.31).
  const dropH = 400 - sim.T[gH], dropV = 400 - sim.T[gV];
  assert.ok(dropH > dropV && Math.abs(dropH / dropV - 1.52 / 1.31) < 0.02, `horizontal/vertical cooling ratio ${(dropH / dropV).toFixed(4)} vs ${(1.52 / 1.31).toFixed(4)}`);

  const fixedOnly = createSolver(scene, { contentsFuel: FUEL, wallConvection: 0 });
  const bothNamed = createSolver(scene, { contentsFuel: FUEL, wallConvection: 0, wallConvectionFds: 1 });
  assert.equal(fixedOnly.P.wallConvectionFds, 0);
  assert.equal(bothNamed.P.wallConvectionFds, 1);
});

test("confinementWallFree suppresses vorticity confinement next to a solid on all six faces", () => {
  const vorticity = STAGES.find(([name]) => name === "vorticity")[1];
  const nx = 7, ny = 7, nz = 7, N = nx * ny * nz;
  const grid = { nx, ny, nz, h: 0.4, origin: [0, 0, 0], axes: [0, 1, 2], cells: N };
  const idx = (i, j, k) => i + nx * (j + ny * k);
  const c = idx(3, 3, 3);
  const uAt = (i, j, k) => i + (nx + 1) * (j + ny * k);
  const vAt = (i, j, k) => i + nx * (j + (ny + 1) * k);
  const wAt = (i, j, k) => i + nx * (j + ny * k);
  // Each single-solid neighbour and the shared face between c and that solid (only cell c can touch that face).
  const cases = [
    ["-x", idx(2, 3, 3), "u", uAt(3, 3, 3)],
    ["+x", idx(4, 3, 3), "u", uAt(4, 3, 3)],
    ["-y", idx(3, 2, 3), "v", vAt(3, 3, 3)],
    ["+y", idx(3, 4, 3), "v", vAt(3, 4, 3)],
    ["-z", idx(3, 3, 2), "w", wAt(3, 3, 3)],
    ["+z", idx(3, 3, 4), "w", wAt(3, 3, 4)],
  ];
  const makeSim = (nb, wallFree) => {
    const fraction = new Float32Array(N * MATERIALS);
    const solid = new Uint8Array(N);
    solid[nb] = 1;
    fraction[nb * MATERIALS + MATERIAL.STONE] = 1;
    const sim = createSolver({ grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner: null }, { contentsFuel: FUEL, leakage: [], confinementWallFree: wallFree });
    for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
      sim.u[uAt(i, j, k)] = j * j + 0.3 * k * k;
      sim.v[vAt(i, j, k)] = k * k + 0.5 * i * i;
      sim.w[wAt(i, j, k)] = i * i + 0.7 * j * j;
    }
    return sim;
  };
  for (const [label, nb, field, face] of cases) {
    const on = makeSim(nb, 1), off = makeSim(nb, 0);
    const before = on[field][face];
    vorticity(on, 0.1);
    vorticity(off, 0.1);
    assert.equal(on[field][face], before, `wallFree on should leave ${label} face unchanged`);
    assert.notEqual(off[field][face], before, `wallFree off should change ${label} face`);
  }
});

test("wallConvectionFds also governs one-dimensional layered walls (walls())", () => {
  const layered = INERT.map((m, idx) => (idx === MATERIAL.STONE ? { ...m, layers: [{ thickness: 0.2, rho: m.rho, c: m.c, k: m.k }] } : m));
  const heatLayered = (wallConvectionFds) => {
    const sim = createSolver(corridor(), { contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], inert: layered, wallLayers: 1, wallConvectionFds });
    assert.ok(sim.wall && sim.wall.cells.length > 0, "layered walls are active");
    for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== SOLID) sim.T[c] = 450;
    walls(sim, 0.5);
    return sim.Ts.reduce((a, T, c) => a + (sim.kind[c] === SOLID ? T - sim.P.ambient : 0), 0);
  };
  const fixed = heatLayered(0), fds = heatLayered(1);
  assert.ok(fds > 0 && fds < fixed, `layered walls with FDS convection (${fds}) should take less heat than fixed 10 (${fixed}) at dT ~ 157 K`);
});

test("1-D corridor under confinementWallFree: slower inflow decays faster and tracks Li et al.'s decay length rho*cp*h_eff*u/h_conv", () => {
  const nx = 34, ny = 3, nz = 3, h = 0.4, N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], cells: N };
  const solid = new Uint8Array(N);
  const fraction = new Float32Array(N * MATERIALS);
  const idx = (i, j, k) => i + nx * (j + ny * k);
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    if (j !== 1 || k !== 1) {
      const c = idx(i, j, k);
      solid[c] = 1;
      fraction[c * MATERIALS + MATERIAL.STONE] = 1;
    }
  }
  const ductScene = { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner: null };
  const hConv = 5.5;
  const runDuct = (uIn) => {
    const sim = createSolver(ductScene, {
      contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [],
      confinementWallFree: 1, wallConvection: hConv, radiation: 0,
    });
    const Ta = sim.P.ambient;
    const uIdx = (i, j, k) => i + (nx + 1) * (j + ny * k);
    for (let s = 0; s < 1000; s += 1) {
      sim.u[uIdx(0, 1, 1)] = uIn;
      sim.u[uIdx(1, 1, 1)] = uIn;
      sim.T[idx(0, 1, 1)] = Ta + 100;
      // Hold walls at ambient to match Li et al. (2024) Eq. 18 assumption.
      for (let c = 0; c < N; c += 1) if (sim.kind[c] === SOLID) sim.Ts[c] = Ta;
      step(sim, 0.05);
    }
    const rise = [];
    const pts = [];
    for (let i = 3; i <= 25; i += 1) {
      const dT = sim.T[idx(i, 1, 1)] - Ta;
      rise.push(dT);
      if (dT > 1) pts.push([i * h, Math.log(dT)]);
    }
    const xm = pts.reduce((a, p) => a + p[0], 0) / pts.length;
    const ym = pts.reduce((a, p) => a + p[1], 0) / pts.length;
    const slope = pts.reduce((a, p) => a + (p[0] - xm) * (p[1] - ym), 0) / pts.reduce((a, p) => a + (p[0] - xm) ** 2, 0);
    const uMid = 0.5 * (sim.u[uIdx(15, 1, 1)] + sim.u[uIdx(16, 1, 1)]);
    const rhoMid = sim.rho[idx(15, 1, 1)];
    // Square 1-cell duct has 4 conducting walls, so hydraulic depth h_eff = h / 4 and alpha = h_conv / c_p.
    const liLength = (rhoMid * 1005 * (h / 4) * uMid) / hConv;
    return { rise, length: -1 / slope, liLength };
  };

  const slow = runDuct(0.4), mid = runDuct(0.8), fast = runDuct(1.6);
  for (let q = 0; q < slow.rise.length; q += 1) {
    assert.ok(slow.rise[q] < mid.rise[q] && mid.rise[q] < fast.rise[q],
      `station ${q}: slow ${slow.rise[q]} < mid ${mid.rise[q]} < fast ${fast.rise[q]}`);
  }
  assert.ok(slow.length < mid.length && mid.length < fast.length,
    `decay lengths should grow with speed: ${slow.length.toFixed(2)}, ${mid.length.toFixed(2)}, ${fast.length.toFixed(2)} m`);
  for (const r of [slow, mid, fast]) {
    assert.ok(Math.abs(r.length - r.liLength) / r.liLength < 0.05,
      `measured decay length ${r.length.toFixed(2)} m against Li et al. ${r.liLength.toFixed(2)} m`);
  }
});
