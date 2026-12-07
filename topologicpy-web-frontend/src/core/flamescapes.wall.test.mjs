/**
 * One-dimensional walls (calibration plan 13.4, item 1): the checks it
 * names, with no measured data. Fixed before the first run: the solver's
 * defaults (wallNodes, wallStretch) and its step, 0.1 s; a 12.7 mm gypsum
 * board (k 0.48, rho 1440, c 840) heated by 10 kW/m^2 on one face against
 * Carslaw and Jaeger's series, read at the heated face, the middle and the
 * back at 30 to 600 s, within 2 % of the heated face's exact rise; a 0.2 m
 * concrete wall (k 1.0, rho 2100, c 880) whose face steps by 500 K against
 * erfc, read at every node down to where erfc falls below 0.01, at 60 to
 * 1200 s, within 0.02 of the step.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, NS, SOLID, createSolver, gasDensity, mixtureCp, step, walls, wallStack, wallStep } from "./flamescapes.js";
import { supported as gpuSupported } from "./flamescapesGpu.js";
import { MATERIALS } from "./voxelize.js";

const TA = DEFAULTS.ambient;
const DT = DEFAULTS.dt;
const GYPSUM = { thickness: 0.0127, k: 0.48, rho: 1440, c: 840 };
const CONCRETE = { thickness: 0.2, k: 1.0, rho: 2100, c: 880 };

/** erfc to a fractional error below 1.2e-7 (Numerical Recipes, erfcc). */
function erfc(x) {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}

/**
 * A slab 0 <= x <= L, insulated at x = 0, a flux q into x = L from t = 0
 * (Carslaw and Jaeger 1959, section 3.3): the rise at x.
 */
function slabRise(x, t, { thickness: L, k, rho, c }, q) {
  const a = k / (rho * c);
  let sum = 0;
  for (let m = 1; m < 400; m += 1) sum += ((-1) ** m / (m * m)) * Math.exp((-a * m * m * Math.PI ** 2 * t) / (L * L)) * Math.cos((m * Math.PI * x) / L);
  return (q * t) / (rho * c * L) + ((q * L) / k) * ((3 * x * x - L * L) / (6 * L * L) - (2 / Math.PI ** 2) * sum);
}

test("13.4 item 1: a gypsum board heated on one face keeps within 2 % of the series solution", () => {
  const s = wallStack([GYPSUM]);
  const T = new Float32Array(s.n).fill(TA);
  const out = [0, 0];
  const q = 1e4;
  let mid = 0;
  for (let i = 0; i < s.n; i += 1) if (Math.abs(s.x[i] - GYPSUM.thickness / 2) < Math.abs(s.x[mid] - GYPSUM.thickness / 2)) mid = i;
  let t = 0, worst = 0;
  for (const until of [30, 60, 120, 300, 600]) {
    // The flux reaches node 0, as a ray reaching the wall's face does (wallEnd); the back is insulated.
    while (t < until - 1e-9) {
      T[0] += (q * DT) / s.C[0];
      wallStep(T, 0, s.n, s.C, 0, s.G, 0, DT, 0, 0, 0, 0, out);
      t += DT;
    }
    const scale = slabRise(GYPSUM.thickness, t, GYPSUM, q);
    for (const i of [0, mid, s.n - 1]) {
      const err = Math.abs(T[i] - TA - slabRise(GYPSUM.thickness - s.x[i], t, GYPSUM, q)) / scale;
      worst = Math.max(worst, err);
      assert.ok(err <= 0.02, `t ${t.toFixed(0)} s, depth ${(s.x[i] * 1000).toFixed(2)} mm: ${(100 * err).toFixed(2)} % of the face's rise`);
    }
  }
  console.log(`gypsum board against the series: worst ${(100 * worst).toFixed(2)} % of the heated face's rise (${s.n} nodes)`);
});

test("13.4 item 1: a concrete face stepped in temperature keeps within 2 % of erfc", () => {
  const s = wallStack([CONCRETE]);
  const T = new Float32Array(s.n).fill(TA);
  const out = [0, 0];
  const step = 500;
  const alpha = CONCRETE.k / (CONCRETE.rho * CONCRETE.c);
  let t = 0, worst = 0, read = 0;
  for (const until of [60, 300, 600, 1200]) {
    // The face held at the step by a coefficient far above any wall's (a Dirichlet face); the back insulated.
    while (t < until - 1e-9) {
      wallStep(T, 0, s.n, s.C, 0, s.G, 0, DT, 1e5, TA + step, 0, 0, out);
      t += DT;
    }
    for (let i = 0; i < s.n; i += 1) {
      const exact = erfc(s.x[i] / (2 * Math.sqrt(alpha * t)));
      const err = Math.abs((T[i] - TA) / step - exact);
      worst = Math.max(worst, err);
      read += 1;
      assert.ok(err <= 0.02, `t ${t.toFixed(0)} s, depth ${(s.x[i] * 1000).toFixed(1)} mm: ${(T[i] - TA) / step} against erfc ${exact}`);
      if (exact < 0.01) break;
    }
  }
  // The back stayed at ambient: the wall was semi-infinite over the test.
  assert.ok(T[s.n - 1] - TA < 0.01 * step, `the back rose ${(T[s.n - 1] - TA).toFixed(2)} K`);
  console.log(`concrete face against erfc: worst ${(100 * worst).toFixed(2)} % of the step over ${read} readings (${s.n} nodes)`);
});

test("13.4 item 1: a wall step gives its gas exactly the heat it loses, at any step", () => {
  const s = wallStack([{ thickness: 0.003, k: 50, rho: 7850, c: 470 }, GYPSUM, { thickness: 0.1, k: 0.04, rho: 30, c: 1000 }], 16);
  const T = new Float64Array(s.n);
  for (let i = 0; i < s.n; i += 1) T[i] = 300 + 10 * i;
  const out = [0, 0];
  for (const dt of [0.01, 0.1, 10]) {
    const before = s.C.reduce((a, c, i) => a + c * T[i], 0);
    wallStep(T, 0, s.n, s.C, 0, s.G, 0, dt, 25, 900, 10, 280, out);
    const after = s.C.reduce((a, c, i) => a + c * T[i], 0);
    assert.ok(Math.abs(after - before + out[0] + out[1]) < 1e-9 * before, `dt ${dt}: ${after - before} against ${-(out[0] + out[1])}`);
    for (const x of T) assert.ok(Number.isFinite(x) && x > 270 && x < 910, `a node at ${x} K`);
  }
  // Every layer has intervals, and the stack's heat is its layers' rho c L.
  assert.ok(Math.abs(s.heat - (0.003 * 7850 * 470 + 0.0127 * 1440 * 840 + 0.1 * 30 * 1000)) < 1e-6 * s.heat);
  assert.ok(Math.abs(s.thickness - 0.1157) < 1e-12);
});

/**
 * A sealed box whose walls are the domain's outermost cells, so all its gas
 * is inside: its walls one cell thick, of a gypsum board (layers) or lumped,
 * no radiation; the lower half of the gas `hot` K above ambient.
 */
function boardBox(options, hot = 300) {
  const nx = 10, ny = 9, nz = 10, h = 0.25;
  const N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * MATERIALS);
  const solid = new Uint8Array(N);
  for (let c = 0; c < N; c += 1) {
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    if (i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1) {
      solid[c] = 1;
      fraction[c * MATERIALS] = 1;
    }
  }
  const board = { name: "gypsum", rho: (GYPSUM.rho * GYPSUM.thickness) / h, c: GYPSUM.c, k: GYPSUM.k, eps: 0.9, layers: [GYPSUM] };
  const fuel = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
  const scene = { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null };
  const sim = createSolver(scene, { contentsFuel: fuel, ignitionFuel: fuel, seed: 1, emitAbove: 1e9, inert: [board, board, board], ...options });
  for (let c = 0; c < N; c += 1) if (sim.kind[c] !== SOLID && Math.floor(c / nx) % ny < ny / 2) sim.T[c] = TA + hot;
  const heat = () => {
    let gas = 0, walls = 0;
    for (let c = 0; c < N; c += 1) {
      if (sim.kind[c] === SOLID) walls += sim.inertC[c] * (sim.Ts[c] - TA);
      else gas += gasDensity(sim.T[c], sim.Y, c * NS) * sim.V * mixtureCp(sim.Y, c * NS) * (sim.T[c] - TA);
    }
    return { gas, walls };
  };
  return { sim, heat };
}

test("13.4 item 1: the walls stage moves heat between the gas and the boards and makes none", () => {
  const { sim } = boardBox({ wallLayers: 1 });
  // The gas's energy as the stage reads it (its density fixed during the stage) and the boards'.
  const energy = () => {
    let e = 0;
    for (let c = 0; c < sim.N; c += 1) e += sim.kind[c] === SOLID ? sim.inertC[c] * sim.Ts[c] : sim.rho[c] * sim.V * mixtureCp(sim.Y, c * NS) * sim.T[c];
    return e;
  };
  let moved = 0, worst = 0;
  for (let s = 0; s < 600; s += 1) {
    const before = energy(), gas = sim.T.slice();
    walls(sim, DT);
    for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== SOLID) moved += sim.rho[c] * sim.V * mixtureCp(sim.Y, c * NS) * (gas[c] - sim.T[c]);
    worst = Math.max(worst, Math.abs(energy() - before));
  }
  assert.ok(moved > 0, "the boards took heat");
  // Float32 fields round each cell's temperature; the stage itself is exact (wallStep).
  assert.ok(worst < 1e-5 * moved, `${worst} J made or lost in a stage, ${moved.toFixed(0)} J moved`);
});

test("13.4 item 1: a sealed box of gypsum boards: its faces heat, and inside first", () => {
  const { sim, heat } = boardBox({ wallLayers: 1 });
  assert.ok(sim.wall && sim.wall.cells.length > 0, "the boards are one-dimensional walls");
  // Every face of the box but its edges and corners: (nx - 2)(ny - 2) cells on each of six faces, and so on.
  assert.equal(sim.wall.cells.length, 2 * (8 * 7 + 8 * 8 + 7 * 8));
  const start = heat();
  while (sim.time < 60 - 1e-9) step(sim, DT);
  const end = heat();
  assert.ok(end.walls > 0.02 * start.gas, `the walls took ${(end.walls / start.gas).toFixed(3)} of it`);
  // Heated from inside only, a board's inner face is hotter than its back (insulated against the domain's side).
  const W = sim.wall;
  let hotter = 0;
  for (let w = 0; w < W.cells.length; w += 1) {
    const axis = W.meta[w] & 3, c = W.cells[w];
    const p = [c % 10, Math.floor(c / 10) % 9, Math.floor(c / 90)][axis];
    const inner = p === 0 ? W.T[w * W.n + W.n - 1] : W.T[w * W.n];
    const back = p === 0 ? W.T[w * W.n] : W.T[w * W.n + W.n - 1];
    if (inner > back) hotter += 1;
  }
  assert.equal(hotter, W.cells.length);
});

test("13.4 item 1: off, or with no material's layers, every wall is lumped as before", () => {
  const off = boardBox({ wallLayers: 0 }).sim;
  assert.equal(off.wall, null);
  const fuel = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
  const grid = { nx: 4, ny: 4, nz: 4, h: 0.25, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: 64 };
  const plain = createSolver({ grid, fraction: new Float32Array(64 * MATERIALS), solid: new Uint8Array(64), contents: { cells: [], masses: [] } }, { contentsFuel: fuel, wallLayers: 1 });
  assert.equal(plain.wall, null);
  // A lumped box and a box of one-dimensional walls, the same boards: the lumped one holds the board's heat per area too.
  const lumped = boardBox({ wallLayers: 0 }).sim, layered = boardBox({ wallLayers: 1 }).sim;
  const c = layered.wall.cells[0];
  assert.ok(Math.abs(lumped.inertC[c] - layered.inertC[c]) < 1e-3 * lumped.inertC[c], `${lumped.inertC[c]} against ${layered.inertC[c]}`);
});

test("13.4 item 1: rays reach a board's face that they cross, not its back", async () => {
  const { fuelsFor } = await import("./fireClasses.js");
  // A board one cell thick at mid-height across the domain, open air above and below, a radiating burner under it.
  const nx = 12, ny = 12, nz = 12, h = 0.25;
  const N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * MATERIALS);
  const solid = new Uint8Array(N);
  const at = (i, j, k) => i + nx * (j + ny * k);
  for (let k = 1; k < nz - 1; k += 1) for (let i = 1; i < nx - 1; i += 1) {
    solid[at(i, 7, k)] = 1;
    fraction[at(i, 7, k) * MATERIALS] = 1;
  }
  const board = { name: "gypsum", rho: (GYPSUM.rho * GYPSUM.thickness) / h, c: GYPSUM.c, k: GYPSUM.k, eps: 0.9, layers: [GYPSUM] };
  const cells = [at(5, 1, 5), at(6, 1, 5), at(5, 1, 6), at(6, 1, 6)];
  const fuel = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
  const scene = { grid, fraction, solid, contents: { cells: [], masses: [] }, burner: { cells, hrr: [[0, 100e3], [1e6, 100e3]], radiantFraction: 0.35, fuel: fuelsFor("A").ignitionFuel } };
  // No convection, so only the rays heat the board.
  const sim = createSolver(scene, { contentsFuel: fuel, ignitionFuel: fuel, seed: 1, wallLayers: 1, wallConvection: 0, inert: [board, board, board] });
  for (let s = 0; s < 20; s += 1) step(sim, DT);
  const W = sim.wall;
  let lower = 0, upper = 0;
  for (let w = 0; w < W.cells.length; w += 1) {
    lower += W.T[w * W.n] - TA;
    upper += W.T[w * W.n + W.n - 1] - TA;
  }
  assert.ok(lower > 1, `the faces towards the burner rose ${lower.toFixed(2)} K in all`);
  assert.ok(upper < 0.1 * lower, `the backs rose ${upper.toFixed(3)} K against ${lower.toFixed(2)} K`);
});

/**
 * Helper for TASK-021 thickWalls tests: a sealed box with identical interior gas
 * cells (6 x 5 x 6 at h = 0.27 m) and either a 1-cell-thick or 2-cell-thick
 * ceiling slab of a 3-layer insulated assembly (gypsum / mineral wool / gypsum).
 */
function slabBox(slabCells, options = {}) {
  const nx = 8, ny = 6 + slabCells, nz = 8, h = 0.27;
  const N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * MATERIALS);
  const solid = new Uint8Array(N);
  const at = (i, j, k) => i + nx * (j + ny * k);
  // Floor at j = 0 (1 cell), walls at i=0,nx-1 and k=0,nz-1 (1 cell), ceiling at j >= 6 (1 or 2 cells).
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    const isWall = i === 0 || i === nx - 1 || k === 0 || k === nz - 1;
    const isFloor = j === 0;
    const isCeil = j >= 6;
    if (isWall || isFloor || isCeil) {
      const c = at(i, j, k);
      solid[c] = 1;
      fraction[c * MATERIALS + (isCeil ? 0 : 1)] = 1;
    }
  }
  const layers = [
    { thickness: 0.0125, rho: 790, c: 900, k: 0.16 },
    { thickness: 0.1, rho: 130, c: 900, k: 0.036 },
    { thickness: 0.0125, rho: 790, c: 900, k: 0.16 },
  ];
  const ceilMat = { name: "lightstud", rho: 262, c: 900, k: 0.16, eps: 0.9, layers };
  const wallMat = { name: "concrete", rho: 2280, c: 1040, k: 1.8, eps: 0.9, layers: [{ thickness: 0.25, rho: 2280, c: 1040, k: 1.8 }] };
  const fuel = { heatOfCombustion: 18e6, yields: { co2: 1.4, co: 0.01, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
  const burnerCells = [at(3, 1, 3), at(4, 1, 3), at(3, 1, 4), at(4, 1, 4)];
  const scene = {
    grid, fraction, solid,
    contents: { cells: [], masses: [] },
    ignition: null, pilot: null,
    burner: options.withBurner ? { cells: burnerCells, hrr: [[0, 30e3], [1e6, 30e3]], radiantFraction: 0.2, fuel } : null,
  };
  const { withBurner, ...solverOpts } = options;
  const sim = createSolver(scene, {
    contentsFuel: fuel, ignitionFuel: fuel, seed: 1, leakage: [],
    inert: [ceilMat, wallMat, wallMat],
    ...solverOpts,
  });
  return { sim, grid, at };
}

test("TASK-021 thickWalls: two-cell-thick ceiling matches one-cell-thick ceiling wall heat within 2 % over 300 s", () => {
  const runSlab = (slabCells, opts) => {
    const { sim, grid, at } = slabBox(slabCells, { emitAbove: 1e9, ...opts });
    const { nx, nz } = grid;
    // Run 300 s keeping interior gas warm with a steady convective heat source (hold bottom row at TA + 250 K via burner).
    while (sim.time < 300 - 1e-9) step(sim, DT);
    let ceilHeat = 0, backHeat = 0, ceil1D = 0;
    for (let k = 1; k < nz - 1; k += 1) for (let i = 1; i < nx - 1; i += 1) {
      const c0 = at(i, 6, k);
      ceilHeat += sim.inertC[c0] * (sim.Ts[c0] - TA);
      if (sim.wall && sim.wall.index[c0] >= 0) ceil1D += 1;
      if (slabCells === 2) {
        const c1 = at(i, 7, k);
        backHeat += sim.inertC[c1] * (sim.Ts[c1] - TA);
      }
    }
    return { ceilHeat, backHeat, ceil1D };
  };
  const oneCell = runSlab(1, { withBurner: true, thickWalls: 0 });
  const twoCellOn = runSlab(2, { withBurner: true, thickWalls: 1 });
  const twoCellOff = runSlab(2, { withBurner: true, thickWalls: 0 });
  assert.equal(oneCell.ceil1D, 36);
  assert.equal(twoCellOn.ceil1D, 36);
  assert.equal(twoCellOff.ceil1D, 0, "with thickWalls off, two-cell-thick ceiling bypasses 1-D walls");
  assert.ok(Math.abs(twoCellOn.backHeat) < 1e-4 * oneCell.ceilHeat, `backing ceiling row stayed near ambient (${twoCellOn.backHeat.toFixed(2)} J vs ${oneCell.ceilHeat.toFixed(0)} J)`);
  const relDiff = Math.abs(twoCellOn.ceilHeat - oneCell.ceilHeat) / oneCell.ceilHeat;
  console.log(`thickWalls 300 s ceiling heat: 1-cell ${oneCell.ceilHeat.toFixed(0)} J, 2-cell on ${twoCellOn.ceilHeat.toFixed(0)} J (${(100 * relDiff).toFixed(3)} %), 2-cell off (lumped) ${twoCellOff.ceilHeat.toFixed(0)} J`);
  assert.ok(relDiff <= 0.02, `two-cell thickWalls ceiling heat ${twoCellOn.ceilHeat.toFixed(0)} J vs one-cell ${oneCell.ceilHeat.toFixed(0)} J (${(100 * relDiff).toFixed(2)} %)`);
});

test("TASK-021 thickWalls: switch off gives bit-identical output, and GPU supported() refuses thickWalls", () => {
  const a = slabBox(2, { withBurner: true }).sim;
  const b = slabBox(2, { withBurner: true, thickWalls: 0 }).sim;
  for (let s = 0; s < 50; s += 1) { step(a, DT); step(b, DT); }
  assert.deepEqual(a.T, b.T);
  assert.deepEqual(a.Ts, b.Ts);
  assert.deepEqual(a.wall.T, b.wall.T);
  assert.equal(a.stats.released, b.stats.released);

  // GPU supported() must accept the scene with thickWalls=0 (no validation burner) and refuse thickWalls=1.
  const gpuOff = slabBox(2, { thickWalls: 0 }).sim;
  const gpuOn = slabBox(2, { thickWalls: 1 }).sim;
  assert.equal(gpuSupported(gpuOff), true);
  assert.equal(gpuSupported(gpuOn), false);
});

test("TASK-021 thickWalls: energy closes with conserveMass=1 and multi-gas-face tie-breaking is deterministic", () => {
  // 2-cell-thick ceiling and walls in a sealed box with burner and conserveMass=1.
  const { sim } = slabBox(2, { withBurner: true, thickWalls: 1, conserveMass: 1, pressureZones: 0 });
  for (let s = 0; s < 300; s += 1) step(sim, DT);
  let gas = 0, wallE = 0;
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === SOLID) wallE += sim.inertC[c] * (sim.Ts[c] - TA);
    else gas += sim.rho[c] * sim.V * mixtureCp(sim.Y, c * NS) * (sim.T[c] - TA);
  }
  const released = sim.stats.released;
  assert.ok(released > 5e5, `expected substantial heat released, got ${released}`);
  const relErr = Math.abs(gas + wallE - released) / released;
  assert.ok(relErr < 1e-3, `energy budget residual ${(100 * relErr).toFixed(4)} % (gas ${gas.toFixed(0)} + walls ${wallE.toFixed(0)} vs released ${released.toFixed(0)})`);

  // Deterministic tie-breaking: interior corner of a 2-cell-thick L-block (gas on +x and +y, solid on -x and -y,
  // equal solid support along z) chooses axis 0 (x) by axis order with exposed layer at +x (reversed stack).
  const nx = 6, ny = 6, nz = 6, h = 0.27, N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const solid = new Uint8Array(N), fraction = new Float32Array(N * MATERIALS);
  const at = (i, j, k) => i + nx * (j + ny * k);
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < 2; j += 1) for (let i = 0; i < 2; i += 1) {
    const c = at(i, j, k);
    solid[c] = 1;
    fraction[c * MATERIALS] = 1;
  }
  const mat = { name: "gypsum", rho: 262, c: 900, k: 0.16, eps: 0.9, layers: [GYPSUM, CONCRETE] };
  const fuel = { heatOfCombustion: 18e6, yields: { co2: 1.4, co: 0.01, soot: 0.015 }, embers: false };
  const cornerSim = createSolver({ grid, fraction, solid, contents: { cells: [], masses: [] } }, { contentsFuel: fuel, ignitionFuel: fuel, inert: [mat, mat, mat], thickWalls: 1 });
  const cCorner = at(1, 1, 3);
  const w = cornerSim.wall.index[cCorner];
  assert.ok(w >= 0, "corner cell of 2x2 thick block should get a 1-D profile");
  assert.equal(cornerSim.wall.meta[w] & 3, 0, "equal transverse support ties break by axis order (x=0 before y=1)");
  assert.equal((cornerSim.wall.meta[w] >> 2) & 1, 1, "gas on +x puts exposed layer[0] at node n-1 (reversed stack)");
});

test("TASK-021b thickWalls: asymmetric two-layer wall puts layers[0] on indoor faces and layers[last] on outdoor faces", () => {
  // Asymmetric assembly: thin insulating interior lining (12.5 mm gypsum) + thick conductive outer concrete (200 mm).
  // Node capacity at the gypsum end is much smaller than at the concrete end, and the gypsum face heats much faster.
  const asymLayers = [GYPSUM, CONCRETE];
  const asymMat = { name: "asym", rho: 2100, c: 1000, k: 0.16, eps: 0.9, layers: asymLayers };
  const fuel = { heatOfCombustion: 18e6, yields: { co2: 1.4, co: 0.01, soot: 0.015 }, embers: false };

  // 1) Roofed two-room building with 2-cell-thick exterior walls, 2-cell-thick roof, 2-cell-thick interior partition,
  //    surrounded by a 1-cell outdoor margin on all sides and above the roof.
  const [nx, ny, nz, h] = [14, 7, 10, 0.27];
  const N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const solid = new Uint8Array(N), fraction = new Float32Array(N * MATERIALS);
  const at = (i, j, k) => i + nx * (j + ny * k);
  const setSolid = (i, j, k) => {
    const c = at(i, j, k);
    solid[c] = 1;
    fraction[c * MATERIALS] = 1;
  };
  for (let k = 1; k <= 8; k += 1) {
    for (let i = 1; i <= 12; i += 1) {
      setSolid(i, 0, k); // ground floor
      setSolid(i, 4, k); // inner roof row
      setSolid(i, 5, k); // outer roof row (j=6 is outdoor sky)
      for (let j = 1; j <= 3; j += 1) {
        const outerWall = i <= 2 || i >= 11 || k <= 2 || k >= 7;
        const partition = i === 6 || i === 7; // 2-cell-thick partition between Room A (i=3..5) and Room B (i=8..10)
        if (outerWall || partition) setSolid(i, j, k);
      }
    }
  }
  const sim = createSolver({ grid, fraction, solid, contents: { cells: [], masses: [] } }, {
    contentsFuel: fuel, ignitionFuel: fuel, inert: [asymMat, asymMat, asymMat],
    thickWalls: 1, wallConvection: 15, emitAbove: 1e9,
  });
  const W = sim.wall;
  const n = W.n;
  const faceCap = (c, gasIsHi) => {
    const w = W.index[c];
    assert.ok(w >= 0, `cell ${c} should be in sim.wall`);
    const s = W.meta[w] >> 2;
    return W.C[s * n + (gasIsHi ? n - 1 : 0)];
  };
  const gypEndCap = W.C[0]; // forward stack node 0 = GYPSUM end
  const concEndCap = W.C[n - 1]; // forward stack node n-1 = CONCRETE end
  assert.ok(concEndCap > gypEndCap && W.G[n - 2] > 2 * W.G[0], `expected distinct ends: C0=${gypEndCap}, Cn=${concEndCap}, G0=${W.G[0]}, Gn=${W.G[n - 2]}`);

  // Left exterior wall (i=1 outer facing -x outdoor, i=2 inner facing +x Room A)
  assert.equal(faceCap(at(2, 2, 5), true), gypEndCap, "left inner wall faces room with gypsum (layers[0])");
  assert.equal(faceCap(at(1, 2, 5), false), concEndCap, "left outer wall faces outdoors with concrete (layers[last])");
  // Right exterior wall (i=11 inner facing -x Room B, i=12 outer facing +x outdoor)
  assert.equal(faceCap(at(11, 2, 5), false), gypEndCap, "right inner wall faces room with gypsum (layers[0])");
  assert.equal(faceCap(at(12, 2, 5), true), concEndCap, "right outer wall faces outdoors with concrete (layers[last])");
  // Roof slab (j=4 inner ceiling facing -y room, j=5 outer roof top facing +y sky)
  assert.equal(faceCap(at(4, 4, 5), false), gypEndCap, "interior ceiling faces room with gypsum (layers[0])");
  assert.equal(faceCap(at(4, 5, 5), true), concEndCap, "exterior roof top faces outdoors with concrete (layers[last])");
  // Interior 2-cell partition wall (i=6 faces -x Room A, i=7 faces +x Room B): BOTH faces are indoor -> gypsum!
  assert.equal(faceCap(at(6, 2, 5), false), gypEndCap, "interior partition left face gets gypsum (layers[0])");
  assert.equal(faceCap(at(7, 2, 5), true), gypEndCap, "interior partition right face gets gypsum (layers[0])");

  // Physical check: heating gas beside left inner wall (gypsum) vs left outer wall (concrete) by +300 K for 60 steps (30 s)
  // heats the thin insulating gypsum surface far faster than the massive concrete exterior surface.
  sim.T[at(3, 2, 5)] = TA + 300;
  sim.T[at(0, 2, 5)] = TA + 300;
  for (let k = 0; k < 60; k += 1) {
    walls(sim, 0.5);
    sim.T[at(3, 2, 5)] = TA + 300;
    sim.T[at(0, 2, 5)] = TA + 300;
  }
  const wIn = W.index[at(2, 2, 5)], wOut = W.index[at(1, 2, 5)];
  const dTIn = W.T[wIn * n + (n - 1)] - TA; // inner gypsum face (+x end)
  const dTOut = W.T[wOut * n] - TA; // outer concrete face (-x end)
  console.log(`TASK-021b asym wall 30 s face rise: indoor gypsum +${dTIn.toFixed(1)} K vs outdoor concrete +${dTOut.toFixed(1)} K`);
  assert.ok(dTIn > 1.4 * dTOut, `expected inner gypsum rise (${dTIn.toFixed(1)} K) > 1.4x outer concrete rise (${dTOut.toFixed(1)} K)`);

  // 2) Unroofed standalone 2-cell-thick asymmetric wall (no covered gas cell): falls back to domain-centre rule.
  const uSolid = new Uint8Array(8 * 4 * 4), uFrac = new Float32Array(8 * 4 * 4 * MATERIALS);
  const uGrid = { nx: 8, ny: 4, nz: 4, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: 8 * 4 * 4 };
  const uAt = (i, j, k) => i + 8 * (j + 4 * k);
  // Wall at i=1,2 (lower half of nx=8): i=2 faces +x (toward domain centre = indoor), i=1 faces -x (away = outdoor).
  for (let k = 0; k < 4; k += 1) for (let j = 0; j < 4; j += 1) for (const i of [1, 2]) {
    const c = uAt(i, j, k);
    uSolid[c] = 1;
    uFrac[c * MATERIALS] = 1;
  }
  const uSim = createSolver({ grid: uGrid, fraction: uFrac, solid: uSolid, contents: { cells: [], masses: [] } }, {
    contentsFuel: fuel, ignitionFuel: fuel, inert: [asymMat, asymMat, asymMat], thickWalls: 1,
  });
  const uW = uSim.wall;
  const uInCap = uW.C[(uW.meta[uW.index[uAt(2, 2, 2)]] >> 2) * uW.n + (uW.n - 1)];
  const uOutCap = uW.C[(uW.meta[uW.index[uAt(1, 2, 2)]] >> 2) * uW.n];
  assert.equal(uInCap, gypEndCap, "unroofed fallback: face toward domain centre gets gypsum (layers[0])");
  assert.equal(uOutCap, concEndCap, "unroofed fallback: face away from domain centre gets concrete (layers[last])");
});
