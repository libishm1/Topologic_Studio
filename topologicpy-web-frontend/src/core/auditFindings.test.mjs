/**
 * Failing regression tests for all 20 PlumeGraph solver audit findings
 * (F-01 through F-20: 19 confirmed, 1 likely; baseline commit 4659d73).
 * Each test reproduces one defect and is marked `todo` so the core test
 * suite stays green until the corresponding fix lands.
 *
 * Run alone: node --test src/core/auditFindings.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import {
  DEFAULTS,
  METHANE,
  MOLAR,
  NS,
  SIGMA,
  SOLID,
  SPECIES,
  STAGES,
  chemistryStage,
  conductionStage,
  createSolver,
  deposition,
  ducts,
  exchange,
  gasDensity,
  mixtureCp,
  moleChange,
  radiationStage,
  solidCapacity,
  step,
  stoichiometry,
  thermophoreticVelocity,
  zoneState,
} from "./flamescapes.js";
import { supported } from "./flamescapesGpu.js";
import {
  DEP_CLAMP,
  DEP_JOULE,
  FUEL_VEC4,
  PARAMS,
  PARAM_BYTES,
  PARAM_SCALARS,
  buildShader,
} from "./flamescapesGpu/kernels.js";
import { gasTablesFrom } from "./gasRadiation.js";
import { fuelsFor } from "./fireClasses.js";
import { createSuppression, sprinklerSetup } from "./suppression.js";
import { MATERIALS } from "./voxelize.js";

const WOOD = {
  heatOfCombustion: 17.5e6,
  yields: { co2: 1.27, co: 0.004, soot: 0.015 },
  embers: false,
  ignitionTemperature: 300,
};

const GAS_TABLES_PATH = fileURLToPath(
  new URL("../../public/gas-radiation/gas-radiation-tables.f32", import.meta.url),
);
const METHODS_DIALOG_PATH = fileURLToPath(
  new URL("../ui/MethodsDialog.jsx", import.meta.url),
);

const cellAt = (nx, ny) => (i, j, k) => i + nx * (j + ny * k);

const stageFn = (name) => {
  const pair = STAGES.find(([n]) => n === name);
  assert.ok(pair, `missing stage ${name}`);
  return pair[1];
};

function makeGridScene({
  nx = 3,
  ny = 3,
  nz = 3,
  h = 0.5,
  solidOf = () => 0,
  contents = { cells: [], masses: [] },
  ignition = null,
  pilot = null,
  burner = null,
  ductsSpec = null,
  fans = null,
} = {}) {
  const N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * MATERIALS);
  const solid = new Uint8Array(N);
  const at = cellAt(nx, ny);
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        const slot = solidOf(i, j, k);
        if (!slot) continue;
        const c = at(i, j, k);
        solid[c] = 1;
        fraction[c * MATERIALS + (slot - 1)] = 1;
      }
    }
  }
  const scene = {
    grid,
    fraction,
    solid,
    contents,
    ignition,
    pilot,
    ...(burner ? { burner } : {}),
    ...(ductsSpec ? { ducts: ductsSpec } : {}),
    ...(fans ? { fans } : {}),
  };
  return { scene, at };
}

test(
  "F-01: WebGPU must either reject burnerVapour=1 or implement 3rd fuel row and vapour burner shader",
  { todo: "REPORT-044 F-01: live default burnerVapour=1 silently ignored on WebGPU (TASK-054)" },
  () => {
  const at = cellAt(3, 3);
  const { scene } = makeGridScene({
    nx: 3,
    ny: 3,
    nz: 3,
    h: 0.4,
    burner: {
      cells: [at(1, 0, 1)],
      hrr: [
        [0, 1e5],
        [60, 1e5],
      ],
      radiantFraction: 0,
      design: true,
      fuel: WOOD,
    },
  });
  const sim = createSolver(scene, {
    contentsFuel: WOOD,
    ignitionFuel: WOOD,
    burnerVapour: 1,
    leakage: [],
  });
  assert.equal(sim.fuels.length, 3, "burnerVapour=1 appends burner fuel at index 2");
  assert.equal(sim.burner.vapourKind, 2, "burner vapour uses fuel index 2");

  if (!supported(sim)) return;

  const gpuFuelRows = (PARAM_BYTES - PARAM_SCALARS * 4) / (FUEL_VEC4 * 16);
  const hasVapourParam = PARAMS.some(([name]) => /vapour|vapor/i.test(name));
  const wgsl = buildShader();
  const burnerMatch = wgsl.match(/fn\s+burner\s*\(\)\s*\{[\s\S]*?\n\}/);
  const kernelHandlesVapour = Boolean(burnerMatch && /vapour|vapor|SPECIES_FUEL|fuelVapour/i.test(burnerMatch[0]));

  assert.ok(
    gpuFuelRows >= sim.fuels.length && hasVapourParam && kernelHandlesVapour,
    `supported(sim) returned true for burnerVapour=1, but WebGPU packs only ${gpuFuelRows} fuel rows (needs ${sim.fuels.length}), hasVapourParam=${hasVapourParam}, kernelHandlesVapour=${kernelHandlesVapour}`,
  );
});

test(
  "F-02: WebGPU supported(sim) rejects CPU-only options (les, vapourMixing, confinementStable, fluxLimiter, ducts>8, radiating design burner)",
  { todo: "REPORT-044 F-02: six CPU-only configurations falsely pass supported(sim)" },
  () => {
  const at = cellAt(3, 3);
  const { scene: plain } = makeGridScene({ nx: 3, ny: 3, nz: 3, h: 0.4 });
  const { scene: ductScene } = makeGridScene({
    nx: 3,
    ny: 3,
    nz: 3,
    h: 0.4,
    ductsSpec: { systems: 9, cells: [at(1, 1, 1)], sys: [0], rate: [0.1] },
  });
  const { scene: radDesignScene } = makeGridScene({
    nx: 3,
    ny: 3,
    nz: 3,
    h: 0.4,
    burner: {
      cells: [at(1, 0, 1)],
      hrr: [
        [0, 5e4],
        [60, 5e4],
      ],
      design: true,
      radiantFraction: 0.3,
      rays: 8,
      fuel: WOOD,
    },
  });

  const cases = [
    ["les=1", createSolver(plain, { contentsFuel: WOOD, ignitionFuel: WOOD, les: 1 })],
    ["vapourMixing=1", createSolver(plain, { contentsFuel: WOOD, ignitionFuel: WOOD, vapourMixing: 1 })],
    ["confinementStable=1", createSolver(plain, { contentsFuel: WOOD, ignitionFuel: WOOD, confinementStable: 1 })],
    ["fluxLimiter=1", createSolver(plain, { contentsFuel: WOOD, ignitionFuel: WOOD, fluxLimiter: 1 })],
    ["ducts.systems=9", createSolver(ductScene, { contentsFuel: WOOD, ignitionFuel: WOOD })],
    [
      "radiating design burner (flameRadiantOnce=0)",
      createSolver(radDesignScene, { contentsFuel: WOOD, ignitionFuel: WOOD, flameRadiantOnce: 0 }),
    ],
  ];

  const bad = cases.filter(([, sim]) => supported(sim)).map(([label]) => label);
  assert.deepEqual(bad, [], `supported(sim) falsely accepted CPU-only configurations: ${bad.join(", ")}`);
});

test(
  "F-03: les=1 with twoStepCO=0 and vapourRadiant=0 keeps burner.lateRadiant finite and radiates burner heat",
  { todo: "REPORT-044 F-03: les=1 without twoStepCO sets burner.lateRadiant=NaN" },
  () => {
  const at = cellAt(4, 4);
  const { scene } = makeGridScene({
    nx: 4,
    ny: 4,
    nz: 4,
    h: 0.4,
    burner: {
      cells: [at(2, 0, 2)],
      hrr: [
        [0, 1e5],
        [60, 1e5],
      ],
      radiantFraction: 0.3,
      rays: 8,
      fuel: METHANE,
    },
  });
  const sim = createSolver(scene, {
    contentsFuel: WOOD,
    ignitionFuel: WOOD,
    les: 1,
    twoStepCO: 0,
    vapourRadiant: 0,
    rays: 8,
    leakage: [],
  });
  for (let i = 0; i < 6; i += 1) step(sim, 0.05);

  assert.ok(
    Number.isFinite(sim.burner.lateRadiant),
    `burner.lateRadiant became ${sim.burner.lateRadiant}`,
  );
  assert.ok(
    Number.isFinite(sim.burner.lateRadiated),
    `burner.lateRadiated became ${sim.burner.lateRadiated}`,
  );
  assert.ok(
    sim.stats.radiated > 0,
    `expected positive burner radiation under les=1, got stats.radiated=${sim.stats.radiated} (released=${sim.stats.released})`,
  );
});

test(
  "F-04: LES extinction reads fuel Tc rather than missing criticalFlameTemperature property",
  { todo: "REPORT-044 F-04: lesLimits lookup reads missing criticalFlameTemperature instead of Tc" },
  () => {
  const highTcFuel = {
    ...WOOD,
    flameLimit: { criticalFlameTemperature: 2200 },
  };
  const at = cellAt(3, 3);
  const { scene } = makeGridScene({ nx: 3, ny: 3, nz: 3, h: 0.4 });
  const sim = createSolver(scene, {
    contentsFuel: highTcFuel,
    ignitionFuel: highTcFuel,
    les: 1,
    leakage: [],
  });
  const c = at(1, 1, 1);
  // T = 500 K (< FREE_BURN_TEMPERATURE 873.15 K), Y_F = 0.05, Y_O2 = 0.14 gives
  // adiabatic flame temperature ~2070 K: above the 1427 C fallback (1700.15 K)
  // but strictly below the fuel's 2200 C Tc (2473.15 K).
  sim.T[c] = 500;
  sim.Y[c * NS + SPECIES.FUEL] = 0.05;
  sim.Y[c * NS + SPECIES.O2] = 0.14;
  sim.rho[c] = gasDensity(sim.T[c], sim.Y, c * NS);

  chemistryStage(sim, 0.05);
  assert.equal(
    sim.stats.released,
    0,
    `expected LES extinction to quench mixture below fuel Tc=2473.15 K, but released ${sim.stats.released.toFixed(1)} J`,
  );
});

test(
  "F-05: spray() wetting does not wrap past j=0 onto ceiling fuel of adjacent Z-slice (i, ny-1, k-1)",
  { todo: "REPORT-044 F-05: spray() column loop wraps past j=0 onto adjacent Z-slice ceiling" },
  () => {
  const at = cellAt(3, 3);
  const target = at(1, 2, 0);
  const { scene } = makeGridScene({
    nx: 3,
    ny: 3,
    nz: 3,
    h: 0.5,
    contents: { cells: [target], masses: [2.0] },
  });
  const sim = createSolver(scene, {
    contentsFuel: WOOD,
    ignitionFuel: WOOD,
    leakage: [],
  });
  const setup = sprinklerSetup(scene, [{ position: [0.75, 1.25, 0.75], rti: 50, C: 0.4, rating: 68, flow: 1.0 }], {
    footprintRadius: 0.1,
  });
  const sup = createSuppression(setup, { mode: "wetting" });
  sup.open[0] = 1;
  sup.columns = [{ top: at(1, 2, 1), count: 3, flux: 1.0 }];
  sim.suppression = sup;

  const wetBefore = sim.moisture[target];
  stageFn("spray")(sim, 0.05);

  assert.equal(
    sim.moisture[target],
    wetBefore,
    `spray in column (1,1) wrapped past j=0 and wetted ceiling fuel at (1,2,0): moisture ${wetBefore} -> ${sim.moisture[target]}`,
  );
  assert.equal(sup.stats.wetted, 0, `expected 0 wetted fuel in empty column (1,1), got ${sup.stats.wetted}`);
});

test(
  "F-06: deposition() uses wallConvectionFds hFds(dT, horizontal) when wallConvectionFds=1 instead of fixed wallConvection=10",
  { todo: "REPORT-044 F-06: deposition() hardcodes wallConvection=10 and ignores wallConvectionFds=1" },
  () => {
  // 2x1x1 grid: solid vertical wall at (0,0,0), hot smoky gas at (1,0,0) with dT = 20 K.
  const at = cellAt(2, 1);
  const { scene } = makeGridScene({
    nx: 2,
    ny: 1,
    nz: 1,
    h: 0.4,
    solidOf: (i) => (i === 0 ? 1 : 0),
  });
  const sim = createSolver(scene, {
    contentsFuel: WOOD,
    ignitionFuel: WOOD,
    wallConvectionFds: 1,
    wallConvection: 10,
    sootDeposition: 1,
    leakage: [],
  });
  const gCell = at(1, 0, 0);
  const wCell = at(0, 0, 0);
  sim.Ts[wCell] = 300;
  sim.T[gCell] = 320;
  sim.Y[gCell * NS + SPECIES.SOOT] = 0.01;
  sim.rho[gCell] = gasDensity(sim.T[gCell], sim.Y, gCell * NS);

  const dt = 0.1;
  const hFdsVertical = 1.31 * Math.pow(20, 1 / 3);
  const cpGas = mixtureCp(sim.Y, gCell * NS);
  const vExpected = thermophoreticVelocity(320, 300, sim.rho[gCell], cpGas, hFdsVertical, sim.P);
  const sootStart = sim.rho[gCell] * sim.V * sim.Y[gCell * NS + SPECIES.SOOT];
  const expectedDep = sootStart * (1 - Math.exp(-(vExpected * dt) / sim.grid.h));

  deposition(sim, dt);
  const actualDep = sim.stats.sootDeposited;
  const ratio = actualDep / expectedDep;

  assert.ok(
    Math.abs(ratio - 1) < 0.05,
    `vertical wall thermophoresis used fixed h=10 instead of hFds=${hFdsVertical.toFixed(3)}: actual/expected=${ratio.toFixed(3)}`,
  );
});

test(
  "F-07: solid skin-refill ordering in chemistry() conserves oxidation reaction heat",
  { todo: "REPORT-044 F-07: solid skin-refill ordering drops C_fresh/C_skin fraction of reaction heat" },
  () => {
  const at = cellAt(3, 3);
  const c = at(1, 1, 1);
  const { scene } = makeGridScene({
    nx: 3,
    ny: 3,
    nz: 3,
    h: 0.5,
    contents: { cells: [c], masses: [5.0] },
  });
  const sim = createSolver(scene, {
    contentsFuel: WOOD,
    ignitionFuel: WOOD,
    pyrolysisA: 0,
    gasA: 0,
    leakage: [],
  });
  sim.Ts[c] = 1200;
  sim.area[c] = 1.0;
  sim.moisture[c] = 0;

  const Ta = sim.P.ambient;
  const Cskin = solidCapacity(sim, c);
  const E0 = Cskin * (sim.Ts[c] - Ta);
  const massBefore = sim.fuelMass[c];

  chemistryStage(sim, 0.2);

  const dOx = massBefore - sim.fuelMass[c];
  const f = dOx / (sim.P.skinDensity * sim.area[c]);
  const Qrel = sim.stats.released;
  const E1 = solidCapacity(sim, c) * (sim.Ts[c] - Ta);
  const target = E0 * (1 - f) + Qrel;
  const relErr = Math.abs(E1 - target) / Qrel;

  assert.ok(dOx > 0 && Qrel > 0, "solid oxidation ran");
  assert.ok(
    relErr < 1e-4,
    `skin-refill ordering dropped ${(relErr * 100).toFixed(3)}% of oxidation heat (E1=${E1.toFixed(1)} J vs target=${target.toFixed(1)} J, f=${(f * 100).toFixed(3)}%)`,
  );
});

test(
  "F-08: balanced mechanical fans in a sealed zone update Z.mass and conserve net supplied mass",
  { todo: "REPORT-044 F-08: balanced fans in sealed zones do not update Z.mass" },
  () => {
  const at = cellAt(4, 3);
  for (const conserveMass of [0, 1]) {
    const { scene } = makeGridScene({
      nx: 4,
      ny: 3,
      nz: 3,
      h: 0.5,
      solidOf: (i, j, k) => (i === 0 || i === 3 || j === 0 || j === 2 || k === 0 || k === 2 ? 1 : 0),
      fans: [
        { flow: 0.05, start: 0, faces: [{ cell: at(1, 1, 1), axis: 0, sign: -1 }] },
        { flow: -0.05, start: 0, faces: [{ cell: at(2, 1, 1), axis: 0, sign: 1 }] },
      ],
    });
    const sim = createSolver(scene, {
      contentsFuel: WOOD,
      ignitionFuel: WOOD,
      conserveMass,
      pressureZones: 1,
      leakage: [],
      wallConvection: 0,
      wallConvectionFds: 0,
      emitAbove: 1e9,
      rays: 0,
    });
    for (const c of [at(1, 1, 1), at(2, 1, 1)]) {
      sim.T[c] = 600;
      sim.rho[c] = gasDensity(sim.T[c], sim.Y, c * NS);
    }
    zoneState(sim);

    const totalGasMass = () =>
      (sim.rho[at(1, 1, 1)] + sim.rho[at(2, 1, 1)]) * sim.V;
    const mStart = totalGasMass();

    step(sim, 0.05);
    step(sim, 0.05);

    const mEnd = totalGasMass();
    const expectedMass = mStart - sim.stats.fanMassOut;
    const zMass = sim.zones.mass[0];

    assert.ok(
      Math.abs(mEnd - expectedMass) < 1e-6,
      `conserveMass=${conserveMass}: gas mass ${mEnd.toFixed(6)} kg != expected ${expectedMass.toFixed(6)} kg (fanMassOut=${sim.stats.fanMassOut.toFixed(6)})`,
    );
    assert.ok(
      Math.abs(zMass - mEnd) < 1e-6,
      `conserveMass=${conserveMass}: stale Z.mass ${zMass.toFixed(6)} kg != true gas mass ${mEnd.toFixed(6)} kg`,
    );
  }
});

test(
  "F-09: radiation insulates below-ground j<0 face and exchanges with touching POROUS fuel",
  { todo: "REPORT-044 F-09: radiation treats j<0 as open and excludes POROUS neighbors" },
  () => {
  const at = cellAt(3, 3);
  // Part A: floor slab at j=0 surrounded horizontally by solids must emit from its top face only.
  const { scene: floorScene } = makeGridScene({
    nx: 3,
    ny: 3,
    nz: 3,
    h: 0.4,
    solidOf: (_i, j) => (j === 0 ? 1 : 0),
  });
  const simA = createSolver(floorScene, {
    contentsFuel: WOOD,
    ignitionFuel: WOOD,
    rays: 16,
    emitAbove: 400,
    leakage: [],
  });
  const fCell = at(1, 0, 1);
  simA.Ts[fCell] = 800;
  const Cfloor = solidCapacity(simA, fCell);
  const dt = 0.05;
  radiationStage(simA, dt);
  const dE = Cfloor * (800 - simA.Ts[fCell]);
  const oneFace = simA.eps[fCell] * SIGMA * (800 ** 4 - simA.P.ambient ** 4) * (simA.grid.h ** 2) * dt;
  assert.ok(
    dE / oneFace <= 1.05,
    `j=0 floor slab emitted ${(dE / oneFace).toFixed(3)}x single-face Stefan-Boltzmann (radiating downward into j<0)`,
  );

  // Part B: 800 K solid slab directly beneath 300 K porous fuel (sides solid) must radiate to fuel.
  const fuel = at(1, 2, 1);
  const { scene: slabScene } = makeGridScene({
    nx: 3,
    ny: 3,
    nz: 3,
    h: 0.4,
    solidOf: (i, j, k) => (j <= 1 || i === 0 || i === 2 || k === 0 || k === 2 ? 1 : 0),
    contents: { cells: [fuel], masses: [2.0] },
  });
  const simB = createSolver(slabScene, {
    contentsFuel: WOOD,
    ignitionFuel: WOOD,
    rays: 16,
    emitAbove: 400,
    leakage: [],
  });
  const slab = at(1, 1, 1);
  simB.Ts[slab] = 800;
  simB.Ts[fuel] = 300;
  radiationStage(simB, dt);
  assert.ok(
    simB.Ts[fuel] > 300,
    `hot solid slab beneath porous fuel transferred zero radiation (Ts_slab=${simB.Ts[slab]}, Ts_fuel=${simB.Ts[fuel]})`,
  );
});

test(
  "F-10: Class D magnesium yields zero carbon soot and conserves mass during combustion",
  { todo: "REPORT-044 F-10: Class D magnesium enters wood pyrolysis into 10% carbon soot and loses gas mass" },
  () => {
  const { contentsFuel, ignitionFuel } = fuelsFor("D");
  const at = cellAt(3, 3);
  const c = at(1, 1, 1);
  const { scene } = makeGridScene({
    nx: 3,
    ny: 3,
    nz: 3,
    h: 0.4,
    contents: { cells: [c], masses: [2.0] },
  });
  const sim = createSolver(scene, {
    contentsFuel,
    ignitionFuel,
    leakage: [],
  });
  sim.Ts[c] = 1000;
  sim.T[c] = 1000;
  sim.rho[c] = gasDensity(sim.T[c], sim.Y, c * NS);

  chemistryStage(sim, 0.05);

  const ySoot = sim.Y[c * NS + SPECIES.SOOT];
  assert.equal(
    ySoot,
    0,
    `Class D magnesium produced carbon soot Y_soot=${ySoot.toExponential(3)} via wood pyrolysis branch`,
  );
});

test(
  "F-11: landing ember energy and spot-ignition jump are accounted for in solver energy ledgers",
  { todo: "REPORT-044 F-11: ember own heat and spot-ignition jump omitted from solver ledgers" },
  () => {
  const at = cellAt(3, 3);
  const c = at(1, 1, 1);
  const { scene } = makeGridScene({
    nx: 3,
    ny: 3,
    nz: 3,
    h: 0.4,
    contents: { cells: [c], masses: [2.0] },
  });
  const sim = createSolver(scene, {
    contentsFuel: WOOD,
    ignitionFuel: WOOD,
    leakage: [],
  });
  sim.Ts[c] = 300;
  sim.moisture[c] = 0;

  // Inject one hot ember inside cell (1,1,1) strong enough to trigger spot ignition.
  const pr = sim.parts;
  pr.n = 1;
  pr.kind[0] = 1;
  pr.x[0] = 1.5;
  pr.x[1] = 1.5;
  pr.x[2] = 1.5;
  pr.T[0] = 1200;
  pr.m[0] = 1e-3;
  pr.age[0] = 0;
  pr.life[0] = 5;

  const C = solidCapacity(sim, c);
  const tsBefore = sim.Ts[c];
  const emberSensible = pr.m[0] * sim.P.emberHeatCapacity * Math.max(0, pr.T[0] - tsBefore);

  stageFn("particleToGrid")(sim, 0.05);

  const dEsolid = C * (sim.Ts[c] - tsBefore);
  const ledgered = sim.stats.released + sim.stats.pilotHeat + emberSensible;
  const unledgered = dEsolid - ledgered;

  assert.ok(
    Math.abs(unledgered) <= 1e-2 * Math.max(1, dEsolid),
    `particleToGrid added ${dEsolid.toFixed(1)} J to solid while only ${ledgered.toFixed(1)} J was ledgered (stats.released=${sim.stats.released}, pilotHeat=${sim.stats.pilotHeat}, spotIgnitions=${sim.stats.spotIgnitions})`,
  );
});

test(
  "F-12: sim.stats.hrr includes active burner heat release rate",
  { todo: "REPORT-044 F-12: chemistry() overwrites stats.hrr and drops burner HRR" },
  () => {
  const at = cellAt(4, 4);
  const { scene } = makeGridScene({
    nx: 4,
    ny: 4,
    nz: 4,
    h: 0.4,
    burner: {
      cells: [at(2, 0, 2)],
      hrr: [
        [0, 5e4],
        [60, 5e4],
      ],
      radiantFraction: 0,
      rays: 0,
      fuel: WOOD,
    },
  });
  const sim = createSolver(scene, {
    contentsFuel: WOOD,
    ignitionFuel: WOOD,
    burnerVapour: 0,
    rays: 0,
    leakage: [],
  });

  step(sim, 0.05);
  assert.ok(
    Math.abs(sim.stats.hrr - 5e4) < 100,
    `expected stats.hrr ~ 50000 W for 50 kW burner, got stats.hrr=${sim.stats.hrr} W (burner.flameRate=${sim.burner.flameRate} W)`,
  );
});

test(
  "F-13: multi-substep outer-shell outflow under conserveMass=1 is tallied in stats.sootLeft",
  { todo: "REPORT-044 F-13: multi-substep outer-shell outflow bypasses shellHeat and sootLeft" },
  () => {
  const at = cellAt(3, 3);
  const { scene } = makeGridScene({ nx: 3, ny: 3, nz: 3, h: 0.4 });
  const sim = createSolver(scene, {
    contentsFuel: WOOD,
    ignitionFuel: WOOD,
    conserveMass: 1,
    rays: 0,
    convection: 0,
    wallConvection: 0,
    wallConvectionFds: 0,
    gravity: 0,
    sootDeposition: 0,
    leakage: [],
  });
  const c = at(2, 1, 1);
  sim.T[c] = 800;
  sim.Y[c * NS + SPECIES.SOOT] = 0.05;
  sim.rho[c] = gasDensity(sim.T[c], sim.Y, c * NS);
  sim.u.fill(10.0);

  const totalSoot = () => {
    let s = 0;
    for (let idx = 0; idx < sim.N; idx += 1) {
      if (sim.kind[idx] !== SOLID) s += sim.rho[idx] * sim.V * sim.Y[idx * NS + SPECIES.SOOT];
    }
    return s;
  };
  const sootStart = totalSoot();

  stageFn("advect")(sim, 0.1);
  stageFn("boundaries")(sim, 0.1);

  const sootRemoved = sootStart - totalSoot();
  assert.ok(sootRemoved > 1e-4, `expected outflow to remove soot, removed=${sootRemoved}`);
  assert.ok(
    Math.abs(sim.stats.sootLeft - sootRemoved) < 0.05 * sootRemoved,
    `multi-substep outflow removed ${sootRemoved.toExponential(3)} kg soot but stats.sootLeft recorded only ${sim.stats.sootLeft.toExponential(3)} kg`,
  );
});

test(
  "F-14: methane gas kinetics and molar change use methane molar mass (0.01604 kg/mol) rather than fixed 0.030 kg/mol",
  { todo: "REPORT-044 F-14: fixed MOLAR[FUEL]=0.030 shifts Eq. F10 rate 2.257x and methane moles 1.870x" },
  () => {
  const st = stoichiometry(METHANE);
  // Stoichiometric CH4 + 2 O2 -> CO2 + 2 H2O has exact zero net mole change (1 + 2 = 1 + 2).
  const Y = new Float32Array(NS);
  Y[SPECIES.O2] = 0.4;
  Y[SPECIES.FUEL] = 0.2;
  const delta = new Float64Array(NS);
  delta[SPECIES.O2] = -st.o2;
  delta[SPECIES.CO2] = st.co2;
  delta[SPECIES.CO] = st.co;
  delta[SPECIES.SOOT] = st.soot;
  delta[SPECIES.H2O] = st.h2o;
  delta[SPECIES.FUEL] = -1.0;
  const { dn } = moleChange(20, Y, 0, delta);
  assert.ok(
    Math.abs(dn) < 0.5,
    `methane combustion moleChange per kg fuel should be ~0 mol (CH4+2O2->CO2+2H2O), got ${dn.toFixed(2)} mol/kg because MOLAR[FUEL]=${MOLAR[SPECIES.FUEL]}`,
  );

  // Westbrook and Dryer (1981) methane Eq. F10 rate check at T=1200 K, Y_F=0.05, Y_O2=0.21.
  const at = cellAt(3, 3);
  const { scene } = makeGridScene({ nx: 3, ny: 3, nz: 3, h: 0.4 });
  const sim = createSolver(scene, {
    contentsFuel: METHANE,
    ignitionFuel: METHANE,
    leakage: [],
  });
  const c = at(1, 1, 1);
  sim.T[c] = 1200;
  sim.Y[c * NS + SPECIES.FUEL] = 0.05;
  sim.Y[c * NS + SPECIES.O2] = 0.21;
  sim.rho[c] = gasDensity(sim.T[c], sim.Y, c * NS);
  const dt = 1e-4;
  const yfBefore = sim.Y[c * NS + SPECIES.FUEL];
  const rhoBefore = sim.rho[c];

  chemistryStage(sim, dt);

  const actualRate = (yfBefore - sim.Y[c * NS + SPECIES.FUEL]) / (yfBefore * dt);
  const cF_ch4 = (rhoBefore * yfBefore) / 0.01604;
  const cO2 = (rhoBefore * 0.21) / MOLAR[SPECIES.O2];
  const expectedRate =
    sim.P.gasA *
    Math.exp(-sim.P.gasE / (8.314462618 * 1200)) *
    Math.pow(cF_ch4, sim.P.gasFuelExponent - 1) *
    Math.pow(cO2, sim.P.gasOxygenExponent);

  assert.ok(
    Math.abs(actualRate / expectedRate - 1) < 0.05,
    `gas combustion rate ratio actual/Eq.F10(M_CH4)=${(actualRate / expectedRate).toFixed(3)} (shifted by fixed MOLAR[FUEL]=0.030)`,
  );
});

test(
  "F-15: GPU radiation deposit clamp DEP_CLAMP accommodates hot-surface single-ray energy without clipping or i32 overflow",
  { todo: "REPORT-044 F-15: GPU DEP_CLAMP=4096 J clips hot-surface rays under surfaceRayStart=1" },
  () => {
  const hHot = 1250;
  const Ta = 300;
  const area = 3.0;
  const eps = 0.9;
  const dt = 0.1;
  const rays = 8;
  const singleRayEnergy = (eps * SIGMA * (hHot ** 4 - Ta ** 4) * area * dt) / rays;

  assert.ok(
    DEP_CLAMP >= singleRayEnergy,
    `single hot-surface ray emits ${singleRayEnergy.toFixed(1)} J > GPU DEP_CLAMP=${DEP_CLAMP} J (silently clips ${(((singleRayEnergy - DEP_CLAMP) / singleRayEnergy) * 100).toFixed(1)}%)`,
  );
  // Also ensure 256 worst-case rays into one cell cannot wrap signed i32 atomic accumulator.
  assert.ok(
    DEP_CLAMP * 256 * DEP_JOULE < 2 ** 31,
    `256 clamped rays at DEP_JOULE=${DEP_JOULE} exceed signed i32 range`,
  );
});

test(
  "F-16: radiationBands() scales soot absorption kappa_s with gas density rho_g as gas bands scale with P/(R T)",
  { todo: "REPORT-044 F-16: radiationBands soot absorption omits gas density rho_g" },
  () => {
  const M = gasTablesFrom(readFileSync(GAS_TABLES_PATH));
  const at = cellAt(3, 3);
  const sootEmissionAt = (T) => {
    const { scene } = makeGridScene({
      nx: 3,
      ny: 3,
      nz: 3,
      h: 0.4,
      solidOf: (i, j, k) => (i === 0 || i === 2 || j === 0 || j === 2 || k === 0 || k === 2 ? 1 : 0),
    });
    const sim = createSolver(scene, {
      contentsFuel: WOOD,
      ignitionFuel: WOOD,
      surfaceRayStart: 1,
      gasRadiation: 1,
      gasTables: M,
      rays: 16,
      leakage: [],
    });
    const c = at(1, 1, 1);
    sim.T[c] = T;
    sim.Y[c * NS + SPECIES.CO2] = 0;
    sim.Y[c * NS + SPECIES.H2O] = 0;
    sim.Y[c * NS + SPECIES.SOOT] = 0.005;
    sim.rho[c] = gasDensity(T, sim.Y, c * NS);
    const Cg = sim.rho[c] * mixtureCp(sim.Y, c * NS) * sim.V;
    radiationStage(sim, 0.01);
    return { emitted: Cg * (T - sim.T[c]), rho: sim.rho[c] };
  };

  const low = sootEmissionAt(600);
  const high = sootEmissionAt(1200);
  const actualRatio = high.emitted / low.emitted;
  const physicalRatio =
    (high.rho * (1200 ** 4 - DEFAULTS.ambient ** 4)) / (low.rho * (600 ** 4 - DEFAULTS.ambient ** 4));

  assert.ok(
    Math.abs(actualRatio / physicalRatio - 1) < 0.15,
    `radiationBands soot emission ratio (1200 K / 600 K) is ${actualRatio.toFixed(2)} vs density-scaled ${physicalRatio.toFixed(2)} (kappa_s omits rho_g)`,
  );
});

test(
  "F-17: diffuse() conserves thermal energy across a density gradient when les=1 and conserveMass=0",
  { todo: "REPORT-044 F-17: diffuse() breaks thermal energy conservation under les=1, conserveMass=0" },
  () => {
  const at = cellAt(4, 3);
  const { scene } = makeGridScene({
    nx: 4,
    ny: 3,
    nz: 3,
    h: 0.4,
    solidOf: (i, j, k) => (i === 0 || i === 3 || j === 0 || j === 2 || k === 0 || k === 2 ? 1 : 0),
  });
  const sim = createSolver(scene, {
    contentsFuel: WOOD,
    ignitionFuel: WOOD,
    les: 1,
    conserveMass: 0,
    leakage: [],
  });
  const c0 = at(1, 1, 1);
  const c1 = at(2, 1, 1);
  sim.T[c0] = 1000;
  sim.T[c1] = 300;
  sim.rho[c0] = 0.35;
  sim.rho[c1] = 1.17;
  sim.nuT ||= new Float32Array(sim.N);
  sim.nuT[c0] = 0.2;
  sim.nuT[c1] = 0.2;

  const thermalEnergy = () =>
    (sim.rho[c0] * mixtureCp(sim.Y, c0 * NS) * (sim.T[c0] - sim.P.ambient) +
      sim.rho[c1] * mixtureCp(sim.Y, c1 * NS) * (sim.T[c1] - sim.P.ambient)) *
    sim.V;

  const E0 = thermalEnergy();
  stageFn("diffuse")(sim, 0.05);
  const E1 = thermalEnergy();
  const relDrift = Math.abs(E1 - E0) / E0;

  assert.ok(
    relDrift < 1e-4,
    `diffuse() under les=1, conserveMass=0 drifted thermal energy by ${(((E1 - E0) / E0) * 100).toFixed(3)}% (E0=${E0.toFixed(1)} J, E1=${E1.toFixed(1)} J)`,
  );
});

test(
  "F-18: GPU conductGas horizontal-face check must not collide with x or z strides when nx=1 or ny=1",
  { todo: "REPORT-044 F-18: GPU conductGas |s-g|==U.nx misclassifies vertical faces when nx=1 or ny=1" },
  () => {
  const wgsl = buildShader();
  const start = wgsl.indexOf("fn conductGas(");
  const end = wgsl.indexOf("fn conductForward(", start);
  assert.ok(start >= 0 && end > start, "found conductGas WGSL function");
  const body = wgsl.slice(start, end);

  assert.equal(
    /max\(s,\s*g\)\s*-\s*min\(s,\s*g\)\s*==\s*U\.nx/.test(body),
    false,
    "GPU conductGas uses |s - g| == U.nx, which misclassifies vertical x-faces when nx=1 and vertical z-faces when ny=1",
  );
});

test(
  "F-19: MethodsDialog.jsx reflects current solver defaults (wallConvectionFds=1, cell gas flame T, conserveMass=0)",
  { todo: "REPORT-044 F-19: MethodsDialog.jsx contradicts current defaults (fixed in REPORT-046)" },
  () => {
  const src = readFileSync(METHODS_DIALOG_PATH, "utf8");
  assert.equal(DEFAULTS.wallConvectionFds, 1);
  assert.equal(DEFAULTS.conserveMass, 0);

  assert.equal(
    /walls\s+and\s+ceilings\s+10/i.test(src),
    false,
    "MethodsDialog.jsx still states walls and ceilings use fixed 10 W/(m^2 K) despite wallConvectionFds=1",
  );
  assert.equal(
    /at\s+McCaffrey&apos;s\s+temperatures/i.test(src),
    false,
    "MethodsDialog.jsx still states design-fire flame uses McCaffrey temperatures instead of cell gas T",
  );
  assert.equal(
    /Its\s+transport\s+keeps\s+the\s+gas&apos;s\s+mass\s+and\s+heat/i.test(src),
    false,
    "MethodsDialog.jsx still claims default transport keeps mass and heat despite conserveMass=0",
  );
});

test(
  "F-20: lumped solid conduction respects mineral wool k=0.036 (no 0.1 floor) and ducts() conserves energy on duplicate cells",
  { todo: "REPORT-044 F-20: inertK >= 0.1 floor inflates mineral wool 2.8x and raw ducts() fails on duplicate cells" },
  () => {
  // Item 3: two adjacent mineral-wool solid cells (k = 0.036 W/(m K)), wallLayers = 0.
  const wool = { name: "mineral wool", rho: 130, c: 900, k: 0.036, eps: 0.9 };
  const woolAt = cellAt(2, 1);
  const { scene: woolScene } = makeGridScene({
    nx: 2,
    ny: 1,
    nz: 1,
    h: 0.4,
    solidOf: () => 1,
  });
  const simW = createSolver(woolScene, {
    contentsFuel: WOOD,
    ignitionFuel: WOOD,
    inert: [wool],
    wallLayers: 0,
    leakage: [],
  });
  const a = woolAt(0, 0, 0);
  const b = woolAt(1, 0, 0);
  simW.Ts[a] = 600;
  simW.Ts[b] = 300;
  const Ca = solidCapacity(simW, a);
  const Cb = solidCapacity(simW, b);
  const dt = 0.1;
  const expectedQ = exchange(600, 300, Ca, Cb, wool.k * simW.grid.h, dt);

  conductionStage(simW, dt);
  const actualQ = Ca * (600 - simW.Ts[a]);
  assert.ok(
    Math.abs(actualQ / expectedQ - 1) < 0.05,
    `lumped solid conduction inflated mineral wool k=0.036 to 0.1 floor: actualQ/expectedQ=${(actualQ / expectedQ).toFixed(3)}`,
  );

  // Item 6: ducts() with a duplicate cell index in D.cells must conserve enthalpy.
  const dAt = cellAt(3, 3);
  const d0 = dAt(1, 1, 1);
  const d1 = dAt(2, 1, 1);
  const { scene: dScene } = makeGridScene({
    nx: 3,
    ny: 3,
    nz: 3,
    h: 0.4,
    ductsSpec: {
      systems: 1,
      cells: [d0, d0, d1],
      sys: [0, 0, 0],
      rate: [0.5, 0.5, 0.5],
    },
  });
  const simD = createSolver(dScene, {
    contentsFuel: WOOD,
    ignitionFuel: WOOD,
    leakage: [],
  });
  simD.T[d0] = 700;
  simD.T[d1] = 300;
  simD.rho[d0] = gasDensity(simD.T[d0], simD.Y, d0 * NS);
  simD.rho[d1] = gasDensity(simD.T[d1], simD.Y, d1 * NS);
  const ductEnergy = () =>
    (simD.rho[d0] * mixtureCp(simD.Y, d0 * NS) * (simD.T[d0] - simD.P.ambient) +
      simD.rho[d1] * mixtureCp(simD.Y, d1 * NS) * (simD.T[d1] - simD.P.ambient)) *
    simD.V;
  const E0 = ductEnergy();
  ducts(simD, 0.1);
  const E1 = ductEnergy();
  assert.ok(
    Math.abs(E1 - E0) / E0 < 1e-4,
    `ducts() with duplicate cell index failed energy conservation: E0=${E0.toFixed(1)} J -> E1=${E1.toFixed(1)} J`,
  );
});
