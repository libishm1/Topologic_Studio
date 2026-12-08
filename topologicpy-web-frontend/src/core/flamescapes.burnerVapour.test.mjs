/**
 * Burner vapour (DEFAULTS.burnerVapour, the FDS work list, 2026-12-01): off by
 * default and then nothing changes; on, the fuel the burner's own cells cannot
 * burn becomes vapour in them, of a fuel kind of the burner's own, and the
 * heat it released plus the heat its vapour holds is its table's energy.
 * Run with npm test, or alone: node --test src/core/flamescapes.burnerVapour.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, NS, SPECIES, burnerEnergy, burnerStep, createSolver, healthReadings, step } from "./flamescapes.js";
import { supported } from "./flamescapesGpu.js";
import { MATERIAL, gridFor, occupancy, raysFor, volumeFractions } from "./voxelize.js";

function box(x0, y0, z0, x1, y1, z1) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: MATERIAL.STONE };
}

const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
const HEPTANE = { heatOfCombustion: 44.6e6, yields: { co2: 2.9, co: 0.008, soot: 0.0149 }, embers: false, ignitionTemperature: 300 };

/** A sealed 2 x 1.6 x 2 m room with a 1 MW burner of heptane: its oxygen lasts some 25 s. */
function sealedRoom() {
  const [W, H, D, h, t] = [2, 1.6, 2, 0.4, 0.4];
  const meshes = [box(-t, -t, -t, W + t, 0, D + t), box(-t, H, -t, W + t, H + t, D + t), box(-t, 0, -t, W + t, H, 0), box(-t, 0, D, W + t, H, D + t), box(-t, 0, 0, 0, H, D), box(W, 0, 0, W + t, H, D)];
  const grid = gridFor(meshes, { upAxis: "y", cell: h, margin: 1, headroom: 0, maxCells: 1e6 });
  const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) });
  const solid = occupancy(grid, fraction);
  const at = (a, b, c) => Math.floor((a - grid.origin[0]) / h) + grid.nx * (Math.floor((b - grid.origin[1]) / h) + grid.ny * Math.floor((c - grid.origin[2]) / h));
  const cells = [at(W / 2 - 0.1, 0.2, D / 2 - 0.1), at(W / 2 + 0.1, 0.2, D / 2 + 0.1)];
  const burner = { cells, hrr: [[0, 1e6], [600, 1e6]], radiantFraction: 0, fuel: HEPTANE };
  return { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner, fuels: { contentsFuel: FUEL, ignitionFuel: FUEL } };
}

function run(options, seconds) {
  const sim = createSolver(sealedRoom(), { contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], ...options });
  while (sim.time < seconds - 1e-9) step(sim, Math.min(sim.P.dt, seconds - sim.time));
  return sim;
}

test("off by default, and off leaves the burner as before (no vapour kind, nothing kept as vapour)", () => {
  assert.equal(DEFAULTS.burnerVapour, 0);
  const sim = run({}, 2);
  assert.equal(sim.burner.vapourKind, undefined);
  assert.equal(sim.burner.vapour, undefined);
});

test("on: in a room out of oxygen the burner's unburnt fuel is vapour in its own cells, of its own fuel", () => {
  const sim = run({ burnerVapour: 1 }, 40);
  const b = sim.burner;
  assert.equal(b.vapourKind, 2);  // after the contents' and the ignition's fuels
  assert.equal(sim.stoich[b.vapourKind], b.stoich);  // the burner's own heptane, not the room's fuel
  assert.ok(b.vapour > 0, "some fuel was kept as vapour");
  assert.equal(b.pending, 0, "nothing waits: the vapour takes what the cells could not burn");
  let inCells = 0;
  for (const c of b.cells) inCells += sim.rho[c] * sim.V * sim.Y[c * NS + SPECIES.FUEL];
  assert.ok(inCells > 0, "fuel vapour stands in the burner's cells");
  for (const c of b.cells) assert.equal(sim.fuelVapourKind[c], b.vapourKind);
});

test("on: the heat the burner released and the heat its vapour holds add up to its table's energy", () => {
  const sim = run({ burnerVapour: 1 }, 40);
  const b = sim.burner;
  const table = burnerEnergy(b, sim.time) - burnerEnergy(b, 0);
  const accounted = b.released + b.vapour * b.stoich.heat;
  assert.ok(Math.abs(accounted - table) <= 1e-6 * table, `${accounted} against ${table}`);
});

test("on: adding cold fuel vapour preserves sensible enthalpy by lowering T as mass and cp rise", () => {
  const sim = createSolver(sealedRoom(), { contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], burnerVapour: 1 });
  const c = sim.burner.cells[0];
  sim.T[c] = 600;
  sim.Y[c * NS + SPECIES.O2] = 0; // no oxygen so the whole step goes to vapour
  burnerStep(sim, 0.2);
  assert.ok(sim.burner.vapour > 0, "fuel entered as vapour");
  assert.ok(sim.T[c] < 600 - 1, `expected T to fall as ambient vapour raises heat capacity, got ${sim.T[c]}`);
  assert.ok(sim.T[c] > sim.P.ambient, `T stayed above ambient, got ${sim.T[c]}`);
});

test("on with non-zero pending0 (oxygen-starved deferral): released + vapour + pending_n equals table + pending_0 over 50 steps", () => {
  // First starve oxygen with burnerVapour=0 to produce organic oxygen-starved pending_0 > 0,
  // then run a burnerVapour=1 solver initialized with that pending_0 for 50 steps and check every step.
  const starved = run({ burnerVapour: 0 }, 30);
  const pending0 = starved.burner.pending;
  assert.ok(pending0 > 1e5, `expected substantial deferred pending heat, got ${pending0}`);

  const sim = createSolver(sealedRoom(), { contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], burnerVapour: 1 });
  sim.burner.pending = pending0;
  const b = sim.burner;
  const H = b.stoich.heat;
  for (let k = 1; k <= 50; k += 1) {
    step(sim, 0.1);
    const table = burnerEnergy(b, sim.time) - burnerEnergy(b, 0);
    const accounted = b.released + b.vapour * H + b.pending;
    const expected = table + pending0;
    assert.ok(
      Math.abs(accounted - expected) <= 1e-6 * expected,
      `step ${k}: released+vapour+pending ${accounted} against table+pending0 ${expected}`
    );
  }
  assert.ok(b.released > 0 && b.vapour > 0, `both released (${b.released}) and vapour (${b.vapour}) should be positive`);
});

/** A 2.4 x 2.0 x 2.4 m room with a 1 MW heptane burner (radiantFraction 0.2) and optional door opening. */
function radiatingRoom({ openDoor = true, hrrW = 1e6 } = {}) {
  const [W, H, D, h, t] = [2.4, 2.0, 2.4, 0.4, 0.4];
  const meshes = [
    box(-t, -t, -t, W + t, 0, D + t),
    box(-t, H, -t, W + t, H + t, D + t),
    box(-t, 0, -t, W + t, H, 0),
    box(-t, 0, 0, 0, H, D),
    box(W, 0, 0, W + t, H, D),
  ];
  if (openDoor) {
    // Front wall with a 0.8 m wide x 1.6 m tall open doorway so vapour burns in fresh air.
    meshes.push(box(-t, 0, D, 0.8, H, D + t), box(1.6, 0, D, W + t, H, D + t), box(0.8, 1.6, D, 1.6, H, D + t));
  } else {
    meshes.push(box(-t, 0, D, W + t, H, D + t));
  }
  const grid = gridFor(meshes, { upAxis: "y", cell: h, margin: 1, headroom: 0, maxCells: 1e6 });
  const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) });
  const solid = occupancy(grid, fraction);
  const at = (a, b, c) => Math.floor((a - grid.origin[0]) / h) + grid.nx * (Math.floor((b - grid.origin[1]) / h) + grid.ny * Math.floor((c - grid.origin[2]) / h));
  const cells = [at(W / 2, 0.2, 0.6)];
  const burner = { cells, hrr: [[0, hrrW], [600, hrrW]], radiantFraction: 0.2, fuel: HEPTANE };
  return { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner, fuels: { contentsFuel: FUEL, ignitionFuel: FUEL } };
}

test("TASK-022 vapourRadiant: oxygen-starved burner with burnerVapour keeps burner.radiant within 2 % of radiantFraction * released", () => {
  const simOff = createSolver(radiatingRoom({ openDoor: true, hrrW: 2e6 }), {
    contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], burnerVapour: 1, conserveMass: 1, vapourRadiant: 0,
  });
  const simOn = createSolver(radiatingRoom({ openDoor: true, hrrW: 2e6 }), {
    contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], burnerVapour: 1, conserveMass: 1, vapourRadiant: 1,
  });
  for (let k = 0; k < 200; k += 1) {
    step(simOff, 0.1);
    step(simOn, 0.1);
  }
  const gasBurntOn = simOn.stats.released - simOn.burner.released;
  assert.ok(gasBurntOn > 0.3 * simOn.stats.released, `expected >30% vapour burning in gas, got ${(100 * gasBurntOn / simOn.stats.released).toFixed(1)}%`);
  const offShare = simOff.burner.radiant / (0.2 * simOff.stats.released);
  const onShare = simOn.burner.radiant / (0.2 * simOn.stats.released);
  console.log(`vapourRadiant starved check: gasBurnt=${(100 * gasBurntOn / simOn.stats.released).toFixed(1)}%, off rad/(rf*rel)=${(100 * offShare).toFixed(1)}%, on rad/(rf*rel)=${(100 * onShare).toFixed(2)}%`);
  assert.ok(offShare < 0.8, `expected switch off to lose >20% of burner radiant share, got ${(100 * offShare).toFixed(1)}%`);
  assert.ok(Math.abs(onShare - 1) <= 0.02, `expected burner.radiant within 2 % of rf*released, got ${(100 * onShare).toFixed(2)}%`);
});

test("TASK-022 vapourRadiant: off by default gives bit-identical output, and GPU supported() refuses vapourRadiant", () => {
  assert.equal(DEFAULTS.vapourRadiant, 0);
  const a = createSolver(radiatingRoom({ openDoor: true, hrrW: 1e6 }), {
    contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], burnerVapour: 1,
  });
  const b = createSolver(radiatingRoom({ openDoor: true, hrrW: 1e6 }), {
    contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], burnerVapour: 1, vapourRadiant: 0,
  });
  for (let k = 0; k < 40; k += 1) {
    step(a, 0.1);
    step(b, 0.1);
  }
  assert.deepEqual(a.T, b.T);
  assert.deepEqual(a.Ts, b.Ts);
  assert.deepEqual(a.rho, b.rho);
  assert.deepEqual(a.Y, b.Y);
  assert.equal(a.burner.radiant, b.burner.radiant);
  assert.equal(a.stats.released, b.stats.released);
  // GPU refusal check on a design-fire scene (which GPU otherwise supports)
  const sc = radiatingRoom({ openDoor: false, hrrW: 5e4 });
  sc.burner = null;
  const gOff = createSolver(sc, { contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], vapourRadiant: 0 });
  const gOn = createSolver(sc, { contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], vapourRadiant: 1 });
  assert.equal(supported(gOff), true);
  assert.equal(supported(gOn), false);
});

test("TASK-022 vapourRadiant: energy closes with conserveMass=1 on a sealed radiating room", () => {
  // High HRR in a sealed room (pressureZones=0 so no zone-compression PV term, leakage=[]):
  // burner cells starve quickly, vapour burns in the room's O2, and rays deposit inside the sealed box.
  const sim = createSolver(radiatingRoom({ openDoor: false, hrrW: 2e6 }), {
    contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], pressureZones: 0,
    burnerVapour: 1, conserveMass: 1, vapourRadiant: 1,
  });
  for (let k = 0; k < 120; k += 1) step(sim, 0.1);
  const Ta = sim.P.ambient;
  let gas = 0, walls = 0;
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.inertC[c] > 0) walls += sim.inertC[c] * (sim.Ts[c] - Ta);
    if (sim.kind[c] !== 2) {
      const o = c * NS;
      let cp = 0, rest = 1;
      const CP = [2200, 918, 844, 1864, 710, 1040];
      for (let s = 0; s < NS; s += 1) { cp += sim.Y[o + s] * CP[s]; rest -= sim.Y[o + s]; }
      cp += Math.max(0, rest) * 1040;
      gas += sim.rho[c] * sim.V * cp * (sim.T[c] - Ta);
    }
  }
  const pendingRad = sim.burner.vapourLateRadiant || 0;
  const total = gas + walls + sim.stats.shellHeat + pendingRad;
  const rel = sim.stats.released;
  const errPct = Math.abs(total - rel) / rel * 100;
  console.log(`vapourRadiant closure: gas=${(gas/1e6).toFixed(3)} walls=${(walls/1e6).toFixed(3)} shell=${(sim.stats.shellHeat/1e6).toFixed(3)} pendRad=${(pendingRad/1e6).toFixed(4)} sum=${(total/1e6).toFixed(3)} vs rel=${(rel/1e6).toFixed(3)} MJ (${errPct.toFixed(2)}%)`);
  assert.ok(rel - sim.burner.released > 0.2 * rel, "substantial gas-phase vapour combustion occurred");
  assert.ok(Math.abs(sim.burner.radiant + pendingRad - 0.2 * rel) <= 1e-6 * rel, "exact radiant share conservation");
  assert.ok(errPct < 1.0, `expected energy closure within 1 %, got ${errPct.toFixed(2)} %`);
});
