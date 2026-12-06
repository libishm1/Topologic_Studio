/**
 * Vapour mixing (DEFAULTS.vapourMixing, 2026-12-02): with burnerVapour on, the
 * burner's vapour burns at least at FDS's mixing rate where it is hot enough;
 * off by default, and without burnerVapour it changes nothing.
 * Run with npm test, or alone: node --test src/core/flamescapes.vapourMixing.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DEFAULTS, NS, SPECIES, STAGES, burnerEnergy, createSolver, step } from "./flamescapes.js";
import { MATERIAL, gridFor, occupancy, raysFor, volumeFractions } from "./voxelize.js";

function box(x0, y0, z0, x1, y1, z1) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: MATERIAL.STONE };
}

const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
const HEPTANE = { heatOfCombustion: 44.6e6, yields: { co2: 2.9, co: 0.008, soot: 0.0149 }, embers: false, ignitionTemperature: 300 };

/** A 2 x 1.6 x 2 m room with a 1 MW heptane burner; `open`, its z = D wall left out (a wide opening). */
function room(open) {
  const [W, H, D, h, t] = [2, 1.6, 2, 0.4, 0.4];
  const meshes = [box(-t, -t, -t, W + t, 0, D + t), box(-t, H, -t, W + t, H + t, D + t), box(-t, 0, -t, W + t, H, 0), box(-t, 0, 0, 0, H, D), box(W, 0, 0, W + t, H, D)];
  if (!open) meshes.push(box(-t, 0, D, W + t, H, D + t));
  const grid = gridFor(meshes, { upAxis: "y", cell: h, margin: 1, headroom: 0, maxCells: 1e6 });
  const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) });
  const solid = occupancy(grid, fraction);
  const at = (a, b, c) => Math.floor((a - grid.origin[0]) / h) + grid.nx * (Math.floor((b - grid.origin[1]) / h) + grid.ny * Math.floor((c - grid.origin[2]) / h));
  const cells = [at(W / 2 - 0.1, 0.2, D / 2 - 0.1), at(W / 2 + 0.1, 0.2, D / 2 + 0.1)];
  const burner = { cells, hrr: [[0, 1e6], [600, 1e6]], radiantFraction: 0, fuel: HEPTANE };
  return { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner, fuels: { contentsFuel: FUEL, ignitionFuel: FUEL } };
}

function run(open, options, seconds) {
  const sim = createSolver(room(open), { contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], ...options });
  while (sim.time < seconds - 1e-9) step(sim, Math.min(sim.P.dt, seconds - sim.time));
  return sim;
}

test("off by default; without burnerVapour, on changes nothing", () => {
  assert.equal(DEFAULTS.vapourMixing, 0);
  const a = run(true, {}, 5), b = run(true, { vapourMixing: 1 }, 5);
  assert.equal(b.stats.released, a.stats.released);
  assert.deepEqual(Array.from(b.T), Array.from(a.T));
});

test("with burnerVapour, the burner's own accounting still adds up to its table", () => {
  const sim = run(false, { burnerVapour: 1, vapourMixing: 1 }, 30);
  const b = sim.burner;
  const table = burnerEnergy(b, sim.time) - burnerEnergy(b, 0);
  assert.ok(Math.abs(b.released + b.vapour * b.stoich.heat - table) <= 1e-6 * table);
});

test("with burnerVapour, more of the vapour burns where it meets air through the opening", () => {
  const off = run(true, { burnerVapour: 1 }, 30), on = run(true, { burnerVapour: 1, vapourMixing: 1 }, 30);
  const gas = (sim) => sim.stats.released - sim.burner.released;  // the heat the gas released, the burner's own aside
  assert.ok(on.burner.vapour > 0, "the burner made vapour");
  assert.ok(gas(on) >= gas(off), `gas heat on ${gas(on)} against off ${gas(off)}`);
});

test("chemistry vapourMixing boosts burner vapour above ignition temperature, leaves cold vapour and non-burner fuel alone", () => {
  const chem = STAGES.find(([name]) => name === "chemistry")[1];
  const zeroBurnerScene = () => {
    const sc = room(true);
    sc.burner = { ...sc.burner, hrr: [[0, 0], [600, 0]] };
    return sc;
  };
  const probe = (opts, Tcell, kindVal) => {
    const sim = createSolver(zeroBurnerScene(), { contentsFuel: FUEL, ignitionFuel: FUEL, leakage: [], burnerVapour: 1, ...opts });
    const c = sim.burner.cells[0];
    sim.T[c] = Tcell;
    sim.Y[c * NS + SPECIES.FUEL] = 0.05;
    sim.fuelVapourKind = new Uint8Array(sim.N);
    sim.fuelVapourKind[c] = kindVal;
    chem(sim, 0.1);
    return sim.stats.released;
  };
  const offHot = probe({ vapourMixing: 0 }, 650, 2);
  const onHot = probe({ vapourMixing: 1 }, 650, 2);
  const onCold = probe({ vapourMixing: 1 }, 500, 2);
  const onOtherKind = probe({ vapourMixing: 1 }, 650, 0);
  const offOtherKind = probe({ vapourMixing: 0 }, 650, 0);
  assert.ok(onHot > offHot * 100, `expected mixing boost above ignition T: on ${onHot} vs off ${offHot}`);
  assert.ok(onCold < 1, `cold burner vapour must not ignite via vapourMixing: ${onCold} J`);
  assert.equal(onOtherKind, offOtherKind, "non-burner vapour kind must not receive burner vapourMixing boost");
});
