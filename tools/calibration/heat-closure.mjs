/**
 * Does the transport conserve heat? (F6 and proposal F of
 * wiki/research/fire-calibration-plan-2026-11-11.md.) Two checks with the
 * walls' exchange and all radiation switched off, so that nothing but the
 * gas holds or carries heat:
 *
 *   mix:    a sealed stone box, no fire; its lowest metre starts at ambient
 *           + 300 K. As it mixes, the gas's heat (rho V cp (T - Ta)) and its
 *           mass should stay as they were.
 *   burner: the Stage 1a room (5 x 4 x 2.7 m, a 0.9 x 2.0 m door) with a
 *           prescribed 150 kW fire of the app's design-fire kind, ramped over
 *           30 s. The heat released should equal the gas's heat plus what
 *           left the domain (stats.shellHeat: the gas the domain's shell held
 *           when it was reset to ambient).
 *   porous: the burner room with the burner's cells porous (contents of no
 *           mass: slowed by porousVelocity, holding no heat of their own), as
 *           burning contents are. The projection weights a porous cell's faces
 *           (2026-11-12; scaled after it, before, the transport made heat
 *           there: closure 1.27, gas at 2,150 K). Accepted: closure 0.9 to 1.0
 *           and the hottest gas's rise within 10 % of the burner run's, on
 *           each cell where both ran.
 *   lumped, layered: the burner room with its walls exchanging heat with the
 *           gas (wallConvection, the app's), radiation still off, its walls a
 *           12.7 mm gypsum board: lumped into their cells (rho scaled to the
 *           board's heat per area, as validation scenes lump boards) or
 *           one-dimensional (wallLayers, calibration plan 13.4 item 1). The
 *           closure counts the walls' heat, inertC (Ts - Ta), with the gas's and
 *           what left; accepted as the burner's: 0.9 to 1.0.
 *   soot:   the layered case with soot deposition on (calibration plan 13.4
 *           item 2). Every burner case also reports its soot's budget: the
 *           soot in the gas, on the surfaces and gone out of the domain, over
 *           the soot released.
 *   contents: (plan 16.16 (b), item 15) the porous case with the burner's
 *           cells holding class A contents of 2 kg a cell, which heat,
 *           pyrolyse and burn, and the solver's vapourEnthalpy on (1; set
 *           --solver vapourEnthalpy=0 for the item off). The closure counts
 *           the gas's heat, the contents' own, C_s (T_s - Ta), what left, and
 *           the heat that left the thermal books with the vapour, the pyrolysis
 *           endotherm and the latent heats (stats.pyrolysisEndotherm,
 *           evaporationHeat, kept only with the item on), over what was
 *           released. Reported, not judged (plan 16.17, decision 6).
 *
 *   node tools/calibration/heat-closure.mjs [--cases mix,burner,porous,lumped,layered,soot,contents] [--cells 0.20,0.27,0.34]
 *        [--horizon 60] [--solver conservative=0,expansion=0] [--json out.json]
 */
import { writeFile } from "node:fs/promises";
import path from "node:path";
import { DEFAULTS, NS, SOLID, SPECIES, createSolver, gasDensity, mixtureCp, step, substepsFor } from "../../topologicpy-web-frontend/src/core/flamescapes.js";
import { fuelsFor } from "../../topologicpy-web-frontend/src/core/fireClasses.js";
import * as V from "../../topologicpy-web-frontend/src/core/voxelize.js";

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : fallback;
};
const cases = flag("--cases", "mix,burner,porous").split(",");
const cells = flag("--cells", "0.20,0.27,0.34").split(",").map(Number);
const horizon = Number(flag("--horizon", 60));
const jsonOut = flag("--json", null);
const SOLVER = Object.fromEntries((flag("--solver", "") || "").split(",").filter(Boolean).map((kv) => kv.split("=")).map(([k, v]) => [k, Number(v)]));
// No wall exchange, no radiation: the gas alone holds the heat.
const ADIABATIC = { wallConvection: 0, emitAbove: 1e9 };
const TA = DEFAULTS.ambient;
const INERT_FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };

function box(x0, y0, z0, x1, y1, z1) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: V.MATERIAL.STONE };
}

function gridOf(lo, hi, h) {
  const n = [0, 1, 2].map((d) => Math.ceil((hi[d] - lo[d]) / h - 1e-6));
  return { nx: n[0], ny: n[1], nz: n[2], h, origin: lo, axes: [0, 1, 2], upAxis: "y", cells: n[0] * n[1] * n[2] };
}

/**
 * The gas's heat above ambient, its mass and its soot, over the open cells
 * not on the domain's shell, or over those `keep` accepts. Its density is the
 * solver's own once it has stepped (a sealed region's at its pressure,
 * pressureZones), and the gas law's at ambient pressure before (the cases
 * set T without it, and pressure zones start at ambient pressure).
 */
function inventory(sim, keep = null) {
  const { nx, ny, nz } = sim.grid;
  let heat = 0, mass = 0, soot = 0;
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === SOLID || (keep && !keep(c))) continue;
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    if (i === 0 || k === 0 || i === nx - 1 || k === nz - 1 || j === ny - 1) continue;
    const rho = sim.steps > 0 ? sim.rho[c] : gasDensity(sim.T[c], sim.Y, c * NS);
    heat += rho * sim.V * mixtureCp(sim.Y, c * NS) * (sim.T[c] - TA);
    mass += rho * sim.V;
    soot += rho * sim.V * sim.Y[c * NS + SPECIES.SOOT];
  }
  return { heat, mass, soot };
}

function run(sim, h, until, each) {
  let substeps = substepsFor(sim.P, h, 0, sim.P.dt), next = 1;
  while (sim.time < until - 1e-9) {
    step(sim, Math.min(sim.P.dt / substeps, next - sim.time));
    if (sim.time >= next - 1e-9) {
      let s = 0;
      for (const a of [sim.u, sim.v, sim.w]) for (const x of a) s = Math.max(s, Math.abs(x));
      substeps = substepsFor(sim.P, h, s, sim.P.dt);
      each?.(Math.round(sim.time));
      next += 1;
    }
  }
}

function mix(h) {
  const W = 3, H = 2.5, D = 3, t = 0.4;
  const boxes = [box(-t, -t, -t, W + t, 0, D + t), box(-t, H, -t, W + t, H + t, D + t), box(-t, 0, -t, W + t, H, 0), box(-t, 0, D, W + t, H, D + t), box(-t, 0, 0, 0, H, D), box(W, 0, 0, W + t, H, D)];
  const lo = [-t - h, -t, -t - h], hi = [W + t + h, H + t + h, D + t + h];
  const grid = gridOf(lo, hi, h);
  const fraction = V.volumeFractions(grid, boxes, { rays: V.raysFor(grid) });
  const solid = V.occupancy(grid, fraction);
  const scene = { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, fuels: { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL } };
  // Sealed (leakage []): the transport's conservation in a closed box, as before leakage (plan 13.11).
  const sim = createSolver(scene, { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, seed: 1, ...ADIABATIC, leakage: [], ...SOLVER });
  // The box's inside only: the air round it is open to the domain's sides.
  const inside = (c) => {
    const i = c % grid.nx, j = Math.floor(c / grid.nx) % grid.ny, k = Math.floor(c / (grid.nx * grid.ny));
    const x = lo[0] + (i + 0.5) * h, y = lo[1] + (j + 0.5) * h, z = lo[2] + (k + 0.5) * h;
    return x > 0 && x < W && y > 0 && y < H && z > 0 && z < D;
  };
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === SOLID || !inside(c)) continue;
    const j = Math.floor(c / grid.nx) % grid.ny;
    if (lo[1] + (j + 0.5) * h < 1.0) sim.T[c] = TA + 300;
  }
  const start = inventory(sim, inside);
  const at = {};
  run(sim, h, horizon, (s) => {
    if (s % 30 === 0 || horizon <= 10) {
      const now = inventory(sim, inside);
      at[s] = { heat: +(now.heat / start.heat).toFixed(3), mass: +(now.mass / start.mass).toFixed(3) };
    }
  });
  return { case: "mix", cell: h, startHeatMJ: +(start.heat / 1e6).toFixed(3), ratios: at };
}

/** A 12.7 mm gypsum board (FDS's gypsum plaster), as an inert material on cells of h m: lumped (rho scaled) with its layers listed. */
const board = (h) => {
  const layer = { thickness: 0.0127, rho: 1440, c: 840, k: 0.48 };
  return { name: "gypsum", rho: (layer.rho * layer.thickness) / h, c: layer.c, k: layer.k, eps: 0.9, layers: [layer] };
};

/**
 * The burner room; with `porous`, its burner's cells porous (contents of no
 * mass); with `walls` ("lumped" or "layered"), its walls gypsum boards that
 * exchange heat with the gas, lumped or one-dimensional; "soot", layered with
 * soot deposition on; with `contents`, the porous cells holding class A
 * contents of 2 kg a cell and the solver's vapourEnthalpy on (plan 16.16 (b)).
 */
function burner(h, porous = false, walls = null, contentsOn = false) {
  const W = 5, D = 4, H = 2.7, t = 0.2, door = [1.5, 2.4], doorH = 2.0, Q = 150e3, RAMP = 30;
  const boxes = [box(-t, -t, -t, W + t, 0, D + t), box(-t, H, -t, W + t, H + t, D + t), box(-t, 0, -t, W + t, H, 0), box(-t, 0, D, W + t, H, D + t), box(-t, 0, 0, 0, H, D), box(W, 0, 0, W + t, H, door[0]), box(W, 0, door[1], W + t, H, D), box(W, doorH, door[0], W + t, H, door[1])];
  const lo = [-t, -t, -t], hi = [W + t + 1.0, H + t + 0.2, D + t];
  const grid = gridOf(lo, hi, h);
  const fraction = V.volumeFractions(grid, boxes, { rays: V.raysFor(grid) });
  const solid = V.occupancy(grid, fraction);
  const at = (i, j, k) => i + grid.nx * (j + grid.ny * k);
  const cellsOf = [];
  for (let k = 0; k < grid.nz; k += 1) for (let i = 0; i < grid.nx; i += 1) {
    const x = lo[0] + (i + 0.5) * h, z = lo[2] + (k + 0.5) * h;
    if (Math.abs(x - 2.5) < 0.3 && Math.abs(z - 2) < 0.3) {
      let j = Math.floor((1e-6 - lo[1]) / h);
      while (solid[at(i, j, k)]) j += 1;
      for (let l = 0; l < 4; l += 1) if (!solid[at(i, j + l, k)]) cellsOf.push(at(i, j + l, k));
    }
  }
  // Contents of no mass make a cell porous with no fuel, water or heat capacity of its own: it burns nothing and holds no heat.
  // With contentsOn (plan 16.16 (b)), class A contents of 2 kg a cell, starting at ambient.
  const contents = contentsOn ? { cells: cellsOf, masses: cellsOf.map(() => 2) } : porous ? { cells: cellsOf, masses: cellsOf.map(() => 0) } : { cells: [], masses: [] };
  const contentsFuel = contentsOn ? fuelsFor("A").contentsFuel : INERT_FUEL;
  const scene = {
    grid, fraction, solid, contents, ignition: null, pilot: null,
    burner: { cells: cellsOf, hrr: [[0, 0], [RAMP, Q], [1e6, Q]], radiantFraction: 0, fuel: fuelsFor("A").ignitionFuel },
    fuels: { contentsFuel, ignitionFuel: INERT_FUEL },
  };
  const exchange = walls ? { emitAbove: 1e9, inert: [board(h), board(h), board(h)], wallLayers: walls === "lumped" ? 0 : 1, sootDeposition: walls === "soot" ? 1 : 0 } : ADIABATIC;
  const sim = createSolver(scene, { contentsFuel, ignitionFuel: INERT_FUEL, seed: 1, ...exchange, ...(contentsOn ? { vapourEnthalpy: 1 } : {}), ...SOLVER });
  // The contents' own heat above ambient, C_s (T_s - Ta), as the solver's solidCapacity counts it (inert part, surface layer, water).
  const contentsCells = contentsOn ? cellsOf.filter((c) => sim.kind[c] !== SOLID) : [];
  const cfContents = contentsFuel.heatCapacity ?? sim.P.fuelHeatCapacity;
  const contentsHeat = () => {
    let e = 0;
    for (const c of contentsCells) e += (sim.inertC[c] + Math.min(sim.fuelMass[c], sim.P.skinDensity * sim.area[c]) * cfContents + sim.moisture[c] * 4186) * (sim.Ts[c] - TA);
    return e;
  };
  const wallHeat = () => {
    let e = 0;
    for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] === SOLID) e += sim.inertC[c] * (sim.Ts[c] - TA);
    return e;
  };
  const start = inventory(sim);
  const rows = {};
  let peakT = sim.P.ambient;
  run(sim, h, horizon, (s) => {
    peakT = Math.max(peakT, sim.stats.maxT);
    if (s % 30 === 0) {
      const now = inventory(sim);
      const put = sim.stats.released + sim.stats.pilotHeat;
      const inWalls = wallHeat();
      // With contents (plan 16.16 (b)): their own heat, and the endotherm and latent heats (0 with the item off, which keeps no tally of them).
      const own = contentsOn ? contentsHeat() : 0;
      const sinks = contentsOn ? (sim.stats.pyrolysisEndotherm ?? 0) + (sim.stats.evaporationHeat ?? 0) : 0;
      rows[s] = {
        releasedMJ: +(put / 1e6).toFixed(3),
        gas: +((now.heat - start.heat) / put).toFixed(3),
        ...(walls ? { walls: +(inWalls / put).toFixed(3) } : {}),
        ...(contentsOn ? { contents: +(own / put).toFixed(3), sinks: +(sinks / put).toFixed(3), sinksTallied: sim.stats.pyrolysisEndotherm !== undefined, contentsReleasedMJ: +((put - (sim.burner?.released ?? 0)) / 1e6).toFixed(3), vapourEnthalpyMJ: sim.stats.vapourEnthalpy !== undefined ? +(sim.stats.vapourEnthalpy / 1e6).toFixed(4) : null, vapourMassKg: sim.stats.vapourMass !== undefined ? +sim.stats.vapourMass.toFixed(4) : null } : {}),
        left: +(sim.stats.shellHeat / put).toFixed(3),
        closure: +((now.heat - start.heat + inWalls + own + sim.stats.shellHeat + sinks) / put).toFixed(3),
        ...(contentsOn ? { closureExact: (now.heat - start.heat + inWalls + own + sim.stats.shellHeat + sinks) / put } : {}),
        maxT: Math.round(sim.stats.maxT),
        // Where a closure short of 1 can go: the mass the transport's floor added, and faces it clamped to a Courant number of 1.
        floorKg: +(sim.stats.massFloor ?? 0).toFixed(4),
        clampedFaces: sim.stats.courantClamped ?? 0,
        // Soot: released, and in the gas, on the surfaces and gone, each over it.
        soot: {
          releasedG: +(sim.stats.sootReleased * 1000).toFixed(2),
          gas: +((now.soot - start.soot) / sim.stats.sootReleased).toFixed(3),
          deposited: +(sim.stats.sootDeposited / sim.stats.sootReleased).toFixed(3),
          left: +(sim.stats.sootLeft / sim.stats.sootReleased).toFixed(3),
          closure: +((now.soot - start.soot + sim.stats.sootDeposited + sim.stats.sootLeft) / sim.stats.sootReleased).toFixed(3),
        },
      };
    }
  });
  const porousCells = porous ? cellsOf.filter((c) => sim.kind[c] !== SOLID).length : 0;
  // The hottest gas over the run, read each second.
  return { case: contentsOn ? "contents" : walls || (porous ? "porous" : "burner"), cell: h, ...(porous ? { porousCells } : {}), ...(walls ? { wallCells: sim.wall?.cells.length ?? 0 } : {}), peakT: Math.round(peakT), rows };
}

const results = [];
for (const h of cells) {
  for (const name of cases) {
    const t0 = performance.now();
    const r = name === "mix" ? mix(h) : burner(h, name === "porous" || name === "contents", ["lumped", "layered", "soot"].includes(name) ? name : null, name === "contents");
    r.wallSeconds = +((performance.now() - t0) / 1000).toFixed(1);
    results.push(r);
    console.log(JSON.stringify(r));
  }
}
// The porous burner against the plain one, on each cell where both ran: the
// closure at the horizon within 0.9 to 1.0, and the hottest gas's rise over
// ambient within 10 % of the plain burner's.
for (const h of cells) {
  const plain = results.find((r) => r.case === "burner" && r.cell === h);
  const por = results.find((r) => r.case === "porous" && r.cell === h);
  if (!plain || !por) continue;
  const closure = por.rows[Math.max(...Object.keys(por.rows).map(Number))]?.closure;
  const rise = (por.peakT - TA) / (plain.peakT - TA);
  const ok = closure >= 0.9 && closure <= 1.0 && Math.abs(rise - 1) <= 0.1;
  const verdict = { cell: h, closure, hottestRise: +rise.toFixed(3), porousPeakK: por.peakT, plainPeakK: plain.peakT, pass: ok };
  results.push({ case: "porous verdict", ...verdict });
  console.log(`porous burner, cell ${h} m: closure ${closure} (0.9 to 1.0), hottest gas's rise ${verdict.hottestRise} of the plain burner's (${por.peakT} K against ${plain.peakT} K, within 10 %): ${ok ? "passes" : "fails"}`);
}
// The walls' cases: the closure at the horizon within 0.9 to 1.0, gas, walls and what left counted.
for (const h of cells) {
  for (const name of ["lumped", "layered", "soot"]) {
    const r = results.find((x) => x.case === name && x.cell === h);
    if (!r) continue;
    const last = r.rows[Math.max(...Object.keys(r.rows).map(Number))];
    const ok = last.closure >= 0.9 && last.closure <= 1.0;
    results.push({ case: `${name} verdict`, cell: h, closure: last.closure, walls: last.walls, pass: ok });
    console.log(`${name} walls, cell ${h} m: closure ${last.closure} (0.9 to 1.0; the walls hold ${last.walls} of the heat, ${r.wallCells} one-dimensional walls): ${ok ? "passes" : "fails"}; soot closure ${last.soot.closure} (deposited ${last.soot.deposited}, gone ${last.soot.left})`);
  }
}
// The contents case (plan 16.16 (b)): its closure at each row, reported and not judged (16.17, decision 6) beside the burner cases' band of 0.9 to 1.0.
for (const r of results.filter((x) => x.case === "contents")) {
  const at = Object.entries(r.rows).filter(([t]) => Number(t) > 0).map(([t, row]) => `${t} s ${row.closure} (gas ${row.gas}, contents ${row.contents}, left ${row.left}, sinks ${row.sinks}${row.sinksTallied ? "" : ", not tallied"})`).join("; ");
  console.log(`contents, cell ${r.cell} m: closure ${at}; reported, not judged (the burner cases' band is 0.9 to 1.0)`);
}
if (jsonOut) {
  await writeFile(path.resolve(jsonOut), JSON.stringify({ generated: new Date().toISOString(), solver: SOLVER, adiabatic: ADIABATIC, results }, null, 1));
  console.log(`wrote ${jsonOut}`);
}
