#!/usr/bin/env node
/**
 * Item 16's second attempt: the diagnosis of the open finding of plan 16.22
 * (the fingerprint tool's pilot room releases 0.488 MJ with the item off and
 * 0.090 MJ with it on), and of the design phase's smaller drop (the GPU
 * check's design phase, its CPU side: 78.33 MJ off, 74.16 MJ on). A
 * diagnosis tool: it changes no solver file and judges nothing.
 *
 * It copies topologicpy-web-frontend/src/core into a temporary folder and
 * patches the copy's flamescapes.js with counters only: the heat of the
 * solids' oxidation and of the gas phase by cell, the pyrolysate vapour and
 * the water evaporated, the oxidation's kinetic rate and its O2 cap in one
 * watched cell, and an export of the step's stage list, so that a stage can
 * be measured on its own. No counter changes a value the solver computes;
 * the tool steps the branch's own solver (flamescapes.js step) beside the
 * copy and prints whether their released heat is the same. With --form
 * linear the copy's item asks dn/n in place of ln(1 + dn/n) (a variant for
 * the diagnosis, not the method), and that run is not compared.
 *
 *   node tools/source-expansion-diagnose.mjs [--case pilot|design] [--item 0|1]
 *        [--dt 0.1] [--form log|linear] [--json out.json]
 *
 * pilot: the fingerprint tool's room with its 200 kW pilot (tools/flamescapes-fingerprint.mjs),
 *   30 s in steps of --dt; the pilot cell watched stage by stage.
 * design: tools/flamescapes-gpu-check.mjs's design phase without a sprinkler, its CPU side, stepped as
 *   runScene steps it (frames of 5 s, steps cut by the last frame's fastest gas), 150 s; the flow
 *   through the room's opening measured at the start of each transport.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const CORE = path.resolve(HERE, "../topologicpy-web-frontend/src/core");
const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 && args[i + 1] !== undefined ? args[i + 1] : fallback;
};
const CASE = flag("--case", "pilot");
const ITEM = Number(flag("--item", "1"));
const DT = Number(flag("--dt", "0.1"));
const FORM = flag("--form", "log");
const JSON_OUT = flag("--json", null);
if (!["pilot", "design"].includes(CASE) || !["log", "linear"].includes(FORM)) throw new Error("--case pilot|design, --form log|linear");

// ---- the patched copy
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "source-expansion-diagnose-"));
fs.cpSync(CORE, tmp, { recursive: true });
process.on("exit", () => fs.rmSync(tmp, { recursive: true, force: true }));
const file = path.join(tmp, "flamescapes.js");
let text = fs.readFileSync(file, "utf8");
// The checkout may end its lines with CRLF.
const EOL = text.includes("\r\n") ? "\r\n" : "\n";
const patch = (from, to) => {
  const at = text.indexOf(from);
  if (at < 0 || text.indexOf(from, at + 1) >= 0) throw new Error(`patch: the text to patch is not found once: ${from}`);
  text = text.replace(from, to);
};
patch("addGas(sim, gcell, SPECIES.H2O, dw);", "addGas(sim, gcell, SPECIES.H2O, dw); if (sim.diag) sim.diag.water += dw;");
patch("dOx = Math.min(dOx, o2 / st.o2);", "const diagKinetic = dOx; dOx = Math.min(dOx, o2 / st.o2); if (sim.diag && c === sim.diag.watch) sim.diag.w = { kinetic: diagKinetic, cap: o2 / st.o2, o2 };");
patch(`released += heat;${EOL}        burnt += dOx;`, `released += heat; if (sim.diag) { sim.diag.ox += heat; sim.diag.oxCell[c] += heat; }${EOL}        burnt += dOx;`);
patch(`released += heat;${EOL}          burnt += dF;`, `released += heat; if (sim.diag) { sim.diag.gas += heat; sim.diag.gasCell[c] += heat; }${EOL}          burnt += dF;`);
patch("addGas(sim, gcell, SPECIES.FUEL, dPy * P.pyrolysisFuel);", "addGas(sim, gcell, SPECIES.FUEL, dPy * P.pyrolysisFuel); if (sim.diag) sim.diag.vapour += dPy * P.pyrolysisFuel;");
if (FORM === "linear") patch("A[c] += Math.log1p(moles.dn / moles.n);", "A[c] += moles.dn / moles.n;");
text += "\n// source-expansion-diagnose: the stage list, for measuring a stage on its own.\nexport { STAGES };\n";
fs.writeFileSync(file, text);
const imp = (dir, f) => import(pathToFileURL(path.join(dir, f)).href);
const V = await imp(tmp, "voxelize.js");
const F = await imp(tmp, "flamescapes.js");
const R = await imp(tmp, "flamescapesRun.js");
const FC = await imp(tmp, "fireClasses.js");
// The branch's own solver, for the check that the counters change nothing.
const Fb = await imp(CORE, "flamescapes.js");

// ---- the scenes
function box(x0, y0, z0, x1, y1, z1) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: V.MATERIAL.STONE };
}
const W = 5, D = 4, H = 2.7, t = 0.2;
const meshes = [box(-t, -t, -t, W + t, 0, D + t), box(-t, H, -t, W + t, H + t, D + t), box(-t, 0, -t, W + t, H, 0), box(-t, 0, D, W + t, H, D + t), box(-t, 0, 0, 0, H, D), box(W, 0, 0, W + t, H, 1.5), box(W, 0, 2.4, W + t, H, D), box(W, 2.0, 1.5, W + t, H, 2.4)];
let scene, fuels, watch;
if (CASE === "pilot") {
  // tools/flamescapes-fingerprint.mjs's first case.
  const geometry = { floors: [meshes[0]], roofs: [meshes[1]], walls: meshes.slice(2), stairs: [], obstacles: [] };
  const { contentsFuel, ignitionFuel, item } = FC.fuelsFor("A");
  scene = R.buildScene(geometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 30000, contentsFuel, ignitionFuel, item, designFire: null, fireLoad: 780e6, seed: 1 });
  scene.pilot = { ...scene.pilot, power: 200000, temperature: undefined, duration: 60 };
  fuels = { contentsFuel: scene.fuels.contentsFuel, ignitionFuel: scene.fuels.ignitionFuel };
  watch = scene.pilot.cells[0];
} else {
  // tools/flamescapes-gpu-check.mjs's design phase (room(0.25, 200000), a fast t-squared 5 kg item, no head).
  const classA = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: true, ignitionTemperature: 300 };
  const grid = V.gridFor(meshes, { upAxis: "y", cell: 0.25, margin: 3, headroom: 3, maxCells: 200000 });
  const fraction = V.volumeFractions(grid, meshes, { rays: V.raysFor(grid) });
  const solid = V.occupancy(grid, fraction);
  const cells = V.interiorCells(grid, fraction, { ceiling: 5, layers: 2 });
  const fuel = V.interiorFuel(grid, cells, { fireLoad: 780e6, heatOfCombustion: 17.5e6, spread: 0.3, layers: 2, seed: 3 });
  const at = (a, b, c) => Math.floor((a - grid.origin[0]) / grid.h) + grid.nx * (Math.floor((b - grid.origin[1]) / grid.h) + grid.ny * Math.floor((c - grid.origin[2]) / grid.h));
  const ign = at(2.5, 0.1, 2.0);
  const fire = R.itemBurner(grid, solid, ign, { alpha: 0.0469, growth: "fast", item: { mass: 5, area: 1 }, fuel: classA });
  const under = new Set(fire.layers.flat());
  const keep = [];
  for (let q = 0; q < cells.length; q += 1) if (!under.has(cells[q])) keep.push(q);
  scene = { grid, fraction, solid, contents: { cells: keep.map((q) => cells[q]), masses: keep.map((q) => fuel.masses[q]) }, ignition: { cell: ign, mass: 2, designFire: fire.design }, pilot: null, burner: fire, fuels: { contentsFuel: classA, ignitionFuel: classA } };
  fuels = { contentsFuel: classA, ignitionFuel: classA };
  watch = -1;
}
const options = { ...fuels, embers: false, dt: 0.1, seed: 1, sourceExpansion: ITEM };
const sim = F.createSolver(scene, options);
// The branch's solver beside the copy, except for the linear variant, whose run differs from the branch's by design.
const compare = !(FORM === "linear" && ITEM);
const base = compare ? Fb.createSolver(scene, options) : null;
const N = sim.N, NS = F.NS, SP = F.SPECIES, g = sim.grid, h = g.h, Vc = sim.V;
sim.diag = { ox: 0, gas: 0, vapour: 0, water: 0, oxCell: new Float64Array(N), gasCell: new Float64Array(N), watch, w: null };
const ijk = (c) => [c % g.nx, Math.floor(c / g.nx) % g.ny, Math.floor(c / (g.nx * g.ny))];
const at = (i, j, k) => i + g.nx * (j + g.ny * k);
const uA = (a, b, c) => a + (g.nx + 1) * (b + g.ny * c), vA = (a, b, c) => a + g.nx * (b + (g.ny + 1) * c), wA = (a, b, c) => a + g.nx * (b + g.ny * c);
const shell = (c) => {
  const [i, j, k] = ijk(c);
  return i === 0 || k === 0 || i === g.nx - 1 || k === g.nz - 1 || j === g.ny - 1;
};
// The domain's gas by species (kg), for the stages measured.
const species = () => {
  const s = new Float64Array(NS + 1);
  for (let c = 0; c < N; c += 1) {
    if (sim.kind[c] === F.SOLID) continue;
    const m = sim.rho[c] * Vc;
    s[NS] += m;
    for (let q = 0; q < NS; q += 1) s[q] += m * sim.Y[c * NS + q];
  }
  return s;
};
const deleted = new Float64Array(NS + 1); // the density2 stage's change, summed
const chemistry = new Float64Array(NS + 1); // the chemistry stage's change, summed
let asked = 0, own = 0, largestA = 0; // the volume the item asks (V A) and the moles' own volume (V (e^A - 1)), open cells off the shell
// The watched cell's faces: [array, face, sign of outward flow].
const faces = (c) => {
  const [i, j, k] = ijk(c);
  return [[sim.u, uA(i, j, k), -1], [sim.u, uA(i + 1, j, k), 1], [sim.v, vA(i, j, k), -1], [sim.v, vA(i, j + 1, k), 1], [sim.w, wA(i, j, k), -1], [sim.w, wA(i, j, k + 1), 1]];
};
const o2Of = (c) => sim.Y[c * NS + SP.O2] * sim.rho[c] * Vc;
// The design room's opening: the x faces through its door wall where both cells are open.
let door = null, inRoom = null;
if (CASE === "design") {
  const cellOf = (x, y, z) => [Math.floor((x - g.origin[0]) / h), Math.floor((y - g.origin[1]) / h), Math.floor((z - g.origin[2]) / h)];
  const [, jw, kw] = cellOf(5.1, 1.0, 3.0);
  let iw = -1;
  for (let i = 0; i < g.nx; i += 1) if (sim.kind[at(i, jw, kw)] === F.SOLID && g.origin[0] + (i + 0.5) * h > 4.5) iw = i;
  door = { iw, faces: [] };
  for (let k = 0; k < g.nz; k += 1) for (let j = 0; j < g.ny; j += 1) if (sim.kind[at(iw, j, k)] !== F.SOLID && sim.kind[at(iw + 1, j, k)] !== F.SOLID) door.faces.push([j, k]);
  inRoom = new Uint8Array(N);
  for (let c = 0; c < N; c += 1) {
    const [i, j, k] = ijk(c);
    const x = g.origin[0] + (i + 0.5) * h, y = g.origin[1] + (j + 0.5) * h, z = g.origin[2] + (k + 0.5) * h;
    if (x > 0 && x < W && y > 0 && y < H && z > 0 && z < D && sim.kind[c] !== F.SOLID) inRoom[c] = 1;
  }
}
const rows = [];
let row = null;
const newRow = () => ({ ox: 0, watchOx: 0, o2In: 0, capSteps: 0, steps: 0, inflow: 0, outflow: 0, facesIn: 0, Ddt: 0, doorAir: 0, doorO2: 0, doorOut: 0, hotPorous: 0, hotBlocked: 0 });
let watchOx0 = 0;
function step(dt) {
  if (sim.P.pressureZones > 0 && sim.zones === undefined) F.zoneState(sim);
  sim.diag.w = null;
  let o2Before = 0;
  for (const [name, fn] of F.STAGES) {
    let before = null;
    if (name === "chemistry" || name === "density2") before = species();
    if (name === "advect") {
      if (watch >= 0) {
        o2Before = o2Of(watch);
        for (const [arr, f, sgn] of faces(watch)) {
          const cn = Math.min(1, (Math.abs(arr[f]) * dt) / h);
          if (arr[f] * sgn < 0) {
            row.inflow += cn;
            row.facesIn += 1;
          } else row.outflow += cn;
        }
      }
      if (door) {
        for (const [j, k] of door.faces) {
          const u = sim.u[uA(door.iw + 1, j, k)];
          const vol = Math.abs(u) * dt * h * h;
          if (u < 0) {
            const up = at(door.iw + 1, j, k);
            row.doorAir += vol * sim.rho[up];
            row.doorO2 += vol * sim.rho[up] * sim.Y[up * NS + SP.O2];
          } else row.doorOut += vol;
        }
        for (let c = 0; c < N; c += 1) {
          if (!(sim.kind[c] === F.POROUS && sim.fuelMass[c] > 0 && sim.Ts[c] > 600)) continue;
          row.hotPorous += 1;
          let nIn = 0;
          for (const [arr, f, sgn] of faces(c)) if (arr[f] * sgn < 0) nIn += 1;
          if (nIn === 0) row.hotBlocked += 1;
        }
      }
    }
    if (name === "expansionEnd" && sim.sourceExpand) {
      const A = sim.sourceExpand;
      for (let c = 0; c < N; c += 1) {
        const a = A[c];
        if (a === 0 || sim.kind[c] === F.SOLID || shell(c)) continue;
        const x = FORM === "linear" ? a : Math.expm1(a);
        asked += Vc * a;
        own += Vc * x;
        if (x > largestA) largestA = x;
      }
    }
    fn(sim, dt);
    if (name === "advect" && watch >= 0) row.o2In += o2Of(watch) - o2Before;
    if (name === "expansionEnd" && watch >= 0) row.Ddt += sim.work.expand[watch] * dt;
    if (before) {
      const after = species();
      const acc = name === "chemistry" ? chemistry : deleted;
      for (let q = 0; q <= NS; q += 1) acc[q] += after[q] - before[q];
    }
  }
  let maxT = sim.P.ambient;
  for (let c = 0; c < N; c += 1) if (sim.kind[c] !== F.SOLID && sim.T[c] > maxT) maxT = sim.T[c];
  sim.stats.maxT = maxT;
  sim.time += dt;
  sim.steps += 1;
  row.steps += 1;
  if (sim.diag.w && sim.diag.w.kinetic > sim.diag.w.cap) row.capSteps += 1;
  if (base) Fb.step(base, dt);
}
const out = { case: CASE, item: ITEM, dt: DT, form: FORM, windows: [] };
const windowEnds = CASE === "pilot" ? [5, 10, 20, 30] : [100, 130, 150];
let lastOx = 0, w0 = 0;
const closeWindow = (end) => {
  row.ox = sim.diag.ox + sim.diag.gas - lastOx;
  lastOx = sim.diag.ox + sim.diag.gas;
  if (watch >= 0) {
    row.watchOx = sim.diag.oxCell[watch] - watchOx0;
    watchOx0 = sim.diag.oxCell[watch];
  }
  out.windows.push({ from: w0, to: end, ...row });
  w0 = end;
  row = newRow();
};
row = newRow();
if (CASE === "pilot") {
  const n = Math.round(30 / DT);
  let wi = 0;
  for (let s = 0; s < n; s += 1) {
    step(DT);
    if (wi < windowEnds.length && sim.time >= windowEnds[wi] - 1e-9) closeWindow(windowEnds[wi++]);
  }
} else {
  let speed = 0, wi = 0;
  for (let k = 0; k < 30; k += 1) {
    const end = (k + 1) * 5;
    const substeps = F.substepsFor(sim.P, h, speed, 0.1);
    while (sim.time < end - 1e-9) step(Math.min(0.1 / substeps, end - sim.time));
    speed = F.healthReadings(sim, g, sim.P, Vc).maxSpeed;
    if (wi < windowEnds.length && end >= windowEnds[wi]) closeWindow(windowEnds[wi++]);
  }
}
// ---- report
const kJ = (x) => (x / 1e3).toFixed(1), MJ = (x) => (x / 1e6).toFixed(4), gr = (x) => (x * 1e3).toFixed(1);
const check = base ? `the branch's own solver: ${MJ(base.stats.released)} MJ, ${sim.stats.released === base.stats.released ? "the same" : "DIFFERENT: the counters changed the run"}` : "the linear variant: not compared with the branch's solver";
console.log(`${CASE}, item ${ITEM ? "on" : "off"}, dt ${DT}, form ${FORM}: released ${MJ(sim.stats.released)} MJ (${check})`);
let watchOx = 0, otherOx = 0;
for (let c = 0; c < N; c += 1) {
  if (c === watch) watchOx += sim.diag.oxCell[c];
  else otherOx += sim.diag.oxCell[c];
}
if (CASE === "pilot") console.log(`  the solids' oxidation ${kJ(sim.diag.ox)} kJ (the pilot cell ${kJ(watchOx)}, the others ${kJ(otherOx)}); the gas phase ${kJ(sim.diag.gas)} kJ; pilot heat ${MJ(sim.stats.pilotHeat)} MJ`);
else console.log(`  the burner ${MJ(sim.burner.released)} MJ; the contents ${MJ(sim.stats.released - sim.burner.released)} MJ: oxidation ${MJ(sim.diag.ox)}, the gas phase ${MJ(sim.diag.gas)}`);
console.log(`  pyrolysate vapour ${gr(sim.diag.vapour)} g, water evaporated ${gr(sim.diag.water)} g; the chemistry stage's change of the domain's O2 ${gr(chemistry[SP.O2])} g; the density2 stage's change of the vapour ${gr(deleted[SP.FUEL])} g, of the water ${gr(deleted[SP.H2O])} g, of all gas ${gr(deleted[NS])} g`);
if (ITEM) console.log(`  the item asked ${asked.toFixed(3)} m3 of the moles' own ${own.toFixed(3)} m3 (${(asked / Math.max(own, 1e-30)).toFixed(3)}); the largest dn/n a step ${largestA.toFixed(3)}; sourceVolume ${sim.stats.sourceVolume.toFixed(3)} m3, sourceMoles ${sim.stats.sourceMoles.toFixed(2)} mol`);
console.log(`  face clamps (courantClamped) ${sim.stats.courantClamped}`);
for (const r of out.windows) {
  const s = Math.max(1, r.steps);
  if (CASE === "pilot") console.log(`  ${r.from} to ${r.to} s: released ${kJ(r.ox)} kJ, the pilot cell's oxidation ${kJ(r.watchOx)} kJ; O2 the transport brought it ${((r.o2In / s) * 1e3).toFixed(3)} g a step; its O2 cap bound in ${((100 * r.capSteps) / s).toFixed(0)} % of steps; its faces: in ${(r.inflow / s).toFixed(3)}, out ${(r.outflow / s).toFixed(3)} cell volumes a step, ${(r.facesIn / s).toFixed(2)} faces in; D dt ${(r.Ddt / s).toFixed(3)}`);
  else console.log(`  ${r.from} to ${r.to} s: the contents released ${MJ(r.ox)} MJ; the opening let in ${r.doorAir.toFixed(2)} kg of air, ${gr(r.doorO2)} g of O2, and let out ${r.doorOut.toFixed(2)} m3; hot porous fuel cells (T_s > 600 K) with every face outward: ${((100 * r.hotBlocked) / Math.max(1, r.hotPorous)).toFixed(1)} % of ${r.hotPorous} cell-steps`);
}
if (CASE === "pilot") {
  let vap = 0, o2box = 0;
  const [pi, pj, pk] = ijk(watch);
  for (let c = 0; c < N; c += 1) {
    if (sim.kind[c] === F.SOLID) continue;
    vap += sim.Y[c * NS + SP.FUEL] * sim.rho[c] * Vc;
    const [i, j, k] = ijk(c);
    if (Math.abs(i - pi) <= 3 && Math.abs(j - pj) <= 3 && Math.abs(k - pk) <= 3) o2box += o2Of(c);
  }
  console.log(`  at ${sim.time.toFixed(0)} s the gas holds ${gr(vap)} g of vapour; the box of 7 cells a side about the pilot cell holds ${gr(o2box)} g of O2; the pilot cell's T_s ${sim.Ts[watch].toFixed(1)} K, lit at ${sim.ignitedAt[watch].toFixed(1)} s`);
}
if (CASE === "design") {
  let o2 = 0, vap = 0;
  for (let c = 0; c < N; c += 1) if (inRoom[c]) {
    o2 += o2Of(c);
    vap += sim.Y[c * NS + SP.FUEL] * sim.rho[c] * Vc;
  }
  console.log(`  at ${sim.time.toFixed(0)} s the room holds ${gr(o2)} g of O2 and ${gr(vap)} g of vapour; burnt ${gr(sim.stats.burnt)} g`);
}
if (JSON_OUT) fs.writeFileSync(JSON_OUT, JSON.stringify({ ...out, released: sim.stats.released, ox: sim.diag.ox, gas: sim.diag.gas, asked, own, largestA, deleted: Array.from(deleted), chemistry: Array.from(chemistry) }));
