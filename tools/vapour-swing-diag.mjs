#!/usr/bin/env node
/**
 * The diagnosis of the swing that item 15's first attempt showed in its check
 * (g) (wiki/research/fire-calibration-plan-2026-11-11.md 16.18, and 16.26
 * part 1): with vapourEnthalpy on, the heat release of the fire next to the
 * flooded room of suppressionSystems.test.mjs ("the agent stays in its room;
 * a fire next door burns as it would") swings frame by frame. Reported only;
 * no line here is a check of the item, and nothing in the solver changes.
 * Every run is on the CPU and repeats exactly.
 *
 *   node tools/vapour-swing-diag.mjs [--part frames,flood,fixed,steps,tallies,rooms] [--json out.json]
 *
 * Parts:
 *   frames   the test's free fire (its scene: two rooms, 0.35 m cells, class
 *            A, the fire at 7.2, 0.75, 2), item on and off, stepped as
 *            runScene steps it (flamescapesRun.js 822 to 831): per 5 s frame
 *            the substeps, the heat release and the fastest gas at its end;
 *   flood    the test's flooded run (room 1 flooded from 0 s), likewise;
 *   fixed    both runs through runScene at one step throughout: dt 0.1 s
 *            with maxSubsteps 1, dt 0.05 s and dt 0.025 s, item on and off;
 *   steps    the free fire at a fixed 0.1 s, item on and off: the step's
 *            heat release from 30 to 60 s, its lag-1 autocorrelation and its
 *            mean change from step to step;
 *   tallies  the free fire at fixed steps of 0.1, 0.05 and 0.025 s, item
 *            off, 30 s, through a copy of src/core in the system's temporary
 *            folder with counters added to its chemistry (no line of its
 *            arithmetic changed): the oxidation's heat, the share in which
 *            dOx = o2 / st.o2 binds, and the oxygen the capped cells held;
 *            then 30 s at 0.1 s with single stages, or groups, subcycled
 *            twice at 0.05 s;
 *   rooms    tools/flamescapes-fingerprint.mjs's two rooms stepped as
 *            runScene steps them, item on and off (the pilot room 300 s, the
 *            design-fire room 600 s); then, item off, one step throughout:
 *            the pilot room at 1 and 2 substeps (150 s), the design-fire room
 *            at 1 and 2 (300 s) and at 4 (200 s).
 * The default is every part but rooms. Cost, on a loaded machine: frames,
 * flood and fixed about 10 minutes; tallies about 10; rooms several hours.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const core = path.resolve(here, "../topologicpy-web-frontend/src/core");
const args = process.argv.slice(2);
const flag = (name, dflt) => {
  const i = args.indexOf(name);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : dflt;
};
const parts = new Set(flag("--part", "frames,flood,fixed,steps,tallies").split(","));
const jsonOut = flag("--json", null);
const report = { tool: "tools/vapour-swing-diag.mjs", plan: "16.18, 16.26", parts: {} };

async function load(dir) {
  const imp = (f) => import(pathToFileURL(path.join(dir, f)).href);
  return { V: await imp("voxelize.js"), F: await imp("flamescapes.js"), R: await imp("flamescapesRun.js"), FC: await imp("fireClasses.js"), SS: await imp("suppressionSystems.js") };
}
const M = await load(core);

function box(V, x0, y0, z0, x1, y1, z1) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: V.MATERIAL.STONE };
}
/** The unit test's two rooms (suppressionSystems.test.mjs 117 to 135) and its fire next door. */
function nextDoor(m) {
  const b = (...a) => box(m.V, ...a);
  const W = 5, D = 4, H = 2.7, W2 = 9.2, t = 0.2;
  const geometry = {
    walls: [b(-t, 0, -t, W2 + t, H, 0), b(-t, 0, D, W2 + t, H, D + t), b(-t, 0, 0, 0, H, D), b(W2, 0, 0, W2 + t, H, D), b(W, 0, 0, W + t, H, 1.5), b(W, 0, 2.4, W + t, H, D), b(W, 2.0, 1.5, W + t, H, 2.4)],
    floors: [b(-t, -t, -t, W2 + t, 0, D + t)], roofs: [b(-t, H, -t, W2 + t, H + t, D + t)], stairs: [], obstacles: [],
  };
  const { contentsFuel, ignitionFuel, item } = m.FC.fuelsFor("A");
  return m.R.buildScene(geometry, { fire: [7.2, 0.75, 2], maxCells: 30000, minCell: 0.35, maxCell: 0.35, contentsFuel, ignitionFuel, item });
}
const room1 = (m) => m.SS.rectangleRoom({ id: "r1", name: "SERVER RM", x0: 0, z0: 0, x1: 5, z1: 4, floor: 0, ceiling: 2.7 });
const nodes = Float32Array.from([2.5, 0.75, 2, 1, 0.75, 1, 4.5, 0.75, 3.5, 7, 0.75, 2]);
/** tools/flamescapes-fingerprint.mjs's two rooms (24 to 45). */
function fingerprintRoom(m, which) {
  const b = (...a) => box(m.V, ...a);
  const W = 5, D = 4, H = 2.7, t = 0.2;
  const geometry = {
    floors: [b(-t, -t, -t, W + t, 0, D + t)], roofs: [b(-t, H, -t, W + t, H + t, D + t)],
    walls: [b(-t, 0, -t, W + t, H, 0), b(-t, 0, D, W + t, H, D + t), b(-t, 0, 0, 0, H, D), b(W, 0, 0, W + t, H, 1.5), b(W, 0, 2.4, W + t, H, D), b(W, 2.0, 1.5, W + t, H, 2.4)],
    stairs: [], obstacles: [],
  };
  const { contentsFuel, ignitionFuel, item } = m.FC.fuelsFor("A");
  if (which === "pilot") {
    const s = m.R.buildScene(geometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 30000, contentsFuel, ignitionFuel, item, designFire: null, fireLoad: 780e6, seed: 1 });
    s.pilot = { ...s.pilot, power: 200000, temperature: undefined, duration: 60 };
    return s;
  }
  return m.R.buildScene(geometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 30000, contentsFuel, ignitionFuel, item, designFire: m.FC.designFireFor("A", "class"), fireLoad: 780e6, seed: 1 });
}
const solver = (m, scene, on, extra = {}) => m.F.createSolver(scene, { contentsFuel: scene.fuels.contentsFuel, ignitionFuel: scene.fuels.ignitionFuel, embers: false, dt: m.F.DEFAULTS.dt, seed: 1, ...(on ? { vapourEnthalpy: 1 } : {}), ...extra });

/** Steps sim as runScene steps it (substeps per frame from the frame before's fastest gas), or at `fixed` substeps; per frame the substeps, kW and fastest gas. */
function byFrames(m, sim, horizon, { fixed = 0, sys = null } = {}) {
  const dt = sim.P.dt;
  let speed = 0, prev = 0;
  const frames = [];
  for (let k = 0; k < Math.round(horizon / 5); k += 1) {
    const end = (k + 1) * 5;
    const substeps = fixed || m.F.substepsFor(sim.P, sim.grid.h, speed, dt);
    while (sim.time < end - 1e-9) m.F.step(sim, Math.min(dt / substeps, end - sim.time));
    speed = m.F.healthReadings(sim, sim.grid, sim.P, sim.V).maxSpeed;
    if (sys) m.R.systemsFrame(sys, { t1: end, vis: m.R.readNodes(sim, sys.detectorCells).vis });
    frames.push({ frame: k + 1, substeps, kW: (sim.stats.released - prev) / 5000, speed });
    prev = sim.stats.released;
  }
  return { frames, released: sim.stats.released, h: sim.grid.h, threshold: (sim.P.cfl * sim.grid.h) / dt };
}
const line = (r) => r.frames.map((f) => `${f.frame}:${f.substeps}/${f.kW.toFixed(1)}/${f.speed.toFixed(2)}`).join(" ");
const MJ = (j) => `${(j / 1e6).toFixed(3)} MJ`;

if (parts.has("frames") || parts.has("flood")) {
  for (const which of ["free", "flood"]) {
    if (!parts.has(which === "free" ? "frames" : "flood")) continue;
    for (const on of [true, false]) {
      const scene = nextDoor(M);
      const sim = solver(M, scene, on);
      let sys = null;
      if (which === "flood") {
        sys = M.R.systemsRun(scene, sim, { rooms: [{ ...room1(M), system: "clean-agent", params: { releaseAt: 0 } }] }, "y");
        sim.systems = sys;
      }
      const r = byFrames(M, sim, 60, { sys });
      report.parts[`${which}-${on ? "on" : "off"}`] = r;
      console.log(`${which}, item ${on ? "on" : "off"} (h ${r.h} m, threshold ${r.threshold.toFixed(2)} m/s): released ${MJ(r.released)}; frame:substeps/kW/fastest gas m/s ${line(r)}`);
    }
  }
}

if (parts.has("fixed")) {
  const rows = [];
  for (const [dt, maxSubsteps] of [[0.1, 1], [0.05, 8], [0.025, 8]]) {
    for (const on of [true, false]) {
      const run = (systems) => M.R.runScene(nextDoor(M), { nodes, horizon: 60, frameSeconds: 5, particles: 0, systems, dt, solverOptions: { ...(on ? { vapourEnthalpy: 1 } : {}), maxSubsteps } });
      const free = run(null), flood = run({ rooms: [{ ...room1(M), system: "clean-agent", params: { releaseAt: 0 } }] });
      const row = { dt, on, free: free.stats.released, flood: flood.stats.released, ratio: flood.stats.released / free.stats.released, substeps: [free.health.substeps, flood.health.substeps] };
      rows.push(row);
      console.log(`fixed step ${dt} s, item ${on ? "on" : "off"}: free ${MJ(row.free)}, flooded ${MJ(row.flood)}, flooded over free ${row.ratio.toFixed(4)} (most substeps ${row.substeps.join(", ")})`);
    }
  }
  report.parts.fixed = rows;
}

if (parts.has("steps")) {
  const out = {};
  for (const on of [true, false]) {
    const sim = solver(M, nextDoor(M), on);
    const q = [];
    while (sim.time < 60 - 1e-9) {
      const r0 = sim.stats.released;
      M.F.step(sim, 0.1);
      if (sim.time > 30 + 1e-9) q.push((sim.stats.released - r0) / 0.1 / 1000);
    }
    const n = q.length, mean = q.reduce((s, x) => s + x, 0) / n;
    let v = 0, c1 = 0, d = 0;
    for (let i = 0; i < n; i += 1) v += (q[i] - mean) ** 2;
    for (let i = 1; i < n; i += 1) { c1 += (q[i] - mean) * (q[i - 1] - mean); d += Math.abs(q[i] - q[i - 1]); }
    out[on ? "on" : "off"] = { mean, lag1: c1 / v, step: d / (n - 1) / mean };
    console.log(`steps, item ${on ? "on" : "off"}, fixed 0.1 s, 30 to 60 s: mean ${mean.toFixed(0)} kW, lag-1 autocorrelation ${(c1 / v).toFixed(3)}, mean step-to-step change ${((100 * d) / (n - 1) / mean).toFixed(1)} % of the mean`);
  }
  report.parts.steps = out;
}

if (parts.has("tallies")) {
  // A copy of src/core with counters in its chemistry, in the system's temporary folder.
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vapour-swing-"));
  for (const f of fs.readdirSync(core)) if (f.endsWith(".js")) fs.copyFileSync(path.join(core, f), path.join(dir, f));
  let s = fs.readFileSync(path.join(dir, "flamescapes.js"), "utf8");
  const CRLF = s.includes("\r\n");
  const rep = (a, b) => {
    if (CRLF) { a = a.split("\n").join("\r\n"); b = b.split("\n").join("\r\n"); }
    const count = s.split(a).length - 1;
    if (count !== 1) throw new Error(`tallies: anchor found ${count} times: ${a.slice(0, 60)}`);
    s = s.replace(a, b);
  };
  const D = "(sim.diag ??= { ox: 0, oxCapped: 0, capped: 0, o2: 0, gas: 0 })";
  const tally = `{ const d = ${D}; d.ox += heat; if (dOx >= (o2 / st.o2) * (1 - 1e-9)) { d.oxCapped += heat; d.capped += 1; d.o2 += o2; d.gas += gasMass; } }\n`;
  rep("        released += heat;\n        burnt += dOx;\n", "        released += heat;\n        burnt += dOx;\n        " + tally);
  rep("      out.heat = heat;\n      out.burnt = dOx;\n", "      out.heat = heat;\n      out.burnt = dOx;\n      " + tally);
  rep("const STAGES = [", "export const STAGES = [");
  fs.writeFileSync(path.join(dir, "flamescapes.js"), s);
  const T = await load(dir);
  const rows = [];
  for (const dt of [0.1, 0.05, 0.025]) {
    const sim = solver(T, nextDoor(T), false, { dt });
    let p = { released: 0, ox: 0, oxCapped: 0, capped: 0, o2: 0, gas: 0 };
    for (let k = 0; k < 6; k += 1) {
      const end = (k + 1) * 5;
      while (sim.time < end - 1e-9) T.F.step(sim, Math.min(dt, end - sim.time));
      const d = { released: sim.stats.released, ...(sim.diag || {}) };
      const f = {};
      for (const key of Object.keys(p)) f[key] = (d[key] || 0) - p[key];
      p = { released: d.released, ox: d.ox || 0, oxCapped: d.oxCapped || 0, capped: d.capped || 0, o2: d.o2 || 0, gas: d.gas || 0 };
      rows.push({ dt, end, ...f });
      console.log(`tallies, item off, fixed ${dt} s, ${end - 5} to ${end} s: released ${(f.released / 5000).toFixed(0)} kW, oxidation ${(f.ox / 5000).toFixed(0)} kW, of it capped by the cell's oxygen ${(f.oxCapped / 5000).toFixed(0)} kW in ${f.capped} cell-steps, which held ${f.capped ? ((1000 * f.o2) / f.capped).toFixed(3) : "-"} g of oxygen a step (Y_O2 ${f.gas ? (f.o2 / f.gas).toFixed(4) : "-"})`);
    }
  }
  // 30 s at 0.1 s with the named stages subcycled twice at 0.05 s.
  const groups = { none: [], chemistry: ["chemistry"], sources: ["pilot", "particles", "radiation", "particleToGrid", "chemistry", "spray", "foamWet", "cullFlameFront", "conduct", "walls", "deposition"], transport: ["advect", "buoyancy", "vorticity", "diffuse"] };
  const sub = {};
  for (const [name, list] of Object.entries(groups)) {
    const sim = solver(T, nextDoor(T), false);
    const set = new Set(list);
    while (sim.time < 30 - 1e-9) {
      if (sim.P.pressureZones > 0 && sim.zones === undefined) T.F.zoneState(sim);
      for (const [stage, fn] of T.F.STAGES) {
        if (set.has(stage)) { fn(sim, 0.05); fn(sim, 0.05); } else fn(sim, 0.1);
      }
      let maxT = sim.P.ambient;
      for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== T.F.SOLID && sim.T[c] > maxT) maxT = sim.T[c];
      sim.stats.maxT = maxT;
      sim.time += 0.1;
      sim.steps += 1;
    }
    sub[name] = sim.stats.released;
    console.log(`tallies, item off, 30 s at 0.1 s, subcycled twice at 0.05 s: ${name} (${list.join(", ") || "none"}): released ${MJ(sim.stats.released)}`);
  }
  report.parts.tallies = { rows, subcycled: sub };
  fs.rmSync(dir, { recursive: true, force: true });
}

if (parts.has("rooms")) {
  const out = {};
  for (const [which, horizon] of [["pilot", 300], ["design", 600]]) {
    for (const on of [true, false]) {
      const r = byFrames(M, solver(M, fingerprintRoom(M, which), on), horizon);
      out[`${which}-${on ? "on" : "off"}`] = r;
      const changes = r.frames.slice(1).filter((f, i) => f.substeps !== r.frames[i].substeps).length;
      console.log(`rooms, ${which}, item ${on ? "on" : "off"} (h ${r.h.toFixed(3)} m, threshold ${r.threshold.toFixed(2)} m/s): released ${MJ(r.released)}, ${changes} changes of the step; frame:substeps/kW/fastest gas m/s ${line(r)}`);
    }
  }
  for (const [which, horizon, fixed] of [["pilot", 150, 1], ["pilot", 150, 2], ["design", 300, 1], ["design", 300, 2], ["design", 200, 4]]) {
    const r = byFrames(M, solver(M, fingerprintRoom(M, which), false), horizon, { fixed });
    out[`${which}-off-fixed${fixed}`] = r;
    console.log(`rooms, ${which}, item off, ${fixed} substep(s) throughout, ${horizon} s: released ${MJ(r.released)}; frame:substeps/kW/fastest gas m/s ${line(r)}`);
  }
  report.parts.rooms = out;
}

if (jsonOut) fs.writeFileSync(jsonOut, JSON.stringify(report, null, 1));
