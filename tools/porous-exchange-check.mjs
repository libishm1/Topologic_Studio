#!/usr/bin/env node
/**
 * The checks of physics item 17, a porous cell's exchanges in conduction
 * solved together (wiki/research/fire-calibration-plan-2026-11-11.md, 16.26
 * "Checks", read with the coordinator's decisions 16.27; src/core/
 * flamescapes.js porousExchange, porousTogether; flamescapesGpu kernels
 * conductShares and conductTogether). Each judged line prints PASS or FAIL
 * with its figure, its reference and its tolerance; lines reported and not
 * judged print REPORT. No measured datum enters any of them.
 *
 *   node tools/porous-exchange-check.mjs [--only s,e2,e3,f,fg,fu,g,h] [--cells 0.2,0.34]
 *        [--json out.json] [--chrome path] [--base-rev 0333e0e] [--test-workers 4]
 *        [--gpu-off branch.json --gpu-on on-agreement.json,on-onestep.json] (e)3
 *        [--gpu-base b1.json,b2.json,b3.json,b4.json --gpu-branch branch.json] (f), the GPU check (part fg)
 *        [--bench-off off.json --bench-on on.json] (h), tools/backend-bench.mjs's files
 *
 * Parts: s is (a), (b), (c), (d) and (e)1, one conduction stage from one state
 * on each path (the CPU's conductionStage; the GPU's conductionPass in
 * Chrome's WebGPU); e2 is (e)2, one full step on each path; e3 is (e)3 from
 * tools/flamescapes-gpu-check.mjs's files; f is (f)'s fingerprints and its
 * runs with no porous cell holding heat (heat-closure's burner and porous
 * rooms, Steckler test 14 through the suite), fu its unit suite (four
 * workers), fg its GPU check comparison; g is (g); h is (h).
 *
 * The scenes (16.26, "Checks"), on cells of 0.20 and 0.34 m:
 *   - the burnt-out scene: a box of 7 x 6 x 7 cells, its outer layer lumped
 *     stone (INERT[0], no layers), inner cells i 1 to 5, j 1 to 4, k 1 to 5;
 *     B = (3, 1, 3) the first item (fuel kind 1, area itemArea + contentsArea
 *     h^2, 1.296e-5 kg of class A, no water); (2, 1, 3), (4, 1, 3), (3, 1, 2)
 *     and (3, 2, 3) contents cells (fuel kind 0, area contentsArea h^2, 1 kg,
 *     their water as createSolver sets it); (3, 1, 4) and every other inner
 *     cell gas; the floor layer's porous cells k = 2.5 W/(m K), the cell above
 *     B 0; stone 293.85 K, the contents' solids 330 K and gas 325 K, the cell
 *     above B 912 K and 900 K, B 385.14 K and 336.88 K, gas (3, 1, 4) 400 K,
 *     every other gas 325 K; air at the gas law's density;
 *   - the sweep: B's fuel at 1, 1e-1, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5,
 *     1e-5, 1e-6 and 1e-7 kg, and 0 (porous, no fuel, no water); then B a
 *     contents cell (fuel kind 0, area contentsArea h^2);
 *   - the isolated cell: 3 x 3 x 3 porous cells, the centre 1.296e-5 kg, then
 *     1 kg, of class A (fuel kind 1, area 1.08 m^2, no water), its solid 385.14
 *     K and gas 336.88 K; the other 26 no fuel and no water (gas 325 K);
 *   - the app's burn-out states: the GPU check's onestep scene (its appScene,
 *     bare: radiation and particles off), stepped on the CPU with the item off,
 *     after 418, 420, 422, 424 and 425 steps; for a stage, the state the
 *     stages before conduct leave.
 *
 * The reference of (a) is this tool's own float64 transcription of 16.26's
 * points 2 to 4: the porous exchanges from the stage's starting temperatures
 * with the shares, by the closed form of flamescapes.js exchange, then the
 * remaining exchanges in the path's order (the CPU's cell order, or the GPU's
 * ten passes).
 */
import { spawnSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..");
const FRONTEND = path.join(ROOT, "topologicpy-web-frontend");
const CORE = path.join(FRONTEND, "src/core");
const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
};
const imp = (dir, f) => import(pathToFileURL(path.join(dir, f)).href);
const F = await imp(CORE, "flamescapes.js");
const V = await imp(CORE, "voxelize.js");
const FC = await imp(CORE, "fireClasses.js");
const R = await imp(CORE, "flamescapesRun.js");
const RC = await imp(CORE, "runCache.js");
if (typeof F.conductionStage !== "function" || !Array.isArray(F.STAGES) || !("porousExchange" in F.DEFAULTS)) throw new Error("this solver has no porousExchange, conductionStage or STAGES (item 17 is not built)");

const ONLY = new Set(flag("--only", "s,e2,e3,f,fu,fg,g,h").split(","));
const CELLS = flag("--cells", "0.2,0.34").split(",").map(Number);
const BASE_REV = flag("--base-rev", "0333e0e");
const FP = { pilot: "d62b581d", design: "29793d1a" };
const APP_STEPS = [418, 420, 422, 424, 425];

const verdicts = {};
const lines = [];
const report = { tool: "tools/porous-exchange-check.mjs", plan: "wiki/research/fire-calibration-plan-2026-11-11.md 16.26, 16.27", cells: CELLS, baseRev: BASE_REV, checks: {} };
function verdict(check, ok, text) {
  verdicts[check] = (verdicts[check] ?? true) && ok;
  const line = `  (${check}) ${ok ? "PASS" : "FAIL"}: ${text}`;
  lines.push(line);
  console.log(line);
}
function reported(check, text) {
  const line = `  (${check}) REPORT: ${text}`;
  lines.push(line);
  console.log(line);
}
const fx = (x, d = 4) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const ex = (x, d = 3) => (Number.isFinite(x) ? x.toExponential(d) : String(x));

// ------------------------------------------------------------ Chrome

async function inChrome(fn, payload, frontend = FRONTEND) {
  const { chromium } = await import("playwright-core");
  const TYPES = { ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".html": "text/html", ".wasm": "application/wasm" };
  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url, "http://x");
    if (url.pathname === "/favicon.ico") return res.writeHead(204).end();
    if (url.pathname === "/" || url.pathname === "/check.html") {
      res.writeHead(200, { "content-type": "text/html" }).end("<!doctype html><meta charset=utf-8><title>Porous exchange check</title>");
      return;
    }
    const file = path.resolve(frontend, "." + decodeURIComponent(url.pathname));
    if (!file.startsWith(frontend)) return res.writeHead(403).end();
    try {
      res.writeHead(200, { "content-type": TYPES[path.extname(file)] || "application/octet-stream", "cache-control": "no-store" }).end(readFileSync(file));
    } catch {
      res.writeHead(404).end();
    }
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch({ executablePath: flag("--chrome", "C:/Program Files/Google/Chrome/Application/chrome.exe"), headless: true });
  try {
    const page = await browser.newPage();
    page.on("console", (msg) => {
      if (!msg.text().includes("powerPreference")) console.log(`  [page] ${msg.text()}`);
    });
    page.on("pageerror", (error) => console.log(`  [pageerror] ${error.message}`));
    await page.goto(`${origin}/check.html`);
    const r = await page.evaluate(fn, { base: `${origin}/src/core/`, ...payload });
    if (r?.error) throw new Error(r.error);
    return r;
  } finally {
    await browser.close();
    server.close();
  }
}

// ------------------------------------------------------------ (a), (b), (c), (d), (e)1: one stage from one state, in the page

/** Runs in the page (serialised by Playwright): every scene's stage on each path and the tool's reference, judged numbers out. */
async function stageSuite({ base, cells, appSteps }) {
  const F = await import(base + "flamescapes.js");
  const V = await import(base + "voxelize.js");
  const R = await import(base + "flamescapesRun.js");
  const G = await import(base + "flamescapesGpu.js");
  const FC = await import(base + "fireClasses.js");
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) return { error: "No WebGPU adapter in this browser." };
  const runner = await G.createGpuRunner(adapter);
  if (!runner) return { error: "createGpuRunner returned null (no device, a limit missing, or the kernels failed to compile)." };
  const info = adapter.info || {};
  const NS = F.NS, dt = 0.1, D = F.DEFAULTS;
  const SOLID = 2, POROUS = 1, GAS = 0;
  const ulp = (x) => {
    const a = Math.abs(x);
    return a > 0 ? 2 ** (Math.floor(Math.log2(a)) - 23) : 2 ** -149;
  };
  // The closed form of flamescapes.js exchange (318 to 323), transcribed.
  const exch = (Ta, Tb, Ca, Cb, Gc, h) => {
    if (!(Ca > 0) || !(Cb > 0) || !(Gc > 0)) return 0;
    const mu = (Ca * Cb) / (Ca + Cb);
    return (Ta - Tb) * mu * (1 - Math.exp((-Gc * h) / mu));
  };
  const clone = (sim, P = sim.P) => {
    const c = { ...sim, P: { ...P }, topo: null, random: V.rng(1), stats: { ...sim.stats }, parts: { ...sim.parts } };
    for (const key of Object.keys(sim)) if (ArrayBuffer.isView(sim[key])) c[key] = sim[key].slice();
    for (const key of Object.keys(sim.parts)) if (ArrayBuffer.isView(sim.parts[key])) c.parts[key] = sim.parts[key].slice();
    for (const k of ["wall", "zones"]) if (sim[k]) {
      c[k] = { ...sim[k] };
      for (const key of Object.keys(sim[k])) if (ArrayBuffer.isView(sim[k][key])) c[k][key] = sim[k][key].slice();
    }
    if (sim.pilot) c.pilot = { ...sim.pilot, cells: [...sim.pilot.cells] };
    c.work = {};
    return c;
  };
  const withItem = (sim, on) => clone(sim, { ...sim.P, porousExchange: on ? 1 : 0 });

  // ---- the tool's model of the stage: bodies 2c (solid, Ts) and 2c + 1 (gas, T)
  const fuelCp = (sim, c) => sim.fuels[sim.fuelKind[c]].heatCapacity ?? sim.P.fuelHeatCapacity;
  const solidC = (sim, c) => sim.inertC[c] + Math.min(sim.fuelMass[c], sim.P.skinDensity * sim.area[c]) * fuelCp(sim, c) + sim.moisture[c] * 4186;
  const gasC = (sim, c) => sim.rho[c] * F.mixtureCp(sim.Y, c * NS) * sim.V;
  /** The stage's exchanges as [a, b, G, porous] in the path's order (cpu: conduct's loop; gpu: the ten passes). */
  function model(sim, order) {
    const { nx, ny, nz, h } = sim.grid;
    const N = sim.N, A = h * h, P = sim.P;
    const coords = (c) => [c % nx, Math.floor(c / nx) % ny, Math.floor(c / (nx * ny))];
    const inGrid = (i, j, k) => i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz;
    const wallAt = (c) => sim.wall && sim.wall.index[c] >= 0;
    const C = new Float64Array(2 * N), T = new Float64Array(2 * N);
    for (let c = 0; c < N; c += 1) {
      C[2 * c] = sim.kind[c] !== GAS ? solidC(sim, c) : 0;
      C[2 * c + 1] = sim.kind[c] !== SOLID ? gasC(sim, c) : 0;
      T[2 * c] = sim.Ts[c];
      T[2 * c + 1] = sim.T[c];
    }
    const ex = [];
    const ok = (c) => sim.kind[c] !== GAS && !wallAt(c) && C[2 * c] > 0;
    const own = (c) => { if (sim.kind[c] === POROUS) ex.push([2 * c, 2 * c + 1, P.convection * Math.max(sim.area[c], A), true]); };
    const face = (c, n) => {
      if (wallAt(n)) return;
      if (sim.kind[n] === GAS) ex.push([2 * c, 2 * n + 1, (sim.kind[c] === SOLID ? P.wallConvection : P.convection) * A, sim.kind[c] === POROUS]);
      else if (C[2 * n] > 0) ex.push([2 * c, 2 * n, (0.5 * (Math.max(sim.inertK[c], 0.1) + Math.max(sim.inertK[n], 0.1)) * A) / h, sim.kind[c] === POROUS || sim.kind[n] === POROUS]);
    };
    if (order === "cpu") {
      for (let c = 0; c < N; c += 1) {
        if (!ok(c)) continue;
        own(c);
        const [i, j, k] = coords(c);
        for (const [a, b, d] of [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]) {
          if (!inGrid(i + a, j + b, k + d)) continue;
          const n = i + a + nx * (j + b + ny * (k + d));
          if (sim.kind[n] === GAS || n > c) face(c, n);
        }
      }
    } else {
      for (let c = 0; c < N; c += 1) if (ok(c)) own(c);
      const stride = [1, nx, nx * ny], dim = [nx, ny, nz];
      for (let axis = 0; axis < 3; axis += 1) for (let parity = 0; parity < 2; parity += 1) for (let c = 0; c < N; c += 1) {
        const p = coords(c);
        if ((p[axis] & 1) !== parity || p[axis] + 1 >= dim[axis] || !ok(c)) continue;
        face(c, c + stride[axis]);
      }
      for (let axis = 0; axis < 3; axis += 1) for (let c = 0; c < N; c += 1) {
        const p = coords(c);
        if (p[axis] === 0 || !ok(c)) continue;
        if (sim.kind[c - stride[axis]] === GAS) face(c, c - stride[axis]);
      }
    }
    const S = new Float64Array(2 * N);
    for (const [a, b, Gc, por] of ex) if (por) { S[a] += Gc; S[b] += Gc; }
    return { C, T0: T.slice(), ex, S };
  }
  /** 16.26 points 2 to 4 in float64: the porous exchanges together (shares), then the rest in order; or, off, all in order. */
  function reference(sim, order, on) {
    const m = model(sim, order);
    const T = m.T0.slice();
    if (on) {
      const d = new Float64Array(T.length);
      for (const [a, b, Gc, por] of m.ex) {
        if (!por) continue;
        const q = exch(T[a], T[b], m.C[a] * (Gc / m.S[a]), m.C[b] * (Gc / m.S[b]), Gc, dt);
        d[a] -= q / m.C[a];
        d[b] += q / m.C[b];
      }
      for (let q = 0; q < T.length; q += 1) T[q] += d[q];
    }
    for (const [a, b, Gc, por] of m.ex) {
      if (on && por) continue;
      const q = exch(T[a], T[b], m.C[a], m.C[b], Gc, dt);
      T[a] -= q / m.C[a];
      T[b] += q / m.C[b];
    }
    return { ...m, T };
  }
  const fieldsOf = (sim) => ({ T: sim.T, Ts: sim.Ts });
  const bodyT = (f, q) => ((q & 1) === 0 ? f.Ts[q >> 1] : f.T[q >> 1]);

  // ---- scenes
  const classA = FC.fuelsFor("A");
  function handGrid(nx, ny, nz, h) {
    return { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: nx * ny * nz };
  }
  /** The burnt-out scene with B's fuel `fuel` as the first item (kind 1) or a contents cell (kind 0). */
  function burntOut(h, fuel, bKind) {
    const nx = 7, ny = 6, nz = 7, N = nx * ny * nz, M = V.MATERIALS;
    const grid = handGrid(nx, ny, nz, h);
    const at = (i, j, k) => i + nx * (j + ny * k);
    const solid = new Uint8Array(N), fraction = new Float32Array(N * M);
    for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
      if (i === 0 || i === nx - 1 || j === 0 || j === ny - 1 || k === 0 || k === nz - 1) {
        solid[at(i, j, k)] = 1;
        fraction[at(i, j, k) * M + V.MATERIAL.STONE] = 1;
      }
    }
    const B = at(3, 1, 3), floorContents = [at(2, 1, 3), at(4, 1, 3), at(3, 1, 2)], above = at(3, 2, 3);
    const contents = { cells: [...floorContents, above, B], masses: [1, 1, 1, 1, bKind === 0 ? fuel : 0] };
    const scene = { grid, fraction, solid, contents, ignition: bKind === 1 ? { cell: B, mass: fuel, area: D.itemArea } : null, pilot: null, fuels: classA };
    const sim = F.createSolver(scene, { contentsFuel: classA.contentsFuel, ignitionFuel: classA.ignitionFuel, dt, seed: 1, maxParticles: 0, emitAbove: 1e9 });
    sim.moisture[B] = 0;
    for (const c of [B, ...floorContents]) sim.inertK[c] = 2.5;
    sim.inertK[above] = 0;
    for (let c = 0; c < N; c += 1) {
      if (sim.kind[c] === SOLID) sim.Ts[c] = 293.85;
      else sim.T[c] = 325;
    }
    for (const c of floorContents) sim.Ts[c] = 330;
    sim.Ts[above] = 912;
    sim.T[above] = 900;
    sim.Ts[B] = 385.14;
    sim.T[B] = 336.88;
    sim.T[at(3, 1, 4)] = 400;
    for (let c = 0; c < N; c += 1) if (sim.kind[c] !== SOLID) sim.rho[c] = F.gasDensity(sim.T[c], sim.Y, c * NS);
    return { sim, B };
  }
  function isolated(h, fuel) {
    const nx = 3, ny = 3, nz = 3, N = 27;
    const grid = handGrid(nx, ny, nz, h);
    const B = 13;
    const cellsAll = Array.from({ length: N }, (_, c) => c);
    const scene = { grid, fraction: new Float32Array(N * V.MATERIALS), solid: new Uint8Array(N), contents: { cells: cellsAll, masses: cellsAll.map(() => 0) }, ignition: { cell: B, mass: fuel, area: D.itemArea }, pilot: null, fuels: classA };
    const sim = F.createSolver(scene, { contentsFuel: classA.contentsFuel, ignitionFuel: classA.ignitionFuel, dt, seed: 1, maxParticles: 0, emitAbove: 1e9 });
    sim.area[B] = 1.08;
    sim.moisture[B] = 0;
    for (let c = 0; c < N; c += 1) sim.T[c] = 325;
    sim.Ts[B] = 385.14;
    sim.T[B] = 336.88;
    for (let c = 0; c < N; c += 1) sim.rho[c] = F.gasDensity(sim.T[c], sim.Y, c * NS);
    return { sim, B };
  }
  /** The app's burn-out states: the GPU check's onestep scene, the state after `steps` steps and the state before its next conduct. */
  async function* appStates(steps) {
    const box = (x0, y0, z0, x1, y1, z1, material) => ({ positions: Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1]), indices: Uint32Array.from([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3]), material });
    const S = V.MATERIAL.STONE, W = 5, Dp = 4, H = 2.7, t = 0.2;
    const meshes = [box(-t, -t, -t, W + t, 0, Dp + t, S), box(-t, H, -t, W + t, H + t, Dp + t, S), box(-t, 0, -t, W + t, H, 0, S), box(-t, 0, Dp, W + t, H, Dp + t, S), box(-t, 0, 0, 0, H, Dp, S), box(W, 0, 0, W + t, H, 1.5, S), box(W, 0, 2.4, W + t, H, Dp, S), box(W, 2.0, 1.5, W + t, H, 2.4, S)];
    // The GPU check's own class A fuel and app scene (tools/flamescapes-gpu-check.mjs, appScene and bare).
    const fuel = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: true, ignitionTemperature: 300 };
    const scene = R.buildScene({ floors: [meshes[0]], roofs: [meshes[1]], walls: meshes.slice(2) }, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 400000, contentsFuel: fuel, ignitionFuel: fuel, ventilation: null });
    const sim0 = F.createSolver(scene, { contentsFuel: fuel, ignitionFuel: fuel, dt, maxParticles: 0, emitAbove: 1e9 });
    let s = 0;
    for (const target of steps) {
      while (s < target) { F.step(sim0, dt); s += 1; }
      const a = clone(sim0);
      let X = null;
      for (const [name, fn] of F.STAGES) {
        if (name === "conduct") { X = clone(a); break; }
        fn(a, dt);
      }
      yield { id: `app after ${target} steps`, start: clone(sim0), sim: X, B: scene.ignition.cell };
    }
  }

  // ---- one scene: every judged number
  async function gpuStage(sim) {
    const g = runner.createSim(sim, {});
    const f = await g.conductionPass({ dt });
    g.destroy();
    return { T: f.T, Ts: f.Ts };
  }
  function mirrorMap(sim, axis) {
    const { nx, ny, nz } = sim.grid;
    const map = new Int32Array(sim.N);
    for (let c = 0; c < sim.N; c += 1) {
      let i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
      if (axis === 0) i = nx - 1 - i;
      else if (axis === 1) j = ny - 1 - j;
      else k = nz - 1 - k;
      map[c] = i + nx * (j + ny * k);
    }
    return map;
  }
  function mirrored(sim, map) {
    const m = clone(sim);
    const perCell = ["kind", "T", "Ts", "rho", "p", "fuelMass", "fuelKind", "moisture", "area", "inertC", "inertK", "eps", "flame", "burning", "ignitedAt", "sootDeposit", "solidLoss", "fuelVapourKind"];
    for (const key of perCell) if (ArrayBuffer.isView(sim[key]) && sim[key].length === sim.N) for (let c = 0; c < sim.N; c += 1) m[key][map[c]] = sim[key][c];
    for (let c = 0; c < sim.N; c += 1) for (let q = 0; q < NS; q += 1) m.Y[map[c] * NS + q] = sim.Y[c * NS + q];
    // The flow does not enter conduction; a mirrored state carries none, and its zones are made again at upload.
    m.u.fill(0);
    m.v.fill(0);
    m.w.fill(0);
    m.zones = undefined;
    if (sim.pilot) m.pilot = { ...sim.pilot, cells: sim.pilot.cells.map((c) => map[c]) };
    return m;
  }
  /** The star of B's solid over the porous exchanges, from the starting state (16.26 point 6's limit and bounds). */
  function starOf(sim, B) {
    const m = model(sim, "cpu");
    const sB = 2 * B, CB = m.C[sB], SB = m.S[sB];
    const parts = m.ex.filter((e) => e[3] && (e[0] === sB || e[1] === sB)).map(([a, b, Gc]) => {
      const o = a === sB ? b : a;
      return { G: Gc, w: Gc / SB, T: m.T0[o], aShare: CB * (Gc / SB), bShare: m.C[o] * (Gc / m.S[o]) };
    });
    const Tstar = parts.reduce((s, p) => s + p.w * p.T, 0);
    const decay = Math.exp((-SB * dt) / CB);
    const bound = parts.reduce((s, p) => s + p.w * Math.abs(m.T0[sB] - p.T) * (p.aShare / (p.aShare + p.bShare) + decay), 0);
    const temps = [m.T0[sB], m.T0[sB + 1], ...parts.map((p) => p.T)];
    return { CB, SB, Tstar, bound, lo: Math.min(...temps), hi: Math.max(...temps), parts: parts.length };
  }
  async function judgeScene(id, sim0, B, kind) {
    const N = sim0.N;
    const r = { id, kind, N, B, info: { fuel: sim0.fuelMass[B], Cs: solidC(sim0, B), area: sim0.area[B] } };
    const on = withItem(sim0, true), off = withItem(sim0, false);
    const cpuOn = clone(on), cpuOff = clone(off);
    F.conductionStage(cpuOn, dt);
    F.conductionStage(cpuOff, dt);
    const gpuOn = await gpuStage(clone(on));
    const gpuOff = await gpuStage(clone(off));
    const refC = reference(on, "cpu", true), refG = reference(on, "gpu", true);
    const C = refC.C;
    // (a) and (e)1
    let aCpu = 0, aCpuBad = 0, aCpuAt = -1, aGpu = 0, aGpuBad = 0, aGpuAt = -1, e1 = 0, e1Bad = 0, e1At = -1, nb = 0;
    for (let q = 0; q < 2 * N; q += 1) {
      if (!(C[q] > 0)) continue;
      nb += 1;
      const t0 = refC.T0[q];
      const tc = bodyT(fieldsOf(cpuOn), q), tg = bodyT(gpuOn, q);
      const tolC = 8 * ulp(refC.T[q]);
      const dC = Math.abs(tc - refC.T[q]);
      if (dC > tolC) aCpuBad += 1;
      if (dC / tolC > aCpu) [aCpu, aCpuAt] = [dC / tolC, q];
      const dRef = refG.T[q] - t0;
      const tolG = Math.max(1e-3 * Math.abs(dRef), 8 * ulp(Math.max(Math.abs(t0), Math.abs(refG.T[q]))));
      const dG = Math.abs(tg - t0 - dRef);
      if (dG > tolG) aGpuBad += 1;
      if (dG / tolG > aGpu) [aGpu, aGpuAt] = [dG / tolG, q];
      const dCpu = tc - t0;
      const tolE = Math.max(1e-3 * Math.abs(dCpu), 8 * ulp(Math.max(Math.abs(t0), Math.abs(tc))));
      const dE = Math.abs(tg - t0 - dCpu);
      if (dE > tolE) e1Bad += 1;
      if (dE / tolE > e1) [e1, e1At] = [dE / tolE, q];
    }
    r.a = { bodies: nb, cpuWorst: aCpu, cpuBad: aCpuBad, cpuAt: aCpuAt, gpuWorst: aGpu, gpuBad: aGpuBad, gpuAt: aGpuAt };
    r.e1 = { worst: e1, bad: e1Bad, at: e1At };
    // (c) conservation: sum C T over the bodies, float64 from the stored values
    const books = (f) => {
      let E = 0, Rsum = 0;
      for (let q = 0; q < 2 * N; q += 1) {
        if (!(C[q] > 0)) continue;
        const t = bodyT(f, q);
        E += C[q] * t;
        if (!Object.is(t, refC.T0[q])) Rsum += C[q] * Math.abs(refC.T0[q]);
      }
      return { E, R: 10 * 2 ** -24 * Rsum };
    };
    const E0 = (() => { let e = 0; for (let q = 0; q < 2 * N; q += 1) if (C[q] > 0) e += C[q] * refC.T0[q]; return e; })();
    const bc = books(fieldsOf(cpuOn)), bg = books(gpuOn), bo = books(fieldsOf(cpuOff));
    r.c = { E0, cpu: { dE: bc.E - E0, R: bc.R }, gpu: { dE: bg.E - E0, R: bg.R }, off: { dE: bo.E - E0, R: bo.R } };
    // (b) at B: the star's closed forms, and B's values on each path
    const st = starOf(on, B);
    r.b = {
      star: st,
      Ts0: on.Ts[B], T0: on.T[B],
      cpu: { Ts: cpuOn.Ts[B], T: cpuOn.T[B] }, gpu: { Ts: gpuOn.Ts[B], T: gpuOn.T[B] },
      cpuOff: { Ts: cpuOff.Ts[B], T: cpuOff.T[B] }, gpuOff: { Ts: gpuOff.Ts[B], T: gpuOff.T[B] },
      ref: { Ts: refC.T[2 * B], T: refC.T[2 * B + 1] },
      ulpTs: ulp(Math.max(Math.abs(st.Tstar), Math.abs(on.Ts[B]))),
    };
    if (kind === "isolated") {
      let differ = 0, gpuWorst = 0;
      for (const key of ["T", "Ts"]) for (let c = 0; c < N; c += 1) {
        if (!Object.is(cpuOn[key][c], cpuOff[key][c])) differ += 1;
        const d0 = gpuOff[key][c] - sim0[key][c], d1 = gpuOn[key][c] - sim0[key][c];
        const tol = Math.max(1e-3 * Math.abs(d0), 8 * ulp(Math.abs(sim0[key][c])));
        gpuWorst = Math.max(gpuWorst, Math.abs(d1 - d0) / tol);
      }
      // the two-body closed form in float64 from the stored values
      const Cs = solidC(on, B), Cg = gasC(on, B), A = on.grid.h ** 2;
      const q = exch(on.Ts[B], on.T[B], Cs, Cg, on.P.convection * Math.max(on.area[B], A), dt);
      r.iso = { differ, gpuOnOffWorst: gpuWorst, closed: { Ts: on.Ts[B] - q / Cs, T: on.T[B] + q / Cg }, ulpTs: ulp(on.Ts[B]), ulpT: ulp(on.T[B]) };
    }
    // (d) mirrors, x, y and z: one stage on the mirrored state against the mirror of one stage on the state
    r.d = [];
    for (const axis of [0, 1, 2]) {
      const map = mirrorMap(on, axis);
      const mOn = mirrored(on, map), mOff = mirrored(off, map);
      const mc = clone(mOn), mco = clone(mOff);
      F.conductionStage(mc, dt);
      F.conductionStage(mco, dt);
      const mg = await gpuStage(clone(mOn));
      let cw = 0, gw = 0, cBad = 0, gBad = 0, offW = 0;
      for (let q = 0; q < 2 * N; q += 1) {
        if (!(C[q] > 0)) continue;
        const qm = 2 * map[q >> 1] + (q & 1);
        const t0 = refC.T0[q];
        const dc = Math.abs(bodyT(fieldsOf(cpuOn), q) - bodyT(fieldsOf(mc), qm));
        const tolC = 8 * ulp(bodyT(fieldsOf(cpuOn), q));
        if (dc > tolC) cBad += 1;
        cw = Math.max(cw, dc / tolC);
        const dg = Math.abs(bodyT(gpuOn, q) - bodyT(mg, qm));
        const tolG = Math.max(1e-3 * Math.abs(bodyT(gpuOn, q) - t0), 8 * ulp(Math.max(Math.abs(t0), Math.abs(bodyT(gpuOn, q)))));
        if (dg > tolG) gBad += 1;
        gw = Math.max(gw, dg / tolG);
        offW = Math.max(offW, Math.abs(bodyT(fieldsOf(cpuOff), q) - bodyT(fieldsOf(mco), qm)));
      }
      r.d.push({ axis: "xyz"[axis], cpuWorst: cw, cpuBad: cBad, gpuWorst: gw, gpuBad: gBad, offMaxK: offW });
    }
    return r;
  }

  const out = { adapter: `${info.vendor || ""} ${info.architecture || ""} ${info.description || ""}`.trim(), scenes: [] };
  const masses = [1, 1e-1, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 1e-6, 1e-7, 0];
  for (const h of cells) {
    const b = burntOut(h, 1.296e-5, 1);
    out.scenes.push(await judgeScene(`burnt-out scene, ${h} m`, b.sim, b.B, "burnt-out"));
    for (const bKind of [1, 0]) for (const m of masses) {
      const s = burntOut(h, m, bKind);
      out.scenes.push(await judgeScene(`sweep, B ${bKind === 1 ? "the first item" : "a contents cell"}, ${m} kg, ${h} m`, s.sim, s.B, m === 0 ? "sweep0" : "sweep"));
    }
    for (const m of [1.296e-5, 1]) {
      const s = isolated(h, m);
      out.scenes.push(await judgeScene(`isolated cell, ${m} kg, ${h} m`, s.sim, s.B, "isolated"));
    }
  }
  for await (const st of appStates(appSteps)) out.scenes.push(await judgeScene(st.id, st.sim, st.B, "app"));
  return out;
}

function checkS() {
  return inChrome(stageSuite, { cells: CELLS, appSteps: APP_STEPS }).then((r) => {
    console.log(`\n(a), (b), (c), (d), (e)1: one conduction stage from one state on each path (adapter ${r.adapter})`);
    report.checks.s = r;
    const body = (q) => `${q & 1 ? "gas" : "solid"} of cell ${q >> 1}`;
    for (const s of r.scenes) {
      // (a)
      verdict("a", s.a.cpuBad === 0, `${s.id}, CPU: ${s.a.bodies} bodies against the reference, the worst at ${fx(s.a.cpuWorst, 3)} of 8 float32 steps (${s.a.cpuAt >= 0 ? body(s.a.cpuAt) : "-"}), ${s.a.cpuBad} beyond`);
      verdict("a", s.a.gpuBad === 0, `${s.id}, GPU: the worst change at ${fx(s.a.gpuWorst, 3)} of max(1e-3 |dT_ref|, 8 float32 steps) (${s.a.gpuAt >= 0 ? body(s.a.gpuAt) : "-"}), ${s.a.gpuBad} beyond`);
      // (e)1
      verdict("e", s.e1.bad === 0, `1 ${s.id}: GPU against CPU, the worst change at ${fx(s.e1.worst, 3)} of max(1e-3 |dT_CPU|, 8 float32 steps) (${s.e1.at >= 0 ? body(s.e1.at) : "-"}), ${s.e1.bad} beyond`);
      // (c)
      verdict("c", Math.abs(s.c.cpu.dE) <= s.c.cpu.R, `${s.id}: sum C T moves ${ex(s.c.cpu.dE)} J on the CPU, against R ${ex(s.c.cpu.R)} J (of ${ex(s.c.E0)} J)`);
      reported("c", `${s.id}: the GPU's ${ex(s.c.gpu.dE)} J (R ${ex(s.c.gpu.R)} J); the item off, CPU ${ex(s.c.off.dE)} J (R ${ex(s.c.off.R)} J)`);
      // (d)
      for (const m of s.d) {
        verdict("d", m.cpuBad === 0, `${s.id}, mirrored in ${m.axis}, CPU: the worst body at ${fx(m.cpuWorst, 3)} of 8 float32 steps, ${m.cpuBad} beyond`);
        verdict("d", m.gpuBad === 0, `${s.id}, mirrored in ${m.axis}, GPU: the worst body at ${fx(m.gpuWorst, 3)} of max(1e-3 |dT|, 8 float32 steps), ${m.gpuBad} beyond`);
        reported("d", `${s.id}, mirrored in ${m.axis}, the item off on the CPU: at most ${ex(m.offMaxK)} K`);
      }
      // (b) at B
      const b = s.b, st = b.star;
      if (s.kind === "isolated") {
        const i = s.iso;
        verdict("b", i.differ === 0, `1 ${s.id}: item on against item off on the CPU, ${i.differ} of ${2 * s.N} values differ (bit for bit)`);
        verdict("b", i.gpuOnOffWorst <= 1, `1 ${s.id}: item on against item off on the GPU, the worst change at ${fx(i.gpuOnOffWorst, 3)} of (a)'s GPU tolerance`);
        const dTs = Math.abs(b.cpu.Ts - i.closed.Ts), dT = Math.abs(b.cpu.T - i.closed.T);
        verdict("b", dTs <= 2 * i.ulpTs && dT <= 2 * i.ulpT, `1 ${s.id}: the centre's T_s ${fx(b.cpu.Ts, 6)} K and T ${fx(b.cpu.T, 6)} K against the two-body closed form ${fx(i.closed.Ts, 6)} and ${fx(i.closed.T, 6)} K, within ${ex(dTs, 2)} and ${ex(dT, 2)} K (2 float32 steps: ${ex(2 * i.ulpTs, 2)} and ${ex(2 * i.ulpT, 2)} K)`);
        const gTs = Math.abs(b.gpu.Ts - i.closed.Ts), gT = Math.abs(b.gpu.T - i.closed.T);
        const tolTs = Math.max(1e-3 * Math.abs(i.closed.Ts - b.Ts0), 8 * i.ulpTs), tolT = Math.max(1e-3 * Math.abs(i.closed.T - b.T0), 8 * i.ulpT);
        verdict("b", gTs <= tolTs && gT <= tolT, `1 ${s.id}, GPU: T_s ${fx(b.gpu.Ts, 6)} K and T ${fx(b.gpu.T, 6)} K against the closed form, within ${ex(gTs, 2)} and ${ex(gT, 2)} K (tolerances ${ex(tolTs, 2)} and ${ex(tolT, 2)} K)`);
        continue;
      }
      if (s.kind === "sweep0") {
        const same = (x) => Object.is(x.Ts, b.Ts0) && Object.is(x.T, b.T0);
        verdict("b", same(b.cpu) && same(b.gpu) && same(b.cpuOff) && same(b.gpuOff), `3 ${s.id}: B's T_s and T before ${b.Ts0} and ${b.T0} K; after, item on, CPU ${b.cpu.Ts}, ${b.cpu.T}, GPU ${b.gpu.Ts}, ${b.gpu.T}; item off, CPU ${b.cpuOff.Ts}, ${b.cpuOff.T}, GPU ${b.gpuOff.Ts}, ${b.gpuOff.T} (bit for bit)`);
        continue;
      }
      // (b)2: the limit, at every fuel mass of the sweep (and the burnt-out scene)
      const dCpu = Math.abs(b.cpu.Ts - st.Tstar), dGpu = Math.abs(b.gpu.Ts - st.Tstar);
      if (s.kind !== "app") {
        verdict("b", dCpu <= st.bound + 4 * b.ulpTs, `2 ${s.id}: B's |T_s' - T*| ${ex(dCpu)} K on the CPU (T_s' ${fx(b.cpu.Ts)} K, T* ${fx(st.Tstar)} K), against the bound ${ex(st.bound)} K plus 4 float32 steps (C_s ${ex(st.CB)} J/K, S ${fx(st.SB)} W/K, ${st.parts} exchanges)`);
        const tolG = Math.max(1e-3 * Math.abs(b.ref.Ts - b.Ts0), 8 * b.ulpTs);
        verdict("b", dGpu <= st.bound + tolG, `2 ${s.id}, GPU: |T_s' - T*| ${ex(dGpu)} K against the bound plus ${ex(tolG, 2)} K`);
        reported("b", `2 ${s.id}, the item off: B's |T_s' - T*| ${ex(Math.abs(b.cpuOff.Ts - st.Tstar))} K on the CPU (T_s' ${fx(b.cpuOff.Ts)} K), ${ex(Math.abs(b.gpuOff.Ts - st.Tstar))} K on the GPU (${fx(b.gpuOff.Ts)} K)`);
        // (b)4: bounds
        const inside = (x, tol) => x >= st.lo - tol && x <= st.hi + tol;
        const t2 = 2 * b.ulpTs;
        verdict("b", inside(b.cpu.Ts, t2) && inside(b.cpu.T, t2), `4 ${s.id}: B's T_s' ${fx(b.cpu.Ts)} K and T' ${fx(b.cpu.T)} K on the CPU within [${fx(st.lo)}, ${fx(st.hi)}] K, 2 float32 steps`);
        const tg4 = Math.max(1e-3 * Math.abs(b.ref.Ts - b.Ts0), 8 * b.ulpTs);
        verdict("b", inside(b.gpu.Ts, tg4) && inside(b.gpu.T, tg4), `4 ${s.id}, GPU: T_s' ${fx(b.gpu.Ts)} K and T' ${fx(b.gpu.T)} K within the range, (a)'s GPU tolerance`);
        reported("b", `4 ${s.id}, the item off: CPU T_s' ${fx(b.cpuOff.Ts)} K and T' ${fx(b.cpuOff.T)} K, GPU ${fx(b.gpuOff.Ts)} K and ${fx(b.gpuOff.T)} K, against [${fx(st.lo)}, ${fx(st.hi)}] K`);
      } else {
        reported("b", `${s.id}: B (cell ${s.B}, ${ex(s.info.fuel)} kg, C_s ${ex(s.info.Cs)} J/K) T_s ${fx(b.Ts0)} K to ${fx(b.cpu.Ts)} K on the CPU and ${fx(b.gpu.Ts)} K on the GPU, its gas ${fx(b.T0)} K to ${fx(b.cpu.T)} and ${fx(b.gpu.T)} K; item off, CPU ${fx(b.cpuOff.Ts)} (${fx(b.cpuOff.T)}) K, GPU ${fx(b.gpuOff.Ts)} (${fx(b.gpuOff.T)}) K; T* ${fx(st.Tstar)} K`);
      }
    }
  });
}

// ------------------------------------------------------------ (e)2: one full step from the app's burn-out states

async function fullSteps({ base, appSteps }) {
  const F = await import(base + "flamescapes.js");
  const V = await import(base + "voxelize.js");
  const R = await import(base + "flamescapesRun.js");
  const G = await import(base + "flamescapesGpu.js");
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) return { error: "No WebGPU adapter in this browser." };
  const runner = await G.createGpuRunner(adapter);
  if (!runner) return { error: "createGpuRunner returned null." };
  const dt = 0.1;
  const clone = (sim, P = sim.P) => {
    const c = { ...sim, P: { ...P }, topo: null, random: V.rng(1), stats: { ...sim.stats }, parts: { ...sim.parts } };
    for (const key of Object.keys(sim)) if (ArrayBuffer.isView(sim[key])) c[key] = sim[key].slice();
    for (const key of Object.keys(sim.parts)) if (ArrayBuffer.isView(sim.parts[key])) c.parts[key] = sim.parts[key].slice();
    for (const k of ["wall", "zones"]) if (sim[k]) {
      c[k] = { ...sim[k] };
      for (const key of Object.keys(sim[k])) if (ArrayBuffer.isView(sim[k][key])) c[k][key] = sim[k][key].slice();
    }
    c.work = {};
    return c;
  };
  const box = (x0, y0, z0, x1, y1, z1, material) => ({ positions: Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1]), indices: Uint32Array.from([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3]), material });
  const S = V.MATERIAL.STONE, W = 5, D = 4, H = 2.7, t = 0.2;
  const meshes = [box(-t, -t, -t, W + t, 0, D + t, S), box(-t, H, -t, W + t, H + t, D + t, S), box(-t, 0, -t, W + t, H, 0, S), box(-t, 0, D, W + t, H, D + t, S), box(-t, 0, 0, 0, H, D, S), box(W, 0, 0, W + t, H, 1.5, S), box(W, 0, 2.4, W + t, H, D, S), box(W, 2.0, 1.5, W + t, H, 2.4, S)];
  const fuel = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: true, ignitionTemperature: 300 };
  const scene = R.buildScene({ floors: [meshes[0]], roofs: [meshes[1]], walls: meshes.slice(2) }, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 400000, contentsFuel: fuel, ignitionFuel: fuel, ventilation: null });
  const sim0 = F.createSolver(scene, { contentsFuel: fuel, ignitionFuel: fuel, dt, maxParticles: 0, emitAbove: 1e9 });
  const B = scene.ignition.cell;
  const rows = [];
  let s = 0;
  for (const target of appSteps) {
    while (s < target) { F.step(sim0, dt); s += 1; }
    const row = { step: target, B, fuel: sim0.fuelMass[B] };
    for (const on of [1, 0]) {
      const P = { ...sim0.P, porousExchange: on };
      const cpu = clone(sim0, P);
      F.step(cpu, dt);
      const g = runner.createSim(clone(sim0, P), {});
      g.step(dt);
      const f = await g.readFields();
      g.destroy();
      let oT = 0, oTc = -1, oTs = 0, oTsc = -1;
      for (let c = 0; c < sim0.N; c += 1) {
        if (c === B) continue;
        if (cpu.kind[c] !== 2) { const d = Math.abs(cpu.T[c] - f.T[c]); if (d > oT) [oT, oTc] = [d, c]; }
        if (cpu.kind[c] !== 0) { const d = Math.abs(cpu.Ts[c] - f.Ts[c]); if (d > oTs) [oTs, oTsc] = [d, c]; }
      }
      row[on ? "on" : "off"] = { cpu: { Ts: cpu.Ts[B], T: cpu.T[B], kind: cpu.kind[B] }, gpu: { Ts: f.Ts[B], T: f.T[B], kind: f.kind[B] }, others: { T: oT, Tcell: oTc, Ts: oTs, Tscell: oTsc } };
    }
    rows.push(row);
  }
  return { rows };
}

async function checkE2() {
  console.log("\n(e)2 One full step on each path from the app's burn-out states");
  const r = await inChrome(fullSteps, { appSteps: APP_STEPS });
  const ulp = (x) => 2 ** (Math.floor(Math.log2(Math.abs(x))) - 23);
  for (const row of r.rows) {
    const o = row.on;
    const ref = 2 * Math.max(o.others.T, o.others.Ts);
    const dTs = Math.abs(o.gpu.Ts - o.cpu.Ts), dT = Math.abs(o.gpu.T - o.cpu.T);
    const tolTs = Math.max(8 * ulp(o.cpu.Ts), ref), tolT = Math.max(8 * ulp(o.cpu.T), ref);
    verdict("e", dTs <= tolTs && dT <= tolT, `2 from the state after ${row.step} steps (B cell ${row.B}, ${ex(row.fuel)} kg), item on: B's |T_s,GPU - T_s,CPU| ${ex(dTs)} K (CPU ${fx(o.cpu.Ts)} K) and |T_GPU - T_CPU| ${ex(dT)} K (CPU ${fx(o.cpu.T)} K), against the larger of 8 float32 steps and twice the other cells' largest, ${ex(o.others.T)} K in T (cell ${o.others.Tcell}) and ${ex(o.others.Ts)} K in T_s (cell ${o.others.Tscell})`);
    const f = row.off;
    reported("e", `2 from the state after ${row.step} steps, item off: B's |T_s,GPU - T_s,CPU| ${ex(Math.abs(f.gpu.Ts - f.cpu.Ts))} K (CPU ${fx(f.cpu.Ts)}, GPU ${fx(f.gpu.Ts)} K), |T_GPU - T_CPU| ${ex(Math.abs(f.gpu.T - f.cpu.T))} K; the other cells' largest ${ex(f.others.T)} K in T and ${ex(f.others.Ts)} K in T_s`);
  }
  report.checks.e2 = r;
}

// ------------------------------------------------------------ (e)3: the GPU check's agreement and onestep, item on, from its files

function checkE3() {
  console.log("\n(e)3 The GPU check's agreement and onestep phases, item on, against the item off and the one-ulp twin");
  const onFile = flag("--gpu-on", null), offFile = flag("--gpu-off", null);
  if (!onFile || !offFile) {
    reported("e", "3 not judged here: give --gpu-on (tools/flamescapes-gpu-check.mjs --phase agreement and onestep on a copy whose DEFAULTS set porousExchange 1) and --gpu-off (the branch's run, item off)");
    return;
  }
  const merged = (list) => Object.assign({}, ...list.split(",").map((f) => JSON.parse(readFileSync(f, "utf8"))));
  const on = merged(onFile), off = merged(offFile);
  const out = [];
  for (const run of on.agreement?.runs || []) {
    const twin = off.agreement.runs.find((x) => x.label === run.label);
    for (const row of run.rows) {
      const o = twin?.rows.find((x) => x.step === row.step);
      if (!o) {
        verdict("e", false, `3 agreement (${run.label}) step ${row.step}: no row with the item off`);
        continue;
      }
      for (const q of ["max", "p99"]) {
        const ref = Math.max(o.gpu.T[q], row.twin.T[q]);
        const ok = row.gpu.T[q] <= 2 * ref;
        verdict("e", ok, `3 agreement (${run.label}) step ${row.step}: GPU's ${q} |dT| from the CPU, item on, ${ex(row.gpu.T[q])} K against at most twice ${ex(ref)} K (item off ${ex(o.gpu.T[q])} K; the twin's, item on, ${ex(row.twin.T[q])} K)`);
        out.push({ phase: "agreement", label: run.label, step: row.step, q, on: row.gpu.T[q], off: o.gpu.T[q], twin: row.twin.T[q], ok });
      }
    }
  }
  for (const row of on.onestep?.rows || []) {
    const o = off.onestep?.rows.find((x) => x.step === row.step);
    if (!o) {
      verdict("e", false, `3 onestep step ${row.step}: no row with the item off`);
      continue;
    }
    const refT = Math.max(o.gpu.T, row.twin.T);
    verdict("e", row.gpu.T <= 2 * refT, `3 onestep from step ${row.step}: GPU's max |dT| from the CPU, item on, ${ex(row.gpu.T)} K against at most twice ${ex(refT)} K (item off ${ex(o.gpu.T)} K; the twin's, item on, ${ex(row.twin.T)} K)`);
    // The phase records no twin T_s; the twin's T is the one twin figure it keeps (a departure, stated).
    const refTs = Math.max(o.gpu.Ts, row.twin.T);
    verdict("e", row.gpu.Ts <= 2 * refTs, `3 onestep from step ${row.step}: GPU's max |dT_s| from the CPU, item on, ${ex(row.gpu.Ts)} K against at most twice ${ex(refTs)} K (item off ${ex(o.gpu.Ts)} K; the twin's T, item on, ${ex(row.twin.T)} K)`);
    out.push({ phase: "onestep", step: row.step, on: { T: row.gpu.T, Ts: row.gpu.Ts }, off: { T: o.gpu.T, Ts: o.gpu.Ts }, twin: row.twin.T });
  }
  report.checks.e3 = out;
}

// ------------------------------------------------------------ helpers for (f), (g), (h)

const tmpRoot = mkdtempSync(path.join(os.tmpdir(), "porous-check-"));
const junction = (target, at) => {
  if (!existsSync(target)) return;
  try {
    symlinkSync(target, at, "junction");
  } catch {
    // An existing link is fine.
  }
};
/** A copy of the working tree's frontend src and tools, its DEFAULTS' porousExchange set to `value`. */
function treeCopy(value) {
  const dir = path.join(tmpRoot, `tree-${value}`);
  if (existsSync(dir)) return dir;
  mkdirSync(path.join(dir, "topologicpy-web-frontend"), { recursive: true });
  cpSync(path.join(FRONTEND, "src"), path.join(dir, "topologicpy-web-frontend/src"), { recursive: true });
  cpSync(path.join(FRONTEND, "package.json"), path.join(dir, "topologicpy-web-frontend/package.json"));
  cpSync(path.join(ROOT, "tools"), path.join(dir, "tools"), { recursive: true });
  junction(path.join(FRONTEND, "node_modules"), path.join(dir, "topologicpy-web-frontend/node_modules"));
  junction(path.join(ROOT, "node_modules"), path.join(dir, "node_modules"));
  const file = path.join(dir, "topologicpy-web-frontend/src/core/flamescapes.js");
  const text = readFileSync(file, "utf8");
  const from = "  porousExchange: 0,";
  if (text.split(from).length !== 2) throw new Error("the DEFAULTS line of porousExchange was not found once");
  writeFileSync(file, text.replace(from, `  porousExchange: ${value},`));
  return dir;
}
/** The base revision's tree (git archive), with the node_modules linked in. */
function baseTree() {
  const dir = path.join(tmpRoot, `base-${BASE_REV}`);
  if (existsSync(dir)) return dir;
  mkdirSync(dir, { recursive: true });
  const tar = path.join(tmpRoot, "base.tar");
  const r = spawnSync("git", ["archive", "-o", tar, BASE_REV, "topologicpy-web-frontend/src", "topologicpy-web-frontend/package.json", "tools"], { cwd: ROOT, encoding: "utf8" });
  if (r.status !== 0) throw new Error(`git archive ${BASE_REV}: ${r.stderr}`);
  // Relative paths: an MSYS tar reads "C:" as a remote host.
  const x = spawnSync("tar", ["-xf", path.basename(tar), "-C", path.basename(dir)], { cwd: tmpRoot, encoding: "utf8" });
  if (x.status !== 0) throw new Error(`tar: ${x.stderr}`);
  junction(path.join(FRONTEND, "node_modules"), path.join(dir, "topologicpy-web-frontend/node_modules"));
  junction(path.join(ROOT, "node_modules"), path.join(dir, "node_modules"));
  return dir;
}
/** The unit suite in a frontend directory, with at most --test-workers workers (default 4): its counts. */
const TEST_WORKERS = Number(flag("--test-workers", 4));
function unitSuite(frontendDir) {
  const t0 = performance.now();
  const r = spawnSync(process.execPath, ["--test", `--test-concurrency=${TEST_WORKERS}`, "src/core/*.test.mjs"], { cwd: frontendDir, encoding: "utf8", maxBuffer: 256 * 2 ** 20 });
  const text = `${r.stdout}\n${r.stderr}`;
  const num = (k) => Number((text.match(new RegExp(`^(?:#|\\u2139) ${k} (\\d+)`, "m")) || [])[1] ?? NaN);
  const failed = [...text.matchAll(/^not ok \d+ - (.+)$/gm), ...text.matchAll(/^\s*\u2716 (.+)$/gm)].map((m) => m[1]);
  return { tests: num("tests"), pass: num("pass"), fail: num("fail"), failed: [...new Set(failed)], seconds: (performance.now() - t0) / 1000 };
}
/** Every typed array of a solver state (and of its walls, zones and burner) and its stats, for a bit-for-bit comparison. */
function stateOf(sim) {
  const arrays = {};
  const take = (prefix, obj) => {
    if (!obj) return;
    for (const [k, v] of Object.entries(obj)) if (ArrayBuffer.isView(v)) arrays[`${prefix}${k}`] = v;
  };
  take("", sim);
  take("parts.", sim.parts);
  take("wall.", sim.wall);
  take("zones.", sim.zones);
  const scalars = {};
  for (const [k, v] of Object.entries(sim.stats)) scalars[`stats.${k}`] = v;
  if (sim.burner) for (const [k, v] of Object.entries(sim.burner)) if (typeof v === "number") scalars[`burner.${k}`] = v;
  scalars.time = sim.time;
  scalars.steps = sim.steps;
  return { arrays, scalars };
}
function sameState(base, other) {
  const differ = [];
  for (const [k, a] of Object.entries(base.arrays)) {
    const b = other.arrays[k];
    if (!b || a.length !== b.length) {
      differ.push(k);
      continue;
    }
    const ua = new Uint8Array(a.buffer, a.byteOffset, a.byteLength), ub = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
    for (let q = 0; q < ua.length; q += 1) if (ua[q] !== ub[q]) { differ.push(k); break; }
  }
  for (const [k, v] of Object.entries(base.scalars)) if (!Object.is(v, other.scalars[k]) && JSON.stringify(v) !== JSON.stringify(other.scalars[k])) differ.push(k);
  return differ;
}
/** Leaves of a JSON value: path -> value. */
function leaves(x, p = "", out = new Map()) {
  if (x && typeof x === "object") {
    if (Array.isArray(x)) x.forEach((v, q) => leaves(v, `${p}[${q}]`, out));
    else for (const [k, v] of Object.entries(x)) leaves(v, p ? `${p}.${k}` : k, out);
  } else out.set(p, x);
  return out;
}
/** A timing leaf of the GPU check (16.18's set): wall times, anything under an `ms` object, and every leaf of a `timing` list. */
const TIMING = /(^|\.)(compileMs|ms|cpuMs|gpuMs|encodeMsPerStep|gpuGridOnlyMs)$|(^|\.)ms\.|(^|\.)timing(\[|\.|$)/;
/**
 * The GPU runScene result a leaf belongs to (16.27, decision 4: a run of one
 * phase), or null for a leaf of no GPU run: the CPU side of every phase, and
 * every leaf of the deterministic phases (agreement, onestep, radiation,
 * systems' agreement, walls, soot, zones, manyzones), which are judged bit for
 * bit. The runScene phases' GPU runs: each sprinklers and design run's `gpu`,
 * each systems run's, embers' and the worker's `gpu`, the ensemble's GPU
 * members together, and phase full's GPU run, which holds every leaf of
 * that phase that is not the CPU's or the scene's size (its `gpu` figures, and
 * the GPU's means and the CPU-GPU comparisons computed from them).
 */
function gpuRunOf(k) {
  const m = k.match(/^((?:sprinklers|design)\[\d+\]|systems\.runs\[\d+\]|embers|worker|ensemble\.runs)\.gpu(?:\.|\[|$)/);
  if (m) return `${m[1]}.gpu`;
  if (/^full\./.test(k) && !/(^|\.)cpu(\.|\[|$)|Cpu$/.test(k) && !/^full\.(cells|nodes|frames|horizon|detectors\.count)$/.test(k)) return "full.gpu";
  return null;
}

// ------------------------------------------------------------ (f)

/** heat-closure.mjs's burner room as it builds it, its burner's cells porous with contents of no mass when `porous`. */
function burnerScene(Vx, FCx, h, porous) {
  const box = (x0, y0, z0, x1, y1, z1) => {
    const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
    const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
    return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: Vx.MATERIAL.STONE };
  };
  const W = 5, D = 4, H = 2.7, t = 0.2, door = [1.5, 2.4], doorH = 2.0, Q = 150e3, RAMP = 30;
  const boxes = [box(-t, -t, -t, W + t, 0, D + t), box(-t, H, -t, W + t, H + t, D + t), box(-t, 0, -t, W + t, H, 0), box(-t, 0, D, W + t, H, D + t), box(-t, 0, 0, 0, H, D), box(W, 0, 0, W + t, H, door[0]), box(W, 0, door[1], W + t, H, D), box(W, doorH, door[0], W + t, H, door[1])];
  const lo = [-t, -t, -t], hi = [W + t + 1.0, H + t + 0.2, D + t];
  const n = [0, 1, 2].map((d) => Math.ceil((hi[d] - lo[d]) / h - 1e-6));
  const grid = { nx: n[0], ny: n[1], nz: n[2], h, origin: lo, axes: [0, 1, 2], upAxis: "y", cells: n[0] * n[1] * n[2] };
  const fraction = Vx.volumeFractions(grid, boxes, { rays: Vx.raysFor(grid) });
  const solid = Vx.occupancy(grid, fraction);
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
  const INERT_FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
  const contents = porous ? { cells: cellsOf, masses: cellsOf.map(() => 0) } : { cells: [], masses: [] };
  return {
    scene: { grid, fraction, solid, contents, ignition: null, pilot: null, burner: { cells: cellsOf, hrr: [[0, 0], [RAMP, Q], [1e6, Q]], radiantFraction: 0, fuel: FCx.fuelsFor("A").ignitionFuel }, fuels: { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL } },
    fuel: INERT_FUEL,
  };
}

async function noHeat(out) {
  const B = baseTree();
  const Fb = await imp(path.join(B, "topologicpy-web-frontend/src/core"), "flamescapes.js");
  const Vb = await imp(path.join(B, "topologicpy-web-frontend/src/core"), "voxelize.js");
  const FCb = await imp(path.join(B, "topologicpy-web-frontend/src/core"), "fireClasses.js");
  out.closure = [];
  for (const porous of [false, true]) {
    const h = 0.2;
    const runs = [];
    for (const [Fx, Vx, FCx, opts] of [[Fb, Vb, FCb, {}], [F, V, FC, { porousExchange: 1 }]]) {
      const { scene, fuel } = burnerScene(Vx, FCx, h, porous);
      runs.push(Fx.createSolver(scene, { contentsFuel: fuel, ignitionFuel: fuel, seed: 1, wallConvection: 0, emitAbove: 1e9, ...opts }));
    }
    const [base, on] = runs;
    let firstDiff = null;
    let substeps = F.substepsFor(on.P, h, 0, on.P.dt), next = 1;
    while (on.time < 60 - 1e-9) {
      const dtx = Math.min(on.P.dt / substeps, next - on.time);
      Fb.step(base, dtx);
      F.step(on, dtx);
      if (on.time >= next - 1e-9) {
        if (!firstDiff) {
          const d = sameState(stateOf(base), stateOf(on));
          if (d.length) firstDiff = { t: next, fields: d };
        }
        let s = 0;
        for (const a of [on.u, on.v, on.w]) for (const x of a) s = Math.max(s, Math.abs(x));
        substeps = F.substepsFor(on.P, h, s, on.P.dt);
        next += 1;
      }
    }
    const d = sameState(stateOf(base), stateOf(on));
    const keys = Object.keys(stateOf(base).arrays).length + Object.keys(stateOf(base).scalars).length;
    const porousCells = porous ? [...on.kind].filter((k) => k === 1).length : 0;
    verdict("f", !d.length && !firstDiff, `item on, no porous cell holding heat: heat-closure's ${porous ? `porous room (${porousCells} porous cells of no mass)` : "burner room"} on ${h} m, 60 s (${on.steps} steps), against the base solver (${BASE_REV}) each second and at the end: ${d.length ? `differs in ${d.join(", ")}` : `all ${keys} fields and stats entries bit-identical`}${firstDiff ? `; first difference at ${firstDiff.t} s in ${firstDiff.fields.join(", ")}` : ""}`);
    out.closure.push({ porous, h, differ: d, firstDiff, steps: on.steps });
  }
  // Steckler test 14 on 0.34 m through the suite, its full 300 s: the item on against the base solver (--solver-rev).
  const suite = (extra, file) => spawnSync(process.execPath, [path.join(ROOT, "tools/calibration/validation-suite.mjs"), "--datasets", "steckler", "--cells", "0.34", "--tests", "steckler/14$", "--jobs", "1", "--json", file, ...extra], { cwd: ROOT, encoding: "utf8", maxBuffer: 64 * 2 ** 20 });
  const fBase = path.join(tmpRoot, "steckler-base.json"), fOn = path.join(tmpRoot, "steckler-on.json");
  const rb = suite(["--solver-rev", BASE_REV], fBase);
  const ro = suite(["--solver", "porousExchange=1"], fOn);
  if (rb.status !== 0 || ro.status !== 0 || !existsSync(fBase) || !existsSync(fOn)) {
    verdict("f", false, `the Steckler runs did not finish: base ${rb.status} ${rb.stderr?.slice(-300)}; on ${ro.status} ${ro.stderr?.slice(-300)}`);
  } else {
    const jb = JSON.parse(readFileSync(fBase, "utf8")), jo = JSON.parse(readFileSync(fOn, "utf8"));
    const lb = leaves(jb.runs), lo = leaves(jo.runs);
    const skip = /(^|\.)(wallSeconds|buildSeconds)$/;
    const differ = [...lb.keys()].filter((k) => !skip.test(k) && !Object.is(lb.get(k), lo.get(k)));
    verdict("f", differ.length === 0 && jb.runs.length === 1 && jb.runs[0].health?.ok === true && jo.runs[0].health?.ok === true, `item on, no porous cell: steckler/14 on 0.34 m, 300 s, through the suite with --solver porousExchange=1 against --solver-rev ${BASE_REV}: ${lb.size} recorded outputs of the base, ${differ.length} differ${differ.length ? ` (${differ.slice(0, 8).join(", ")})` : ""}, wall times aside (health base ${JSON.stringify(jb.runs[0].health)}, on ${JSON.stringify(jo.runs[0].health)})`);
    out.steckler = { outputs: lb.size, differ };
  }
}

/** The GPU check's runs, leaf by leaf (16.27, decision 4). */
function gpuOff(out) {
  const gb = flag("--gpu-base", null), gr = flag("--gpu-branch", null);
  if (!gb || !gr) {
    reported("f", "the GPU check's comparison not judged here: give --gpu-base (four runs of the base) and --gpu-branch (the branch's run, item off)");
    return;
  }
  const bases = gb.split(",").map((f) => leaves(JSON.parse(readFileSync(f, "utf8"))));
  const branch = leaves(JSON.parse(readFileSync(gr, "utf8")));
  const timing = (k) => TIMING.test(k);
  const keys = new Set([...bases.flatMap((b) => [...b.keys()]), ...branch.keys()]);
  // The nondeterministic GPU runs: a run any of whose leaves differ between two base runs.
  const nondet = new Set();
  for (const k of keys) {
    if (timing(k)) continue;
    const run = gpuRunOf(k);
    if (!run) continue;
    const vals = bases.map((b) => b.get(k));
    if (vals.some((v) => !Object.is(v, vals[0]))) nondet.add(run);
  }
  // Also a leaf of no GPU run that differs between base runs: reported (the rule judges it bit for bit).
  const baseOwnElse = [];
  const judged = [], differ = [], reportedRuns = new Map();
  for (const k of keys) {
    if (timing(k)) continue;
    const run = gpuRunOf(k);
    const vals = bases.map((b) => b.get(k));
    const v = branch.get(k);
    if (run && nondet.has(run)) {
      const nums = vals.filter((x) => typeof x === "number");
      const r = reportedRuns.get(run) || { leaves: 0, outside: [] };
      r.leaves += 1;
      if (typeof v === "number" && nums.length === vals.length && (v < Math.min(...nums) || v > Math.max(...nums))) r.outside.push(`${k}: ${v} against ${Math.min(...nums)} to ${Math.max(...nums)}`);
      else if (typeof v !== "number" && !vals.some((x) => Object.is(x, v))) r.outside.push(`${k}: ${JSON.stringify(v)} against ${JSON.stringify([...new Set(vals)])}`);
      reportedRuns.set(run, r);
      continue;
    }
    judged.push(k);
    if (vals.some((x) => !Object.is(x, vals[0]))) baseOwnElse.push(k);
    if (!vals.every((x) => Object.is(x, v))) differ.push(`${k}: branch ${JSON.stringify(v)}, base ${JSON.stringify([...new Set(vals.map((x) => JSON.stringify(x)))].map((s) => JSON.parse(s ?? "null")))}`);
  }
  verdict("f", differ.length === 0, `tools/flamescapes-gpu-check.mjs, all phases, item off: ${judged.length} leaves judged bit for bit (every leaf of the deterministic phases and the CPU side of every phase, timings apart), ${differ.length} differ from the base's ${bases.length} runs${differ.length ? `: ${differ.slice(0, 8).join("; ")}` : ""}${baseOwnElse.length ? `; ${baseOwnElse.length} of them vary between base runs themselves: ${baseOwnElse.slice(0, 5).join(", ")}` : ""}`);
  for (const [run, r] of reportedRuns) reported("f", `the GPU run ${run} varies between the ${bases.length} base runs: its ${r.leaves} leaves reported, not judged; the branch's outside the base's range in ${r.outside.length}${r.outside.length ? `: ${r.outside.slice(0, 4).join("; ")}` : ""}`);
  out.gpu = { judged: judged.length, differ, nondet: [...nondet], baseOwnElse, reported: Object.fromEntries(reportedRuns) };
}

async function checkF() {
  console.log("\n(f) Off is off");
  const out = report.checks.f || {};
  if (ONLY.has("f")) {
    const fp = spawnSync(process.execPath, [path.join(ROOT, "tools/flamescapes-fingerprint.mjs")], { cwd: ROOT, encoding: "utf8" });
    const got = { pilot: (fp.stdout.match(/pilot: .*fingerprint (\w+)/) || [])[1], design: (fp.stdout.match(/design fire: .*fingerprint (\w+)/) || [])[1] };
    verdict("f", got.pilot === FP.pilot && got.design === FP.design, `tools/flamescapes-fingerprint.mjs (300 steps, item off): ${got.pilot} and ${got.design} against the base's ${FP.pilot} and ${FP.design}`);
    out.fingerprints = got;
    await noHeat(out);
  }
  if (ONLY.has("fu")) {
    const branch = unitSuite(FRONTEND);
    const base = unitSuite(path.join(baseTree(), "topologicpy-web-frontend"));
    verdict("f", branch.fail === 0 && branch.pass === base.pass && branch.tests === base.tests, `the unit suite, item off: ${branch.pass} of ${branch.tests} pass, ${branch.fail} fail, against the base (${BASE_REV}) ${base.pass} of ${base.tests}, ${base.fail} fail${branch.failed.length ? `; failed: ${branch.failed.join("; ")}` : ""}${base.failed.length ? `; base failed: ${base.failed.join("; ")}` : ""} (${TEST_WORKERS} workers, ${branch.seconds.toFixed(0)} s and ${base.seconds.toFixed(0)} s)`);
    out.unit = { branch, base };
  }
  if (ONLY.has("fg")) gpuOff(out);
  report.checks.f = out;
}

// ------------------------------------------------------------ (g)

function checkG() {
  console.log("\n(g) The unit suite with the default set to 1 (a copy of the working tree's src)");
  const dir = treeCopy(1);
  const r = unitSuite(path.join(dir, "topologicpy-web-frontend"));
  verdict("g", r.fail === 0 && r.pass === r.tests, `the unit suite with DEFAULTS.porousExchange 1: ${r.pass} of ${r.tests} pass, ${r.fail} fail${r.failed.length ? `: ${r.failed.join("; ")}` : ""} (${TEST_WORKERS} workers, ${r.seconds.toFixed(0)} s)`);
  report.checks.g = r;
}

// ------------------------------------------------------------ (h)

/** The fingerprint tool's two rooms, 300 steps, with the given solver options: fingerprint and ms a step (conduct's and the step's). */
function fingerprintRooms(options) {
  const box = (x0, y0, z0, x1, y1, z1) => {
    const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
    const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
    return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: V.MATERIAL.STONE };
  };
  const W = 5, D = 4, H = 2.7, t = 0.2;
  const geometry = {
    floors: [box(-t, -t, -t, W + t, 0, D + t)], roofs: [box(-t, H, -t, W + t, H + t, D + t)],
    walls: [box(-t, 0, -t, W + t, H, 0), box(-t, 0, D, W + t, H, D + t), box(-t, 0, 0, 0, H, D), box(W, 0, 0, W + t, H, 1.5), box(W, 0, 2.4, W + t, H, D), box(W, 2.0, 1.5, W + t, H, 2.4)],
    stairs: [], obstacles: [],
  };
  const { contentsFuel, ignitionFuel, item } = FC.fuelsFor("A");
  const make = {
    pilot: () => {
      const s = R.buildScene(geometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 30000, contentsFuel, ignitionFuel, item, designFire: null, fireLoad: 780e6, seed: 1 });
      s.pilot = { ...s.pilot, power: 200000, temperature: undefined, duration: 60 };
      return s;
    },
    design: () => R.buildScene(geometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 30000, contentsFuel, ignitionFuel, item, designFire: FC.designFireFor("A", "class"), fireLoad: 780e6, seed: 1 }),
  };
  const out = {};
  for (const [name, m] of Object.entries(make)) {
    const scene = m();
    const sim = F.createSolver(scene, { contentsFuel: scene.fuels.contentsFuel, ignitionFuel: scene.fuels.ignitionFuel, embers: false, seed: 1, ...options });
    sim.profile = {};
    const t0 = performance.now();
    for (let s = 0; s < 300; s += 1) F.step(sim, 0.1);
    const ms = (performance.now() - t0) / 300;
    const fp = RC.fingerprint([sim.T, sim.Ts, sim.Y, sim.u, sim.v, sim.w, sim.rho, sim.p, sim.fuelMass, sim.moisture, sim.parts.x.subarray(0, sim.parts.n * 3), Float64Array.of(sim.stats.released, sim.stats.radiated, sim.parts.n)]);
    out[name] = { fingerprint: fp, ms, conduct: sim.profile.conduct / 300, cells: scene.grid.cells };
  }
  return out;
}

function checkH() {
  console.log("\n(h) Speed (reported, not judged; measured on a loaded machine)");
  const runs = [];
  for (const [label, opts] of [["off", {}], ["on", { porousExchange: 1 }], ["off", {}], ["on", { porousExchange: 1 }]]) runs.push({ label, ...fingerprintRooms(opts) });
  for (const room of ["pilot", "design"]) {
    const pick = (label) => runs.filter((r) => r.label === label).map((r) => r[room]);
    const [o1, o2] = pick("off"), [n1, n2] = pick("on");
    reported("h", `the fingerprint tool's ${room === "pilot" ? "200 kW pilot room" : "design-fire room"} (${o1.cells} cells, 300 steps), two runs each: conduct ${fx(o1.conduct, 3)} and ${fx(o2.conduct, 3)} ms a step off, ${fx(n1.conduct, 3)} and ${fx(n2.conduct, 3)} ms on; the step ${fx(o1.ms, 2)} and ${fx(o2.ms, 2)} ms off, ${fx(n1.ms, 2)} and ${fx(n2.ms, 2)} ms on`);
    reported("f", `with the item on and contents, the fingerprint of the ${room} room is ${n1.fingerprint} (off ${o1.fingerprint}, the base's ${FP[room]})`);
  }
  report.checks.h = { runs };
  const bo = flag("--bench-off", null), bn = flag("--bench-on", null);
  if (bo && bn) {
    const off = JSON.parse(readFileSync(bo, "utf8")), on = JSON.parse(readFileSync(bn, "utf8"));
    const rows = [];
    for (const cs of on.cases || []) {
      const o = (off.cases || []).find((x) => x.name === cs.name);
      for (const [set, s1] of Object.entries(cs.sets || {})) {
        const s0 = o?.sets?.[set];
        const r1 = s1.runs?.[0], r0 = s0?.runs?.[0];
        const line = (r, sx) => (r ? `${r.msPerStep.toFixed(2)} ms a step, ${r.realTime.toFixed(2)} times real time, ${r.hrr.length * 5} s of ${on.horizon} s, released ${r.releasedMJ.toFixed(3)} MJ, peak ${r.peakKw.toFixed(0)} kW, ${r.untenable} untenable nodes, ${sx.cells} cells` : "-");
        reported("h", `tools/backend-bench.mjs ${cs.name} ${set} (one run): item off ${line(r0, s0)}; on ${line(r1, s1)}`);
        rows.push({ name: cs.name, set, off: r0 ? { ...r0, hrr: undefined, cells: s0.cells } : null, on: r1 ? { ...r1, hrr: undefined, cells: s1.cells } : null });
      }
    }
    report.checks.h.bench = rows;
  }
}

// ------------------------------------------------------------ run

const t0 = performance.now();
console.log(`Item 17 checks: cells ${CELLS.join(", ")} m, base ${BASE_REV}`);
try {
  if (ONLY.has("s")) await checkS();
  if (ONLY.has("e2")) await checkE2();
  if (ONLY.has("e3")) checkE3();
  if (ONLY.has("f") || ONLY.has("fu") || ONLY.has("fg")) await checkF();
  if (ONLY.has("g")) checkG();
  if (ONLY.has("h")) checkH();
} finally {
  try {
    rmSync(tmpRoot, { recursive: true, force: true });
  } catch {
    // A junction left in the temporary directory is harmless.
  }
}
report.verdicts = verdicts;
report.lines = lines;
report.seconds = (performance.now() - t0) / 1000;
const counts = { pass: lines.filter((l) => l.includes(") PASS:")).length, fail: lines.filter((l) => l.includes(") FAIL:")).length, reported: lines.filter((l) => l.includes(") REPORT:")).length };
report.counts = counts;
console.log(`\nVerdicts (16.26's checks as 16.27 reads them; (h) reported): ${counts.pass} PASS, ${counts.fail} FAIL, ${counts.reported} reported`);
for (const [k, v] of Object.entries(verdicts)) console.log(`  (${k}) ${v ? "PASS" : "FAIL"}`);
console.log(`${report.seconds.toFixed(1)} s`);
const json = flag("--json", null);
if (json) writeFileSync(json, JSON.stringify(report, null, 1));
