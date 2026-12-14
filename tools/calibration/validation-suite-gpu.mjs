/**
 * WebGPU runner for the held-out experimental validation suite (TASK-103).
 *
 * Executes the exact same dataset definitions, geometry voxelisation (lib/fds.mjs),
 * 1 s probe sampling, steady/transient reductions (lib/stats.mjs, lib/head.mjs,
 * lib/probes.mjs), sealed-door representation filter (lib/represented.mjs), and
 * NUREG-1824 statistics/verdicts (validation-suite.mjs bothWays/summarise/printTables)
 * as tools/calibration/validation-suite.mjs, stepping the solver natively on WebGPU
 * inside headless Chrome via playwright-core.
 *
 * Refuses any fallback/software WebGPU adapter and fails loudly if supported(sim)
 * is false (never falls back to CPU silently). Supports incremental JSONL
 * checkpointing (--checkpoint / --resume) for crash-safe full 218-run campaigns.
 *
 *   node tools/calibration/validation-suite-gpu.mjs
 *        [--datasets steckler,nbs,nistnrc,wtc,atf] [--cells 0.20,0.27,0.34]
 *        [--tests REGEX] [--snap seal|nearest|holes] [--pockets drop|keep]
 *        [--burner-vapour] [--vapour-mixing] [--walls test|stone] [--fuel test|app]
 *        [--wall-layers] [--leakage] [--shift dx,dy] [--strict-seal]
 *        [--surface-ray-start] [--surface-emit-floor] [--source-expansion]
 *        [--burnout-heat] [--all-cells] [--horizon-cap S] [--solver k=v,...]
 *        [--json out.json] [--checkpoint out.jsonl] [--resume]
 *        [--chrome PATH] [--headed] [--dry-supported] [--help]
 */
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import { CLAIM, PLAN, SERIES, VERDICT, bothWays, printTables } from "./validation-suite.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../..");
const CORE = path.join(ROOT, "topologicpy-web-frontend/src/core");
const require = createRequire(import.meta.url);

function usage() {
  console.log(`Usage: node tools/calibration/validation-suite-gpu.mjs [options]
  --datasets LIST       Comma-separated datasets (default: steckler,nbs,nistnrc,wtc,atf)
  --cells LIST          Comma-separated cell sizes in m (default: 0.20,0.27,0.34)
  --tests REGEX         Regex filter on "dataset/test" (or "dataset/test@cell" if @ present)
  --snap RULE           seal | nearest | holes (default: seal)
  --pockets RULE        drop | keep (default: drop)
  --burner-vapour       Enable burnerVapour=1
  --vapour-mixing       Enable vapourMixing=1
  --walls MODE          test | stone (default: test)
  --fuel MODE           test | app (default: test)
  --wall-layers         Pass layered wall profiles
  --leakage             Pass FDS input leakage
  --shift dx,dy         Geometry grid shift in m
  --strict-seal         Enable strictSeal occupancy and roof-bounded burnerBase
  --surface-ray-start   Enable surfaceRayStart=1
  --surface-emit-floor  Enable surfaceEmitFloor=1 (requires --surface-ray-start)
  --source-expansion    Enable sourceExpansion=1
  --burnout-heat        Enable burnoutHeat=1
  --all-cells           Run cell sizes listed in PLAN.skipCells
  --horizon-cap S       Cap every run's horizon to S seconds (smoke test only)
  --solver k=v,...      Solver DEFAULTS numeric overrides
  --json FILE           Output full validation-suite JSON report
  --checkpoint FILE     Incremental JSONL checkpoint file (default: <json>.jsonl if --json set)
  --resume              Skip runs already present in --checkpoint and merge into final report
  --chrome PATH         Chrome executable path
  --headed              Launch non-headless Chrome
  --allow-software      CI only: accept a software WebGPU adapter (SwiftShader); results are NOT for calibration
  --dry-supported       Pure-Node check that every selected case passes flamescapesGpu.supported(sim)
  --help, -h            Print this usage message and exit`);
}

function harnessDigests() {
  const out = {};
  const add = (rel) => (out[rel] = createHash("sha256").update(readFileSync(path.join(HERE, rel))).digest("hex").slice(0, 16));
  add("validation-suite.mjs");
  add("validation-suite-gpu.mjs");
  for (const f of readdirSync(path.join(HERE, "lib")).filter((f) => f.endsWith(".mjs")).sort()) add(`lib/${f}`);
  for (const f of readdirSync(path.join(HERE, "data")).filter((f) => f.endsWith(".json")).sort()) add(`data/${f}`);
  return out;
}

function gitState() {
  const git = (...a) => {
    try {
      return execFileSync("git", a, { cwd: ROOT, encoding: "utf8" }).trim();
    } catch {
      return null;
    }
  };
  const files = ["flamescapes.js", "flamescapesRun.js", "flamescapesGpu.js", "flamescapesGpu/kernels.js", "voxelize.js", "fireClasses.js"];
  const digests = {};
  for (const f of files) {
    try {
      digests[f] = createHash("sha256").update(readFileSync(path.join(CORE, f))).digest("hex").slice(0, 16);
    } catch {
      digests[f] = null;
    }
  }
  return {
    head: git("rev-parse", "HEAD"),
    branch: git("rev-parse", "--abbrev-ref", "HEAD"),
    status: (git("status", "--porcelain") || "").split("\n").filter(Boolean),
    solverDiff: (git("diff", "--stat", "HEAD", "--", "topologicpy-web-frontend/src/core") || "").split("\n").filter(Boolean),
    solverDigests: digests,
    harnessDigests: harnessDigests(),
  };
}

async function loadChromium() {
  if (process.env.PW_PATH) {
    const pw = require(process.env.PW_PATH);
    return pw.chromium;
  }
  try {
    const pw = await import("playwright-core");
    return pw.chromium;
  } catch {
    const fallback = path.resolve(ROOT, "../TopologicStudio-Next/node_modules/playwright-core/index.js");
    if (existsSync(fallback)) return require(fallback).chromium;
    throw new Error("playwright-core not found (install in node_modules or set PW_PATH)");
  }
}

async function dryCheckSupported(cases) {
  const F = await import(pathToFileURL(path.join(CORE, "flamescapes.js")).href);
  const R = await import(pathToFileURL(path.join(CORE, "flamescapesRun.js")).href);
  const FC = await import(pathToFileURL(path.join(CORE, "fireClasses.js")).href);
  const VX = await import(pathToFileURL(path.join(CORE, "voxelize.js")).href);
  const G = await import(pathToFileURL(path.join(CORE, "flamescapesGpu.js")).href);
  const L = await import("./lib/fds.mjs");

  const A = FC.fuelsFor("A").ignitionFuel;
  const INERT_FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
  let pass = 0;
  const failed = [];
  for (const c of cases) {
    const { test: T, h } = c;
    const geo = { ...T.geometry, fire: [] };
    const gr = L.gridFor(geo, h, VX, { snap: c.snap, ...(c.shift ? { shift: c.shift } : {}), ...(c.strictSeal ? { strictSeal: true } : {}) });
    let inert = null;
    if (c.walls !== "stone" && T.materials) {
      const slots = T.materials.slots;
      inert = [0, 1, 2].map((q) => {
        const m = slots[q] || slots[0];
        const lumped = { rho: m.arealMass / h, c: m.c, k: m.k, eps: m.eps };
        return c.wallLayers && m.layers?.length ? { ...lumped, layers: m.layers.map((l) => ({ thickness: l.thickness, rho: l.rho, c: l.c, k: l.k })) } : lumped;
      });
    }
    const base = L.burnerBase(gr, T.burner, c.strictSeal ? { strictSeal: true } : undefined);
    const fuel = c.fuelRule !== "app" && T.fuel
      ? { heatOfCombustion: T.fuel.heatOfCombustion, yields: { co2: T.fuel.yields.co2, co: T.fuel.yields.co ?? 0, soot: T.fuel.yields.soot ?? 0 }, embers: false, ignitionTemperature: A.ignitionTemperature }
      : T.co2PerJ ? { ...A, yields: { ...A.yields, co2: T.co2PerJ * A.heatOfCombustion } } : A;
    const spec = R.itemBurner(gr.grid, gr.solid, base.cells[0].c, { alpha: 0.0117, item: { area: T.burner.area, mass: 1 }, fuel });
    spec.hrr = T.burner.hrrW;
    spec.design = null;
    if (c.fuelRule !== "app" && T.burner.radiantFraction != null) {
      spec.radiantFraction = T.burner.radiantFraction;
      spec.rays = 16;
    }
    const leakage = !c.leakage
      ? null
      : !T.leakage
      ? []
      : [
          ...T.leakage.zones.map((z) => ({ area_m2: z.area_m2, referencePressure_Pa: z.referencePressure_Pa, pressureExponent: z.pressureExponent, toZone: z.to, source: "ZONE LEAK_AREA" })),
          ...T.leakage.hvac.filter((v) => v.area_m2 != null).map((v) => ({ area_m2: v.area_m2, ventXb: v.ventXb, to: v.vent2, source: `HVAC ${v.type || "leak"} '${v.id}'` })),
        ];
    const scene = { grid: gr.grid, fraction: gr.fraction, solid: gr.solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner: spec, fuels: { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL } };
    const sim = F.createSolver(scene, {
      contentsFuel: INERT_FUEL,
      ignitionFuel: INERT_FUEL,
      seed: 1,
      ambient: T.ambientC + 273.15,
      ...(inert ? { inert } : {}),
      ...(leakage ? { leakage } : {}),
      ...(c.surfaceRayStart ? { surfaceRayStart: 1 } : {}),
      ...(c.surfaceEmitFloor ? { surfaceEmitFloor: 1 } : {}),
      ...(c.sourceExpansion ? { sourceExpansion: 1 } : {}),
      ...(c.burnoutHeat ? { burnoutHeat: 1 } : {}),
      ...(c.burnerVapour ? { burnerVapour: 1 } : {}),
      ...(c.vapourMixing ? { vapourMixing: 1 } : {}),
      ...c.solver,
    });
    if (G.supported(sim)) pass += 1;
    else failed.push(c.id);
  }
  console.log(`dry-supported: ${pass}/${cases.length} supported on WebGPU`);
  if (failed.length) {
    console.error(`UNSUPPORTED (${failed.length}): ${failed.slice(0, 10).join(", ")}${failed.length > 10 ? " ..." : ""}`);
    process.exitCode = 1;
  }
}

/**
 * Browser-side execution of one validation case on WebGPU.
 * Serialized into Chrome via page.evaluate; uses the exact repository ESM modules
 * served over local HTTP with zero per-second IPC overhead.
 */
async function runCaseInBrowser(c) {
  const { F, R, FC, VX, G, L, S, HD, PR, runner } = window.__valSuite;
  const t0 = performance.now();
  const { test: T, h, horizon, dataset } = c;
  const geo = { ...T.geometry, fire: [] };
  const gr = L.gridFor(geo, h, VX, { snap: c.snap, ...(c.shift ? { shift: c.shift } : {}), ...(c.strictSeal ? { strictSeal: true } : {}) });
  const { grid, solid } = gr;
  const KELVIN = 273.15;
  const Ta = T.ambientC + KELVIN;

  let inert = null, wallCells = null;
  if (c.walls !== "stone" && T.materials) {
    const M = VX.MATERIALS;
    const slots = T.materials.slots;
    wallCells = [0, 0, 0];
    for (let k = 0; k < grid.nz; k += 1) for (let j = 0; j < grid.ny; j += 1) for (let i = 0; i < grid.nx; i += 1) {
      const cc = gr.at(i, j, k);
      const f = gr.fraction[cc * M];
      if (!(f > 0)) continue;
      const [x, y, z] = gr.centre(i, j, k);
      let slot = 0;
      for (const r of T.materials.rules) {
        const inBox = !r.xb || (x >= r.xb[0] - h && x <= r.xb[1] + h && y >= r.xb[2] - h && y <= r.xb[3] + h && z >= r.xb[4] - h && z <= r.xb[5] + h);
        if (inBox && (!r.floor || z < gr.bbox[4])) {
          slot = r.slot;
          break;
        }
      }
      if (slot) {
        gr.fraction[cc * M] = 0;
        gr.fraction[cc * M + slot] += f;
      }
      if (solid[cc]) wallCells[slot] += 1;
    }
    inert = [0, 1, 2].map((q) => {
      const m = slots[q] || slots[0];
      const lumped = { rho: m.arealMass / h, c: m.c, k: m.k, eps: m.eps };
      return c.wallLayers && m.layers?.length ? { ...lumped, layers: m.layers.map((l) => ({ thickness: l.thickness, rho: l.rho, c: l.c, k: l.k })) } : lumped;
    });
  }

  const base = L.burnerBase(gr, T.burner, c.strictSeal ? { strictSeal: true } : undefined);
  if (!base.cells.length) throw new Error(`${c.id}: no open cell over the burner`);
  const cell0 = base.cells[0].c;
  const A = FC.fuelsFor("A").ignitionFuel;
  const fuel = c.fuelRule !== "app" && T.fuel
    ? { heatOfCombustion: T.fuel.heatOfCombustion, yields: { co2: T.fuel.yields.co2, co: T.fuel.yields.co ?? 0, soot: T.fuel.yields.soot ?? 0 }, embers: false, ignitionTemperature: A.ignitionTemperature }
    : T.co2PerJ ? { ...A, yields: { ...A.yields, co2: T.co2PerJ * A.heatOfCombustion } } : A;
  const spec = R.itemBurner(grid, solid, cell0, { alpha: 0.0117, item: { area: T.burner.area, mass: 1 }, fuel });
  spec.hrr = T.burner.hrrW;
  spec.design = null;
  if (c.fuelRule !== "app" && T.burner.radiantFraction != null) {
    spec.radiantFraction = T.burner.radiantFraction;
    spec.rays = 16;
  }
  const INERT_FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
  const scene = { grid, fraction: gr.fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner: spec, fuels: { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL } };
  const leakage = !c.leakage
    ? null
    : !T.leakage
    ? []
    : [
        ...T.leakage.zones.map((z) => ({ area_m2: z.area_m2, referencePressure_Pa: z.referencePressure_Pa, pressureExponent: z.pressureExponent, toZone: z.to, source: "ZONE LEAK_AREA" })),
        ...T.leakage.hvac.filter((v) => v.area_m2 != null).map((v) => ({ area_m2: v.area_m2, ventXb: v.ventXb, to: v.vent2, source: `HVAC ${v.type || "leak"} '${v.id}'` })),
      ];
  const surfaceRayStart = c.surfaceRayStart ? { surfaceRayStart: 1 } : {};
  const surfaceEmitFloor = c.surfaceEmitFloor ? { surfaceEmitFloor: 1 } : {};
  const sourceExpansion = c.sourceExpansion ? { sourceExpansion: 1 } : {};
  const burnoutHeat = c.burnoutHeat ? { burnoutHeat: 1 } : {};
  const burnerVapour = c.burnerVapour ? { burnerVapour: 1 } : {};
  const vapourMixing = c.vapourMixing ? { vapourMixing: 1 } : {};

  const sim = F.createSolver(scene, {
    contentsFuel: INERT_FUEL,
    ignitionFuel: INERT_FUEL,
    seed: 1,
    ambient: Ta,
    ...(inert ? { inert } : {}),
    ...(leakage ? { leakage } : {}),
    ...surfaceRayStart,
    ...surfaceEmitFloor,
    ...sourceExpansion,
    ...burnoutHeat,
    ...burnerVapour,
    ...vapourMixing,
    ...c.solver,
  });
  if (!G.supported(sim)) throw new Error(`${c.id}: flamescapesGpu.supported(sim) returned false (refusing CPU fallback)`);

  let wallCheck = null;
  if (inert) {
    const wc = solid.findIndex((s0) => s0 === 1);
    const f = Array.from({ length: VX.MATERIALS }, (_, m) => gr.fraction[wc * VX.MATERIALS + m]);
    const expect = f.reduce((a, x, m) => a + (m < 3 ? x * inert[m].rho * inert[m].c * h ** 3 : 0), 0);
    wallCheck = { honoured: Math.abs(sim.inertC[wc] - expect) <= 1e-6 * expect, cellHeatCapacity: +sim.inertC[wc].toFixed(1), expected: +expect.toFixed(1) };
  }

  // Topology regions for connect() match CPU's topology(sim) identically (no contents cells change kind).
  const topo = F.topology(sim);
  let trees = (T.trees || []).map((tr) => {
    const t = L.treeCells(gr, tr.x, tr.y, (tr.z0 ?? 0) + tr.H, tr.z0 ?? null, { pockets: c.pockets });
    return { ...tr, all: t.cells, pocket: { dropped: t.dropped, midTree: t.midTree, ceiling: L.column(gr, tr.x, tr.y, tr.z0 ?? null).top } };
  });
  let points = (T.points || []).map((p) => ({ ...p, cell: null }));
  let door = T.door ? { col: L.column(gr, T.door.x, T.door.y, null) } : null;
  const uAt = (i, j, k) => i + (grid.nx + 1) * (j + grid.ny * k);
  const vAt = (i, j, k) => i + grid.nx * (j + (grid.ny + 1) * k);
  const wAt = (i, j, k) => i + grid.nx * (j + grid.ny * k);
  let probes = (T.probes || []).map((p) => ({ ...p, cell: null }));
  let doorFlow = null;
  let region = null;

  const connect = () => {
    const home = cell0;
    const reg = topo?.region;
    const inHome = (cc) => reg[cc] === reg[home];
    const ok = (cc) => sim.kind[cc] !== F.SOLID && inHome(cc);
    trees = trees.map((tr) => {
      const kept = tr.all.filter((q) => ok(q.c));
      const floor = kept.length ? kept[0].z - h / 2 : 0;
      const top = kept.length ? kept[kept.length - 1].z + h / 2 : 0;
      const end = tr.pocket.dropped.length && tr.all.length ? tr.all[tr.all.length - 1].z + h / 2 - floor : null;
      return { ...tr, dropped: tr.all.length - kept.length, modelH: top - floor, z: kept.map((q) => q.z - floor), cells: kept.map((q) => q.c), end };
    });
    points = points.map((p) => {
      const cell = L.deviceCell(gr, p.x, p.y, p.z, ok);
      if (!p.path) return { ...p, cell };
      const cells = new Set();
      for (let q = 0; q <= 8; q += 1) {
        const [a, b] = p.path;
        const d = L.deviceCell(gr, a[0] + ((b[0] - a[0]) * q) / 8, a[1] + ((b[1] - a[1]) * q) / 8, a[2] + ((b[2] - a[2]) * q) / 8, ok);
        if (d) cells.add(d.c);
      }
      return { ...p, cell, pathCells: [...cells] };
    });
    if (door) {
      const d = door.col;
      const kept = d.cells.filter((q) => ok(q.c));
      door.faces = kept.map((q) => [uAt(d.i, q.j, d.k), uAt(d.i + 1, q.j, d.k)]);
      door.z = kept.map((q) => q.z - gr.bbox[4]);
      door.sill = kept.length ? kept[0].z - h / 2 - gr.bbox[4] : null;
      door.soffit = kept.length ? kept[kept.length - 1].z + h / 2 - gr.bbox[4] : null;
      const jm = kept.length ? kept[kept.length >> 1].j : 0;
      let w = 0;
      for (let k = 0; k < grid.nz; k += 1) if (ok(gr.at(d.i, jm, k))) w += 1;
      door.width = w * h;
    }
    probes = probes.map((p) => ({ ...p, cell: L.deviceCell(gr, p.x, p.y, p.z, ok) }));
    if (T.doorFlow) {
      const f = T.doorFlow;
      const faces = [];
      if (f.axis === "y") {
        const kF = Math.round((f.plane - grid.origin[2]) / h);
        for (let j = 0; j < grid.ny; j += 1) for (let i = 0; i < grid.nx; i += 1) {
          const [x, , z] = gr.centre(i, j, kF);
          if (x < f.x[0] || x > f.x[1] || z < f.z[0] || z > f.z[1] || kF < 1 || kF >= grid.nz) continue;
          const a = gr.at(i, j, kF - 1), b = gr.at(i, j, kF);
          if (!ok(a) || !ok(b)) continue;
          faces.push({ w: wAt(i, j, kF), outside: f.inward > 0 ? a : b, inside: f.inward > 0 ? b : a });
        }
        doorFlow = { faces, inward: f.inward, area: faces.length * h * h, plane: grid.origin[2] + kF * h, axis: "y" };
      } else {
        const iF = Math.round((f.plane - grid.origin[0]) / h);
        for (let k = 0; k < grid.nz; k += 1) for (let j = 0; j < grid.ny; j += 1) {
          const [, y, z] = gr.centre(iF, j, k);
          if (y < f.y[0] || y > f.y[1] || z < f.z[0] || z > f.z[1] || iF < 1 || iF >= grid.nx) continue;
          const a = gr.at(iF - 1, j, k), b = gr.at(iF, j, k);
          if (!ok(a) || !ok(b)) continue;
          faces.push({ u: uAt(iF, j, k), outside: f.inward > 0 ? a : b, inside: f.inward > 0 ? b : a });
        }
        doorFlow = { faces, inward: f.inward, area: faces.length * h * h, plane: grid.origin[0] + iF * h };
      }
    }
    let n = 0;
    for (let cc = 0; cc < sim.N; cc += 1) if (ok(cc)) n += 1;
    region = { source: "solver regions", openCells: n };
  };

  const MOLAR = F.MOLAR, NS = F.NS, SP = F.SPECIES, MN2 = 0.028014;
  const moleFraction = (Y, c0, s) => {
    let inv = 0, rest = 1;
    for (let q = 0; q < NS; q += 1) {
      const y = Y[c0 * NS + q];
      inv += y / MOLAR[q];
      rest -= y;
    }
    inv += Math.max(0, rest) / MN2;
    return Y[c0 * NS + s] / MOLAR[s] / inv;
  };
  const x0O2 = (() => {
    const y = 0.232;
    return y / 0.032 / (y / 0.032 + (1 - y) / MN2);
  })();
  const along = (fields, axis, { i, j, k }) =>
    axis === "x"
      ? 0.5 * (fields.u[uAt(i, j, k)] + fields.u[uAt(i + 1, j, k)])
      : axis === "z"
      ? 0.5 * (fields.v[vAt(i, j, k)] + fields.v[vAt(i, j + 1, k)])
      : 0.5 * (fields.w[wAt(i, j, k)] + fields.w[wAt(i, j, k + 1)]);

  const dt = sim.P.dt;
  const slots = Math.ceil(1 / dt) * Math.max(1, sim.P.maxSubsteps || 1) + 2;
  const gpu = runner.createSim(sim, { slots });
  const seconds = [];
  let treeT = [], pointV = [], probeV = [];
  const flowIn = [], flowOut = [], flowHeatOut = [];
  const doorU = [];
  let speed = 0, mostSubsteps = 1, health = null, peakSpeed = 0;
  let statsReleased = 0, statsRadiated = 0, statsPilot = 0, statsRadiatedOut = 0, itemBefore = 0;
  let actualSteps = 0;
  const ledger = [];
  const ledgerEvery = Math.max(1, Math.round(horizon / 10));
  const MJ = (x) => (Number.isFinite(x) ? +(x / 1e6).toFixed(4) : null);

  const built = performance.now();
  try {
    for (let k = 0; k < horizon; k += 1) {
      const end = k + 1;
      const substeps = F.substepsFor(sim.P, h, speed, dt);
      mostSubsteps = Math.max(mostSubsteps, substeps);
      while (gpu.time < end - 1e-9) {
        gpu.step(Math.min(dt / substeps, end - gpu.time));
        actualSteps += 1;
      }
      const frame = await gpu.readFrame({ particles: false });
      const burnerDelta = sim.burner ? sim.burner.released - itemBefore : 0;
      if (sim.burner) itemBefore = sim.burner.released;
      statsReleased += frame.released + burnerDelta;
      statsRadiated += frame.radiated;
      statsPilot += frame.pilotHeat;
      if (frame.radiatedOut !== undefined) statsRadiatedOut += frame.radiatedOut;

      const reading = { maxT: frame.maxT, maxSpeed: frame.maxSpeed, gasHeat: frame.gasHeat, nonFinite: frame.nonFinite };
      speed = reading.maxSpeed;
      peakSpeed = Math.max(peakSpeed, speed);
      const verdict = F.healthVerdict(reading, statsReleased + statsPilot);
      if (!verdict.ok) {
        health = { ok: false, reason: verdict.reason, time: end, value: Number.isFinite(verdict.value) ? +verdict.value.toFixed(1) : null };
        break;
      }

      const fields = await gpu.readFields();
      if (end % ledgerEvery === 0 || end === horizon) {
        let walls = 0;
        for (let cc = 0; cc < sim.N; cc += 1) if (sim.inertC[cc] > 0) walls += sim.inertC[cc] * (fields.Ts[cc] - Ta);
        ledger.push({
          t: end,
          released: MJ(statsReleased),
          radiated: MJ(statsRadiated),
          gas: MJ(reading.gasHeat),
          walls: MJ(walls),
          shell: null,
          leakKg: null,
          leak: null,
          leakAbs: null,
          radiatedOut: c.surfaceRayStart ? MJ(statsRadiatedOut) : null,
          surfaceRays: null,
          surfaceCrossings: null,
        });
      }
      if (k === 0) {
        connect();
        treeT = trees.map(() => []);
        pointV = points.map(() => []);
        probeV = probes.map(() => []);
      }
      seconds.push(end);
      trees.forEach((tr, q) => treeT[q].push(Float32Array.from(tr.cells, (cc) => fields.T[cc])));
      points.forEach((p, q) => {
        if (!p.cell) return pointV[q].push(NaN);
        const cc = p.cell.c;
        if (p.quantity === "smoke") {
          const list = p.pathCells?.length ? p.pathCells : [cc];
          let rs = 0;
          for (const c1 of list) rs += fields.rho[c1] * fields.Y[c1 * NS + SP.SOOT];
          const K = R.SOOT_EXTINCTION * (rs / list.length);
          return pointV[q].push(100 * (1 - Math.exp(-K)));
        }
        pointV[q].push(p.quantity === "o2" ? moleFraction(fields.Y, cc, SP.O2) : p.quantity === "co2" ? moleFraction(fields.Y, cc, SP.CO2) : p.quantity === "soot" ? fields.Y[cc * NS + SP.SOOT] : fields.T[cc]);
      });
      if (door) doorU.push(Float32Array.from(door.faces, ([a, b]) => 0.5 * (fields.u[a] + fields.u[b])));
      probes.forEach((p, q) => probeV[q].push(p.cell ? +(p.sign * along(fields, p.axis, p.cell)).toFixed(3) : null));
      if (doorFlow) {
        let fin = 0, fout = 0, hout = 0;
        for (const fc of doorFlow.faces) {
          const un = doorFlow.inward * (fc.w != null ? fields.w[fc.w] : fields.u[fc.u]);
          if (un > 0) fin += un * fields.rho[fc.outside] * h * h;
          else {
            fout -= un * fields.rho[fc.inside] * h * h;
            hout -= (un * fields.rho[fc.inside] * h * h * 1005 * (fields.T[fc.inside] - Ta)) / 1000;
          }
        }
        flowIn.push(+fin.toFixed(4));
        flowOut.push(+fout.toFixed(4));
        flowHeatOut.push(+hout.toFixed(2));
      }
    }
  } finally {
    gpu.destroy();
  }
  const ran = performance.now();
  health ||= { ok: true, maxSpeed: +peakSpeed.toFixed(2), substeps: mostSubsteps };

  const headSeries = {};
  trees.forEach((tr, q) => {
    if (!tr.z) return;
    const pick = tr.z.map((z, i) => (z >= 1.5 - h && z <= 2.0 + h ? i : -1)).filter((i) => i >= 0);
    if (!pick.length) return;
    headSeries[tr.id] = { z: pick.map((i) => +tr.z[i].toFixed(3)), T: pick.map((i) => treeT[q].map((row) => +row[i].toFixed(2))), ...(tr.end != null ? { end: +tr.end.toFixed(3) } : {}) };
  });

  const pairs = [];
  const push = (quantity, device, model, measured, extra = {}) => pairs.push({ dataset, test: T.id, cell: h, quantity, device, model: Number.isFinite(model) ? +model.toFixed(4) : null, measured: Number.isFinite(measured) ? +measured.toFixed(4) : null, ...extra });
  const mean = (rows) => {
    const out = new Float64Array(rows[0].length);
    for (const r of rows) for (let q = 0; q < r.length; q += 1) out[q] += r[q] / rows.length;
    return out;
  };
  if (health.ok) {
    if (T.steady) {
      const from = c.steadyFrom;
      const pick = seconds.map((s, q) => (s > from ? q : -1)).filter((q) => q >= 0);
      if (!pick.length) throw new Error(`${c.id}: no readings after ${from} s (horizon ${horizon} s)`);
      trees.forEach((tr, q) => {
        const prof = mean(pick.map((p) => treeT[q][p]));
        const jt = S.janssensTran(tr.z, Array.from(prof), tr.modelH);
        const m = T.measured.trees[tr.id];
        push("hglTemperature", tr.id, jt.upper - Ta, m.Tu - T.ambientC);
        push("hglDepth", tr.id, tr.modelH - jt.height, m.H - m.zi);
      });
      if (door && T.measured.door.z.length) {
        const u = mean(pick.map((p) => doorU[p]));
        const z = door.z.slice().reverse(), v = Array.from(u).reverse();
        const md = T.measured.door;
        push("doorVelocity", "door", Math.max(...v), Math.max(...md.V));
        const mz = md.z.map((zz, q) => [zz, md.V[q]]).sort((a, b) => a[0] - b[0]);
        const at = (zz) => {
          if (zz <= mz[0][0]) return mz[0][1];
          for (let q = 1; q < mz.length; q += 1) if (zz <= mz[q][0]) return mz[q - 1][1] + ((zz - mz[q - 1][0]) / (mz[q][0] - mz[q - 1][0])) * (mz[q][1] - mz[q - 1][1]);
          return mz[mz.length - 1][1];
        };
        const cellMean = (zc) => { let a = 0; for (let q = 0; q < 20; q += 1) a += at(zc - h / 2 + ((q + 0.5) * h) / 20); return a / 20; };
        const zTop = mz[mz.length - 1][0];
        const cellsIn = door.z.filter((zc) => zc - h / 2 < zTop);
        if (cellsIn.length) push("doorVelocityCell", "door", Math.max(...v), Math.max(...cellsIn.map(cellMean)));
        push("neutralPlane", "door", S.crossing(z, v), S.crossing(md.z, md.V));
      }
    } else {
      const M = T.measured;
      const dts = M.times.slice(1).map((t, q) => t - M.times[q]).sort((a, b) => a - b);
      const spacing = dts[dts.length >> 1] || 1;
      const at = (t, series) => {
        const lo = t - spacing / 2, hi = t + spacing / 2;
        const rows = [];
        for (let q = 0; q < seconds.length; q += 1) if (seconds[q] > lo && seconds[q] <= hi) rows.push(series[q]);
        return rows.length ? rows : null;
      };
      const inWindow = (w) => M.times.map((t, q) => [t, q]).filter(([t]) => t >= Math.max(1, w[0]) && t <= Math.min(w[1], horizon));
      trees.forEach((tr, q) => {
        const m = M.trees[tr.id];
        for (const quantity of ["hglTemperature", "hglDepth"]) {
          const w = T.windows[quantity];
          let best = null, bestM = null;
          for (const [t, iq] of inWindow(w)) {
            const rows = at(t, treeT[q]);
            const meas = quantity === "hglTemperature" ? m.Tu[iq] : m.zi[iq];
            if (!rows || meas == null) continue;
            const jt = S.janssensTran(tr.z, Array.from(mean(rows)), tr.modelH);
            const mv = quantity === "hglTemperature" ? jt.upper - Ta : tr.modelH - jt.height;
            const ev = quantity === "hglTemperature" ? meas - T.ambientC : m.H - meas;
            best = best == null ? mv : Math.max(best, mv);
            bestM = bestM == null ? ev : Math.max(bestM, ev);
          }
          push(quantity, tr.id, best, bestM);
        }
      });
      points.forEach((p, q) => {
        const series = M.points[p.id];
        if (!p.cell || !series) return;
        const pre = M.times.map((t, iq) => (t <= 0 && series[iq] != null && series[iq] > 0.01 ? series[iq] : null)).filter((x) => x != null);
        const x0 = pre.length ? pre.reduce((a, b) => a + b, 0) / pre.length : p.quantity === "o2" ? 0.209 : 0;
        let best = null, bestM = null, sum = 0, sumM = 0, count = 0;
        for (const [t, iq] of inWindow(T.windows[p.quantity])) {
          const rows = at(t, pointV[q].map((x) => [x]));
          const meas = series[iq];
          if (!rows || meas == null || (p.quantity === "o2" && meas < 0.01)) continue;
          const mv = mean(rows)[0];
          const model = p.quantity === "o2" ? x0O2 - mv : p.quantity === "co2" || p.quantity === "smoke" || p.quantity === "soot" ? mv : mv - Ta;
          const measured = p.quantity === "o2" ? x0 - meas : p.quantity === "co2" || p.quantity === "smoke" || p.quantity === "soot" ? meas - x0 : meas - T.ambientC;
          if (p.metric === "mean") {
            sum += model;
            sumM += measured;
            count += 1;
          } else {
            best = best == null ? model : Math.max(best, model);
            bestM = bestM == null ? measured : Math.max(bestM, measured);
          }
        }
        const mVal = p.metric === "mean" ? (count ? sum / count : null) : best;
        const eVal = p.metric === "mean" ? (count ? sumM / count : null) : bestM;
        push(p.quantity, p.id, mVal, eVal, { moved: p.cell.moved });
      });
    }
  }

  const head = HD.headPairs({ dataset, cell: h, horizon, health, series: { from: 1, step: 1, head: headSeries } }, T, c.steadyFrom);
  pairs.push(...head.pairs);
  const probeSeries = Object.fromEntries(probes.map((p, q) => [p.id, probeV[q] || []]));
  const flowSeries = doorFlow ? { in: flowIn, out: flowOut, heatOut: flowHeatOut, faces: doorFlow.faces.length, plane: doorFlow.plane } : null;
  const probed = PR.probePairs({ dataset, cell: h, horizon, health, series: { from: 1, step: 1, probes: probeSeries, doorFlow: flowSeries } }, T);
  pairs.push(...probed.pairs);

  const burnerIntegral = (table, t1) => {
    let E = 0;
    for (let q = 1; q < table.length; q += 1) {
      const [a, qa] = table[q - 1], [b, qb] = table[q];
      if (a >= t1) break;
      const e = Math.min(b, t1);
      const qe = b > a ? qa + ((qb - qa) * (e - a)) / (b - a) : qb;
      E += 0.5 * (qa + qe) * (e - a);
    }
    const [tl, ql] = table[table.length - 1];
    if (t1 > tl) E += ql * (t1 - tl);
    return E;
  };
  const Qpeak = Math.max(...T.burner.hrrW.map((r) => r[1]));
  return {
    id: c.id,
    backend: "webgpu",
    dataset,
    test: T.id,
    cell: h,
    horizon,
    snap: c.snap ?? "seal",
    pockets: c.pockets ?? "drop",
    ...(c.shift ? { shift: c.shift } : {}),
    ...(c.strictSeal ? { strictSeal: true } : {}),
    grid: [grid.nx, grid.ny, grid.nz],
    cells: grid.cells,
    openCells: solid.reduce((a, s) => a + (s ? 0 : 1), 0),
    actualSteps,
    plumeIndex: +S.plumeIndex(Qpeak, h).toFixed(2),
    peakKW: Math.round(Qpeak / 1000),
    burner: {
      baseMoved: base.moved,
      cells: spec.layers.reduce((a, l) => a + l.length, 0),
      columns: spec.layers[0]?.length ?? 0,
      layers: spec.layers.length,
      radiantFraction: spec.radiantFraction,
      radiantMJ: +((sim.burner?.radiant ?? 0) / 1e6).toFixed(3),
      released: +(statsReleased / 1e6).toFixed(3),
      expectedMJ: +(burnerIntegral(T.burner.hrrW, health.ok ? horizon : health.time) / 1e6).toFixed(3),
    },
    trees: trees.map((tr) => ({ id: tr.id, modelCeiling: tr.modelH != null ? +tr.modelH.toFixed(3) : null, nominal: tr.H, cells: tr.cells ? tr.cells.length : null, droppedCells: tr.dropped ?? null, pockets: { dropped: tr.pocket.dropped.map((q) => ({ z: +q.z.toFixed(3), j: q.j, c: q.c, ...(q.pocket ? { pocket: true } : {}) })), midTree: tr.pocket.midTree, endsAt: tr.all.length ? +(tr.all[tr.all.length - 1].z + h / 2).toFixed(3) : null, snappedCeiling: tr.pocket.ceiling != null ? +tr.pocket.ceiling.toFixed(3) : null } })),
    points: points.map((p) => ({ id: p.id, moved: p.cell ? p.cell.moved : null, ...(p.pathCells ? { pathCells: p.pathCells.length } : {}) })),
    fuel: { heatOfCombustion: fuel.heatOfCombustion, yields: fuel.yields, rule: c.fuelRule !== "app" && T.fuel ? "the test fuel's" : T.co2PerJ ? "class A, CO2 per joule matched" : "class A as the app has it" },
    solverOptions: { ambient: Ta, ...(inert ? { inert } : {}), ...(leakage ? { leakage } : {}), ...surfaceRayStart, ...surfaceEmitFloor, ...sourceExpansion, ...burnoutHeat, ...burnerVapour, ...vapourMixing, ...c.solver },
    door: door && door.z ? { cells: door.z.length, width: +door.width.toFixed(3), sill: door.sill != null ? +door.sill.toFixed(3) : null, soffit: door.soffit != null ? +door.soffit.toFixed(3) : null, measured: { width: T.opening?.[0]?.width ?? null, sill: T.door.sill, soffit: T.door.soffit } } : null,
    region,
    walls: inert ? { slots: T.materials.slots.map((m) => m.surface), rhoModel: inert.map((m) => +m.rho.toFixed(2)), solidCells: wallCells, check: wallCheck } : "the solver's stone",
    health,
    ledger,
    series: { from: 1, step: 1, head: headSeries, ...(probes.length ? { probes: probeSeries } : {}), ...(flowSeries ? { doorFlow: flowSeries } : {}) },
    head: { excluded: head.excluded, missing: head.missing },
    ...(probes.length ? { probes: { cells: probes.map((p) => ({ id: p.id, moved: p.cell ? p.cell.moved : null })), notes: probed.notes } } : {}),
    ...(doorFlow ? { doorFlow: { faces: doorFlow.faces.length, area: +doorFlow.area.toFixed(3), plane: +doorFlow.plane.toFixed(3), measuredArea: T.doorFlow.area ?? null } } : {}),
    wallSeconds: +((ran - built) / 1000).toFixed(2),
    buildSeconds: +((built - t0) / 1000).toFixed(2),
    pairs,
  };
}

async function main() {
  const args = process.argv.slice(2);
  if (args.includes("--help") || args.includes("-h")) {
    usage();
    return;
  }
  const flag = (name, fallback) => {
    const i = args.indexOf(name);
    return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
  };
  const datasets = flag("--datasets", "steckler,nbs,nistnrc,wtc,atf").split(",");
  const cellsArg = flag("--cells", "0.20,0.27,0.34").split(",").map(Number);
  const solver = Object.fromEntries((flag("--solver", "") || "").split(",").filter(Boolean).map((kv) => kv.split("=")).map(([k, v]) => [k, Number(v)]));
  const only = flag("--tests", null);
  const jsonOut = flag("--json", null);
  const checkpointFile = flag("--checkpoint", jsonOut ? `${jsonOut}.jsonl` : null);
  const resume = args.includes("--resume");
  const snapRule = flag("--snap", "seal");
  const pocketRule = flag("--pockets", "drop");
  if (!["seal", "nearest", "holes"].includes(snapRule)) throw new Error(`--snap ${snapRule}: seal, nearest or holes`);
  if (!["drop", "keep"].includes(pocketRule)) throw new Error(`--pockets ${pocketRule}: drop or keep`);
  const shiftRaw = flag("--shift", null);
  let shift = null;
  if (shiftRaw != null) {
    const parts = shiftRaw.split(",").map(Number);
    if (parts.length !== 2 || !parts.every(Number.isFinite)) throw new Error(`--shift ${shiftRaw}: expected dx,dy in metres`);
    if (parts[0] !== 0 || parts[1] !== 0) shift = parts;
  }
  const wallLayers = args.includes("--wall-layers");
  const leakageOn = args.includes("--leakage");
  const surfaceRayStartOn = args.includes("--surface-ray-start");
  const surfaceEmitFloorOn = args.includes("--surface-emit-floor");
  if (surfaceEmitFloorOn && !surfaceRayStartOn) throw new Error("--surface-emit-floor requires --surface-ray-start");
  const sourceExpansionOn = args.includes("--source-expansion");
  const burnoutHeatOn = args.includes("--burnout-heat");
  const burnerVapourOn = args.includes("--burner-vapour");
  const vapourMixingOn = args.includes("--vapour-mixing");
  const strictSealOn = args.includes("--strict-seal");
  const walls = flag("--walls", "test");
  const fuelRule = flag("--fuel", "test");
  const CHROME = flag("--chrome", "C:/Program Files/Google/Chrome/Application/chrome.exe");
  const HEADED = args.includes("--headed");
  const ALLOW_SOFTWARE = args.includes("--allow-software");
  const DRY_SUPPORTED = args.includes("--dry-supported");
  const horizonCap = Number(flag("--horizon-cap", Infinity));

  const cases = [];
  const skipped = [];
  for (const d of datasets) {
    const plan = PLAN[d];
    if (!plan) throw new Error(`unknown dataset ${d} (known: ${Object.keys(PLAN).join(", ")})`);
    const data = JSON.parse(readFileSync(path.join(HERE, "data", `${d}.json`), "utf8"));
    for (const h of cellsArg) {
      if ((plan.skipCells || []).some((x) => Math.abs(x - h) < 1e-9) && !args.includes("--all-cells")) {
        skipped.push({ dataset: d, cell: h, why: "too slow on this cell for the suite's time budget (plan section 12); --all-cells runs it" });
        continue;
      }
      for (const T of data.tests) {
        const id = `${d}/${T.id}`;
        const fullId = `${id}@${h}`;
        if (only) {
          const rx = new RegExp(only);
          if (!(only.includes("@") ? rx.test(fullId) : rx.test(id))) continue;
        }
        const horizon = Math.min(plan.horizon(T), horizonCap);
        const bb = T.geometry.meshes.reduce((a, m) => [Math.min(a[0], m[0]), Math.max(a[1], m[1]), Math.min(a[2], m[2]), Math.max(a[3], m[3]), Math.min(a[4], m[4]), Math.max(a[5], m[5])], [Infinity, -Infinity, Infinity, -Infinity, Infinity, -Infinity]);
        const vol = (bb[1] - bb[0] + 2 * h) * (bb[3] - bb[2] + 2 * h) * (bb[5] - bb[4] + 2 * h);
        const cost = (vol / h ** 3) * horizon * Math.max(2, Math.sqrt(T.burner.peakW / 1e5));
        cases.push({
          id: fullId,
          dataset: d,
          test: T,
          h,
          horizon,
          solver,
          steadyFrom: plan.steadyFrom,
          cost,
          walls,
          fuelRule,
          wallLayers,
          leakage: leakageOn,
          snap: snapRule,
          pockets: pocketRule,
          ...(shift ? { shift } : {}),
          ...(strictSealOn ? { strictSeal: true } : {}),
          surfaceRayStart: surfaceRayStartOn,
          surfaceEmitFloor: surfaceEmitFloorOn,
          sourceExpansion: sourceExpansionOn,
          burnoutHeat: burnoutHeatOn,
          ...(burnerVapourOn ? { burnerVapour: true } : {}),
          ...(vapourMixingOn ? { vapourMixing: true } : {}),
        });
      }
    }
  }
  cases.sort((a, b) => b.cost - a.cost);
  if (!cases.length) throw new Error("No cases matched the filter.");

  if (DRY_SUPPORTED) {
    await dryCheckSupported(cases);
    return;
  }

  // Resume checkpoint map: case id -> completed run object.
  const doneMap = new Map();
  if (resume && checkpointFile && existsSync(checkpointFile)) {
    for (const line of readFileSync(checkpointFile, "utf8").replace(/^\uFEFF/, "").split(/\r?\n/)) {
      if (!line.trim()) continue;
      const r = JSON.parse(line);
      doneMap.set(r.id, r);
    }
    console.log(`Resumed ${doneMap.size} completed runs from ${checkpointFile}`);
  } else if (checkpointFile && !resume && existsSync(checkpointFile)) {
    writeFileSync(checkpointFile, "");
  }
  if (checkpointFile) mkdirSync(path.dirname(path.resolve(checkpointFile)), { recursive: true });

  const measures = {};
  for (const cs of cases) {
    const m = (measures[cs.dataset] ||= new Set());
    if (cs.test.trees?.length) (m.add("hglTemperature"), m.add("hglDepth"));
    if (cs.test.trees?.some((tr) => tr.head?.length)) m.add("headTemperature");
    if (cs.test.probes?.length) m.add("doorVelocity");
    if (cs.test.profiles?.length) m.add("neutralPlane");
    if (cs.test.doorFlow) m.add("doorMassFlow");
    for (const p of cs.test.points || []) m.add(p.quantity);
    if (cs.test.door && cs.test.measured?.door?.z?.length) (m.add("doorVelocity"), m.add("doorVelocityCell"), m.add("neutralPlane"));
  }

  // Local static HTTP server exposing only src/core/* and tools/calibration/lib/* to Chrome.
  const TYPES = { ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".html": "text/html" };
  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url, "http://x");
    if (url.pathname === "/" || url.pathname === "/suite.html") {
      res.writeHead(200, { "content-type": "text/html" }).end("<!doctype html><meta charset=utf-8><title>PlumeGraph WebGPU Validation Suite</title>");
      return;
    }
    const rel = decodeURIComponent(url.pathname);
    if (!(rel.startsWith("/topologicpy-web-frontend/src/core/") || rel.startsWith("/tools/calibration/lib/"))) {
      res.writeHead(403).end();
      return;
    }
    const file = path.resolve(ROOT, "." + rel);
    if (!file.startsWith(ROOT)) {
      res.writeHead(403).end();
      return;
    }
    try {
      const body = await readFile(file);
      res.writeHead(200, { "content-type": TYPES[path.extname(file)] || "application/octet-stream", "cache-control": "no-store" }).end(body);
    } catch {
      res.writeHead(404).end();
    }
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;

  const chromium = await loadChromium();
  const softwareArgs = ["--enable-unsafe-webgpu", "--enable-unsafe-swiftshader", "--enable-features=Vulkan", "--use-vulkan=swiftshader", "--use-webgpu-adapter=swiftshader", "--disable-vulkan-surface", "--use-angle=swiftshader"];
  const browser = await chromium.launch({ executablePath: CHROME, headless: !HEADED, ...(ALLOW_SOFTWARE ? { args: softwareArgs } : {}) });
  const page = await browser.newPage();
  page.on("pageerror", (err) => console.error("[pageerror]", err.message));
  await page.goto(`${origin}/suite.html`);

  let gpuInfo;
  try {
    gpuInfo = await page.evaluate(async ({ baseOrigin, allowSoftware }) => {
      const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) throw new Error("No WebGPU adapter available");
      const info = adapter.info || {};
      const fallback = Boolean(adapter.isFallbackAdapter || info.isFallbackAdapter || /swiftshader|software|warp|llvmpipe/i.test(`${info.vendor} ${info.architecture} ${info.description}`));
      if (fallback && !allowSoftware) throw new Error(`Refusing fallback WebGPU adapter: ${JSON.stringify(info)}`);
      const F = await import(baseOrigin + "/topologicpy-web-frontend/src/core/flamescapes.js");
      const R = await import(baseOrigin + "/topologicpy-web-frontend/src/core/flamescapesRun.js");
      const FC = await import(baseOrigin + "/topologicpy-web-frontend/src/core/fireClasses.js");
      const VX = await import(baseOrigin + "/topologicpy-web-frontend/src/core/voxelize.js");
      const G = await import(baseOrigin + "/topologicpy-web-frontend/src/core/flamescapesGpu.js");
      const L = await import(baseOrigin + "/tools/calibration/lib/fds.mjs");
      const S = await import(baseOrigin + "/tools/calibration/lib/stats.mjs");
      const HD = await import(baseOrigin + "/tools/calibration/lib/head.mjs");
      const PR = await import(baseOrigin + "/tools/calibration/lib/probes.mjs");
      const tc0 = performance.now();
      const runner = await G.createGpuRunner(adapter);
      if (!runner) throw new Error("createGpuRunner returned null");
      const compileMs = +(performance.now() - tc0).toFixed(1);
      window.__valSuite = { F, R, FC, VX, G, L, S, HD, PR, runner };
      return {
        vendor: info.vendor || "",
        architecture: info.architecture || "",
        device: info.device || "",
        description: info.description || "",
        fallback,
        compileMs,
      };
    }, { baseOrigin: origin, allowSoftware: ALLOW_SOFTWARE });

    if (gpuInfo.fallback) console.log("SOFTWARE WebGPU ADAPTER (--allow-software): a code check only, NOT for calibration");
    console.log(`WebGPU adapter: ${gpuInfo.vendor} ${gpuInfo.architecture} ${gpuInfo.description} (fallback=${gpuInfo.fallback}, compile=${gpuInfo.compileMs} ms)`);
    console.log(`${cases.length} runs (1 WebGPU serial${skipped.length ? `; skipped: ${skipped.map((s) => `${s.dataset} at ${s.cell} m`).join(", ")}` : ""})`);

    const t0 = performance.now();
    const runs = new Array(cases.length);
    let done = 0;
    for (let q = 0; q < cases.length; q += 1) {
      const c = cases[q];
      if (doneMap.has(c.id)) {
        runs[q] = doneMap.get(c.id);
        done += 1;
        console.log(`  [${done}/${cases.length}] ${c.id}: RESUMED (${runs[q].wallSeconds} s)`);
        continue;
      }
      const r = await page.evaluate(runCaseInBrowser, c);
      runs[q] = r;
      if (checkpointFile) appendFileSync(checkpointFile, JSON.stringify(r) + "\n");
      done += 1;
      const brief = r.pairs.filter((p) => ["hglTemperature", "doorVelocity", "ceilingJet"].includes(p.quantity)).slice(0, 3).map((p) => `${p.quantity} ${p.device} ${p.model?.toFixed?.(1)}/${p.measured?.toFixed?.(1)}`).join("; ");
      console.log(`  [${done}/${cases.length}] ${r.id}: ${r.cells} cells, ${r.actualSteps} steps, ${r.wallSeconds} s${r.health.ok ? "" : `, STOPPED (${r.health.reason} at ${r.health.time ?? "?"} s)`}; ${brief}`);
    }

    const F = await import(pathToFileURL(path.join(CORE, "flamescapes.js")).href);
    const S = await import("./lib/stats.mjs");
    const report = {
      generated: new Date().toISOString(),
      tool: "tools/calibration/validation-suite-gpu.mjs",
      plan: "wiki/research/fire-calibration-plan-2026-11-11.md, section 12 (pre-registered before the baseline)",
      backend: "webgpu",
      gpu: gpuInfo,
      node: process.version,
      cpu: os.cpus()[0]?.model?.trim(),
      jobs: 1,
      wallSeconds: (performance.now() - t0) / 1000,
      git: gitState(),
      solver: { overrides: solver, defaults: { ...F.DEFAULTS }, health: { ...F.HEALTH } },
      settings: {
        datasets,
        cells: cellsArg,
        tests: only,
        ...(shift ? { shift } : {}),
        ...(strictSealOn ? { strictSeal: "on: 1-D normal-crest seal rule in occupancy() and roof-bounded burnerBase (--strict-seal; TASK-040)" } : {}),
        snap: snapRule === "nearest" ? "nearest: every face to its nearest cell plane (plan 13.21)" : snapRule === "holes" ? "holes: the seal rule, then each HOLE and open vent to its nearest cell planes (snapHoles, 2026-12-01)" : "seal (the voxeliser's rule before plan 13.21)",
        pockets: pocketRule === "keep" ? "kept (the trees as before plan 13.22)" : "a tree ends below its first pocket (plan 13.22)",
        fuel: fuelRule === "app" ? "class A, CO2 per joule matched (diagnostic)" : "each test's own fuel: heat of combustion and yields (plan 12.9)",
        walls: walls === "stone" ? "the solver's stone (diagnostic)" : `each test's own surfaces from its FDS input, areal heat capacity matched over one cell${wallLayers ? "; and their layers passed to the solver (--wall-layers)" : " (lumped; no layers passed)"}`,
        surfaceRayStart: surfaceRayStartOn ? "on (--surface-ray-start)" : "off",
        surfaceEmitFloor: surfaceEmitFloorOn ? "on (--surface-emit-floor)" : "off",
        burnerFlameRays: "off",
        flameRadiantOnce: "off",
        sourceExpansion: sourceExpansionOn ? "on (--source-expansion)" : "off",
        ...(burnoutHeatOn ? { burnoutHeat: "on (--burnout-heat)" } : {}),
        burnerVapour: burnerVapourOn ? "on: the burner's unburnt fuel becomes vapour in its cells, carried and burnt by the gas (--burner-vapour)" : "off",
        ...(vapourMixingOn ? { vapourMixing: "on (--vapour-mixing)" } : {}),
        plan: Object.fromEntries(Object.entries(PLAN).map(([k, v]) => [k, { horizon: String(v.horizon), steadyFrom: v.steadyFrom ?? null, skipCells: v.skipCells ?? [] }])),
        skipped,
        series: SERIES,
        verdictRule: VERDICT,
        claimRule: CLAIM,
        sigmaE: S.SIGMA_E,
        measures: Object.fromEntries(Object.entries(measures).map(([d, q]) => [d, [...q]])),
      },
      runs,
    };
    await bothWays(report, S, measures, Object.fromEntries(cases.map((cs) => [`${cs.dataset}/${cs.test.id}`, cs.test])));
    printTables(report);
    if (jsonOut) {
      mkdirSync(path.dirname(path.resolve(jsonOut)), { recursive: true });
      writeFileSync(path.resolve(jsonOut), JSON.stringify(report, null, 1) + "\n");
      console.log(`\nwrote ${jsonOut}`);
    }
  } finally {
    await browser.close();
    server.close();
  }
}

if (process.argv[1] && path.resolve(process.argv[1]).toLowerCase() === fileURLToPath(import.meta.url).toLowerCase()) {
  await main();
}
