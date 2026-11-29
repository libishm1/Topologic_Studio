#!/usr/bin/env node
/**
 * The checks of physics item 13, a timber lining that heats, pyrolyses,
 * ignites and adds its fuel (wiki/research/fire-calibration-plan-2026-11-11.md,
 * 16.11 "Checks", read with the coordinator's decisions in 16.12;
 * src/core/flamescapes.js timberLinings, TIMBER_SOUTHERN_PINE, timberSetup,
 * timberFaces, timberVapour). Every reference is a closed form, a balance or
 * bit-identity. No measured datum enters a judged line; (i) is reported.
 *
 *   node tools/timber-lining-check.mjs [--only a,b,c,d,e,f,g,i,j] [--cells 0.2,0.34]
 *        [--dts 0.1,0.05] [--base-rev 8442efd] [--no-closure] [--json out.json]
 *
 * The scene (16.11, "Its scene"): a box of 4 x 4 x 4 inner cells, its shell
 * one cell of stone (INERT[0], lumped), with one wall one cell thick at its
 * x-low side (16 cells, the grid's side behind it) of the timber material,
 * in slot 3 (MATERIAL.WOOD) of a four-entry inert list (16.12, decision 9).
 * Each wall cell is a one-dimensional wall along x; its first layer faces the
 * room (+x, node n - 1), its back faces the grid's side (node 0). (d)2 adds a
 * partition: the timber wall one cell thick at inner x = 2 of a box 5 cells
 * long, gas on both sides.
 *
 * The flux (16.11, "The flux"): each step q dt / C[node] is added to a face's
 * end node (the wall's float32 capacities), as a ray adds it, before `walls`
 * runs. "No loss": wallConvection 0 and emitAbove 1e9. "Linear loss":
 * wallConvection 31.3 W/(m^2 K), the gas reset to ambient, air, at the
 * gas law's density each step. The walls stage runs alone (no other stage),
 * the tool adding dt to sim.time and 1 to sim.steps after each call; (b)3,
 * (f) and (i) also run the radiation stage each step, and (e)'s whole-solver
 * part and (f)'s second part run `step`. In the no-loss scenes the gas starts
 * at 600 K, so that (e)3's enthalpy is not trivially 0. Settings: dt 0.1 and
 * 0.05 s, cells of 0.20 and 0.34 m.
 *
 * The reference timber: TIMBER_SOUTHERN_PINE (k rho c 0.183e6, alpha
 * 1.962e-7 m^2/s, T_p 593.15 K, Y_c 0.24, 13.88 MJ/kg, grading 1.5).
 * Closed forms: Carslaw and Jaeger's flux solution with erfc computed to
 * about 1e-14 (series below 3, continued fraction above); the plan's printed
 * figures beside.
 */
import { execFileSync, spawnSync } from "node:child_process";
import { cpSync, mkdtempSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { writeFile } from "node:fs/promises";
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
const imp = (f) => import(pathToFileURL(path.join(CORE, f)).href);
const F = await imp("flamescapes.js");
const V = await imp("voxelize.js");
const FC = await imp("fireClasses.js");
if (!F.TIMBER_SOUTHERN_PINE || typeof F.chemistryStage !== "function") throw new Error("this solver has no item 13 (TIMBER_SOUTHERN_PINE, chemistryStage)");

const ONLY = new Set(flag("--only", "a,b,c,d,e,f,g,i,j").split(","));
const CELLS = flag("--cells", "0.2,0.34").split(",").map(Number);
const DTS = flag("--dts", "0.1,0.05").split(",").map(Number);
const BASE_REV = flag("--base-rev", "8442efd");
const M = V.MATERIALS;
const WOOD = V.MATERIAL.WOOD;
const PINE = F.TIMBER_SOUTHERN_PINE;
const TA = F.DEFAULTS.ambient;
const TP = PINE.timber.ignition;
const KRC = PINE.k * PINE.rho * PINE.c;
const ALPHA = PINE.k / (PINE.rho * PINE.c);
const YC = PINE.timber.charYield;
const RHO_V = PINE.rho * (1 - YC); // kg of vapour a m^3 charred
const GYPSUM = { thickness: 0.0127, k: 0.48, rho: 1440, c: 840 }; // 13.4's board (flamescapes.wall.test.mjs)
const INERT_FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
const NO_LOSS = { wallConvection: 0, emitAbove: 1e9 };
const H_IG = 31.3; // Tran and White's h_ig for southern pine (Table 3)
const QCR_LIN = H_IG * (TP - TA);
const LOSS3 = 10 * (TP - TA) + PINE.eps * F.SIGMA * (TP ** 4 - TA ** 4); // (b)3's losses at T_p
const ON = { timberLinings: 1 };
const OFF = { timberLinings: 0 };

const verdicts = {};
const lines = [];
const report = { tool: "tools/timber-lining-check.mjs", plan: "wiki/research/fire-calibration-plan-2026-11-11.md 16.11 and 16.12", timber: { ...PINE, timber: { ...PINE.timber }, alpha: ALPHA, krc: KRC }, cells: CELLS, dts: DTS, checks: {} };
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
function departure(check, text) {
  const line = `  (${check}) DEPARTURE: ${text}`;
  lines.push(line);
  console.log(line);
}
const f2 = (x) => (Number.isFinite(x) ? x.toFixed(2) : String(x));
const f3 = (x) => (Number.isFinite(x) ? x.toFixed(3) : String(x));
const f4 = (x) => (Number.isFinite(x) ? x.toFixed(4) : String(x));
const ex = (x) => (Number.isFinite(x) ? x.toExponential(2) : String(x));
const pc = (x) => (Number.isFinite(x) ? `${(100 * x).toFixed(2)} %` : String(x));
const mm = (x) => (Number.isFinite(x) ? (1000 * x).toFixed(3) : String(x));
/** One float32 step (ulp) at x. */
function ulp32(x) {
  const a = Math.fround(Math.abs(x));
  const b = new Float32Array([a]);
  const u = new Uint32Array(b.buffer);
  u[0] += 1;
  return b[0] - a;
}

// ------------------------------------------------------------ closed forms

/** erfc to about 1e-14: the Maclaurin series of erf below 3, Lentz's continued fraction above. */
function erfc(x) {
  if (x < 0) return 2 - erfc(-x);
  if (x < 3) {
    let term = x, sum = x;
    for (let n = 1; n < 200; n += 1) {
      term *= (-x * x) / n;
      const add = term / (2 * n + 1);
      sum += add;
      if (Math.abs(add) < 1e-17 * Math.abs(sum)) break;
    }
    return 1 - (2 / Math.sqrt(Math.PI)) * sum;
  }
  // erfc x = exp(-x^2)/sqrt(pi) * 1/(x + 1/2/(x + 1/(x + 3/2/(x + ...))))
  const tiny = 1e-300;
  let f = x, C = x, D = 0;
  for (let n = 1; n < 500; n += 1) {
    const a = n / 2;
    D = x + a * D;
    D = Math.abs(D) < tiny ? tiny : D;
    C = x + a / C;
    C = Math.abs(C) < tiny ? tiny : C;
    D = 1 / D;
    const delta = C * D;
    f *= delta;
    if (Math.abs(delta - 1) < 1e-16) break;
  }
  return Math.exp(-x * x) / (Math.sqrt(Math.PI) * f);
}

/** Carslaw and Jaeger: a semi-infinite solid under a constant absorbed flux q, no loss: the rise at depth x, time t. */
function riseFlux(x, t, q) {
  const r = Math.sqrt(ALPHA * t);
  return ((2 * q) / PINE.k) * (r / Math.sqrt(Math.PI)) * Math.exp((-x * x) / (4 * ALPHA * t)) - ((q * x) / PINE.k) * erfc(x / (2 * r));
}
/** The no-loss time to ignition, (pi/4) k rho c (T_p - T_a)^2 / q^2. */
const tigNoLoss = (q) => (Math.PI / 4) * KRC * ((TP - TA) / q) ** 2;
/** The face's rise with a linear loss h, as a fraction of q/h: 1 - exp(tau) erfc(sqrt tau), tau = h^2 t / (k rho c). */
const linFrac = (tau) => 1 - Math.exp(tau) * erfc(Math.sqrt(tau));
function tauFor(share) {
  let lo = 0, hi = 50;
  for (let it = 0; it < 200; it += 1) {
    const mid = (lo + hi) / 2;
    if (linFrac(mid) < share) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}
/** The char front: the depth where the rise is T_p - T_a, by bisection (0 before the face reaches it). */
function frontExact(t, q) {
  if (riseFlux(0, t, q) <= TP - TA) return 0;
  let lo = 0, hi = 20 * Math.sqrt(ALPHA * t) + 0.01;
  for (let it = 0; it < 200; it += 1) {
    const mid = (lo + hi) / 2;
    if (riseFlux(mid, t, q) >= TP - TA) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

// ------------------------------------------------------------ scenes

/** A material of layers (the first faces the room) as createSolver takes it; eps the timber's 0.88. */
function material(layers, name = "timber") {
  const t = layers.reduce((a, l) => a + l.thickness, 0);
  const areal = layers.reduce((a, l) => a + l.rho * l.thickness, 0);
  return { name, rho: areal / t, c: layers.reduce((a, l) => a + l.rho * l.c * l.thickness, 0) / areal, k: layers[0].k, eps: PINE.eps, layers };
}
/** The reference timber's layer, with its ignition temperature replaced when `ignition` is given ((a) sets 1e4 K). */
function pine(thickness, ignition = null) {
  const wood = ignition == null ? PINE : { ...PINE, timber: { ...PINE.timber, ignition } };
  return F.timberLayer(thickness, wood);
}

/**
 * The tool's box on cells of h m: kind "side" (the wall at x-low, the grid's
 * side behind it; nx 6) or "partition" (the wall at inner x = 2; nx 7). The
 * wall's cells hold `mat` in slot 3; the shell is stone. `gasT` sets every
 * gas cell's temperature (and its density by the gas law).
 */
function buildBox(Fm, { h, mat, kind = "side", options = {}, gasT = null }) {
  const nx = kind === "side" ? 6 : 7, ny = 6, nz = 6, N = nx * ny * nz;
  const wallI = kind === "side" ? 0 : 3;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * M);
  const solid = new Uint8Array(N);
  for (let c = 0; c < N; c += 1) {
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    const inner = j > 0 && j < ny - 1 && k > 0 && k < nz - 1;
    if (i === wallI && inner) {
      solid[c] = 1;
      fraction[c * M + WOOD] = 1;
    } else if (i === 0 || i === nx - 1 || !inner) {
      solid[c] = 1;
      fraction[c * M] = 1;
    }
  }
  const scene = { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null };
  const sim = Fm.createSolver(scene, { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, seed: 1, inert: [Fm.INERT[0], Fm.INERT[1], Fm.INERT[2], mat], ...options });
  if (gasT != null) setGas(Fm, sim, gasT);
  return sim;
}
/** Every gas cell to temperature T, air, at the gas law's density. */
function setGas(Fm, sim, T) {
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] !== Fm.GAS) continue;
    sim.T[c] = T;
    for (let s = 0; s < Fm.NS; s += 1) sim.Y[c * Fm.NS + s] = 0;
    sim.Y[c * Fm.NS + Fm.SPECIES.O2] = Fm.Y_O2_AIR;
    sim.rho[c] = Fm.gasDensity(T, sim.Y, c * Fm.NS);
  }
}
/** The wall node of wall w facing direction d (DIRS: 0 +x, 1 -x). */
function faceNode(sim, w, d) {
  const axis = sim.wall.meta[w] & 3;
  return d === 2 * axis ? sim.wall.n - 1 : 0;
}
/** q dt / C[node] into the face of every wall towards each direction of `flux` ([[d, q W/m^2], ...]). */
function heatFaces(sim, dt, flux) {
  const W = sim.wall, n = W.n;
  for (let w = 0; w < W.cells.length; w += 1) {
    const s = W.meta[w] >> 2;
    for (const [d, q] of flux) {
      const node = faceNode(sim, w, d);
      W.T[w * n + node] += (q * dt) / W.C[s * n + node];
    }
  }
}
/** The timber face of wall w towards direction d, or -1. */
function faceOf(sim, w, d) {
  const TB = sim.wall.timber;
  if (!TB) return -1;
  for (let f = TB.first[w]; f >= 0 && f < TB.first[w] + TB.count[w]; f += 1) if (TB.dir[f] === d) return f;
  return -1;
}
/** Hold the non-timber solids (the stone shell) at ambient. */
function holdShell(sim) {
  const W = sim.wall;
  for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] === F.SOLID && !(W && W.index[c] >= 0)) sim.Ts[c] = TA;
}
/** A deep copy of a solver (typed arrays copied; functions shared: the walls stage draws no random number). */
function cloneDeep(x, seen = new Map()) {
  if (x === null || typeof x !== "object") return x;
  if (seen.has(x)) return seen.get(x);
  if (ArrayBuffer.isView(x)) {
    const y = x.slice();
    seen.set(x, y);
    return y;
  }
  if (Array.isArray(x)) {
    const y = [];
    seen.set(x, y);
    for (const v of x) y.push(cloneDeep(v, seen));
    return y;
  }
  const y = {};
  seen.set(x, y);
  for (const k of Object.keys(x)) y[k] = cloneDeep(x[k], seen);
  return y;
}

// ------------------------------------------------------------ the balances, every step ((e)1, (e)2's tallies, (e)3)

/** Per-step closure of mass and the endotherm's tally, and (in no-loss scenes) the gas's enthalpy around the vapour. */
function makeLedger(label) {
  return { label, steps: 0, worstMass: 0, worstFaces: 0, worstEndo: 0, worstReleasedVsDelta: 0, worstGas: 0, gasReadings: 0, maxRelease: 0 };
}
function gasHeat(sim, c) {
  return sim.rho[c] * sim.V * F.mixtureCp(sim.Y, c * F.NS) * (sim.T[c] - TA);
}
/** The open cells beside the timber faces. */
function receivingCells(sim) {
  const TB = sim.wall.timber, g = sim.grid, out = new Set();
  if (!TB) return [];
  const step = [1, -1, g.nx, -g.nx, g.nx * g.ny, -g.nx * g.ny];
  for (let f = 0; f < TB.faces; f += 1) {
    const c = sim.wall.cells[TB.wall[f]];
    const i = c % g.nx;
    const d = TB.dir[f];
    if ((d === 1 && i === 0) || (d === 0 && i === g.nx - 1)) continue;
    const nb = c + step[d];
    if (sim.kind[nb] !== F.SOLID) out.add(nb);
  }
  return [...out];
}
/**
 * One walls step with the balances read around it. `gasCheck`: the scene has
 * no exchange with the gas (no loss), so a receiving cell's enthalpy changes
 * only by the vapour.
 */
function ledgerStep(sim, dt, L, gasCheck, recv) {
  const TB = sim.wall.timber;
  const before = gasCheck ? recv.map((c) => gasHeat(sim, c)) : null;
  const relBefore = TB ? TB.released.slice() : null;
  F.walls(sim, dt);
  sim.time += dt;
  sim.steps += 1;
  if (!TB) return;
  L.steps += 1;
  const st = sim.stats;
  const P = st.timberPyrolysed;
  if (P > 0) {
    L.worstMass = Math.max(L.worstMass, Math.abs(TB.toGas + st.timberOut - P) / P);
    let sum = 0;
    for (let f = 0; f < TB.faces; f += 1) sum += TB.released[f];
    L.worstMass = Math.max(L.worstMass, Math.abs(sum - P) / P);
    L.worstEndo = Math.max(L.worstEndo, Math.abs(st.timberEndotherm - sim.P.pyrolysisHeat * P) / Math.max(sim.P.pyrolysisHeat * P, 1e-300));
  }
  const A = sim.grid.h ** 2;
  for (let f = 0; f < TB.faces; f += 1) {
    const e = TB.ends[TB.end[f]];
    const total = e.rho * e.L * A;
    const parts = e.rho * (e.L - TB.delta[f]) * A + e.rho * e.yc * TB.delta[f] * A + TB.released[f];
    L.worstFaces = Math.max(L.worstFaces, Math.abs(parts - total) / total);
    if (TB.delta[f] > 0) L.worstReleasedVsDelta = Math.max(L.worstReleasedVsDelta, Math.abs(TB.released[f] - e.rho * (1 - e.yc) * A * TB.delta[f]) / (e.rho * (1 - e.yc) * A * TB.delta[f]));
    L.maxRelease = Math.max(L.maxRelease, TB.released[f] - relBefore[f]);
  }
  if (gasCheck) {
    recv.forEach((c, q) => {
      const after = gasHeat(sim, c);
      if (after === before[q] && sim.Y[c * F.NS] === 0) return;
      const tol = 2 * ulp32(sim.T[c]) * sim.rho[c] * sim.V * F.mixtureCp(sim.Y, c * F.NS);
      L.worstGas = Math.max(L.worstGas, Math.abs(after - before[q]) / tol);
      L.gasReadings += 1;
    });
  }
}
const ledgers = [];
function closeLedger(L) {
  ledgers.push(L);
  return L;
}

// ------------------------------------------------------------ (a)

function checkA() {
  console.log("\n(a) the face's rise against erfc, before onset (T_p set to 1e4 K)");
  const out = [];
  for (const Lt of [0.018, 0.064]) {
    const stack = F.wallStack([pine(Lt, 1e4)], F.DEFAULTS.wallNodes, F.DEFAULTS.wallStretch);
    for (const h of CELLS) for (const dt of DTS) for (const q of [14.1e3, 20e3, 25e3, 30e3]) {
      const sim = buildBox(F, { h, mat: material([pine(Lt, 1e4)]), options: { ...NO_LOSS, ...ON } });
      const W = sim.wall, n = W.n;
      const led = closeLedger(makeLedger(`(a) ${Lt * 1000} mm ${q / 1e3} kW ${h} m ${dt} s`));
      const reads = [30, 60, 120, 300].filter((t) => 4 * Math.sqrt(ALPHA * t) < Lt);
      let s = 0, worst = 0, worstFace = 0, count = 0, uniform = true;
      for (const until of reads) {
        const target = Math.round(until / dt);
        while (s < target) {
          heatFaces(sim, dt, [[0, q]]);
          ledgerStep(sim, dt, led, false, []);
          s += 1;
        }
        const t = s * dt;
        const scale = riseFlux(0, t, q);
        for (let i = 0; i < n; i += 1) {
          const exact = riseFlux(stack.x[i], t, q);
          const node = n - 1 - i; // the room's face at node n - 1 (its stack reversed)
          for (let w = 1; w < W.cells.length; w += 1) if (W.T[w * n + node] !== W.T[node]) uniform = false;
          const err = Math.abs(W.T[node] - TA - exact) / scale;
          worst = Math.max(worst, err);
          if (i === 0) worstFace = Math.max(worstFace, err);
          count += 1;
          if (exact < 0.01 * scale) break;
        }
      }
      const faces = sim.stats.timberFaces;
      out.push({ L: Lt, h, dt, q, worst, worstFace, count, faces, uniform });
    }
    const mine = out.filter((r) => r.L === Lt);
    const worst = Math.max(...mine.map((r) => r.worst));
    const count = mine.reduce((a, r) => a + r.count, 0);
    verdict("a", worst <= 0.02 && mine.every((r) => r.faces === 0 && r.uniform), `${Lt * 1000} mm: worst ${pc(worst)} of the face's exact rise over ${count} readings (${mine.length} cases: 14.1, 20, 25, 30 kW/m^2; dt ${DTS.join(", ")} s; cells ${CELLS.join(", ")} m), against 2 % (the face alone ${pc(Math.max(...mine.map((r) => r.worstFace)))}; the model's face 1.20 % at 18 mm, 1.64 % at 64 mm); first interval ${mm(stack.x[1])} mm; no face past onset; every wall the same`);
  }
  report.checks.a = out;
}

// ------------------------------------------------------------ (b)

function checkB() {
  console.log("\n(b) time to ignition");
  const res = { noLoss: [], linear: [], critical: [] };
  // 1. No loss.
  for (const Lt of [0.018, 0.064]) {
    for (const q of [14.1e3, 20e3, 25e3, 30e3]) {
      const exact = tigNoLoss(q);
      if (!(4 * Math.sqrt(ALPHA * exact) < Lt) && Lt === 0.018) continue;
      for (const h of CELLS) for (const dt of DTS) {
        const sim = buildBox(F, { h, mat: material([pine(Lt)]), options: { ...NO_LOSS, ...ON }, gasT: 600 });
        const led = closeLedger(makeLedger(`(b)1 ${Lt * 1000} mm ${q / 1e3} kW ${h} m ${dt} s`));
        const recv = receivingCells(sim);
        const TB = sim.wall.timber;
        const until = Math.round((exact + 60) / dt);
        let pending = false;
        for (let s = 0; s < until; s += 1) {
          heatFaces(sim, dt, [[0, q]]);
          ledgerStep(sim, dt, led, true, recv);
          // (e)2 from one state: about every 50 steps past onset, at the first step whose front moves.
          if (s % 50 === 25) pending = true;
          if (pending && sim.stats.timberFaces > 0 && h === CELLS[0] && dt === DTS[0]) pending = !oneState(sim, dt, `(b)1 ${Lt * 1000} mm ${q / 1e3} kW at ${f2((s + 1) * dt)} s`);
        }
        const tig = [];
        for (let w = 0; w < sim.wall.cells.length; w += 1) tig.push(TB.charAt[faceOf(sim, w, 0)]);
        const t0 = Math.max(...tig), t1 = Math.min(...tig);
        const err = Math.abs(t0 - exact);
        res.noLoss.push({ L: Lt, q, h, dt, tig: t0, tigMin: t1, exact, err, beyondStep: Math.max(0, err - dt) / exact, pass: err <= 0.05 * exact + dt && t0 === t1 });
      }
      const mine = res.noLoss.filter((r) => r.L === Lt && r.q === q);
      const worst = mine.reduce((a, r) => (Math.abs(r.tig - r.exact) / r.exact > Math.abs(a.tig - a.exact) / a.exact ? r : a));
      verdict("b", mine.every((r) => r.pass), `(b)1 no loss, ${Lt * 1000} mm, ${q / 1e3} kW/m^2: t_ig ${mine.map((r) => f2(r.tig)).join(", ")} s (cells ${CELLS.join(", ")} m x dt ${DTS.join(", ")} s) against (pi/4) k rho c dT^2/q^2 = ${f2(exact)} s; worst ${pc((worst.tig - worst.exact) / worst.exact)} (${pc(worst.beyondStep)} beyond one step), within 5 % + dt; every face the same`);
    }
  }
  // 2. Linear loss.
  reported("b", `(b)2's q''_cr = h_ig (T_p - T_a) = ${f2(QCR_LIN)} W/m^2 absorbed (plan 9.39 kW/m^2); / 0.88 = ${f2(QCR_LIN / 0.88)} W/m^2 incident (Tran and White's 10.68)`);
  for (const [Lt, mults] of [[0.064, [1.5, 2, 3]], [0.018, [3]]]) {
    for (const m of mults) {
      const tau = tauFor(1 / m);
      const exact = (tau * KRC) / H_IG ** 2;
      for (const h of CELLS) for (const dt of DTS) {
        const sim = buildBox(F, { h, mat: material([pine(Lt)]), options: { wallConvection: H_IG, emitAbove: 1e9, ...ON } });
        const led = closeLedger(makeLedger(`(b)2 ${Lt * 1000} mm ${m} q_cr ${h} m ${dt} s`));
        const TB = sim.wall.timber;
        const until = Math.round((1.5 * exact + 30) / dt);
        for (let s = 0; s < until; s += 1) {
          setGas(F, sim, TA);
          heatFaces(sim, dt, [[0, m * QCR_LIN]]);
          ledgerStep(sim, dt, led, false, []);
        }
        const tig = [];
        for (let w = 0; w < sim.wall.cells.length; w += 1) tig.push(TB.charAt[faceOf(sim, w, 0)]);
        const t0 = Math.max(...tig);
        const err = Math.abs(t0 - exact);
        const janssens = 1 + 0.73 * (KRC / (H_IG ** 2 * t0)) ** 0.547;
        res.linear.push({ L: Lt, m, h, dt, tau, tig: t0, exact, err, janssens, pass: err <= 0.05 * exact + dt && Math.min(...tig) === t0 });
      }
      const mine = res.linear.filter((r) => r.L === Lt && r.m === m);
      const worst = mine.reduce((a, r) => (r.err > a.err ? r : a));
      verdict("b", mine.every((r) => r.pass), `(b)2 linear loss h ${H_IG}, ${Lt * 1000} mm, ${m} q_cr (${f2(m * QCR_LIN)} W/m^2): t_ig ${mine.map((r) => f2(r.tig)).join(", ")} s against ${f2(exact)} s (tau ${f4(tau)}); worst ${pc((worst.tig - worst.exact) / worst.exact)} (${pc(Math.max(0, worst.err - worst.dt) / worst.exact)} beyond one step), within 5 % + dt`);
      reported("b", `(b)2 beside, Janssens's correlation 1 + 0.73 (k rho c/(h_ig^2 t_ig))^0.547 at the solver's t_ig: ${mine.map((r) => f3(r.janssens)).join(", ")} against q''/q''_cr = ${m}; at the exact t_ig ${f3(1 + 0.73 * (KRC / (H_IG ** 2 * exact)) ** 0.547)}`);
    }
  }
  // 3. The critical flux with the solver's own surface.
  reported("b", `(b)3's losses at T_p: 10 x ${f2(TP - TA)} + 0.88 sigma (T_p^4 - T_a^4) = ${f2(10 * (TP - TA))} + ${f2(LOSS3 - 10 * (TP - TA))} = ${f2(LOSS3)} W/m^2`);
  for (const [label, extra] of [["the solver's defaults (surfaceRayStart 0)", {}], ["surfaceRayStart 1 (a surface's rays start on its face; beside)", { surfaceRayStart: 1 }]]) {
    const judged = Object.keys(extra).length === 0;
    for (const share of [0.95, 1.05, 1.5]) {
      const rows = [];
      for (const h of CELLS) for (const dt of DTS) {
        const r = runB3(h, dt, share * LOSS3, 3600, extra);
        rows.push({ h, dt, ...r });
        res.critical.push({ label, share, h, dt, ...r });
      }
      const text = rows.map((r) => `${r.h} m, ${r.dt} s: ${r.onset === Infinity ? `below T_p for 3600 s (hottest face ${f2(r.maxFace)} K)` : `onset at ${f2(r.onset)} s`}`).join("; ");
      if (share === 0.95 && judged) verdict("b", rows.every((r) => r.onset === Infinity), `(b)3 ${label}, 0.95 x ${f2(LOSS3)} W/m^2 absorbed, 64 mm, back insulated: ${text}`);
      else if (share === 0.95) reported("b", `(b)3 ${label}, 0.95 x ${f2(LOSS3)} W/m^2: ${text}`);
      else reported("b", `(b)3 ${label}, ${share} x ${f2(LOSS3)} W/m^2, time to onset: ${text}`);
    }
  }
  report.checks.b = res;
}

/**
 * (b)3's procedure: the 64 mm layer, gas held at ambient (air), the stone
 * shell held at ambient, wallConvection 10, emitAbove 500, eps 0.88; each step
 * the radiation stage, the flux into the face's node, the walls stage.
 */
function runB3(h, dt, q, horizon, extra = {}, { options = ON, stop = null } = {}) {
  const sim = buildBox(F, { h, mat: material([pine(0.064)]), options: { wallConvection: 10, emitAbove: 500, ...options, ...extra } });
  const TB = sim.wall.timber;
  const n = sim.wall.n;
  let maxFace = TA, onset = Infinity;
  const steps = Math.round(horizon / dt);
  for (let s = 0; s < steps; s += 1) {
    setGas(F, sim, TA);
    holdShell(sim);
    F.radiationStage(sim, dt);
    heatFaces(sim, dt, [[0, q]]);
    F.walls(sim, dt);
    sim.time += dt;
    sim.steps += 1;
    for (let w = 0; w < sim.wall.cells.length; w += 1) maxFace = Math.max(maxFace, sim.wall.T[w * n + n - 1]);
    if (TB && onset === Infinity) {
      for (let f = 0; f < TB.faces; f += 1) onset = Math.min(onset, TB.charAt[f]);
      if (onset < Infinity && !stop) break;
    }
    if (stop?.(sim)) break;
  }
  return { onset, maxFace, sim };
}

// ------------------------------------------------------------ (c)

function checkC() {
  console.log("\n(c) the char front against the closed form (no loss, pyrolysisHeat 0)");
  const out = [];
  for (const Lt of [0.018, 0.064]) {
    for (const q of [14.1e3, 25e3, 37.6e3]) {
      const reads = [60, 120, 300, 600].filter((t) => 4 * Math.sqrt(ALPHA * t) < Lt && frontExact(t, q) > 0);
      if (!reads.length) {
        reported("c", `${Lt * 1000} mm, ${q / 1e3} kW/m^2: no reading (4 sqrt(alpha t) < L and delta_exact > 0 hold at none of 60, 120, 300, 600 s)`);
        continue;
      }
      for (const h of CELLS) for (const dt of DTS) {
        const sim = buildBox(F, { h, mat: material([pine(Lt)]), options: { ...NO_LOSS, ...ON, pyrolysisHeat: 0 }, gasT: 600 });
        const led = closeLedger(makeLedger(`(c) ${Lt * 1000} mm ${q / 1e3} kW ${h} m ${dt} s`));
        const recv = receivingCells(sim);
        const TB = sim.wall.timber;
        let s = 0;
        for (const until of reads) {
          const target = Math.round(until / dt);
          while (s < target) {
            heatFaces(sim, dt, [[0, q]]);
            ledgerStep(sim, dt, led, true, recv);
            s += 1;
          }
          const t = s * dt;
          const ds = [];
          for (let w = 0; w < sim.wall.cells.length; w += 1) ds.push(TB.delta[faceOf(sim, w, 0)]);
          const delta = ds[0];
          const exact = frontExact(t, q);
          const tol = Math.max(0.06 * exact, 1e-4);
          out.push({ L: Lt, q, h, dt, t, delta, exact, err: delta - exact, rel: (delta - exact) / exact, pass: Math.abs(delta - exact) <= tol && ds.every((x) => x === delta) });
        }
      }
      const mine = out.filter((r) => r.L === Lt && r.q === q);
      const worst = mine.reduce((a, r) => (Math.abs(r.rel) > Math.abs(a.rel) ? r : a));
      const byT = reads.map((t) => {
        const rs = mine.filter((r) => Math.abs(r.t - t) < 1e-6);
        return `${t} s: ${rs.map((r) => mm(r.delta)).join(", ")} against ${mm(rs[0].exact)} mm`;
      });
      verdict("c", mine.every((r) => r.pass), `${Lt * 1000} mm, ${q / 1e3} kW/m^2: ${byT.join("; ")}; worst ${pc(worst.rel)} (${mm(worst.err)} mm), within 6 % or 0.1 mm; every face the same`);
    }
  }
  report.checks.c = out;
  const cl = ledgers.filter((l) => l.label.startsWith("(c)"));
  const worst = Math.max(...cl.map((l) => l.worstReleasedVsDelta));
  verdict("c", worst <= 1e-12, `in every step of every (c) case (${cl.reduce((a, l) => a + l.steps, 0)} steps), each face's released mass equals rho (1 - Y_c) h^2 delta within ${ex(worst)} of it (1e-12)`);
}

// ------------------------------------------------------------ (d)

function checkD() {
  console.log("\n(d) burn-out");
  const out = [];
  const Lt = 0.018, q = 30e3;
  for (const h of CELLS) for (const dt of DTS) {
    // 1. An 18 mm timber layer backed by the gypsum board.
    {
      const sim = buildBox(F, { h, mat: material([pine(Lt), { ...GYPSUM }]), options: { ...NO_LOSS, ...ON }, gasT: 600 });
      const led = closeLedger(makeLedger(`(d)1 ${h} m ${dt} s`));
      const recv = receivingCells(sim);
      const TB = sim.wall.timber;
      let reachedAt = -1, after = 0, s = 0, dMax = 0, pending = false;
      const total = RHO_V * h * h * Lt;
      while (s * dt < 3600 - 1e-9) {
        const before = TB.released.slice();
        heatFaces(sim, dt, [[0, q]]);
        ledgerStep(sim, dt, led, true, recv);
        s += 1;
        for (let f = 0; f < TB.faces; f += 1) dMax = Math.max(dMax, TB.delta[f]);
        if (reachedAt >= 0) for (let f = 0; f < TB.faces; f += 1) after += TB.released[f] - before[f];
        if (reachedAt < 0 && [...Array(sim.wall.cells.length).keys()].every((w) => TB.delta[faceOf(sim, w, 0)] >= Lt)) reachedAt = s * dt;
        if (reachedAt >= 0 && s * dt >= reachedAt + 600 - 1e-9) break;
        if (s % 200 === 100) pending = true;
        if (pending && h === CELLS[0] && dt === DTS[0] && reachedAt < 0 && TB.released[0] > 0) pending = !oneState(sim, dt, `(d)1 at ${f2(s * dt)} s`);
      }
      let worstTotal = 0;
      for (let f = 0; f < TB.faces; f += 1) worstTotal = Math.max(worstTotal, Math.abs(TB.released[f] - total) / total);
      const ok = reachedAt >= 0 && dMax === Lt && worstTotal <= 1e-12 && after === 0 && TB.faces === sim.wall.cells.length;
      out.push({ case: 1, h, dt, reachedAt, dMax, worstTotal, after, faces: TB.faces, pass: ok });
    }
    // 2. A single 18 mm layer open on both ends, both faces heated: the grid's side behind it, and a partition.
    for (const kind of ["side", "partition"]) {
      const sim = buildBox(F, { h, mat: material([pine(Lt)]), kind, options: { ...NO_LOSS, ...ON }, gasT: 600 });
      const led = closeLedger(makeLedger(`(d)2 ${kind} ${h} m ${dt} s`));
      const recv = receivingCells(sim);
      const TB = sim.wall.timber;
      let worstSum = 0, reachedAt = -1, s = 0, after = 0;
      const total = RHO_V * h * h * Lt;
      while (s * dt < 3600 - 1e-9) {
        const before = TB.released.slice();
        heatFaces(sim, dt, [[0, q], [1, q]]);
        ledgerStep(sim, dt, led, true, recv);
        s += 1;
        let all = true;
        for (let w = 0; w < sim.wall.cells.length; w += 1) {
          const sum = TB.delta[faceOf(sim, w, 0)] + TB.delta[faceOf(sim, w, 1)];
          worstSum = Math.max(worstSum, (sum - Lt) / Lt);
          if (Math.abs(sum - Lt) > 1e-12 * Lt) all = false;
        }
        if (reachedAt >= 0) for (let f = 0; f < TB.faces; f += 1) after += TB.released[f] - before[f];
        if (reachedAt < 0 && all) reachedAt = s * dt;
        if (reachedAt >= 0 && s * dt >= reachedAt + 600 - 1e-9) break;
      }
      let worstTotal = 0, endSum = 0;
      for (let w = 0; w < sim.wall.cells.length; w += 1) {
        const f0 = faceOf(sim, w, 0), f1 = faceOf(sim, w, 1);
        worstTotal = Math.max(worstTotal, Math.abs(TB.released[f0] + TB.released[f1] - total) / total);
        endSum = Math.max(endSum, Math.abs(TB.delta[f0] + TB.delta[f1] - Lt) / Lt);
      }
      const ok = reachedAt >= 0 && worstSum <= 1e-12 && endSum <= 1e-12 && worstTotal <= 1e-12 && after === 0;
      const f0 = faceOf(sim, 0, 0), f1 = faceOf(sim, 0, 1);
      out.push({ case: 2, kind, h, dt, reachedAt, worstSum, endSum, worstTotal, after, deltas: [TB.delta[f0], TB.delta[f1]], onsets: [TB.charAt[f0], TB.charAt[f1]], out: sim.stats.timberOut, pass: ok });
    }
  }
  const d1 = out.filter((r) => r.case === 1);
  verdict("d", d1.every((r) => r.pass), `(d)1 18 mm timber over the 12.7 mm gypsum board, 30 kW/m^2, no loss: delta reached 18 mm at ${d1.map((r) => f2(r.reachedAt)).join(", ")} s (cells ${CELLS.join(", ")} m x dt ${DTS.join(", ")} s) and stopped there (largest ${mm(Math.max(...d1.map((r) => r.dMax)))} mm); each face's total released within ${ex(Math.max(...d1.map((r) => r.worstTotal)))} of rho (1 - Y_c) h^2 x 0.018 m (1e-12); ${Math.max(...d1.map((r) => r.after))} kg released in the 600 s after`);
  for (const kind of ["side", "partition"]) {
    const d2 = out.filter((r) => r.case === 2 && r.kind === kind);
    verdict("d", d2.every((r) => r.pass), `(d)2 a single 18 mm layer, both faces 30 kW/m^2 (${kind === "side" ? "its back on the grid's side" : "a partition, gas both sides"}): the two depths summed to at most 18 mm in every step (worst excess ${ex(Math.max(...d2.map((r) => r.worstSum)))} of L, 1e-12) and to 18 mm at ${d2.map((r) => f2(r.reachedAt)).join(", ")} s (within ${ex(Math.max(...d2.map((r) => r.endSum)))}); total released as (d)1's within ${ex(Math.max(...d2.map((r) => r.worstTotal)))}; nothing after; one wall's depths ${d2.map((r) => r.deltas.map(mm).join(" + ")).join("; ")} mm`);
    if (kind === "side") reported("d", `(d)2 side: the back faces' vapour went out of the grid: stats.timberOut ${d2.map((r) => ex(r.out)).join(", ")} kg`);
  }
  report.checks.d = out;
}

// ------------------------------------------------------------ (e)

/**
 * (e)2 from one state: the wall nodes' heat after walls with the item on,
 * less that with it off (the timber state removed), against minus the step's
 * endotherm, within the float32 rounding of the node writes.
 */
const oneStates = [];
function oneState(sim, dt, label) {
  const on = cloneDeep(sim), off = cloneDeep(sim);
  off.wall.timber = null;
  const TB = on.wall.timber;
  const delta0 = TB.delta.slice();
  F.walls(on, dt);
  F.walls(off, dt);
  const W = on.wall, n = W.n, A = on.grid.h ** 2, Lp = on.P.pyrolysisHeat;
  // Per wall: the endotherm its faces took this step (as the solver computes it), and its nodes' heat on less off.
  let worst = 0, sumE = 0, sumR = 0, writes = 0, residual = 0, ok = true, bound = 0;
  for (let w = 0; w < W.cells.length; w += 1) {
    let E = 0, faces = 0;
    for (let f = TB.first[w]; f >= 0 && f < TB.first[w] + TB.count[w]; f += 1) {
      if (!(TB.delta[f] > delta0[f])) continue;
      const e = TB.ends[TB.end[f]];
      E += Lp * (e.rho * (1 - e.yc) * A * (TB.delta[f] - delta0[f]));
      faces += 1;
    }
    const s = W.meta[w] >> 2;
    let dH = 0, b = 0, R = 0, nodes = 0, b64 = 0;
    for (let q = 0; q < n; q += 1) {
      const a = W.T[w * n + q], t = off.wall.T[w * n + q];
      if (a === t) continue;
      const cap = W.C[s * n + q] * A;
      dH += (a - t) * cap;
      b += 0.5 * ulp32(t) * cap;
      // The rounding as radRoundoff computes it: (stored - meant) x capacity, meant the node less E / capacity.
      R += (a - (t - E / cap)) * cap;
      b64 += 4 * 2 ** -52 * Math.abs(t) * cap;
      nodes += 1;
    }
    if (!faces && !nodes) continue;
    writes += faces;
    sumE += E;
    sumR += R;
    bound += b;
    if (!(Math.abs(dH + E) <= b + 1e-12 * E)) ok = false;
    if (nodes === 1 && faces === 1) residual = Math.max(residual, Math.abs(dH + E - R) / b64);
    worst = Math.max(worst, Math.abs(dH + E) / b);
  }
  // A step in which no front moved has nothing to compare; the caller tries the next.
  if (!writes) return false;
  oneStates.push({ label, E: sumE, R: sumR, bound, writes, worst, residual, solverR: on.wall.timber.roundoff - sim.wall.timber.roundoff, pass: ok });
  return true;
}

function checkE() {
  console.log("\n(e) mass and energy closure");
  // 1 and 2's tallies, in every step of (a) to (d).
  const used = ledgers.filter((l) => l.steps > 0);
  if (used.length) {
    const steps = used.reduce((a, l) => a + l.steps, 0);
    const wm = Math.max(...used.map((l) => l.worstMass)), wf = Math.max(...used.map((l) => l.worstFaces)), we = Math.max(...used.map((l) => l.worstEndo));
    verdict("e", wm <= 1e-12 && wf <= 1e-12, `(e)1 in every step of (a) to (d) (${used.length} runs, ${steps} steps): the vapour given to gas cells plus timberOut, and the faces' released masses, equal the sum of delta-m within ${ex(wm)} of it; each face's unburnt + char + released equals rho L h^2 within ${ex(wf)} (1e-12)`);
    verdict("e", we <= 1e-12, `(e)2 stats.timberEndotherm equals pyrolysisHeat x the sum of delta-m within ${ex(we)} of it in every step (1e-12)`);
    const gl = used.filter((l) => l.gasReadings > 0);
    const wg = Math.max(0, ...gl.map((l) => l.worstGas));
    verdict("e", wg <= 1 && gl.length > 0, `(e)3 each receiving cell's rho V c_p (T - T_a), the gas at 600 K, is the same before and after the vapour within ${f3(wg)} of two float32 steps of its T (at most 1), over ${gl.reduce((a, l) => a + l.gasReadings, 0)} readings in ${gl.length} no-loss runs`);
  }
  if (oneStates.length) {
    const worst = oneStates.reduce((a, r) => (r.worst > a.worst ? r : a));
    verdict("e", oneStates.every((r) => r.pass), `(e)2 from one state, ${oneStates.length} states ((b)1 and (d)1 on ${CELLS[0]} m, ${DTS[0]} s): each wall's nodes' heat after walls with the item on, less that with it off, equals minus its endotherm within the float32 rounding of its node writes; worst ${f3(worst.worst)} of that rounding's bound (at most 1; ${worst.label}: ${worst.writes} writes, endotherm ${ex(worst.E)} J, bound ${ex(worst.bound)} J); the rounding as (stored - meant) x capacity, ${ex(worst.R)} J there, closes the difference within ${f3(Math.max(...oneStates.map((r) => r.residual)))} of four float64 steps of the node's heat (at most 1)`);
    reported("e", `(e)2 the rounding of the endotherm's node writes, (stored - meant) x capacity, over the ${oneStates.length} states: from ${ex(Math.min(...oneStates.map((r) => r.R)))} to ${ex(Math.max(...oneStates.map((r) => r.R)))} J a step, against endotherms of ${ex(Math.min(...oneStates.map((r) => r.E)))} to ${ex(Math.max(...oneStates.map((r) => r.E)))} J; the solver's own tally of it (wall.timber.roundoff) agrees within ${ex(Math.max(...oneStates.map((r) => Math.abs(r.solverR - r.R))))} J (float64 sums)`);
  }
  // 4. The heat of the flame.
  for (const h of CELLS) {
    const sim = buildBox(F, { h, mat: material([pine(0.064)]), options: ON });
    const g = sim.grid, c = 2 + g.nx * (2 + g.ny * 2);
    const st = sim.stoich[2];
    const want = F.stoichiometry({ heatOfCombustion: 13.88e6, yields: FC.FIRE_CLASSES.A.fuel.yields });
    const sameStoich = ["o2", "co2", "co", "soot", "h2o", "ash", "heat"].every((k) => Object.is(st[k], want[k]));
    for (let s = 0; s < F.NS; s += 1) sim.Y[c * F.NS + s] = 0;
    sim.Y[c * F.NS + F.SPECIES.FUEL] = 0.02;
    sim.Y[c * F.NS + F.SPECIES.O2] = 0.2;
    sim.T[c] = 1200;
    sim.rho[c] = F.gasDensity(1200, sim.Y, c * F.NS);
    sim.fuelVapourKind = new Uint8Array(sim.N);
    sim.fuelVapourKind[c] = 2;
    const m0 = sim.rho[c] * sim.V, Y0 = Array.from(sim.Y.subarray(c * F.NS, (c + 1) * F.NS));
    const rel0 = sim.stats.released, b0 = sim.stats.burnt, t0 = sim.stats.timberReleased;
    F.chemistryStage(sim, 0.1);
    const released = sim.stats.released - rel0, burnt = sim.stats.burnt - b0, timber = sim.stats.timberReleased - t0;
    const m1 = sim.rho[c] * sim.V, Y1 = Array.from(sim.Y.subarray(c * F.NS, (c + 1) * F.NS));
    const nu = { [F.SPECIES.FUEL]: -1, [F.SPECIES.O2]: -st.o2, [F.SPECIES.CO2]: st.co2, [F.SPECIES.CO]: st.co, [F.SPECIES.SOOT]: st.soot, [F.SPECIES.H2O]: st.h2o };
    let worstY = 0;
    for (let s = 0; s < F.NS; s += 1) {
      const dm = m1 * Y1[s] - m0 * Y0[s];
      const tol = 4 * (ulp32(Y0[s]) + ulp32(Y1[s])) * m1 + 4 * Math.abs(Y1[s]) * ulp32(sim.rho[c]) * sim.V;
      worstY = Math.max(worstY, Math.abs(dm - nu[s] * burnt) / tol);
    }
    const heatErr = Math.abs(released - 13.88e6 * burnt) / released;
    verdict("e", sameStoich && burnt > 0 && heatErr <= 1e-9 && timber === released && worstY <= 1, `(e)4 ${h} m: a cell at 1200 K with oxygen and timber vapour (kind 2) burnt ${ex(burnt)} kg in one chemistry stage and released ${ex(released)} J, 13.88 MJ/kg x the vapour burnt within ${ex(heatErr)} of it (1e-9); stats.timberReleased ${timber === released ? "holds it exactly" : `holds ${timber}`}; each species' change within ${f3(worstY)} of four float32 steps of its Y and rho (at most 1) of the timber fuel's stoichiometry (O2 ${f4(st.o2)}, CO2 ${f4(st.co2)}, CO ${st.co}, soot ${st.soot}, H2O ${f4(st.h2o)} kg/kg; ${sameStoich ? "class A's yields at 13.88 MJ/kg" : "NOT class A's at 13.88"})`);
  }
  // The whole solver, (b)3's scene with air, past onset.
  for (const h of CELLS) {
    const dt = DTS[0];
    const sim = buildBox(F, { h, mat: material([pine(0.064)]), options: { wallConvection: 10, emitAbove: 500, ...ON } });
    const TB = sim.wall.timber;
    const n = sim.wall.n;
    let worst = 0, worstE = 0, onset = Infinity, steps = 0;
    while (sim.time < 1200 && !(onset < Infinity && sim.time > onset + 120)) {
      for (let w = 0; w < sim.wall.cells.length; w += 1) {
        const s = sim.wall.meta[w] >> 2;
        sim.wall.T[w * n + n - 1] += (1.5 * LOSS3 * dt) / sim.wall.C[s * n + n - 1];
      }
      F.step(sim, dt);
      steps += 1;
      const P = sim.stats.timberPyrolysed;
      if (P > 0) {
        worst = Math.max(worst, Math.abs(TB.toGas + sim.stats.timberOut - P) / P);
        worstE = Math.max(worstE, Math.abs(sim.stats.timberEndotherm - sim.P.pyrolysisHeat * P) / (sim.P.pyrolysisHeat * P));
      }
      for (let f = 0; f < TB.faces; f += 1) onset = Math.min(onset, TB.charAt[f]);
    }
    let fuelInGas = 0;
    for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== F.SOLID) fuelInGas += sim.rho[c] * sim.V * sim.Y[c * F.NS];
    verdict("e", onset < Infinity && sim.stats.timberPyrolysed > 0 && worst <= 1e-12 && worstE <= 1e-12, `(e) whole solver, (b)3's scene with air on ${h} m, ${dt} s, 1.5 x ${f2(LOSS3)} W/m^2 into the face before each step (${steps} steps, onset at ${f2(onset)} s): vapour given plus timberOut equals the sum of delta-m within ${ex(worst)}, the endotherm's tally within ${ex(worstE)} (1e-12); pyrolysed ${ex(sim.stats.timberPyrolysed)} kg, ${ex(fuelInGas)} kg of fuel vapour in the gas, ${ex(sim.stats.timberReleased)} J of it burnt`);
  }
}

// ------------------------------------------------------------ (f)

/** Every field of two solvers, and every stats entry of the one with fewer (the base's), bit for bit: the names that differ. */
function differences(a, b, { skipTimber = true } = {}) {
  const diffs = [];
  const sameArray = (x, y) => {
    if (!x || !y) return x === y;
    if (x.constructor !== y.constructor || x.length !== y.length) return false;
    return Buffer.from(x.buffer, x.byteOffset, x.byteLength).equals(Buffer.from(y.buffer, y.byteOffset, y.byteLength));
  };
  const same = (x, y) => {
    if (ArrayBuffer.isView(x) || ArrayBuffer.isView(y)) return sameArray(x, y);
    if (x && y && typeof x === "object" && typeof y === "object") {
      const keys = new Set([...Object.keys(x), ...Object.keys(y)]);
      for (const k of keys) if (!(skipTimber && k === "timber") && !same(x[k], y[k])) return false;
      return true;
    }
    return Object.is(x, y);
  };
  for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) {
    if (["P", "work", "random", "profile", "grid", "fuels", "stoich", "pilot", "ducts", "suppression", "systems", "stats", "parts", "wall"].includes(k)) continue;
    if (!same(a[k], b[k])) diffs.push(k);
  }
  for (const k of ["kind", "x", "vel", "T", "m", "age", "life"]) if (!same(a.parts[k], b.parts[k])) diffs.push(`parts.${k}`);
  if (a.parts.n !== b.parts.n) diffs.push("parts.n");
  if (!same(a.wall, b.wall)) diffs.push("wall");
  const keys = Object.keys(a.stats).length <= Object.keys(b.stats).length ? Object.keys(a.stats) : Object.keys(b.stats);
  for (const k of keys) if (!same(a.stats[k], b.stats[k])) diffs.push(`stats.${k}`);
  return diffs;
}

function checkF() {
  console.log("\n(f) before onset the item changes nothing ((b)3's scene, 1.5 x the losses at T_p)");
  const out = [];
  for (const h of CELLS) for (const dt of DTS) {
    // The tool's (b)3 procedure.
    const pair = [ON, OFF].map((o) => buildBox(F, { h, mat: material([pine(0.064)]), options: { wallConvection: 10, emitAbove: 500, ...o } }));
    const [on, off] = pair;
    let s = 0, first = -1, diffs = [];
    const n = on.wall.n;
    while (s * dt < 3600) {
      for (const sim of pair) {
        setGas(F, sim, TA);
        holdShell(sim);
        F.radiationStage(sim, dt);
        heatFaces(sim, dt, [[0, 1.5 * LOSS3]]);
        F.walls(sim, dt);
        sim.time += dt;
        sim.steps += 1;
      }
      s += 1;
      const onsetNow = on.stats.timberFaces > 0;
      if (onsetNow) {
        first = s;
        break;
      }
      diffs = differences(on, off);
      if (diffs.length) break;
    }
    // The whole solver, air, the flux into the face before each step.
    const full = [ON, OFF].map((o) => buildBox(F, { h, mat: material([pine(0.064)]), options: { wallConvection: 10, emitAbove: 500, ...o } }));
    let s2 = 0, first2 = -1, diffs2 = [];
    while (s2 * dt < 3600) {
      for (const sim of full) {
        for (let w = 0; w < sim.wall.cells.length; w += 1) {
          const st = sim.wall.meta[w] >> 2;
          sim.wall.T[w * n + n - 1] += (1.5 * LOSS3 * dt) / sim.wall.C[st * n + n - 1];
        }
        F.step(sim, dt);
      }
      s2 += 1;
      if (full[0].stats.timberFaces > 0) {
        first2 = s2;
        break;
      }
      diffs2 = differences(full[0], full[1]);
      if (diffs2.length) break;
    }
    const afterFull = first2 > 0 ? differences(full[0], full[1]) : [];
    out.push({ h, dt, onsetStep: first, diffs, fullOnsetStep: first2, fullDiffs: diffs2, fullAfterOnset: afterFull });
    verdict("f", first > 0 && diffs.length === 0, `${h} m, ${dt} s, the tool's (b)3 procedure: on and off bit for bit the same in every field and every stats entry of the base in all ${first - 1} steps before the onset step (${first > 0 ? `onset in step ${first}, t ${f2(first * dt)} s` : "no onset"})${diffs.length ? `; DIFFER in ${diffs.join(", ")} at step ${s}` : ""}`);
    verdict("f", first2 > 0 && diffs2.length === 0, `${h} m, ${dt} s, the whole solver (step, air): the same in all ${first2 - 1} steps before the onset step (step ${first2}, t ${f2(first2 * dt)} s)${diffs2.length ? `; DIFFER in ${diffs2.join(", ")} at step ${s2}` : ""}; in the onset step they differ in ${afterFull.join(", ") || "nothing"}`);
  }
  report.checks.f = out;
}

// ------------------------------------------------------------ (g)

/** The base's src/core at rev, from git, in a temporary directory. */
function baseCore(rev) {
  const dir = mkdtempSync(path.join(os.tmpdir(), "timber-base-"));
  const core = path.join(dir, "topologicpy-web-frontend", "src", "core");
  mkdirSync(core, { recursive: true });
  const files = execFileSync("git", ["ls-tree", "--name-only", rev, "topologicpy-web-frontend/src/core/"], { cwd: ROOT, encoding: "utf8" }).split("\n").map((p) => p.split("/").pop()).filter((f) => f.endsWith(".js"));
  for (const f of files) writeFileSync(path.join(core, f), execFileSync("git", ["show", `${rev}:topologicpy-web-frontend/src/core/${f}`], { cwd: ROOT, maxBuffer: 1 << 28 }));
  writeFileSync(path.join(dir, "package.json"), JSON.stringify({ type: "module" }));
  const resolved = execFileSync("git", ["rev-parse", rev], { cwd: ROOT, encoding: "utf8" }).trim();
  return { dir, core, rev: resolved };
}

/** This tree's src/core and the fingerprint tool in a temporary directory, DEFAULTS.timberLinings set to `value`. */
function copyWithDefault(value) {
  const dir = mkdtempSync(path.join(os.tmpdir(), "timber-default-"));
  const core = path.join(dir, "topologicpy-web-frontend", "src", "core");
  mkdirSync(core, { recursive: true });
  for (const f of readdirSync(CORE).filter((x) => x.endsWith(".js"))) cpSync(path.join(CORE, f), path.join(core, f));
  cpSync(path.join(CORE, "flamescapesGpu"), path.join(core, "flamescapesGpu"), { recursive: true });
  const src = readFileSync(path.join(core, "flamescapes.js"), "utf8");
  const edited = src.replace(/\n {2}timberLinings: 0,(\r?\n)/, (m, eol) => `\n  timberLinings: ${value},${eol}`);
  if (edited === src) throw new Error("could not set the default of timberLinings");
  writeFileSync(path.join(core, "flamescapes.js"), edited);
  mkdirSync(path.join(dir, "tools"), { recursive: true });
  cpSync(path.join(ROOT, "tools", "flamescapes-fingerprint.mjs"), path.join(dir, "tools", "flamescapes-fingerprint.mjs"));
  writeFileSync(path.join(dir, "package.json"), JSON.stringify({ type: "module" }));
  return dir;
}

function fingerprints(root) {
  const r = spawnSync(process.execPath, [path.join(root, "tools", "flamescapes-fingerprint.mjs")], { cwd: root, encoding: "utf8", maxBuffer: 1 << 24 });
  const fps = [...(r.stdout || "").matchAll(/fingerprint ([0-9a-f]+).*?, ([\d.]+) ms a step/g)].map((m) => ({ fp: m[1], ms: Number(m[2]) }));
  return { fps, out: r.stdout, err: r.stderr };
}

async function checkG() {
  console.log(`\n(g) off is off (the part run here; the unit suite, lint and the GPU check run apart)`);
  const base = baseCore(BASE_REV);
  report.checks.g = { baseRev: base.rev };
  try {
    const B = await import(pathToFileURL(path.join(base.core, "flamescapes.js")).href);
    // A scene with a one-dimensional wall and no timber: a gypsum board in the timber's place, the gas hot.
    const run = (Fm, options) => {
      const sim = buildBox(Fm, { h: 0.2, mat: { ...material([{ ...GYPSUM }], "gypsum"), eps: 0.9 }, options: { emitAbove: 500, ...options } });
      setGas(Fm, sim, 900);
      for (let s = 0; s < 300; s += 1) Fm.step(sim, 0.1);
      return sim;
    };
    const b0 = run(B, {});
    for (const [name, o] of [["timberLinings 0", OFF], ["timberLinings 1 (no timber layer)", ON]]) {
      const sim = run(F, o);
      const d = differences(b0, sim, { skipTimber: false });
      const extra = Object.keys(sim.stats).filter((k) => !(k in b0.stats));
      verdict("g", d.length === 0 && extra.length === 0 && !("timber" in sim.wall && sim.wall.timber), `a 4 x 4 x 4 box on 0.2 m with a one-dimensional gypsum wall at x-low, the gas at 900 K, 300 full steps, ${name}, against the base at ${base.rev.slice(0, 7)}: ${d.length ? `differ in ${d.join(", ")}` : "every field and every stats entry bit for bit the same"}${extra.length ? `; extra stats ${extra.join(", ")}` : ""} (released ${f4(sim.stats.released)} J, ${Object.keys(sim.stats).length} stats entries)`);
    }
  } finally {
    rmSync(base.dir, { recursive: true, force: true });
  }
  // The fingerprint tool, this tree (default 0) and a copy with the default 1.
  const want = ["d62b581d", "29793d1a"];
  const here = fingerprints(ROOT);
  verdict("g", here.fps.map((x) => x.fp).join(",") === want.join(","), `tools/flamescapes-fingerprint.mjs (300 steps, both cases), timberLinings 0: ${here.fps.map((x) => x.fp).join(", ") || here.err.slice(0, 200)} against the base's ${want.join(", ")} (${here.fps.map((x) => `${f2(x.ms)} ms a step`).join(", ")}, under load)`);
  const copy = copyWithDefault(1);
  try {
    const one = fingerprints(copy);
    verdict("g", one.fps.map((x) => x.fp).join(",") === want.join(","), `the same with the default set to 1 (a copy of this tree's src/core, not committed; no timber layer in either case): ${one.fps.map((x) => x.fp).join(", ") || one.err.slice(0, 200)} (${one.fps.map((x) => `${f2(x.ms)} ms a step`).join(", ")})`);
    report.checks.g.fingerprints = { off: here.fps, defaultOne: one.fps };
  } finally {
    rmSync(copy, { recursive: true, force: true });
  }
  // The GPU's own test, read from its source, on a timber scene with the item on.
  const gpuSrc = readFileSync(path.join(CORE, "flamescapesGpu.js"), "utf8");
  const baseGpu = execFileSync("git", ["show", `${BASE_REV}:topologicpy-web-frontend/src/core/flamescapesGpu.js`], { cwd: ROOT, maxBuffer: 1 << 28 }).toString("utf8");
  const unchanged = baseGpu.split("\r\n").join("\n") === gpuSrc.split("\r\n").join("\n");
  const kernels = execFileSync("git", ["diff", "--stat", BASE_REV, "--", "topologicpy-web-frontend/src/core/flamescapesGpu.js", "topologicpy-web-frontend/src/core/flamescapesGpu"], { cwd: ROOT, encoding: "utf8" }).trim();
  reported("g", `flamescapesGpu.js and flamescapesGpu/ are ${unchanged && !kernels ? "the base's, unchanged" : `CHANGED: ${kernels}`}`);
  const m = gpuSrc.match(/function supported\(sim\) \{([\s\S]*?)\n\}/);
  if (m) {
    const supported = new Function("sim", m[1]);
    const timberOn = buildBox(F, { h: 0.2, mat: material([pine(0.018)]), options: ON });
    const timberOff = buildBox(F, { h: 0.2, mat: material([pine(0.018)]), options: OFF });
    departure("g", `16.11 point 13 and (g) ask that supported() return false with the item on and a timber face present; the brief keeps every GPU file unchanged, so it returns ${supported(timberOn)} there (${timberOn.wall.timber.faces} timber faces) and ${supported(timberOff)} with the item off. A GPU run would treat a timber lining as inert. The app does not offer the switch (16.12, decision 7), and the study runner and this tool run the CPU's runScene and stages.`);
  }
}

// ------------------------------------------------------------ (i)

function checkI() {
  console.log("\n(i) reported, not judged: a cone-like comparison with Tran and White's southern pine");
  const table2 = { 15: [909, 570], 22: [85, 85], 34: [35, 26], 51: [5, 5] };
  const out = [];
  for (const [label, extra] of [["defaults", {}], ["surfaceRayStart 1", { surfaceRayStart: 1 }]]) {
    for (const qk of [15, 22, 34, 51]) {
      const dt = 0.1, h = 0.2;
      let atDelta = null;
      const r = runB3(h, dt, qk * 1e3, 4 * 3600, extra, {
        stop: (sim) => {
          const TB = sim.wall.timber;
          const f = faceOf(sim, 0, 0);
          if (!atDelta && TB.delta[f] >= 0.036) atDelta = { t: sim.time, released: TB.released[f], delta: TB.delta[f] };
          return Boolean(atDelta);
        },
      });
      const sim = r.sim, TB = sim.wall.timber, f = faceOf(sim, 0, 0);
      const A = h * h;
      let row = { label, qk, onset: r.onset, table2: table2[qk] };
      if (atDelta) {
        const span = atDelta.t - r.onset;
        row = { ...row, reached36At: atDelta.t, mlr: (1000 * atDelta.released) / A / span, charRate: (1000 * atDelta.delta * 60) / span };
      } else row = { ...row, reached36At: null, deltaAt4h: TB.delta[f] };
      out.push(row);
    }
    for (const r of out.filter((x) => x.label === label)) {
      reported("i", `${label}, 64 mm, ${r.qk} kW/m^2 incident (absorbed whole), the solver's losses: onset ${f2(r.onset)} s against Table 2's ${r.table2.join(" and ")} s; ${r.reached36At ? `delta 36 mm at ${f2(r.reached36At)} s: mean mass loss ${f2(r.mlr)} g/(m^2 s), charring ${f3(r.charRate)} mm/min (Table 4: 3.80 to 8.99; 0.377 to 0.851)` : `delta ${mm(r.deltaAt4h)} mm at 4 h`}`);
    }
  }
  report.checks.i = { cone: out };
  if (!args.includes("--no-closure")) {
    const json = path.join(os.tmpdir(), `timber-closure-${process.pid}.json`);
    const t0 = performance.now();
    const r = spawnSync(process.execPath, [path.join(ROOT, "tools", "calibration", "heat-closure.mjs"), "--cases", "layered,timber", "--cells", "0.27", "--horizon", "300", "--json", json], { cwd: ROOT, encoding: "utf8", maxBuffer: 1 << 26 });
    const secs = (performance.now() - t0) / 1000;
    try {
      const res = JSON.parse(readFileSync(json, "utf8")).results;
      rmSync(json, { force: true });
      for (const c of res.filter((x) => x.case === "layered" || x.case === "timber")) {
        const last = c.rows[Math.max(...Object.keys(c.rows).map(Number))];
        reported("i", `heat-closure ${c.case}, 0.27 m, 300 s: closure ${last.closure} (gas ${last.gas}, walls ${last.walls}, left ${last.left}; released ${last.releasedMJ} MJ)${c.timber ? `; timber: ${c.timber.faces} faces, ${c.timber.onset} past onset${c.timber.firstOnset != null ? ` (first at ${c.timber.firstOnset} s)` : ""}, pyrolysed ${c.timber.pyrolysedKg} kg, endotherm ${c.timber.endothermMJ} MJ, its vapour's heat ${c.timber.releasedMJ} MJ; closure with the endotherm counted ${c.timber.closureWithEndotherm}` : ""}; ${c.wallSeconds} s of wall time`);
      }
      report.checks.i.closure = res;
      report.checks.j = { ...(report.checks.j || {}), closureSeconds: secs };
    } catch (e) {
      reported("i", `heat-closure did not run: ${e.message}; ${String(r.stderr).slice(0, 400)}`);
    }
  }
}

// ------------------------------------------------------------ (j)

function checkJ() {
  console.log("\n(j) speed, reported, not judged (under load)");
  for (const h of CELLS) {
    const dt = DTS[0];
    const rows = {};
    for (const [name, o] of [["on", ON], ["off", OFF]]) {
      const sim = buildBox(F, { h, mat: material([pine(0.064)]), options: { wallConvection: 10, emitAbove: 500, ...o } });
      sim.profile = {};
      const n = sim.wall.n;
      const steps = 5000;
      const t0 = performance.now();
      for (let s = 0; s < steps; s += 1) {
        for (let w = 0; w < sim.wall.cells.length; w += 1) {
          const st = sim.wall.meta[w] >> 2;
          sim.wall.T[w * n + n - 1] += (1.5 * LOSS3 * dt) / sim.wall.C[st * n + n - 1];
        }
        F.step(sim, dt);
      }
      rows[name] = { step: (performance.now() - t0) / steps, walls: sim.profile.walls / steps, faces: sim.stats.timberFaces ?? 0 };
    }
    reported("j", `(b)3's scene, the whole solver, ${h} m, ${5000} steps of ${dt} s at 1.5 x the losses: walls ${f4(rows.on.walls)} ms a step on, ${f4(rows.off.walls)} off; a step ${f4(rows.on.step)} ms on, ${f4(rows.off.step)} off (${rows.on.faces} faces past onset on)`);
  }
  if (report.checks.g?.fingerprints) {
    const g = report.checks.g.fingerprints;
    reported("j", `the fingerprint tool's ms a step with timberLinings 0: ${g.off.map((x) => f2(x.ms)).join(" and ")} (pilot room, design fire); with the default 1: ${g.defaultOne.map((x) => f2(x.ms)).join(" and ")}; the base's from the same tool beside the build`);
  }
}

// ------------------------------------------------------------ run

const t0 = performance.now();
console.log(`Item 13 checks: southern pine k ${f4(PINE.k)} W/(m K), rho ${PINE.rho}, c ${f2(PINE.c)} J/(kg K), alpha ${ex(ALPHA)} m^2/s, k rho c ${f2(KRC)}, T_p ${TP} K, Y_c ${YC}, ${PINE.timber.heat / 1e6} MJ/kg, grading ${PINE.stretch}; cells ${CELLS.join(", ")} m; dt ${DTS.join(", ")} s`);
reported("ref", `no-loss t_ig (pi/4) k rho c (T_p - T_a)^2/q^2 at 14.1, 20, 25, 30 kW/m^2: ${[14.1e3, 20e3, 25e3, 30e3].map((q) => f2(tigNoLoss(q))).join(", ")} s (plan 65.06, 32.34, 20.70, 14.37); linear-loss tau at 1.5, 2, 3 q_cr: ${[1.5, 2, 3].map((m) => f4(tauFor(1 / m))).join(", ")}, t_ig ${[1.5, 2, 3].map((m) => f2((tauFor(1 / m) * KRC) / H_IG ** 2)).join(", ")} s (plan 2.0464, 0.5915, 0.1656; 382.25, 110.49, 30.94)`);
if (ONLY.has("a")) checkA();
if (ONLY.has("b")) checkB();
if (ONLY.has("c")) checkC();
if (ONLY.has("d")) checkD();
if (ONLY.has("e")) checkE();
if (ONLY.has("f")) checkF();
if (ONLY.has("g")) await checkG();
if (ONLY.has("i")) checkI();
if (ONLY.has("j")) checkJ();
report.ledgers = ledgers;
report.oneStates = oneStates;
report.verdicts = verdicts;
report.lines = lines;
report.seconds = (performance.now() - t0) / 1000;
const counts = { pass: lines.filter((l) => l.includes(") PASS:")).length, fail: lines.filter((l) => l.includes(") FAIL:")).length, reported: lines.filter((l) => l.includes(") REPORT:")).length, departures: lines.filter((l) => l.includes(") DEPARTURE:")).length };
report.counts = counts;
console.log(`\nVerdicts (16.11's checks; (g)'s unit suite, lint and GPU check, and (h), run apart): ${counts.pass} PASS, ${counts.fail} FAIL, ${counts.reported} reported, ${counts.departures} departure(s)`);
for (const [k, v] of Object.entries(verdicts)) console.log(`  (${k}) ${v ? "PASS" : "FAIL"}`);
console.log(`${report.seconds.toFixed(1)} s`);
const json = flag("--json", null);
if (json) await writeFile(json, JSON.stringify(report, null, 1));
process.exitCode = counts.fail ? 1 : 0;
