#!/usr/bin/env node
/**
 * Item 19's checks (wiki/research/fire-calibration-plan-2026-11-11.md 16.31,
 * with 16.32): the porous multiplier as a drag rate (flamescapes.js
 * porousRate, porousRateTable, porousFace, project). This tool runs, on the
 * CPU, the closed forms (a) and the convergence of the contents' heat release
 * as the step falls (b). The GPU's checks (c) and the off-is-off checks (d)
 * to (f) run elsewhere (16.31, part 8).
 *
 *   node tools/porous-rate-check.mjs --part a [--item 1|0] [--json out.json]
 *   node tools/porous-rate-check.mjs --part b --scene nextdoor|pilot|design [--item 1|0]
 *        [--steps 0.1,0.05,0.025,0.0125] [--seeds 2,3] [--json out.json]
 *   node tools/porous-rate-check.mjs --part b-run --scene S --dt D --seed N --json DIR/b-S-itemI-dtD-sN.json
 *   node tools/porous-rate-check.mjs --part b-judge --scene S [--item 1|0] --dir DIR   (the runs side by side, then judged)
 *
 *   node tools/porous-rate-check.mjs --part c [--only c1,c2,c3,c4] [--json out.json]   (in Chrome, as tools/flamescapes-gpu-check.mjs)
 *
 * --item 0 runs the parts 16.31 reports with the item off (the present rule);
 * it judges nothing.
 *
 * (a)1 porousFace against e, phi and u~ from 16.31's points 2 and 3 in float64.
 * (a)2 a sealed box of 10 x 10 x 10 cells of 0.20 m, its 8 x 8 x 8 inside
 *      porous (contents of no mass): a circulation decays as exp(-beta2 t).
 * (a)3 the same box from rest under a constant force F: (F/beta2)(1 - exp(-beta2 t)).
 * (a)4 the pilot room at 15 s (0.1 s steps, the item on from the start): one
 *      projectStage call against the formula from the stage's own u0, u* and p.
 * (b)  one scene at fixed steps: Q, the contents' heat over the horizon; the
 *      clamped faces; the three finest consecutive clamp-free steps; seeds 2
 *      and 3 at the finest; passes 1 and 2; the observed order, Richardson's
 *      value and the grid convergence index (reported).
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const CORE = path.resolve(HERE, "../topologicpy-web-frontend/src/core");
const imp = (f) => import(pathToFileURL(path.join(CORE, f)).href);
const V = await imp("voxelize.js");
const F = await imp("flamescapes.js");
const R = await imp("flamescapesRun.js");
const FC = await imp("fireClasses.js");

const args = process.argv.slice(2);
const flag = (n, d) => {
  const i = args.indexOf(n);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : d;
};
const PART = flag("--part", "a");
const ITEM = Number(flag("--item", "1"));
const JSON_OUT = flag("--json", null);
const U32 = 2 ** -24;
const report = { tool: "tools/porous-rate-check.mjs", plan: "16.31, 16.32", part: PART, item: ITEM, lines: [] };
let failures = 0;
const judge = (name, pass, detail) => {
  const judged = ITEM === 1;
  if (judged && !pass) failures += 1;
  const line = `${judged ? (pass ? "PASS" : "FAIL") : "REPORT"} ${name}: ${detail}`;
  report.lines.push({ name, judged, pass, detail });
  console.log(line);
};
const ulp32 = (x) => {
  const a = Math.abs(Math.fround(x));
  if (a === 0) return 2 ** -149;
  return 2 ** (Math.floor(Math.log2(a)) - 23);
};
const T0 = F.POROUS_REFERENCE_STEP;

// ---------------------------------------------------------------- (a)
if (PART === "a") {
  // (a)1 the face function
  if (ITEM === 1) {
    let worst = 0, cases = 0, bad = 0;
    for (const m of [0.5, 0.14, 0.1]) {
      for (const dt of [0.1, 0.05, 0.025, 0.0125, 0.00625]) {
        for (const n of [0, 1, 2]) {
          for (const u0 of [0, 1e-6, -1e-6, 0.1, -0.1, 1, -1, 10, -10]) {
            for (const us of [0, 1e-6, -1e-6, 0.1, -0.1, 1, -1, 10, -10]) {
              cases += 1;
              const got = F.porousFace(u0, us, n, m, dt);
              const x = (n * Math.log(1 / m) * dt) / T0;
              const e = x > 0 ? Math.exp(-x) : 1;
              const phi = x > 0 ? -Math.expm1(-x) / x : 1;
              const ut = n === 0 ? us : e * u0 + phi * (us - u0);
              const off = (a, b) => (b === 0 ? (Math.abs(a) <= 1e-18 ? 0 : Infinity) : Math.abs(a - b) / Math.abs(b));
              const r = Math.max(off(got.e, e), off(got.phi, phi), off(got.uTilde, ut));
              const exact = n !== 0 || (got.e === 1 && got.phi === 1 && Object.is(got.uTilde, us));
              if (!(r <= 1e-12) || !exact) bad += 1;
              worst = Math.max(worst, r);
            }
          }
        }
      }
    }
    judge("(a)1 porousFace", bad === 0, `${cases} cases, ${bad} outside 1e-12 relative (or not exact at n 0); the largest relative difference ${worst.toExponential(2)}`);
  }

  // (a)2 and (a)3 the sealed porous box
  const box = (dt, force) => {
    const nx = 10, ny = 10, nz = 10, h = 0.2, N = nx * ny * nz;
    const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], cells: N };
    const fraction = new Float32Array(N * V.MATERIALS);
    const solid = new Uint8Array(N);
    const cells = [];
    for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
      const c = i + nx * (j + ny * k);
      if (i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1) {
        solid[c] = 1;
        fraction[c * V.MATERIALS + V.MATERIAL.STONE] = 1;
      } else cells.push(c);
    }
    const fuel = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
    const scene = { grid, fraction, solid, contents: { cells, masses: cells.map(() => 0) }, ignition: null, pilot: null, fuels: { contentsFuel: fuel, ignitionFuel: fuel } };
    const sim = F.createSolver(scene, { contentsFuel: fuel, ignitionFuel: fuel, gravity: 0, vorticity: 0, projection: 1000, projectionTolerance: 0, porousRate: ITEM, seed: 1, dt });
    // The circulation: the discrete curl of a stream function on the z-edges, 0 on the box's walls, the same in every layer.
    const psi = (I, J) => (I >= 1 && I <= nx - 1 && J >= 1 && J <= ny - 1 ? Math.sin((Math.PI * (I - 1)) / (nx - 2)) * Math.sin((Math.PI * (J - 1)) / (ny - 2)) : 0);
    const uA = (i, j, k) => i + (nx + 1) * (j + ny * k), vA = (i, j, k) => i + nx * (j + (ny + 1) * k);
    const field = { u: new Float64Array(sim.u.length), v: new Float64Array(sim.v.length) };
    let big = 0;
    for (let k = 1; k < nz - 1; k += 1) {
      for (let j = 1; j < ny - 1; j += 1) for (let i = 1; i < nx; i += 1) field.u[uA(i, j, k)] = (psi(i, j + 1) - psi(i, j)) / h;
      for (let j = 1; j < ny; j += 1) for (let i = 1; i < nx - 1; i += 1) field.v[vA(i, j, k)] = -(psi(i + 1, j) - psi(i, j)) / h;
    }
    for (const a of [field.u, field.v]) for (let q = 0; q < a.length; q += 1) big = Math.max(big, Math.abs(a[q]));
    const scaleTo = force ? 10 / big : 1 / big;
    for (const a of [field.u, field.v]) for (let q = 0; q < a.length; q += 1) a[q] *= scaleTo;
    if (!force) {
      sim.u.set(field.u);
      sim.v.set(field.v);
    }
    sim.work = { expand: new Float64Array(N) };
    const start = { u: Float64Array.from(sim.u), v: Float64Array.from(sim.v), w: Float64Array.from(sim.w) };
    const beta2 = (2 * Math.log(1 / sim.P.porousVelocity)) / T0;
    const out = [];
    const steps = Math.round(2 / dt);
    for (let s = 1; s <= steps; s += 1) {
      sim.work.u0 = Float32Array.from(sim.u);
      sim.work.v0 = Float32Array.from(sim.v);
      sim.work.w0 = Float32Array.from(sim.w);
      if (force) {
        for (let q = 0; q < sim.u.length; q += 1) sim.u[q] += field.u[q] * dt;
        for (let q = 0; q < sim.v.length; q += 1) sim.v[q] += field.v[q] * dt;
      }
      F.projectStage(sim, dt);
      const t = s * dt;
      if ([0.5, 1, 2].some((x) => Math.abs(t - x) < 1e-9)) {
        let worst = 0, refMax = 0, largest = 0;
        const ref = (q, a, f0) => (force ? (f0[q] / beta2) * -Math.expm1(-beta2 * t) : Math.exp(-beta2 * t) * a[q]);
        for (const [arr, a0, f0] of [[sim.u, start.u, field.u], [sim.v, start.v, field.v], [sim.w, start.w, new Float64Array(sim.w.length)]]) {
          for (let q = 0; q < arr.length; q += 1) {
            const r = ref(q, a0, f0);
            refMax = Math.max(refMax, Math.abs(r));
            worst = Math.max(worst, Math.abs(arr[q] - r));
            largest = Math.max(largest, Math.abs(arr[q]));
          }
        }
        out.push({ t, steps: s, worst, refMax, largest, bound: 8 * s * U32 * refMax });
      }
    }
    return out;
  };
  for (const force of [false, true]) {
    for (const dt of [0.1, 0.05, 0.025, 0.0125]) {
      const rows = box(dt, force);
      for (const r of rows) {
        const name = `${force ? "(a)3 constant force" : "(a)2 free decay"}, dt ${dt} s, t ${r.t} s`;
        judge(name, r.worst <= r.bound, `largest |u - u_ref| ${r.worst.toExponential(3)} m/s against ${r.bound.toExponential(3)} (8 k 2^-24 max|u_ref|, k ${r.steps}); max|u_ref| ${r.refMax.toExponential(4)}, the largest face ${r.largest.toExponential(4)} m/s`);
      }
    }
  }

  // (a)4 a mixed state: the pilot room at 15 s
  {
    const W = 5, D = 4, H = 2.7, t = 0.2;
    const bx = (x0, y0, z0, x1, y1, z1) => ({ positions: Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1]), indices: Uint32Array.from([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3]), material: V.MATERIAL.STONE });
    const geometry = { floors: [bx(-t, -t, -t, W + t, 0, D + t)], roofs: [bx(-t, H, -t, W + t, H + t, D + t)], walls: [bx(-t, 0, -t, W + t, H, 0), bx(-t, 0, D, W + t, H, D + t), bx(-t, 0, 0, 0, H, D), bx(W, 0, 0, W + t, H, 1.5), bx(W, 0, 2.4, W + t, H, D), bx(W, 2.0, 1.5, W + t, H, 2.4)], stairs: [], obstacles: [] };
    const { contentsFuel, ignitionFuel, item } = FC.fuelsFor("A");
    const scene = R.buildScene(geometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 30000, contentsFuel, ignitionFuel, item, designFire: null, fireLoad: 780e6, seed: 1 });
    scene.pilot = { ...scene.pilot, power: 200000, temperature: undefined, duration: 60 };
    const sim = F.createSolver(scene, { contentsFuel, ignitionFuel, embers: false, seed: 1, porousRate: ITEM });
    for (let s = 0; s < 150; s += 1) F.step(sim, 0.1);
    const g = sim.grid, { nx, ny, nz, h } = g, dt = 0.1;
    const uStar = { u: Float32Array.from(sim.u), v: Float32Array.from(sim.v), w: Float32Array.from(sim.w) };
    const u0 = { u: sim.work.u0, v: sim.work.v0, w: sim.work.w0 };
    F.projectStage(sim, dt);
    const at = (i, j, k) => i + nx * (j + ny * k);
    const kindAt = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz ? -1 : sim.kind[at(i, j, k)]);
    const solid = (i, j, k) => kindAt(i, j, k) === F.SOLID;
    const pn = (i, j, k) => (kindAt(i, j, k) === F.POROUS ? 1 : 0);
    const pr = (i, j, k) => (i < 0 || k < 0 || i >= nx || j >= ny || k >= nz || j < 0 ? 0 : sim.p[at(i, j, k)]);
    const k2 = dt / (sim.rho0 * h);
    const { e, phi } = F.porousRateTable(sim.P.porousVelocity, dt);
    let plain = 0, plainBad = 0, touched = 0, touchedBad = 0, worst = 0;
    const visit = (arr, star, start, f, im, jm, km, i, j, k) => {
      if (solid(im, jm, km) || solid(i, j, k)) return;
      const n = pn(im, jm, km) + pn(i, j, k);
      const corr = k2 * (pr(i, j, k) - pr(im, jm, km));
      if (n === 0) {
        plain += 1;
        if (!Object.is(arr[f], Math.fround(1 * (star[f] - corr)))) plainBad += 1;
      } else {
        touched += 1;
        const ref = e[n] * start[f] + phi[n] * (star[f] - start[f]) - phi[n] * corr;
        const d = Math.abs(arr[f] - ref);
        worst = Math.max(worst, d / ulp32(arr[f]));
        if (d > ulp32(arr[f])) touchedBad += 1;
      }
    };
    for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i <= nx; i += 1) visit(sim.u, uStar.u, u0.u, i + (nx + 1) * (j + ny * k), i - 1, j, k, i, j, k);
    for (let k = 0; k < nz; k += 1) for (let j = 1; j <= ny; j += 1) for (let i = 0; i < nx; i += 1) visit(sim.v, uStar.v, u0.v, i + nx * (j + (ny + 1) * k), i, j - 1, k, i, j, k);
    for (let k = 0; k <= nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) visit(sim.w, uStar.w, u0.w, i + nx * (j + ny * k), i, j, k - 1, i, j, k);
    if (ITEM === 1) {
      judge("(a)4 faces beside no porous cell", plainBad === 0, `${plain} faces, ${plainBad} not bit for bit u* - k2 dp`);
      judge("(a)4 faces beside a porous cell", touchedBad === 0, `${touched} faces, ${touchedBad} beyond one float32 step of e u0 + phi (u* - u0) - phi k2 dp; the largest ${worst.toFixed(3)} steps`);
    }
    // Reported: the largest |div u - D| over open cells.
    let res = 0;
    const D0 = sim.work.expandUsed;
    for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
      const c = at(i, j, k);
      if (sim.kind[c] === F.SOLID) continue;
      const dv = (sim.u[i + 1 + (nx + 1) * (j + ny * k)] - sim.u[i + (nx + 1) * (j + ny * k)] + sim.v[i + nx * (j + 1 + (ny + 1) * k)] - sim.v[i + nx * (j + (ny + 1) * k)] + sim.w[i + nx * (j + ny * (k + 1))] - sim.w[i + nx * (j + ny * k)]) / h;
      res = Math.max(res, Math.abs(dv - (D0 ? D0[c] : 0)));
    }
    console.log(`REPORT (a)4 the largest |div u - D| over open cells, item ${ITEM ? "on" : "off"}: ${res.toExponential(3)} /s (${sim.stats.sweeps} sweeps)`);
    report.lines.push({ name: "(a)4 residual", judged: false, detail: res });
  }
}

// ---------------------------------------------------------------- (b)
if (PART === "b" || PART === "b-run" || PART === "b-judge") {
  const SCENE = flag("--scene", "nextdoor");
  const STEPS = flag("--steps", "0.1,0.05,0.025,0.0125").split(",").map(Number);
  const SEEDS = flag("--seeds", "2,3").split(",").filter(Boolean).map(Number);
  const HORIZON = { nextdoor: 60, pilot: 150, design: 200 }[SCENE];
  const bx = (x0, y0, z0, x1, y1, z1) => ({ positions: Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1]), indices: Uint32Array.from([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3]), material: V.MATERIAL.STONE });
  const sceneOf = () => {
    const { contentsFuel, ignitionFuel, item } = FC.fuelsFor("A");
    const W = 5, D = 4, H = 2.7, t = 0.2;
    if (SCENE === "nextdoor") {
      const W2 = 9.2;
      const geometry = { walls: [bx(-t, 0, -t, W2 + t, H, 0), bx(-t, 0, D, W2 + t, H, D + t), bx(-t, 0, 0, 0, H, D), bx(W2, 0, 0, W2 + t, H, D), bx(W, 0, 0, W + t, H, 1.5), bx(W, 0, 2.4, W + t, H, D), bx(W, 2.0, 1.5, W + t, H, 2.4)], floors: [bx(-t, -t, -t, W2 + t, 0, D + t)], roofs: [bx(-t, H, -t, W2 + t, H + t, D + t)], stairs: [], obstacles: [] };
      return R.buildScene(geometry, { fire: [7.2, 0.75, 2], maxCells: 30000, minCell: 0.35, maxCell: 0.35, contentsFuel, ignitionFuel, item });
    }
    const geometry = { floors: [bx(-t, -t, -t, W + t, 0, D + t)], roofs: [bx(-t, H, -t, W + t, H + t, D + t)], walls: [bx(-t, 0, -t, W + t, H, 0), bx(-t, 0, D, W + t, H, D + t), bx(-t, 0, 0, 0, H, D), bx(W, 0, 0, W + t, H, 1.5), bx(W, 0, 2.4, W + t, H, D), bx(W, 2.0, 1.5, W + t, H, 2.4)], stairs: [], obstacles: [] };
    if (SCENE === "pilot") {
      const s = R.buildScene(geometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 30000, contentsFuel, ignitionFuel, item, designFire: null, fireLoad: 780e6, seed: 1 });
      s.pilot = { ...s.pilot, power: 200000, temperature: undefined, duration: 60 };
      return s;
    }
    return R.buildScene(geometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 30000, contentsFuel, ignitionFuel, item, designFire: FC.designFireFor("A", "class"), fireLoad: 780e6, seed: 1 });
  };
  const run = (dt, seed) => {
    const scene = sceneOf();
    const sim = F.createSolver(scene, { contentsFuel: scene.fuels.contentsFuel, ignitionFuel: scene.fuels.ignitionFuel, embers: false, seed, dt, porousRate: ITEM });
    const n = Math.round(HORIZON / dt);
    const frames = [];
    let prev = 0;
    for (let s = 1; s <= n; s += 1) {
      F.step(sim, dt);
      if (Math.abs(sim.time - 5 * Math.round(sim.time / 5)) < 1e-6 && Math.round(sim.time / 5) > frames.length) {
        const q = sim.stats.released - (sim.burner?.released || 0);
        frames.push(+((q - prev) / 5000).toFixed(2));
        prev = q;
      }
    }
    const Q = sim.stats.released - (sim.burner?.released || 0);
    return { dt, seed, Q, clamped: sim.stats.courantClamped, frames };
  };
  // 16.31 (b): the steps 0.1/2^k, k = 0 to 3, then k = 4, 5 and 6 added in turn while fewer than three
  // consecutive steps clamp no face; the trio is the three finest consecutive clamp-free steps among those
  // of the sequence so far (seed 1). Runs at steps beyond the sequence's present end are not used.
  const free = (rows) => {
    const one = rows.filter((r) => r.seed === 1);
    const byK = (k) => one.find((r) => Math.abs(r.dt - 0.1 / 2 ** k) < 1e-12);
    for (let K = 3; K <= 6; K += 1) {
      if (!byK(K)) return { need: 0.1 / 2 ** K };
      for (let c = K; c >= 2; c -= 1) {
        const t = [byK(c - 2), byK(c - 1), byK(c)];
        if (t.every((r) => r && r.clamped === 0)) return { trio: t };
      }
    }
    return { none: true };
  };
  const verdict = (rows, trio) => {
    const [A, B, C] = trio;
    const seeds = rows.filter((r) => r.dt === C.dt).map((r) => r.Q);
    const delta = Math.max(...seeds) - Math.min(...seeds);
    const d1 = A.Q - B.Q, d2 = B.Q - C.Q;
    judge(`(b) ${SCENE} pass 1`, Math.abs(d2) <= Math.max(0.1 * C.Q, delta), `|Q_b - Q_c| ${(Math.abs(d2) / 1e6).toFixed(4)} MJ against max(0.10 Q_c, delta) = max(${((0.1 * C.Q) / 1e6).toFixed(4)}, ${(delta / 1e6).toFixed(4)}) MJ; steps ${A.dt}, ${B.dt}, ${C.dt} s; seeds at ${C.dt} s: ${rows.filter((r) => r.dt === C.dt).map((r) => r.seed).join(", ")}`);
    judge(`(b) ${SCENE} pass 2`, Math.abs(d2) <= Math.abs(d1) + delta, `|Q_b - Q_c| ${(Math.abs(d2) / 1e6).toFixed(4)} MJ against |Q_a - Q_b| + delta = ${((Math.abs(d1) + delta) / 1e6).toFixed(4)} MJ`);
    const p = Math.log2(Math.abs(d1) / Math.abs(d2));
    const rich = p > 0 ? C.Q + (C.Q - B.Q) / (2 ** p - 1) : null;
    const gci = p > 0 ? (1.25 * Math.abs(d2)) / ((2 ** p - 1) * C.Q) : null;
    console.log(`REPORT (b) ${SCENE}: Q_a ${(A.Q / 1e6).toFixed(4)}, Q_b ${(B.Q / 1e6).toFixed(4)}, Q_c ${(C.Q / 1e6).toFixed(4)} MJ; delta ${(delta / 1e6).toFixed(4)} MJ; observed order ${p.toFixed(3)}${rich !== null ? `, Richardson ${(rich / 1e6).toFixed(4)} MJ, GCI ${(100 * gci).toFixed(2)} %` : ""}`);
    report.verdict = { A: A.dt, B: B.dt, C: C.dt, QA: A.Q, QB: B.Q, QC: C.Q, delta, p, rich, gci, seeds };
  };
  const show = (r) => console.log(`  ${SCENE}, item ${ITEM ? "on" : "off"}, dt ${r.dt} s, seed ${r.seed}: Q ${(r.Q / 1e6).toFixed(4)} MJ, clamped face-steps ${r.clamped}`);
  if (PART === "b-run") {
    // One run (scene, dt, seed), for running the runs side by side; b-judge reads them.
    const r = run(Number(flag("--dt", "0.1")), Number(flag("--seed", "1")));
    show(r);
    report.run = { scene: SCENE, item: ITEM, ...r };
  } else if (PART === "b-judge") {
    const dir = flag("--dir", ".");
    const rows = [];
    for (const f of fs.readdirSync(dir)) {
      if (!f.startsWith(`b-${SCENE}-item${ITEM}-`) || !f.endsWith(".json")) continue;
      const j = JSON.parse(fs.readFileSync(path.join(dir, f), "utf8"));
      if (j.run) rows.push(j.run);
    }
    rows.sort((x, y) => y.dt - x.dt || x.seed - y.seed);
    rows.forEach(show);
    report.rows = rows;
    const one = rows.filter((r) => r.seed === 1).map((r) => r.dt);
    for (const dt of STEPS) if (!one.includes(dt)) throw new Error(`b-judge: no seed-1 run at ${dt} s`);
    const f = free(rows);
    const trio = f.trio;
    if (f.need) console.log(`NEEDS (b) ${SCENE}: a seed-1 run at ${f.need} s (fewer than three consecutive clamp-free steps so far)`);
    else if (f.none) judge(`(b) ${SCENE}`, false, "no three consecutive steps clamp no face by 0.1/2^6 s");
    else {
      const have = rows.filter((r) => r.dt === trio[2].dt).map((r) => r.seed);
      const missing = SEEDS.filter((x) => !have.includes(x));
      if (missing.length) console.log(`NEEDS (b) ${SCENE}: seeds ${missing.join(", ")} at ${trio[2].dt} s`);
      else verdict(rows, trio);
    }
  } else {
    const rows = [];
    for (const dt of STEPS) {
      const r = run(dt, 1);
      rows.push(r);
      show(r);
    }
    let f = free(rows);
    while (f.need) {
      const r = run(f.need, 1);
      rows.push(r);
      show(r);
      f = free(rows);
    }
    const trio = f.trio;
    if (!trio) judge(`(b) ${SCENE}`, false, "no three consecutive steps clamp no face by 0.1/2^6 s");
    else {
      for (const seed of SEEDS) {
        const r = run(trio[2].dt, seed);
        rows.push(r);
        show(r);
      }
      verdict(rows, trio);
    }
    report.rows = rows;
  }
}

// ---------------------------------------------------------------- (c)
// CPU against GPU (16.31 (c), with 16.35): in real Chrome, as tools/flamescapes-gpu-check.mjs runs it.
if (PART === "c") {
  const http = await import("node:http");
  const { readFile } = await import("node:fs/promises");
  const { chromium } = await import("playwright-core");
  const FRONTEND = path.resolve(HERE, "../topologicpy-web-frontend");
  const TYPES = { ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".html": "text/html" };
  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url, "http://x");
    if (url.pathname === "/favicon.ico") return void res.writeHead(204).end();
    if (url.pathname === "/" || url.pathname === "/check.html") {
      res.writeHead(200, { "content-type": "text/html" });
      return void res.end("<!doctype html><meta charset=utf-8><title>porous-rate check</title>");
    }
    const file = path.resolve(FRONTEND, "." + decodeURIComponent(url.pathname));
    if (!file.startsWith(FRONTEND)) return void res.writeHead(403).end();
    try {
      const body = await readFile(file);
      res.writeHead(200, { "content-type": TYPES[path.extname(file)] || "application/octet-stream", "cache-control": "no-store" });
      res.end(body);
    } catch {
      res.writeHead(404).end();
    }
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch({ executablePath: flag("--chrome", "C:/Program Files/Google/Chrome/Application/chrome.exe"), headless: true });
  const page = await browser.newPage();
  page.setDefaultTimeout(0);
  page.on("console", (m) => {
    if (m.type() === "log") console.log(`  [page] ${m.text()}`);
    else if (m.type() === "error" && !m.text().includes("404")) console.log(`  [page error] ${m.text()}`);
  });
  page.on("pageerror", (e) => console.log(`  [pageerror] ${e.message}`));
  await page.goto(`${origin}/check.html`);
  const only = flag("--only", "c1,c2,c3,c4");
  const res = await page.evaluate(suiteC, { base: `${origin}/src/core/`, only });
  await browser.close();
  server.close();
  if (res.error) {
    console.log(`ERROR ${res.error}`);
    failures += 1;
  }
  for (const l of res.lines || []) {
    if (l.judged) judge(l.name, l.pass, l.detail);
    else report.lines.push(l);
  }
  report.adapter = res.adapter;
}

/** Everything below runs in the page (serialised by Playwright), so it holds its own helpers. */
async function suiteC({ base, only }) {
  const V = await import(base + "voxelize.js");
  const F = await import(base + "flamescapes.js");
  const R = await import(base + "flamescapesRun.js");
  const FC = await import(base + "fireClasses.js");
  const G = await import(base + "flamescapesGpu.js");
  const K = await import(base + "flamescapesGpu/kernels.js");
  const lines = [];
  const log = (s) => console.log(s);
  const line = (name, judged, pass, detail) => {
    lines.push({ name, judged, pass, detail });
    log(`${judged ? (pass ? "PASS" : "FAIL") : "REPORT"} ${name}: ${detail}`);
  };
  const u = 2 ** -24;
  const f32 = Math.fround;
  const ulp32 = (x) => {
    const a = Math.abs(f32(x));
    return a === 0 ? 2 ** -149 : 2 ** (Math.floor(Math.log2(a)) - 23);
  };
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) return { error: "No WebGPU adapter." };
  const runner = await G.createGpuRunner(adapter);
  if (!runner) return { error: "createGpuRunner returned null." };
  const device = runner.device;
  const info = adapter.info || {};
  const errors = [];
  device.addEventListener?.("uncapturederror", (e) => errors.push(e.error?.message || String(e.error)));

  // ---- the tool's own entry points, appended to the solver's shader text and compiled apart
  const probe = `
@compute @workgroup_size(64)
fn probeTilde(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= U.N) { return; }
  red[i] = porousTilde(u32(cf[3u * i + 2u]), cf[3u * i], cf[3u * i + 1u]);
}
fn probeFace(t: u32) -> vec4<i32> {
  let nx = U.nx; let ny = U.ny;
  if (t < U.nu) { return vec4<i32>(vec3<i32>(vec3<u32>(t % (nx + 1u), (t / (nx + 1u)) % ny, t / ((nx + 1u) * ny))), 0); }
  if (t < U.nu + U.nv) { let r = t - U.nu; return vec4<i32>(vec3<i32>(vec3<u32>(r % nx, (r / nx) % (ny + 1u), r / (nx * (ny + 1u)))), 1); }
  let r = t - U.nu - U.nv;
  return vec4<i32>(vec3<i32>(vec3<u32>(r % nx, (r / nx) % ny, r / (nx * ny))), 2);
}
@compute @workgroup_size(64)
fn probeFaces(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t >= U.nu + U.nv + U.nw) { return; }
  let f = probeFace(t);
  let q = f.xyz;
  var e = vec3<i32>(1, 0, 0);
  if (f.w == 1) { e = vec3<i32>(0, 1, 0); if (q.y == 0) { red[t] = 0.0; return; } }
  if (f.w == 2) { e = vec3<i32>(0, 0, 1); }
  red[t] = porousFaceTilde(t, q - e, q);
}
@compute @workgroup_size(64)
fn probeForce(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t >= U.nu + U.nv + U.nw) { return; }
  vel[t] = vel[t] + red[t] * U.dt;
}
`;
  const module = device.createShaderModule({ code: K.buildShader() + probe, label: "porous-rate-check" });
  const msgs = ((await module.getCompilationInfo?.())?.messages || []).filter((m) => m.type === "error");
  if (msgs.length) return { error: `probe WGSL: ${msgs.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}` };
  const pipe = (entry, bindings) => {
    const layout = device.createBindGroupLayout({ entries: bindings.map((b) => ({ binding: b, visibility: GPUShaderStage.COMPUTE, buffer: { type: b === 0 ? "uniform" : "storage" } })) });
    return { layout, pipeline: device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module, entryPoint: entry } }), bindings };
  };
  const P_TILDE = pipe("probeTilde", [0, 1, 10]);
  const P_FACES = pipe("probeFaces", [0, 3, 4, 5, 10]);
  const P_FORCE = pipe("probeForce", [0, 4, 10]);
  const storage = (bytes) => device.createBuffer({ size: Math.max(16, bytes), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const run = (p, buffers, threads, encIn = null) => {
    const enc = encIn || device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(p.pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: p.layout, entries: p.bindings.map((b) => ({ binding: b, resource: { buffer: buffers[b] } })) }));
    pass.dispatchWorkgroups(Math.ceil(threads / 64));
    pass.end();
    if (!encIn) device.queue.submit([enc.finish()]);
  };
  const readBuf = async (buffer, offset, count) => {
    const staging = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(buffer, offset, staging, 0, count * 4);
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return out;
  };
  const sameBits = (a, b) => {
    if (!a || !b) return a === b;
    if (a.length !== b.length) return false;
    const x = new Uint8Array(a.buffer, a.byteOffset, a.byteLength), y = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
    if (x.length !== y.length) return false;
    for (let i = 0; i < x.length; i += 1) if (x[i] !== y[i]) return false;
    return true;
  };

  // ---- (c)1 the face term from identical inputs
  if (only.includes("c1")) {
    const vals = [0, 1e-6, -1e-6, 0.1, -0.1, 1, -1, 10, -10];
    const idx = Object.fromEntries(K.PARAMS.map(([n], i) => [n, i]));
    let cases = 0, bad = 0, worst = 0, hostBad = 0, hostCases = 0;
    for (const m of [0.5, 0.14, 0.1]) {
      for (const dt of [0.1, 0.05, 0.025, 0.0125, 0.00625]) {
        const tab = F.porousRateTable(m, dt);
        const params = new ArrayBuffer(K.PARAM_BYTES);
        const pf = new Float32Array(params), pu = new Uint32Array(params);
        const list = [];
        for (const n of [0, 1, 2]) for (const u0 of vals) for (const us of vals) list.push([f32(u0), f32(us), n]);
        pu[idx.N] = list.length;
        pf[idx.porousVel] = m;
        pf[idx.porousE1] = tab.e[1];
        pf[idx.porousE2] = tab.e[2];
        pf[idx.porousPhi1] = tab.phi[1];
        pf[idx.porousPhi2] = tab.phi[2];
        const e32 = [1, pf[idx.porousE1], pf[idx.porousE2]], p32 = [1, pf[idx.porousPhi1], pf[idx.porousPhi2]];
        const ubuf = device.createBuffer({ size: K.PARAM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(ubuf, 0, params);
        const inp = storage(list.length * 12), out = storage(list.length * 4);
        device.queue.writeBuffer(inp, 0, Float32Array.from(list.flat()));
        run(P_TILDE, { 0: ubuf, 1: inp, 10: out }, list.length);
        const got = await readBuf(out, 0, list.length);
        for (let i = 0; i < list.length; i += 1) {
          const [u0, us, n] = list[i];
          const e = e32[n], phi = p32[n];
          const ref = n === 0 ? us : e * u0 + phi * (us - u0);
          const bound = 2 * u * (Math.abs(e * u0) + 2 * phi * Math.abs(us - u0) + Math.abs(ref));
          const d = Math.abs(got[i] - ref);
          cases += 1;
          if (!(d <= bound)) bad += 1;
          if (bound > 0) worst = Math.max(worst, d / bound);
        }
        ubuf.destroy();
        inp.destroy();
        out.destroy();
      }
    }
    // The host's own upload: a GpuSim's float32 parameters after a step of each dt, against porousRateTable rounded once.
    {
      const nx = 6, ny = 6, nz = 6, N = nx * ny * nz;
      const grid = { nx, ny, nz, h: 0.2, origin: [0, 0, 0], axes: [0, 1, 2], cells: N };
      const fraction = new Float32Array(N * V.MATERIALS);
      const fuel = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
      const scene = { grid, fraction, solid: new Uint8Array(N), contents: { cells: [100], masses: [0] }, ignition: null, pilot: null, fuels: { contentsFuel: fuel, ignitionFuel: fuel } };
      for (const m of [0.5, 0.14, 0.1]) {
        const sim = F.createSolver(scene, { contentsFuel: fuel, ignitionFuel: fuel, porousRate: 1, porousVelocity: m, maxParticles: 0, emitAbove: 1e9 });
        const gpu = runner.createSim(sim, {});
        for (const dt of [0.1, 0.05, 0.025, 0.0125, 0.00625]) {
          gpu.step(dt);
          const tab = F.porousRateTable(m, dt);
          for (const [name, v] of [["porousE1", tab.e[1]], ["porousE2", tab.e[2]], ["porousPhi1", tab.phi[1]], ["porousPhi2", tab.phi[2]]]) {
            hostCases += 1;
            if (gpu.paramF[gpu.paramIndex[name]] !== f32(v)) hostBad += 1;
          }
        }
        await gpu.finish();
        gpu.destroy();
      }
    }
    line("(c)1 the face term from identical inputs", true, bad === 0, `${cases} cases, ${bad} beyond 2u(|e u0| + 2 phi |u* - u0| + |u~|); the largest share of the bound used ${worst.toFixed(3)}`);
    line("(c)1 the host's float32 e and phi", true, hostBad === 0, `${hostCases} values after steps of 0.1 to 0.00625 s at m 0.5, 0.14 and 0.1; ${hostBad} not porousRateTable's float64 rounded once`);
  }

  // ---- the scenes
  const box = (x0, y0, z0, x1, y1, z1) => ({ positions: Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1]), indices: Uint32Array.from([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3]), material: V.MATERIAL.STONE });
  const W = 5, D = 4, H = 2.7, t = 0.2;
  const roomWalls = [box(-t, 0, -t, W + t, H, 0), box(-t, 0, D, W + t, H, D + t), box(-t, 0, 0, 0, H, D), box(W, 0, 0, W + t, H, 1.5), box(W, 0, 2.4, W + t, H, D), box(W, 2.0, 1.5, W + t, H, 2.4)];
  const roomGeometry = { floors: [box(-t, -t, -t, W + t, 0, D + t)], roofs: [box(-t, H, -t, W + t, H + t, D + t)], walls: roomWalls, stairs: [], obstacles: [] };
  const A = FC.fuelsFor("A");
  const classA = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: true, ignitionTemperature: 300 };
  const bare = { maxParticles: 0, emitAbove: 1e9, embers: false };
  const scenes = {
    nextdoor: () => {
      const W2 = 9.2;
      const geometry = { walls: [box(-t, 0, -t, W2 + t, H, 0), box(-t, 0, D, W2 + t, H, D + t), box(-t, 0, 0, 0, H, D), box(W2, 0, 0, W2 + t, H, D), box(W, 0, 0, W + t, H, 1.5), box(W, 0, 2.4, W + t, H, D), box(W, 2.0, 1.5, W + t, H, 2.4)], floors: [box(-t, -t, -t, W2 + t, 0, D + t)], roofs: [box(-t, H, -t, W2 + t, H + t, D + t)], stairs: [], obstacles: [] };
      return R.buildScene(geometry, { fire: [7.2, 0.75, 2], maxCells: 30000, minCell: 0.35, maxCell: 0.35, contentsFuel: A.contentsFuel, ignitionFuel: A.ignitionFuel, item: A.item });
    },
    pilot: () => {
      const s = R.buildScene(roomGeometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 30000, contentsFuel: A.contentsFuel, ignitionFuel: A.ignitionFuel, item: A.item, designFire: null, fireLoad: 780e6, seed: 1 });
      s.pilot = { ...s.pilot, power: 200000, temperature: undefined, duration: 60 };
      return s;
    },
    design: () => R.buildScene(roomGeometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 30000, contentsFuel: A.contentsFuel, ignitionFuel: A.ignitionFuel, item: A.item, designFire: FC.designFireFor("A", "class"), fireLoad: 780e6, seed: 1 }),
    // tools/flamescapes-gpu-check.mjs's onestep scene (its appScene, its class A fuel).
    app: () => {
      const s = R.buildScene({ floors: [roomGeometry.floors[0]], roofs: [roomGeometry.roofs[0]], walls: roomWalls }, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 400000, contentsFuel: classA, ignitionFuel: classA });
      s.fuels = { contentsFuel: classA, ignitionFuel: classA };
      return s;
    },
  };
  const solverOf = (scene, opts) => F.createSolver(scene, { contentsFuel: scene.fuels.contentsFuel, ignitionFuel: scene.fuels.ignitionFuel, seed: 1, ...bare, ...opts });
  const cloneSim = (sim, P = {}) => {
    const c = { ...sim, P: { ...sim.P, ...P }, topo: null, random: V.rng(sim.P.seed), stats: { ...sim.stats }, parts: { ...sim.parts } };
    for (const key of Object.keys(sim)) if (ArrayBuffer.isView(sim[key])) c[key] = sim[key].slice();
    for (const key of Object.keys(sim.parts)) if (ArrayBuffer.isView(sim.parts[key])) c.parts[key] = sim.parts[key].slice();
    if (sim.wall) {
      c.wall = { ...sim.wall };
      for (const key of Object.keys(sim.wall)) if (ArrayBuffer.isView(sim.wall[key])) c.wall[key] = sim.wall[key].slice();
    }
    if (sim.zones) {
      c.zones = { ...sim.zones };
      for (const key of Object.keys(sim.zones)) if (ArrayBuffer.isView(sim.zones[key])) c.zones[key] = sim.zones[key].slice();
    }
    if (sim.burner) {
      c.burner = { ...sim.burner };
      for (const key of Object.keys(sim.burner)) if (ArrayBuffer.isView(sim.burner[key])) c.burner[key] = sim.burner[key].slice();
    }
    c.work = {};
    return c;
  };
  // The states of (c)2 and (c)3, the item on in their history.
  const stateList = [["nextdoor", 0.05, [200, 600]], ["pilot", 0.05, [300]], ["design", 0.025, [6000]], ["app", 0.1, [100, 300]]];
  const states = [];
  if (only.includes("c2") || only.includes("c3")) {
    for (const [name, dt, at] of stateList) {
      const sim = solverOf(scenes[name](), { dt, porousRate: 1 });
      let s = 0;
      for (const target of at) {
        while (s < target) {
          F.step(sim, dt);
          s += 1;
        }
        const st = cloneSim(sim);
        st.work = { u0: sim.work.u0.slice(), v0: sim.work.v0.slice(), w0: sim.work.w0.slice(), expand: Float64Array.from(sim.work.expand, (x) => f32(x)) };
        states.push({ label: `${name} at step ${target} (${(target * dt).toFixed(1)} s at ${dt} s)`, dt, sim: st });
        log(`state ${states.at(-1).label}: ${sim.grid.nx}x${sim.grid.ny}x${sim.grid.nz}`);
      }
    }
  }
  // The GPU's projection alone on an uploaded state: u* in vel (the upload), u0 in snap from 0, D in cf as written.
  const project = (gpu, { terms = false, sweeps = true, dt }) => {
    const d = gpu.dims, N = d.N, nuvw = d.nu + d.nv + d.nw;
    gpu.setParams({ dt, settle: 0 });
    gpu.writeParams();
    const enc = device.createCommandEncoder();
    enc.clearBuffer(gpu.buf.atom, K.AT_FIELDS * N * 4, gpu.gsSlots * 4);
    let pass = enc.beginComputePass();
    gpu.dispatch(pass, "topology");
    gpu.dispatch(pass, "projectZero");
    gpu.dispatch(pass, "sealedMean");
    gpu.dispatch(pass, "divergence");
    pass.end();
    let out = null;
    if (terms) {
      out = storage(nuvw * 4);
      run(P_FACES, { 0: gpu.buf.U, 3: gpu.buf.ci, 4: gpu.buf.vel, 5: gpu.buf.snap, 10: out }, nuvw, enc);
    }
    if (sweeps) {
      pass = enc.beginComputePass();
      for (let s = 0; s < gpu.sim.P.projection; s += 1) {
        gpu.dispatch(pass, "gsRed", [s * gpu.sweepStride]);
        gpu.dispatch(pass, "gsBlack", [s * gpu.sweepStride]);
      }
      gpu.dispatch(pass, "projectUpdate");
      pass.end();
    }
    device.queue.submit([enc.finish()]);
    return out;
  };
  const upload = (sim, { u0, D }) => {
    const gpu = runner.createSim(sim, {});
    const d = gpu.dims;
    const snapU = new Float32Array(d.nu + d.nv + d.nw);
    snapU.set(u0.u, 0);
    snapU.set(u0.v, d.nu);
    snapU.set(u0.w, d.nu + d.nv);
    device.queue.writeBuffer(gpu.buf.snap, 0, snapU);
    device.queue.writeBuffer(gpu.buf.cf, K.CF.D * d.N * 4, Float32Array.from(D));
    return gpu;
  };

  // ---- (c)2 the item's terms from identical inputs (judged), and the solved velocities (reported)
  if (only.includes("c2")) {
    for (const S of states) {
      const sim = S.sim, g = sim.grid, { nx, ny, nz } = g;
      const hh = f32(g.h);
      const u0 = { u: S.sim.work.u0, v: S.sim.work.v0, w: S.sim.work.w0 };
      const on = cloneSim(sim, { porousRate: 1, projection: 1000, projectionTolerance: 0, dt: S.dt });
      const gpu = upload(on, { u0, D: new Float32Array(sim.N) });
      const facesBuf = project(gpu, { terms: true, sweeps: false, dt: S.dt });
      const d = gpu.dims, nuvw = d.nu + d.nv + d.nw;
      const tildeG = await readBuf(facesBuf, 0, nuvw);
      const divG = await readBuf(gpu.buf.cf, K.CF.div * sim.N * 4, sim.N);
      const velZ = await readBuf(gpu.buf.vel, 0, nuvw);
      facesBuf.destroy();
      gpu.destroy();
      // The references: float64 from the same float32 inputs, with the host's float32 e and phi.
      const tab = F.porousRateTable(sim.P.porousVelocity, S.dt);
      const e32 = [1, f32(tab.e[1]), f32(tab.e[2])], p32 = [1, f32(tab.phi[1]), f32(tab.phi[2])];
      const at = (i, j, k) => i + nx * (j + ny * k);
      const kindAt = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz ? -1 : sim.kind[at(i, j, k)]);
      const solid = (i, j, k) => kindAt(i, j, k) === F.SOLID;
      const pn = (i, j, k) => (sim.P.porousVelocity < 1 && kindAt(i, j, k) === F.POROUS ? 1 : 0);
      const ref = new Float64Array(nuvw), bnd = new Float64Array(nuvw);
      let faces = 0, facesBad = 0, closedBad = 0, worstF = 0, plain = 0, plainExact = 0, porousFaces = 0;
      const face = (tt, us, u0v, im, jm, km, i, j, k, ground) => {
        if (ground || solid(im, jm, km) || solid(i, j, k)) {
          if (tildeG[tt] !== 0) closedBad += 1;
          return;
        }
        const n = pn(im, jm, km) + pn(i, j, k);
        const r = n === 0 ? us : e32[n] * u0v + p32[n] * (us - u0v);
        ref[tt] = r;
        bnd[tt] = 2 * u * (Math.abs(e32[n] * u0v) + 2 * p32[n] * Math.abs(us - u0v) + Math.abs(r));
        faces += 1;
        if (n > 0) porousFaces += 1;
        const dd = Math.abs(tildeG[tt] - r);
        if (!(dd <= bnd[tt])) facesBad += 1;
        if (bnd[tt] > 0) worstF = Math.max(worstF, dd / bnd[tt]);
        if (n === 0) {
          plain += 1;
          if (tildeG[tt] === r) plainExact += 1;
        }
      };
      // u* is the GPU's vel after projectZero (the CPU zeroes the same faces); u0 as uploaded.
      for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i <= nx; i += 1) {
        const tt = i + (nx + 1) * (j + ny * k);
        face(tt, velZ[tt], f32(u0.u[tt]), i - 1, j, k, i, j, k, false);
      }
      for (let k = 0; k < nz; k += 1) for (let j = 0; j <= ny; j += 1) for (let i = 0; i < nx; i += 1) {
        const tt = d.nu + i + nx * (j + (ny + 1) * k);
        face(tt, velZ[tt], f32(u0.v[tt - d.nu]), i, j - 1, k, i, j, k, j === 0);
      }
      for (let k = 0; k <= nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
        const tt = d.nu + d.nv + i + nx * (j + ny * k);
        face(tt, velZ[tt], f32(u0.w[tt - d.nu - d.nv]), i, j, k - 1, i, j, k, false);
      }
      line(`(c)2 u~ per face, ${S.label}`, true, facesBad === 0 && closedBad === 0, `${faces} open faces (${porousFaces} beside a porous cell), ${facesBad} beyond (c)1's bound, ${closedBad} closed faces not 0; the largest share of the bound used ${worstF.toFixed(3)}; of ${plain} faces beside no porous cell, ${plainExact} bit for bit u*`);
      let cells = 0, cellsBad = 0, worstC = 0;
      for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
        const c = at(i, j, k);
        if (sim.kind[c] === F.SOLID) continue;
        const fs6 = [i + 1 + (nx + 1) * (j + ny * k), i + (nx + 1) * (j + ny * k), d.nu + i + nx * (j + 1 + (ny + 1) * k), d.nu + i + nx * (j + (ny + 1) * k), d.nu + d.nv + i + nx * (j + ny * (k + 1)), d.nu + d.nv + i + nx * (j + ny * k)];
        const sg = [1, -1, 1, -1, 1, -1];
        let sum = 0, abs = 0, fb = 0;
        for (let q = 0; q < 6; q += 1) {
          sum += sg[q] * ref[fs6[q]];
          abs += Math.abs(ref[fs6[q]]);
          fb += bnd[fs6[q]];
        }
        const dv = sum / hh;
        const bound = fb / hh + (5 * u * abs) / hh + 2.5 * ulp32(dv);
        const dd = Math.abs(divG[c] - dv);
        cells += 1;
        if (!(dd <= bound)) cellsBad += 1;
        worstC = Math.max(worstC, dd / bound);
      }
      line(`(c)2 divergence of u~ per cell, ${S.label}`, true, cellsBad === 0, `${cells} open cells, ${cellsBad} beyond the six faces' bounds over h plus 5u sum|u~|/h and 2.5 ulp; the largest share of the bound used ${worstC.toFixed(3)}`);

      // Reported: the solved velocities, item on against item off, on each path (1000 sweeps, tolerance 0).
      const solved = {};
      for (const rate of [1, 0]) {
        const cpu = cloneSim(sim, { porousRate: rate, projection: 1000, projectionTolerance: 0, dt: S.dt });
        cpu.work = { u0: u0.u.slice(), v0: u0.v.slice(), w0: u0.w.slice(), expand: S.sim.work.expand.slice() };
        F.projectStage(cpu, S.dt);
        const gq = upload(cloneSim(sim, { porousRate: rate, projection: 1000, projectionTolerance: 0, dt: S.dt }), { u0, D: S.sim.work.expand });
        project(gq, { dt: S.dt });
        const vg = await readBuf(gq.buf.vel, 0, nuvw);
        gq.destroy();
        const vc = new Float32Array(nuvw);
        vc.set(cpu.u, 0);
        vc.set(cpu.v, d.nu);
        vc.set(cpu.w, d.nu + d.nv);
        solved[rate] = { vc, vg };
      }
      const diffs = (a, b) => {
        const x = new Float64Array(a.length);
        for (let q = 0; q < a.length; q += 1) x[q] = Math.abs(a[q] - b[q]);
        x.sort();
        return { max: x[x.length - 1], p99: x[Math.floor(0.99 * (x.length - 1))] };
      };
      const dC = new Float64Array(nuvw), dG = new Float64Array(nuvw);
      let dMax = 0;
      for (let q = 0; q < nuvw; q += 1) {
        dC[q] = solved[1].vc[q] - solved[0].vc[q];
        dG[q] = solved[1].vg[q] - solved[0].vg[q];
        dMax = Math.max(dMax, Math.abs(dC[q]));
      }
      const a = diffs(dG, dC), b = diffs(solved[0].vg, solved[0].vc), c2 = diffs(solved[1].vg, solved[1].vc);
      line(`(c)2 solved velocities, ${S.label}`, false, null, `the item's change on the CPU, largest ${dMax.toExponential(3)} m/s; |delta_GPU - delta_CPU| largest ${a.max.toExponential(3)}, p99 ${a.p99.toExponential(3)} m/s; the paths' item-off difference largest ${b.max.toExponential(3)}, p99 ${b.p99.toExponential(3)}; item-on difference largest ${c2.max.toExponential(3)}, p99 ${c2.p99.toExponential(3)}`);
    }
  }

  // ---- (c)3 one whole step from a shared state, each path against itself
  if (only.includes("c3")) {
    const cpuFields = (s) => ({ T: s.T, Ts: s.Ts, rho: s.rho, Y: s.Y, fuel: s.fuelMass, moisture: s.moisture, kind: s.kind, burning: s.burning, soot: s.sootDeposit, wallT: s.wall?.T ?? null, zonesPi: s.zones?.pi ?? null, zonesMass: s.zones?.mass ?? null, D: s.work.expand });
    const gpuFields = async (gpu) => {
      const f = await gpu.readFields();
      const Dg = await readBuf(gpu.buf.cf, K.CF.D * gpu.dims.N * 4, gpu.dims.N);
      return { T: f.T, Ts: f.Ts, rho: f.rho, Y: f.Y, fuel: f.fuelMass, moisture: f.moisture, kind: f.kind, burning: f.burning, soot: f.sootDeposit, wallT: f.wallT, zonesPi: f.zones?.pi ?? null, zonesMass: f.zones?.mass ?? null, D: Dg, u: f.u, v: f.v, w: f.w, p: f.p };
    };
    const keys = ["T", "Ts", "rho", "Y", "fuel", "moisture", "kind", "burning", "soot", "wallT", "zonesPi", "zonesMass", "D"];
    for (const S of states) {
      const sim = S.sim;
      const con = cloneSim(sim, { porousRate: 1 }), coff = cloneSim(sim, { porousRate: 0 });
      F.step(con, S.dt);
      F.step(coff, S.dt);
      const A1 = cpuFields(con), B1 = cpuFields(coff);
      const cpuDiff = keys.filter((k) => !sameBits(A1[k], B1[k]));
      line(`(c)3 pass 1, CPU, ${S.label}`, true, cpuDiff.length === 0, cpuDiff.length ? `differ: ${cpuDiff.join(", ")}` : `every field before the projection bit for bit the same, item on and off (${keys.join(", ")})`);
      const fields = {};
      for (const [key, rate] of [["on", 1], ["off", 0], ["off2", 0]]) {
        const gpu = runner.createSim(cloneSim(sim, { porousRate: rate }), {});
        gpu.step(S.dt);
        fields[key] = await gpuFields(gpu);
        gpu.destroy();
      }
      const gDiff = keys.filter((k) => !sameBits(fields.on[k], fields.off[k]));
      line(`(c)3 pass 1, GPU, ${S.label}`, true, gDiff.length === 0, gDiff.length ? `differ: ${gDiff.join(", ")}` : "every field before the projection bit for bit the same, item on and off");
      const rDiff = [...keys, "u", "v", "w", "p"].filter((k) => !sameBits(fields.off[k], fields.off2[k]));
      line(`(c)3 pass 2, GPU repeats, ${S.label}`, true, rDiff.length === 0, rDiff.length ? `differ: ${rDiff.join(", ")}` : "the item-off step twice from one state: every field bit for bit the same");
    }
  }

  // ---- (c)4 (a)2 and (a)3 on the GPU's projection passes
  if (only.includes("c4")) {
    for (const force of [false, true]) {
      for (const dt of [0.1, 0.05, 0.025, 0.0125]) {
        const nx = 10, ny = 10, nz = 10, h = 0.2, N = nx * ny * nz;
        const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], cells: N };
        const fraction = new Float32Array(N * V.MATERIALS), solidM = new Uint8Array(N), cells = [];
        for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
          const c = i + nx * (j + ny * k);
          if (i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1) {
            solidM[c] = 1;
            fraction[c * V.MATERIALS + V.MATERIAL.STONE] = 1;
          } else cells.push(c);
        }
        const fuel = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
        const scene = { grid, fraction, solid: solidM, contents: { cells, masses: cells.map(() => 0) }, ignition: null, pilot: null, fuels: { contentsFuel: fuel, ignitionFuel: fuel } };
        const sim = F.createSolver(scene, { contentsFuel: fuel, ignitionFuel: fuel, gravity: 0, vorticity: 0, projection: 1000, projectionTolerance: 0, porousRate: 1, seed: 1, dt, ...bare });
        const psi = (I, J) => (I >= 1 && I <= nx - 1 && J >= 1 && J <= ny - 1 ? Math.sin((Math.PI * (I - 1)) / (nx - 2)) * Math.sin((Math.PI * (J - 1)) / (ny - 2)) : 0);
        const uA = (i, j, k) => i + (nx + 1) * (j + ny * k), vA = (i, j, k) => i + nx * (j + (ny + 1) * k);
        const fu = new Float64Array(sim.u.length), fv = new Float64Array(sim.v.length);
        let big = 0;
        for (let k = 1; k < nz - 1; k += 1) {
          for (let j = 1; j < ny - 1; j += 1) for (let i = 1; i < nx; i += 1) fu[uA(i, j, k)] = (psi(i, j + 1) - psi(i, j)) / h;
          for (let j = 1; j < ny; j += 1) for (let i = 1; i < nx - 1; i += 1) fv[vA(i, j, k)] = -(psi(i + 1, j) - psi(i, j)) / h;
        }
        for (const a of [fu, fv]) for (let q = 0; q < a.length; q += 1) big = Math.max(big, Math.abs(a[q]));
        const sc = force ? 10 / big : 1 / big;
        for (const a of [fu, fv]) for (let q = 0; q < a.length; q += 1) a[q] *= sc;
        if (!force) {
          sim.u.set(fu);
          sim.v.set(fv);
        }
        const gpu = runner.createSim(sim, {});
        const d = gpu.dims, nuvw = d.nu + d.nv + d.nw;
        device.queue.writeBuffer(gpu.buf.cf, K.CF.D * N * 4, new Float32Array(N));
        const start = new Float64Array(nuvw);
        start.set(sim.u, 0);
        start.set(sim.v, d.nu);
        start.set(sim.w, d.nu + d.nv);
        const Fv = new Float64Array(nuvw);
        Fv.set(fu, 0);
        Fv.set(fv, d.nu);
        const fbuf = storage(nuvw * 4);
        device.queue.writeBuffer(fbuf, 0, Float32Array.from(Fv));
        const beta2 = (2 * Math.log(1 / sim.P.porousVelocity)) / F.POROUS_REFERENCE_STEP;
        const steps = Math.round(2 / dt);
        gpu.setParams({ dt, settle: 0 });
        gpu.writeParams();
        for (let s = 1; s <= steps; s += 1) {
          const enc = device.createCommandEncoder();
          enc.copyBufferToBuffer(gpu.buf.vel, 0, gpu.buf.snap, 0, nuvw * 4);
          if (force) run(P_FORCE, { 0: gpu.buf.U, 4: gpu.buf.vel, 10: fbuf }, nuvw, enc);
          device.queue.submit([enc.finish()]);
          project(gpu, { dt });
          const tt = s * dt;
          if ([0.5, 1, 2].some((x) => Math.abs(tt - x) < 1e-9)) {
            const vel = await readBuf(gpu.buf.vel, 0, nuvw);
            let worst = 0, refMax = 0;
            for (let q = 0; q < nuvw; q += 1) {
              const r = force ? (Fv[q] / beta2) * -Math.expm1(-beta2 * tt) : Math.exp(-beta2 * tt) * start[q];
              refMax = Math.max(refMax, Math.abs(r));
              worst = Math.max(worst, Math.abs(vel[q] - r));
            }
            const bound = (force ? 20 : 16) * s * u * refMax;
            line(`(c)4 ${force ? "(a)3 constant force" : "(a)2 free decay"} on the GPU, dt ${dt} s, t ${tt} s`, true, worst <= bound, `largest |u - u_ref| ${worst.toExponential(3)} m/s against ${bound.toExponential(3)} (${force ? 20 : 16} k 2^-24 max|u_ref|, k ${s}); max|u_ref| ${refMax.toExponential(4)}`);
          }
        }
        fbuf.destroy();
        gpu.destroy();
      }
    }
  }
  if (errors.length) line("WebGPU errors", true, false, errors.slice(0, 5).join(" | "));
  return { lines, adapter: { vendor: info.vendor, architecture: info.architecture, description: info.description } };
}

report.failures = failures;
if (JSON_OUT) fs.writeFileSync(JSON_OUT, JSON.stringify(report, null, 1));
console.log(ITEM === 1 ? `${failures} judged line(s) failed` : "item off: reported only");
process.exitCode = failures ? 1 : 0;
