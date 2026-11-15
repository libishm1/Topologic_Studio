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

report.failures = failures;
if (JSON_OUT) fs.writeFileSync(JSON_OUT, JSON.stringify(report, null, 1));
console.log(ITEM === 1 ? `${failures} judged line(s) failed` : "item off: reported only");
process.exitCode = failures ? 1 : 0;
