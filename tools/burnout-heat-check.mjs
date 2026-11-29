#!/usr/bin/env node
/**
 * The checks of physics item 18, burn-out's last heat and the flame front of
 * a solid that holds no heat (wiki/research/fire-calibration-plan-2026-11-11.md,
 * 16.33, "Checks", read with the coordinator's decisions in 16.34, the
 * corrections in 16.38 and the second attempt's two lines in 16.41;
 * src/core/flamescapes.js burnoutHeat, chemistry,
 * spawnSolidT; flamescapesGpu/kernels.js chemCell, spawnSolidT). Each judged
 * line prints PASS or FAIL with its figure, its reference and its tolerance;
 * lines reported and not judged print REPORT. No measured data enters any.
 *
 *   node tools/burnout-heat-check.mjs [--only a,b1,b2,c1,c2,c3] [--cells 0.2,0.34]
 *        [--seeds 1,2] [--steps 1500] [--json out.json] [--chrome path] [--headed]
 *
 * Cells of 0.20 and 0.34 m, fixed steps of 0.1 s, seed 1 (16.30, decision 7:
 * no burn-out's timing is read as converged). "On" is burnoutHeat 1, "off" 0.
 *
 * The isolated cell: 3 x 3 x 3 porous cells; the 26 outer hold no fuel and no
 * water, so the centre (13) has only its own gas. The centre is a first item,
 * fuel kind 1, class A of 17.5 MJ/kg (the GPU check's), area 1.08 m^2, no
 * water, its gas air at 900 K, unless said; gasA 0 and emitAbove 1e9 K unless
 * said. (i) T_s 1300 K, fuel 1e-8 to 2.93e-4 kg; (ii) T_s 2000 K, nitrogen,
 * 1e-4 kg; (iii) T_s 2000 K, O2 mass fraction 0.01, 1e-3 kg (16.38); (iv) 1e-2
 * kg at (i)'s temperatures; (v) a class B liquid, 1e-8 kg, T_s 400 K; (vi)
 * class D magnesium at (i)'s masses and temperatures; (vii) the centre of no
 * capacity, T_s 1e9 K, its gas at 1200 K with fuel vapour (Y 0.02) and O2
 * (Y 0.2), gasA as the solver has it.
 *
 * (a) One chemistry stage (chemistryStage) on (i) to (vi), on and off. 1. The
 *     gas: T_g = T_g0 + Q_b / (rho' V cp(Y')) within 2 float32 steps of T, Q_b
 *     from the tool's float64 transcription of flamescapes.js's rates and rho',
 *     Y' as stored after the stage. 2. T_s = float32(T_a) exactly, the kind
 *     gas, the fuel 0, the flag as transcribed. 3. stats.burnoutHeat = Q_b
 *     within 1e-12 relative. 4. (iv) and (vi): every field bit-identical on
 *     and off. 5. (v): T bit-identical on and off, T_s = float32(T_a) on.
 *     The same on the GPU (c1) with (c)1's tolerance for 1 and exactly for 2.
 * (b)1 (i) at the masses that set the flag, and (vii): one chemistry stage,
 *     then particleStep: six flame-front particles, each at exactly max(T,
 *     T_a) of the centre's stored T (off: reported).
 * (b)2 The GPU check's room (appScene), the solver's own burning and the app's
 *     default design fire (class A, designFireFor("A", "class")), radiation
 *     and particles on, `--steps` fixed steps, seeds 1 and 2, on: at every
 *     particle stage every gas cell's T_s = float32(T_a) (but a temperature
 *     pilot's cells while it lasts), and every flame-front particle spawned in
 *     the stage carries max(T, s(c)) of its cell (spawnSolidT); embers are off
 *     in these runs, as in the app's default. Reported on and off: particles
 *     above 1e4 K and the steps holding one.
 * (c)1 GPU against CPU, one chemistry stage from identical inputs (every
 *     isolated scene; chemistryPass): for every body (each cell's T and T_s),
 *     |D_item,GPU - D_item,CPU| <= max(1e-3 |D_item,CPU|, 8 float32 steps),
 *     D_item = X_on - X_off on each path; the burnt-out centre's T_s
 *     float32(T_a) on both. 16.41: the kind and the flag equal on both paths;
 *     where the centre burns out, its fuel equal on both; in every scene, the
 *     centre's fuel item difference (on minus off) equal on both paths, bit
 *     for bit. Reported: the paths' fuel difference, on and off, and the first
 *     attempt's clause (kind, fuel and flag equal), not judged.
 * (c)2 One full step from one shared state, on each path, on and off: the bare
 *     room before step 427; with radiation and particles on, before each of
 *     the first six burn-out steps; the design fire before the first particle
 *     stage at which a cell of no capacity burns. Judged by (c)1's rule: the
 *     burnt-out cells' T. 16.41: with the item on, each burnt-out cell's T_s
 *     equals float32(T_a) on both paths, exactly; reported: their T_s item
 *     difference on each path, the off paths' T_s, and the first attempt's
 *     T_s line by (c)1's rule (16.38), not judged. Then one more step, on: every
 *     flame-front particle alive carries a value its source gives (a cell's
 *     T, or the T_s of a non-gas cell that holds heat, or T_a, at the stage;
 *     or a temperature it already had), so the particles of a burnt-out cell
 *     or a cell of no capacity carry that cell's stored T. Reported: the other
 *     bodies' item differences, beside the float64 model's difference between
 *     the two paths' orders of `conduct` (16.38: item 17's subject), and the
 *     particles above 1e4 K.
 * (c)3 tools/flamescapes-gpu-check.mjs phases agreement and onestep, on and on
 *     a copy whose DEFAULTS set burnoutHeat 1: at every checkpoint the GPU's
 *     largest and 99th percentile |dT| from the CPU, and onestep's largest
 *     |dT_s| (non-gas cells), at most twice the larger of the same off and the
 *     CPU's one-ulp twin's on (the twin keeps no T_s, so T_s is held to off).
 *
 * (d), (e) and (f) run apart: tools/flamescapes-fingerprint.mjs, the unit
 * suite, tools/flamescapes-gpu-check.mjs, tools/calibration/heat-closure.mjs,
 * tools/calibration/validation-suite.mjs and tools/backend-bench.mjs.
 */
import http from "node:http";
import { cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { spawnSync } from "node:child_process";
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
const R = await imp("flamescapesRun.js");
const FC = await imp("fireClasses.js");
if (!("burnoutHeat" in F.DEFAULTS) || typeof F.chemistryStage !== "function") throw new Error("this solver has no item 18 (burnoutHeat, chemistryStage)");

const ONLY = new Set(flag("--only", "a,b1,c1,c2").split(","));
const CELLS = flag("--cells", "0.2,0.34").split(",").map(Number);
const SEEDS = flag("--seeds", "1,2").split(",").map(Number);
const STEPS = Number(flag("--steps", 1500));
const DT = 0.1;
const TA = F.DEFAULTS.ambient;
const TA32 = Math.fround(TA);
const CLASS_A = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: true, ignitionTemperature: 300 };
const FUEL_B = FC.fuelsFor("B").ignitionFuel;
const FUEL_D = FC.fuelsFor("D").ignitionFuel;
const CENTRE = 13;

const verdicts = {};
const lines = [];
const report = { tool: "tools/burnout-heat-check.mjs", plan: "wiki/research/fire-calibration-plan-2026-11-11.md 16.33, 16.34, 16.38, 16.41", dt: DT, seed: 1, cells: CELLS, ambient: TA, checks: {} };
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
const ex = (x) => (Number.isFinite(x) ? x.toExponential(4) : String(x));
/** One float32 step at x: the spacing of float32 values at |x|. */
function ulp(x) {
  const a = Math.abs(Math.fround(x));
  if (a === 0) return 2 ** -149;
  return 2 ** (Math.floor(Math.log2(a)) - 23);
}

// ------------------------------------------------------------ the isolated cell (also run in the page)

/** 3 x 3 x 3 porous cells; the centre a first item of spec.mass kg (null: of no capacity). Self-contained: sent to the page as text. */
function isolated(F, V, spec) {
  const n = 3, N = 27, centre = 13, h = spec.h, M = V.MATERIALS;
  const grid = { nx: n, ny: n, nz: n, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const outer = [];
  for (let c = 0; c < N; c += 1) if (c !== centre) outer.push(c);
  const noCapacity = spec.mass == null;
  const contents = noCapacity ? { cells: [...outer, centre], masses: new Array(N).fill(0) } : { cells: outer, masses: outer.map(() => 0) };
  const scene = { grid, fraction: new Float32Array(N * M), solid: new Uint8Array(N), contents, ignition: noCapacity ? null : { cell: centre, mass: spec.mass, area: 1.08 }, pilot: null, fuels: { contentsFuel: spec.contentsFuel, ignitionFuel: spec.ignitionFuel } };
  const options = { contentsFuel: spec.contentsFuel, ignitionFuel: spec.ignitionFuel, dt: 0.1, seed: 1, emitAbove: 1e9, burnoutHeat: spec.on, ...(spec.gasA === undefined ? {} : { gasA: spec.gasA }) };
  const sim = F.createSolver(scene, options);
  sim.moisture.fill(0);
  for (let c = 0; c < N; c += 1) {
    const Y = c === centre ? spec.Y : spec.Yout ?? spec.Y;
    sim.T[c] = c === centre ? spec.Tg : spec.ToutG ?? spec.Tg;
    for (let s = 0; s < 6; s += 1) sim.Y[c * 6 + s] = Y[s];
    sim.rho[c] = F.gasDensity(sim.T[c], sim.Y, c * 6);
  }
  sim.Ts[centre] = spec.Ts;
  return sim;
}

/** flamescapes.js chemistry's rates for porous cell c (its own gas), 1680 to 1752, in float64 as the code computes them. */
function transcribe(sim, c) {
  const P = sim.P, st = sim.stoich[sim.fuelKind[c]];
  const yO = sim.Y[c * 6 + 1];
  const o2 = yO * (sim.rho[c] * sim.V);
  const f = sim.fuelMass[c];
  const skin = Math.min(f, P.skinDensity * sim.area[c]);
  const ko = F.arrhenius(P.oxidationA, P.oxidationE, sim.Ts[c]) * (yO / F.Y_O2_AIR);
  let dOx = skin * (1 - F.survives(ko, DT));
  dOx = Math.min(dOx, o2 / st.o2);
  const starved = 1 - Math.min(1, yO / F.Y_O2_AIR);
  const kp = F.arrhenius(P.pyrolysisA, P.pyrolysisE, sim.Ts[c]) * (0.25 + 0.75 * starved);
  const dPy = Math.max(0, skin - dOx) * (1 - F.survives(kp, DT));
  let left = f;
  if (dOx > 0) left = Math.fround(left - dOx);
  if (dPy > 0) left = Math.fround(left - dPy);
  const burnout = sim.kind[c] === F.POROUS && sim.inertC[c] === 0 && !(st.ash > 0 && dOx > 0) && left <= 1e-7;
  const heat = dOx * st.heat;
  let Qb = 0;
  if (dOx > 0) Qb += heat;
  if (dPy > 0) Qb -= dPy * P.pyrolysisHeat;
  return { dOx, dPy, left, burnout, Qb, flag: dOx > 0 && heat >= P.burningFlux * sim.area[c] * DT };
}

const AIR = [0, 0.232, 0, 0, 0, 0];
const N2 = [0, 0, 0, 0, 0, 0];
function isolatedCases(h) {
  const A = { contentsFuel: CLASS_A, ignitionFuel: CLASS_A };
  const cases = [];
  for (const m of [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 2.93e-4]) cases.push({ id: `(i) ${m} kg`, kind: "i", spec: { h, ...A, mass: m, Ts: 1300, Tg: 900, Y: AIR, gasA: 0 } });
  cases.push({ id: "(ii) 1e-4 kg", kind: "ii", spec: { h, ...A, mass: 1e-4, Ts: 2000, Tg: 900, Y: N2, gasA: 0 } });
  cases.push({ id: "(iii) 1e-3 kg", kind: "iii", spec: { h, ...A, mass: 1e-3, Ts: 2000, Tg: 900, Y: [0, 0.01, 0, 0, 0, 0], gasA: 0 } });
  cases.push({ id: "(iv) 1e-2 kg", kind: "iv", spec: { h, ...A, mass: 1e-2, Ts: 1300, Tg: 900, Y: AIR, gasA: 0 } });
  cases.push({ id: "(v) class B 1e-8 kg", kind: "v", spec: { h, contentsFuel: CLASS_A, ignitionFuel: FUEL_B, mass: 1e-8, Ts: 400, Tg: 900, Y: AIR, gasA: 0 } });
  for (const m of [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 2.93e-4]) cases.push({ id: `(vi) Mg ${m} kg`, kind: "vi", spec: { h, contentsFuel: CLASS_A, ignitionFuel: FUEL_D, mass: m, Ts: 1300, Tg: 900, Y: AIR, gasA: 0 } });
  cases.push({ id: "(vii) no capacity", kind: "vii", spec: { h, ...A, mass: null, Ts: 1e9, Tg: 1200, Y: [0.02, 0.2, 0, 0, 0, 0], Yout: AIR, ToutG: 900 } });
  return cases;
}
const FIELDS = ["T", "Ts", "rho", "Y", "fuelMass", "moisture", "kind", "burning", "inertC", "solidLoss", "u", "v", "w", "p"];
function sameFields(a, b) {
  const diff = [];
  for (const k of FIELDS) {
    const x = a[k], y = b[k];
    if (!x && !y) continue;
    if (!x || !y || x.length !== y.length) { diff.push(k); continue; }
    for (let q = 0; q < x.length; q += 1) if (!Object.is(x[q], y[q])) { diff.push(k); break; }
  }
  return diff;
}

// ------------------------------------------------------------ (a) the cell's balance at burn-out, CPU

function checkA() {
  console.log("\n(a) The cell's balance at burn-out, CPU (one chemistry stage)");
  const rows = [];
  for (const h of CELLS) {
    for (const cs of isolatedCases(h)) {
      if (cs.kind === "vii") continue;
      const on = isolated(F, V, { ...cs.spec, on: 1 });
      const off = isolated(F, V, { ...cs.spec, on: 0 });
      const tr = transcribe(on, CENTRE);
      const T0 = on.T[CENTRE], Ts0 = on.Ts[CENTRE];
      F.chemistryStage(on, DT);
      F.chemistryStage(off, DT);
      const c = CENTRE;
      const row = { h, id: cs.id, kind: cs.kind, transcribed: { dOx: tr.dOx, dPy: tr.dPy, left: tr.left, burnout: tr.burnout, Qb: tr.Qb, flag: tr.flag }, on: { T: on.T[c], Ts: on.Ts[c], kind: on.kind[c], fuel: on.fuelMass[c], burning: on.burning[c], burnoutHeat: on.stats.burnoutHeat, burnouts: on.stats.burnouts }, off: { T: off.T[c], Ts: off.Ts[c], kind: off.kind[c], fuel: off.fuelMass[c] } };
      rows.push(row);
      if (cs.kind === "i" || cs.kind === "ii" || cs.kind === "iii") {
        if (!tr.burnout) {
          verdict("a", false, `${h} m ${cs.id}: the transcription says the call does not burn the cell out (left ${ex(tr.left)} kg); the case is not as 16.33 fixes it`);
          continue;
        }
        const Cg = on.rho[c] * on.V * F.mixtureCp(on.Y, c * 6);
        const ref = T0 + tr.Qb / Cg;
        const d = Math.abs(on.T[c] - ref), tol = 2 * ulp(ref);
        verdict("a", d <= tol, `1. ${h} m ${cs.id}: T_g ${on.T[c].toFixed(6)} K against T_g0 + Q_b/C_g' = ${ref.toFixed(6)} K (Q_b ${tr.Qb.toFixed(6)} J, C_g' ${Cg.toFixed(6)} J/K): ${ex(d)} K, within 2 float32 steps (${ex(tol)} K)`);
        const ok2 = Object.is(on.Ts[c], TA32) && on.kind[c] === 0 && on.fuelMass[c] === 0 && on.burning[c] === (tr.flag ? 1 : 0);
        verdict("a", ok2, `2. ${h} m ${cs.id}: T_s ${on.Ts[c]} (float32 T_a ${TA32}), kind ${on.kind[c]}, fuel ${on.fuelMass[c]}, flag ${on.burning[c]} (transcribed ${tr.flag ? 1 : 0})`);
        const rel = Math.abs(on.stats.burnoutHeat - tr.Qb) / Math.abs(tr.Qb);
        verdict("a", rel <= 1e-12, `3. ${h} m ${cs.id}: stats.burnoutHeat ${on.stats.burnoutHeat} J against Q_b ${tr.Qb} J: ${ex(rel)} relative, within 1e-12; burnouts ${on.stats.burnouts}`);
        reported("a", `${h} m ${cs.id}, off: T_g ${off.T[c].toFixed(6)} K (unchanged from ${T0.toFixed(6)}: ${off.T[c] === T0}), T_s ${ex(Ts0)} -> ${ex(off.Ts[c])} K, kind ${off.kind[c]}; Q_b in no field`);
      } else if (cs.kind === "iv" || cs.kind === "vi") {
        const diff = sameFields(on, off);
        verdict("a", diff.length === 0 && on.kind[c] !== 0, `4. ${h} m ${cs.id}: every field bit-identical on and off${diff.length ? ` (differ: ${diff.join(", ")})` : ""}; the centre stays ${on.kind[c] === 1 ? "porous" : "gas"} (fuel ${ex(on.fuelMass[c])} kg, transcription burn-out ${tr.burnout})`);
      } else if (cs.kind === "v") {
        let sameT = true;
        for (let q = 0; q < on.N; q += 1) if (!Object.is(on.T[q], off.T[q])) sameT = false;
        verdict("a", sameT && Object.is(on.Ts[c], TA32) && on.kind[c] === 0, `5. ${h} m ${cs.id}: T bit-identical on and off: ${sameT}; on, T_s ${on.Ts[c]} (float32 T_a), kind ${on.kind[c]}; off, T_s ${off.Ts[c]} K, kind ${off.kind[c]}`);
      }
    }
  }
  report.checks.a = rows;
}

// ------------------------------------------------------------ (b)1 the flame front of the isolated cell, CPU

function checkB1() {
  console.log("\n(b)1 The isolated cell's next particle stage, CPU (one chemistry stage, then particleStep)");
  const rows = [];
  for (const h of CELLS) {
    for (const cs of isolatedCases(h)) {
      if (cs.kind !== "i" && cs.kind !== "vii") continue;
      const probe = isolated(F, V, { ...cs.spec, on: 1 });
      if (cs.kind === "i" && !transcribe(probe, CENTRE).flag) continue;
      const out = {};
      for (const on of [1, 0]) {
        const sim = isolated(F, V, { ...cs.spec, on });
        F.chemistryStage(sim, DT);
        const T = sim.T[CENTRE], Ts = sim.Ts[CENTRE], burning = sim.burning[CENTRE];
        F.particleStep(sim, DT);
        const temps = Array.from(sim.parts.T.subarray(0, sim.parts.n)).filter((_, q) => sim.parts.kind[q] === 0);
        out[on ? "on" : "off"] = { T, Ts, burning, n: temps.length, temps };
      }
      const want = Math.fround(Math.max(out.on.T, TA32));
      const ok = out.on.n === 6 && out.on.temps.every((t) => Object.is(t, want));
      verdict("b1", ok, `${h} m ${cs.id}: ${out.on.n} flame-front particles, at ${[...new Set(out.on.temps)].join(", ")} K; the centre's stored T ${out.on.T} K, so max(T, T_a) = ${want} K`);
      reported("b1", `${h} m ${cs.id}, off: ${out.off.n} particles at ${[...new Set(out.off.temps)].map(ex).join(", ")} K (the centre's T_s ${ex(out.off.Ts)} K, T ${out.off.T} K)`);
      rows.push({ h, id: cs.id, ...out });
    }
  }
  report.checks.b1 = rows;
}

// ------------------------------------------------------------ the app's room (the GPU check's appScene)

function roomMeshes(Vm) {
  const box = (x0, y0, z0, x1, y1, z1, material) => ({ positions: Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1]), indices: Uint32Array.from([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3]), material });
  const S = Vm.MATERIAL.STONE, W = 5, D = 4, H = 2.7, t = 0.2;
  const m = [box(-t, -t, -t, W + t, 0, D + t, S), box(-t, H, -t, W + t, H + t, D + t, S), box(-t, 0, -t, W + t, H, 0, S), box(-t, 0, D, W + t, H, D + t, S), box(-t, 0, 0, 0, H, D, S), box(W, 0, 0, W + t, H, 1.5, S), box(W, 0, 2.4, W + t, H, D, S), box(W, 2.0, 1.5, W + t, H, 2.4, S)];
  return { floors: [m[0]], roofs: [m[1]], walls: m.slice(2) };
}

// ------------------------------------------------------------ (b)2 the app's runs, CPU

/** flamescapes.js step, stage by stage (STAGES), calling before(name) ahead of each stage: (b)2 reads the state the particle stage reads, after the pilot and the burner. */
function stepStages(sim, dt, before) {
  if (sim.P.pressureZones > 0 && sim.zones === undefined) F.zoneState(sim);
  for (const [name, fn] of F.STAGES) {
    before?.(name);
    fn(sim, dt);
  }
  let maxT = sim.P.ambient;
  for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== F.SOLID && sim.T[c] > maxT) maxT = sim.T[c];
  sim.stats.maxT = maxT;
  sim.time += dt;
  sim.steps += 1;
  return sim;
}

function checkB2() {
  console.log(`\n(b)2 The app's runs, CPU, ${STEPS} fixed steps of ${DT} s, radiation and particles on, embers off`);
  const rows = [];
  // The tool's stage-by-stage step must be flamescapes.js's step: 150 steps of the room, item on, both ways, every field.
  {
    const mk = () => F.createSolver(R.buildScene(roomMeshes(V), { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 400000, contentsFuel: CLASS_A, ignitionFuel: CLASS_A, ventilation: null, seed: SEEDS[0] }), { contentsFuel: CLASS_A, ignitionFuel: CLASS_A, dt: DT, burnoutHeat: 1 });
    const a = mk(), b = mk();
    for (let s = 0; s < 150; s += 1) {
      F.step(a, DT);
      stepStages(b, DT);
    }
    const diff = sameFields(a, b);
    reported("b2", `the tool's stage-by-stage step against flamescapes.js step, 150 steps: ${diff.length ? `differ in ${diff.join(", ")}` : "bit-identical in every field"}`);
    if (diff.length) throw new Error("(b)2: the tool's stepping departs from flamescapes.js step");
  }
  for (const seed of SEEDS) {
    for (const scene of ["solver", "design"]) {
      for (const on of [1, 0]) {
        const sc = R.buildScene(roomMeshes(V), { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 400000, contentsFuel: CLASS_A, ignitionFuel: CLASS_A, ventilation: null, seed, ...(scene === "design" ? { designFire: FC.designFireFor("A", "class") } : {}) });
        const sim = F.createSolver(sc, { contentsFuel: CLASS_A, ignitionFuel: CLASS_A, dt: DT, burnoutHeat: on });
        const pilotCells = new Set(sim.pilot?.temperature ? sim.pilot.cells : []);
        let gasBad = 0, gasBadFirst = null, spawnBad = 0, spawnBadFirst = null, spawned = 0, hotSteps = 0, hotMax = 0, hotSpawned = 0;
        for (let s = 1; s <= STEPS; s += 1) {
          let expect = null;
          stepStages(sim, DT, (name) => {
            if (name === "particles") {
              // The state the particle stage reads: after the pilot (and the burner).
              const pilotOn = sim.pilot && sim.time < sim.pilot.duration;
              if (on) {
                for (let c = 0; c < sim.N; c += 1) {
                  if (sim.kind[c] !== 0 || (pilotOn && pilotCells.has(c))) continue;
                  if (!Object.is(sim.Ts[c], TA32)) { gasBad += 1; gasBadFirst ??= { step: s, c, Ts: sim.Ts[c] }; }
                }
              }
              expect = new Set();
              for (let c = 0; c < sim.N; c += 1) {
                if (!sim.burning[c]) continue;
                const sc2 = on ? (sim.kind[c] !== 0 && F.solidCapacity(sim, c) > 0 ? sim.Ts[c] : TA32) : sim.Ts[c];
                expect.add(Math.fround(Math.max(sim.T[c], sc2)));
              }
            } else if (name === "radiation") {
              // Just after the particle stage: the particles it spawned (age dt), and every flame-front particle's temperature.
              const pr = sim.parts;
              let hot = false;
              for (let q = 0; q < pr.n; q += 1) {
                if (pr.kind[q] !== 0) continue;
                const fresh = pr.age[q] < 1.5 * DT;
                if (pr.T[q] > 1e4) {
                  hot = true;
                  hotMax = Math.max(hotMax, pr.T[q]);
                  if (fresh) hotSpawned += 1;
                }
                if (!fresh) continue;
                spawned += 1;
                if (!expect.has(pr.T[q])) { spawnBad += 1; spawnBadFirst ??= { step: s, T: pr.T[q] }; }
              }
              if (hot) hotSteps += 1;
            }
          });
        }
        const row = { seed, scene, on, gasBad, gasBadFirst, spawned, spawnBad, spawnBadFirst, hotSteps, hotSpawned, hotMax, burnouts: sim.stats.burnouts ?? null, burnoutHeat: sim.stats.burnoutHeat ?? null, released: sim.stats.released };
        rows.push(row);
        if (on) {
          verdict("b2", gasBad === 0, `seed ${seed}, ${scene}: every gas cell's T_s = float32(T_a) at every particle stage of ${STEPS} (${gasBad} found otherwise${gasBadFirst ? `, first ${JSON.stringify(gasBadFirst)}` : ""}); ${row.burnouts} cells turned gas, ${(row.burnoutHeat ?? 0).toFixed(2)} J to their gas`);
          verdict("b2", spawnBad === 0, `seed ${seed}, ${scene}: every flame-front particle spawned (${spawned}, read just after the particle stage) carries max(T, s(c)) of a burning cell at its stage (${spawnBad} otherwise${spawnBadFirst ? `, first ${JSON.stringify(spawnBadFirst)}` : ""})`);
        }
        reported("b2", `seed ${seed}, ${scene}, ${on ? "on" : "off"}: steps holding a particle above 1e4 K ${hotSteps}, fresh ones ${hotSpawned}, hottest ${ex(hotMax)} K; released ${(row.released / 1e6).toFixed(3)} MJ`);
      }
    }
  }
  report.checks.b2 = rows;
}

// ------------------------------------------------------------ the float64 model of conduct's two orders (16.38's report)

/** conduct's exchanges in the CPU's order or the GPU's (item 17's models, 16.26), float64; returns the bodies' temperatures. */
function conductModel(sim, order) {
  const { nx, ny, nz, h } = sim.grid, N = sim.N, P = sim.P, A = h * h;
  const coords = (c) => [c % nx, Math.floor(c / nx) % ny, Math.floor(c / (nx * ny))];
  const inGrid = (i, j, k) => i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz;
  const wallAt = (c) => sim.wall && sim.wall.index[c] >= 0;
  const Cb = new Float64Array(2 * N), Tb = new Float64Array(2 * N);
  for (let c = 0; c < N; c += 1) {
    Cb[2 * c] = sim.kind[c] !== 0 ? F.solidCapacity(sim, c) : 0;
    Cb[2 * c + 1] = sim.kind[c] !== 2 ? sim.rho[c] * F.mixtureCp(sim.Y, c * 6) * sim.V : 0;
    Tb[2 * c] = sim.Ts[c];
    Tb[2 * c + 1] = sim.T[c];
  }
  const ex2 = [];
  const ok = (c) => sim.kind[c] !== 0 && !wallAt(c) && Cb[2 * c] > 0;
  const own = (c) => { if (sim.kind[c] === 1 && Cb[2 * c] > 0) ex2.push([2 * c, 2 * c + 1, P.convection * Math.max(sim.area[c], A)]); };
  const face = (c, n) => {
    if (wallAt(n)) return;
    if (sim.kind[n] === 0) ex2.push([2 * c, 2 * n + 1, (sim.kind[c] === 2 ? P.wallConvection : P.convection) * A]);
    else if (Cb[2 * n] > 0) ex2.push([2 * c, 2 * n, (0.5 * (Math.max(sim.inertK[c], 0.1) + Math.max(sim.inertK[n], 0.1)) * A) / h]);
  };
  if (order === "cpu") {
    for (let c = 0; c < N; c += 1) {
      if (!ok(c)) continue;
      own(c);
      const [i, j, k] = coords(c);
      for (const [a, b, d] of [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]) {
        if (!inGrid(i + a, j + b, k + d)) continue;
        const n = i + a + nx * (j + b + ny * (k + d));
        if (sim.kind[n] === 0 || n > c) face(c, n);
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
      if (sim.kind[c - stride[axis]] === 0) face(c, c - stride[axis]);
    }
  }
  for (const e of ex2) {
    const q = F.exchange(Tb[e[0]], Tb[e[1]], Cb[e[0]], Cb[e[1]], e[2], DT);
    Tb[e[0]] -= q / Cb[e[0]];
    Tb[e[1]] += q / Cb[e[1]];
  }
  return Tb;
}

const cloneSim = (sim, on) => {
  const c = { ...sim, P: { ...sim.P, burnoutHeat: on }, topo: null, random: V.rng(sim.P.seed), stats: { ...sim.stats }, parts: { ...sim.parts } };
  for (const key of Object.keys(sim)) if (ArrayBuffer.isView(sim[key])) c[key] = sim[key].slice();
  for (const key of Object.keys(sim.parts)) if (ArrayBuffer.isView(sim.parts[key])) c.parts[key] = sim.parts[key].slice();
  if (sim.wall) { c.wall = { ...sim.wall }; for (const key of Object.keys(sim.wall)) if (ArrayBuffer.isView(sim.wall[key])) c.wall[key] = sim.wall[key].slice(); }
  if (sim.zones) { c.zones = { ...sim.zones }; for (const key of Object.keys(sim.zones)) if (ArrayBuffer.isView(sim.zones[key])) c.zones[key] = sim.zones[key].slice(); }
  c.work = {};
  if (on && !("burnoutHeat" in c.stats)) Object.assign(c.stats, { burnoutHeat: 0, burnouts: 0 });
  return c;
};

/**
 * The app's states for (c)2, found on the CPU with the item off: before the bare room's first burn-out step; with
 * radiation and particles on, before each of the first six burn-out steps; the design fire before the first particle
 * stage at which a cell of no capacity burns. Returns [{ id, sim (the state), cells (the burnt-out cells or the cells
 * of no capacity) }]. Self-contained but for cloneSim's shape: run in Node for the model, and in the page (as text).
 */
function appStates(F, V, R, FC, roomMeshes, CLASS_A, clone) {
  const out = [];
  const make = (designFire, options) => {
    const sc = R.buildScene(roomMeshes(V), { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 400000, contentsFuel: CLASS_A, ignitionFuel: CLASS_A, ventilation: null, seed: 1, ...(designFire ? { designFire } : {}) });
    return F.createSolver(sc, { contentsFuel: CLASS_A, ignitionFuel: CLASS_A, dt: 0.1, ...options });
  };
  const burnouts = (id, sim, want, maxSteps) => {
    let found = 0;
    for (let s = 0; s < maxSteps && found < want; s += 1) {
      const before = clone(sim, 0);
      const kinds = sim.kind.slice();
      F.step(sim, 0.1);
      if (sim.kindVersion !== before.kindVersion) {
        const cells = [];
        for (let c = 0; c < sim.N; c += 1) if (kinds[c] !== 0 && sim.kind[c] === 0) cells.push(c);
        out.push({ id: `${id}, before step ${s + 1}`, sim: before, cells });
        found += 1;
      }
    }
  };
  burnouts("bare room", make(null, { emitAbove: 1e9, maxParticles: 0 }), 1, 1500);
  burnouts("radiation and particles on", make(null, {}), 6, 2000);
  const design = make(FC.designFireFor("A", "class"), {});
  for (let s = 0; s < 4000; s += 1) {
    const cells = [];
    for (let c = 0; c < design.N; c += 1) if (design.burning[c] && design.kind[c] !== 0 && !(F.solidCapacity(design, c) > 0)) cells.push(c);
    if (cells.length) { out.push({ id: `design fire, before step ${s + 1} (a cell of no capacity burning)`, sim: clone(design, 0), cells, noCapacity: true }); break; }
    F.step(design, 0.1);
  }
  return out;
}

// ------------------------------------------------------------ the page (GPU)

/** Runs in the page: (c)1 and (c)2's GPU sides, with the CPU sides computed in the same page from the same states. */
async function gpuSuite({ base, builder, statesSrc, roomSrc, cloneSrc, cases, doC1, doC2, CLASS_A }) {
  const F = await import(base + "flamescapes.js");
  const V = await import(base + "voxelize.js");
  const R = await import(base + "flamescapesRun.js");
  const FC = await import(base + "fireClasses.js");
  const G = await import(base + "flamescapesGpu.js");
  const isolated = new Function(`return ${builder}`)();
  const appStates = new Function(`return ${statesSrc}`)();
  const roomMeshes = new Function(`return ${roomSrc}`)();
  const cloneSim = new Function("V", `return ${cloneSrc}`)(V);
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) return { error: "No WebGPU adapter in this browser." };
  const runner = await G.createGpuRunner(adapter);
  if (!runner) return { error: "createGpuRunner returned null" };
  const info = adapter.info || {};
  const out = { adapter: `${info.vendor} ${info.architecture} ${info.description || ""}`.trim(), c1: [], c2: [] };
  const pick = (s) => ({ T: Array.from(s.T), Ts: Array.from(s.Ts), kind: Array.from(s.kind), fuel: Array.from(s.fuelMass), burning: Array.from(s.burning), rho: Array.from(s.rho), Y: Array.from(s.Y) });
  if (doC1) {
    for (const cs of cases) {
      const r = { id: cs.id, h: cs.spec.h, kind: cs.kind };
      for (const on of [1, 0]) {
        const cpu = isolated(F, V, { ...cs.spec, on });
        const gsim = isolated(F, V, { ...cs.spec, on });
        const gpu = runner.createSim(gsim, {});
        const g = await gpu.chemistryPass({ dt: 0.1 });
        gpu.destroy();
        F.chemistryStage(cpu, 0.1);
        r[on ? "on" : "off"] = { cpu: pick(cpu), gpu: pick(g) };
      }
      out.c1.push(r);
    }
  }
  if (doC2) {
    const states = appStates(F, V, R, FC, roomMeshes, CLASS_A, cloneSim);
    const capOf = (sim, fuel, moist, c) => sim.inertC[c] + Math.min(fuel[c], sim.P.skinDensity * sim.area[c]) * (sim.fuels[sim.fuelKind[c]].heatCapacity ?? sim.P.fuelHeatCapacity) + moist[c] * 4186;
    const ta32 = Math.fround(F.DEFAULTS.ambient);
    // The values a flame-front particle may carry after a step from a state: a cell's T, a non-gas cell's T_s where it holds heat, T_a, or what a particle already carried.
    const sources = (sim, fields, prev) => {
      const S = new Set(prev);
      S.add(ta32);
      for (let c = 0; c < sim.N; c += 1) {
        if (fields.kind[c] !== 2) S.add(fields.T[c]);
        if (fields.kind[c] !== 0 && capOf(sim, fields.fuelMass, fields.moisture, c) > 0) S.add(fields.Ts[c]);
      }
      return S;
    };
    const flameTemps = (temps, kinds) => { const t = []; for (let q = 0; q < kinds.length; q += 1) if (kinds[q] === 0) t.push(temps[q]); return t; };
    for (const st of states) {
      // With a burner (the design fire) the pilot stage changes its cells' T before the particle stage, which no host can read on the GPU:
      // there the sources are not known exactly, and the judged part is that no particle carries the cells' T_s.
      const r = { id: st.id, cells: st.cells, noCapacity: !!st.noCapacity, steps: st.sim.steps, burner: !!st.sim.burner };
      const particles = st.sim.P.maxParticles > 0;
      const cpuState = { 1: cloneSim(st.sim, 1), 0: cloneSim(st.sim, 0) };
      for (const on of [1, 0]) {
        const cpu = cloneSim(cpuState[on], on);
        const gpu = runner.createSim(cpuState[on], { snapMax: particles ? 20000 : 0 });
        const prevCpu = flameTemps(Array.from(cpu.parts.T.subarray(0, cpu.parts.n)), Array.from(cpu.parts.kind.subarray(0, cpu.parts.n)));
        const S0 = sources(cpu, { T: cpu.T, Ts: cpu.Ts, kind: cpu.kind, fuelMass: cpu.fuelMass, moisture: cpu.moisture }, prevCpu);
        F.step(cpu, 0.1);
        gpu.step(0.1);
        const fr1 = await gpu.readFrame({ particles });
        const g1 = await gpu.readFields();
        const res = { cpu: pick(cpu), gpu: pick(g1) };
        if (particles) {
          const c1t = flameTemps(Array.from(cpu.parts.T.subarray(0, cpu.parts.n)), Array.from(cpu.parts.kind.subarray(0, cpu.parts.n)));
          const g1t = flameTemps(Array.from(fr1.particles.temps), Array.from(fr1.particles.kinds));
          // Step 1's particle stage read the shared state: S0 on both paths.
          res.step1 = { cpuOutside: c1t.filter((t) => !S0.has(t)).length, gpuOutside: g1t.filter((t) => !S0.has(t)).length, cpuHot: c1t.filter((t) => t > 1e4).length, gpuHot: g1t.filter((t) => t > 1e4).length, n: [c1t.length, g1t.length], atTs: st.cells.map((c) => ({ c, Ts: st.sim.Ts[c], T: st.sim.T[c], cpu: st.sim.Ts[c] !== st.sim.T[c] ? c1t.filter((t) => t === st.sim.Ts[c]).length : null, gpu: st.sim.Ts[c] !== st.sim.T[c] ? g1t.filter((t) => t === st.sim.Ts[c]).length : null, cpuAtT: c1t.filter((t) => t === st.sim.T[c]).length, gpuAtT: g1t.filter((t) => t === st.sim.T[c]).length })) };
          // One more step: the sources are each path's own state after step 1.
          const Sc = sources(cpu, { T: cpu.T, Ts: cpu.Ts, kind: cpu.kind, fuelMass: cpu.fuelMass, moisture: cpu.moisture }, c1t);
          const Sg = sources(cpu, { T: g1.T, Ts: g1.Ts, kind: g1.kind, fuelMass: g1.fuelMass, moisture: g1.moisture }, g1t);
          const cellT = st.cells.map((c) => ({ c, cpu: cpu.T[c], gpu: g1.T[c], cpuTs: cpu.Ts[c], gpuTs: g1.Ts[c] }));
          F.step(cpu, 0.1);
          gpu.step(0.1);
          const fr2 = await gpu.readFrame({ particles: true });
          const c2t = flameTemps(Array.from(cpu.parts.T.subarray(0, cpu.parts.n)), Array.from(cpu.parts.kind.subarray(0, cpu.parts.n)));
          const g2t = flameTemps(Array.from(fr2.particles.temps), Array.from(fr2.particles.kinds));
          res.step2 = { cpuOutside: c2t.filter((t) => !Sc.has(t)).length, gpuOutside: g2t.filter((t) => !Sg.has(t)).length, cpuHot: c2t.filter((t) => t > 1e4).length, gpuHot: g2t.filter((t) => t > 1e4).length, n: [c2t.length, g2t.length], atCellT: cellT.map((x) => ({ c: x.c, cpu: c2t.filter((t) => t === x.cpu).length, gpu: g2t.filter((t) => t === x.gpu).length, cpuAtTs: x.cpuTs !== x.cpu ? c2t.filter((t) => t === x.cpuTs).length : null, gpuAtTs: x.gpuTs !== x.gpu ? g2t.filter((t) => t === x.gpuTs).length : null })) };
        }
        gpu.destroy();
        r[on ? "on" : "off"] = res;
      }
      out.c2.push(r);
    }
  }
  return out;
}

async function runPage(payload) {
  const { chromium } = await import("playwright-core");
  const TYPES = { ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".html": "text/html", ".wasm": "application/wasm" };
  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url, "http://x");
    if (url.pathname === "/" || url.pathname === "/check.html") return res.writeHead(200, { "content-type": "text/html" }).end("<!doctype html><meta charset=utf-8><title>Burn-out heat check</title>");
    const file = path.resolve(FRONTEND, "." + decodeURIComponent(url.pathname));
    if (!file.startsWith(FRONTEND)) return res.writeHead(403).end();
    let body;
    try {
      body = await readFile(file);
    } catch {
      return res.writeHead(404).end();
    }
    res.writeHead(200, { "content-type": TYPES[path.extname(file)] || "application/octet-stream", "cache-control": "no-store" }).end(body);
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch({ executablePath: flag("--chrome", "C:/Program Files/Google/Chrome/Application/chrome.exe"), headless: !args.includes("--headed") });
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(0);
    page.on("console", (m) => console.log(`  [page] ${m.text()}`));
    page.on("pageerror", (e) => console.log(`  [pageerror] ${e.message}`));
    await page.goto(`${origin}/check.html`);
    const r = await page.evaluate(gpuSuite, { base: `${origin}/src/core/`, builder: isolated.toString(), statesSrc: appStates.toString(), roomSrc: roomMeshes.toString(), cloneSrc: cloneSim.toString(), CLASS_A, ...payload });
    if (r.error) throw new Error(r.error);
    return r;
  } finally {
    await browser.close();
    server.close();
  }
}

/** The item's own difference on each path, judged by (c)1's rule for the given bodies. */
function itemRule(onCpu, offCpu, onGpu, offGpu) {
  const dc = onCpu - offCpu, dg = onGpu - offGpu;
  const tol = Math.max(1e-3 * Math.abs(dc), 8 * ulp(onCpu));
  return { dc, dg, d: Math.abs(dg - dc), tol, ok: Math.abs(dg - dc) <= tol };
}

async function checkC(doC1, doC2) {
  console.log("\n(c) GPU against CPU in headless Chrome");
  const cases = CELLS.flatMap((h) => isolatedCases(h));
  const r = await runPage({ cases, doC1, doC2 });
  report.adapter = r.adapter;
  console.log(`  adapter: ${r.adapter}`);
  if (doC1) {
    console.log("\n(c)1 One chemistry stage from identical inputs");
    for (const cs of r.c1) {
      const { on, off } = cs;
      let worst = { d: 0 }, fails = 0;
      for (const f of ["T", "Ts"]) {
        for (let c = 0; c < 27; c += 1) {
          const x = itemRule(on.cpu[f][c], off.cpu[f][c], on.gpu[f][c], off.gpu[f][c]);
          if (!x.ok) fails += 1;
          if (x.d / x.tol > (worst.d / worst.tol || 0)) worst = { ...x, f, c };
        }
      }
      const equal = (k) => on.cpu[k].every((v, q) => v === on.gpu[k][q]);
      const burntOut = on.cpu.kind[CENTRE] === 0;
      const tsOk = !burntOut || (Object.is(on.cpu.Ts[CENTRE], TA32) && Object.is(on.gpu.Ts[CENTRE], TA32));
      // 16.41: the kind and the flag equal on both paths; where the centre burns out, its fuel equal on both;
      // in every scene, the centre's fuel item difference (on minus off) equal on both paths, bit for bit.
      const kindFlag = equal("kind") && equal("burning");
      const fuelOut = !burntOut || Object.is(on.cpu.fuel[CENTRE], on.gpu.fuel[CENTRE]);
      const dFuelCpu = on.cpu.fuel[CENTRE] - off.cpu.fuel[CENTRE], dFuelGpu = on.gpu.fuel[CENTRE] - off.gpu.fuel[CENTRE];
      const dFuelOk = Object.is(dFuelCpu, dFuelGpu);
      verdict("c1", fails === 0 && kindFlag && fuelOut && dFuelOk && tsOk, `${cs.h} m ${cs.id}: ${fails} bodies outside max(1e-3 |D|, 8 float32 steps); worst ${worst.f ? `${worst.f} of cell ${worst.c}: D_CPU ${ex(worst.dc)}, D_GPU ${ex(worst.dg)}, ${ex(worst.d)} against ${ex(worst.tol)}` : "none"}; kind and flag equal: ${kindFlag}; ${burntOut ? `the burnt-out centre's fuel ${on.cpu.fuel[CENTRE]} and ${on.gpu.fuel[CENTRE]} kg, equal: ${fuelOut}` : "the centre does not burn out"}; the centre's fuel item difference D_CPU ${ex(dFuelCpu)}, D_GPU ${ex(dFuelGpu)} kg, bit-equal: ${dFuelOk}${burntOut ? `; the centre's T_s ${on.cpu.Ts[CENTRE]} and ${on.gpu.Ts[CENTRE]} (float32 T_a)` : ""}`);
      const pathFuel = (s) => { const d = s.gpu.fuel[CENTRE] - s.cpu.fuel[CENTRE]; return `${ex(d)} kg (${(d / ulp(s.cpu.fuel[CENTRE])).toFixed(1)} float32 steps)`; };
      reported("c1", `${cs.h} m ${cs.id}: the paths' fuel at the centre, GPU minus CPU: on ${pathFuel(on)}, off ${pathFuel(off)}`);
      const same = equal("kind") && equal("fuel") && equal("burning");
      reported("c1", `${cs.h} m ${cs.id}: the first attempt's line (16.33), not judged: ${fails === 0 && same && tsOk ? "would PASS" : "would FAIL"}; kind, fuel and flag equal: ${same}`);
      // (a) on the GPU: the gas against the reference from the GPU's own stored rho' and Y', with (c)1's tolerance; T_s, kind, fuel and flag exactly.
      if (cs.kind === "i" || cs.kind === "ii" || cs.kind === "iii") {
        const sim = isolated(F, V, { ...isolatedCases(cs.h).find((k) => k.id === cs.id).spec, on: 1 });
        const tr = transcribe(sim, CENTRE);
        const Y = Float32Array.from(on.gpu.Y);
        const Cg = on.gpu.rho[CENTRE] * sim.V * F.mixtureCp(Y, CENTRE * 6);
        const ref = sim.T[CENTRE] + tr.Qb / Cg;
        const d = Math.abs(on.gpu.T[CENTRE] - ref), tol = Math.max(1e-3 * Math.abs(ref - sim.T[CENTRE]), 8 * ulp(ref));
        const ok2 = Object.is(on.gpu.Ts[CENTRE], TA32) && on.gpu.kind[CENTRE] === 0 && on.gpu.fuel[CENTRE] === 0 && on.gpu.burning[CENTRE] === (tr.flag ? 1 : 0);
        verdict("a", d <= tol && ok2, `GPU ${cs.h} m ${cs.id}: T_g ${on.gpu.T[CENTRE].toFixed(4)} K against ${ref.toFixed(4)} K (${ex(d)} K within ${ex(tol)} K); T_s ${on.gpu.Ts[CENTRE]}, kind ${on.gpu.kind[CENTRE]}, fuel ${on.gpu.fuel[CENTRE]}, flag ${on.gpu.burning[CENTRE]}`);
      } else if (cs.kind === "iv" || cs.kind === "vi") {
        const same4 = ["T", "Ts", "kind", "fuel", "burning", "rho", "Y"].every((k) => on.gpu[k].every((v, q) => Object.is(v, off.gpu[k][q])));
        verdict("a", same4, `GPU ${cs.h} m ${cs.id}: every field read back bit-identical on and off: ${same4}`);
      } else if (cs.kind === "v") {
        const sameT = on.gpu.T.every((v, q) => Object.is(v, off.gpu.T[q]));
        verdict("a", sameT && Object.is(on.gpu.Ts[CENTRE], TA32) && on.gpu.kind[CENTRE] === 0, `GPU ${cs.h} m ${cs.id}: T bit-identical on and off: ${sameT}; on, T_s ${on.gpu.Ts[CENTRE]}, kind ${on.gpu.kind[CENTRE]}`);
      }
    }
    report.checks.c1 = r.c1.map((cs) => ({ id: cs.id, h: cs.h }));
  }
  if (doC2) {
    console.log("\n(c)2 One full step from one shared state, then one more");
    // The float64 model of conduct's two orders, on Node's CPU from the same states (the CPU is deterministic).
    const nodeStates = appStates(F, V, R, FC, roomMeshes, CLASS_A, cloneSim);
    const rows = [];
    for (const st of r.c2) {
      const { on, off } = st;
      for (const c of st.cells) {
        if (st.noCapacity) continue;
        const x = itemRule(on.cpu.T[c], off.cpu.T[c], on.gpu.T[c], off.gpu.T[c]);
        verdict("c2", x.ok, `${st.id}, burnt-out cell ${c}, T: D_CPU ${ex(x.dc)}, D_GPU ${ex(x.dg)} K, ${ex(x.d)} against ${ex(x.tol)} K`);
        // 16.41: with the item on, each burnt-out cell's T_s equals float32(T_a) on both paths, exactly.
        const tsOn = Object.is(on.cpu.Ts[c], TA32) && Object.is(on.gpu.Ts[c], TA32);
        verdict("c2", tsOn, `${st.id}, burnt-out cell ${c}, T_s on: CPU ${on.cpu.Ts[c]}, GPU ${on.gpu.Ts[c]} K, against float32(T_a) ${TA32} K exactly`);
        const y = itemRule(on.cpu.Ts[c], off.cpu.Ts[c], on.gpu.Ts[c], off.gpu.Ts[c]);
        reported("c2", `${st.id}, burnt-out cell ${c}, T_s: item difference D_CPU ${ex(y.dc)}, D_GPU ${ex(y.dg)} K; off: CPU ${ex(off.cpu.Ts[c])}, GPU ${ex(off.gpu.Ts[c])} K`);
        reported("c2", `${st.id}, burnt-out cell ${c}, the first attempt's T_s line (16.38), not judged: ${y.ok ? "would PASS" : "would FAIL"}; ${ex(y.d)} against ${ex(y.tol)} K`);
      }
      if (on.step1 && st.burner) {
        const atTs = (s) => [...s.step1.atTs.map((a) => (a.cpu ?? 0) + (a.gpu ?? 0)), ...s.step2.atCellT.map((a) => (a.cpuAtTs ?? 0) + (a.gpuAtTs ?? 0))].reduce((x, y) => x + y, 0);
        verdict("c2", atTs(on) === 0, `${st.id}, on: flame-front particles at the cells' T_s after steps 1 and 2, both paths: ${atTs(on)}; at the cells' stored T after step 1: ${JSON.stringify(on.step1.atTs.map((a) => [a.c, a.cpuAtT, a.gpuAtT]))} (with the burner, the sources' T are not all readable on the GPU: 'a value no source gives' is reported, CPU ${on.step1.cpuOutside} and ${on.step2.cpuOutside}, GPU ${on.step1.gpuOutside} and ${on.step2.gpuOutside})`);
        reported("c2", `${st.id}: particles above 1e4 K after steps 1 and 2, on: CPU ${on.step1.cpuHot}, ${on.step2.cpuHot}; GPU ${on.step1.gpuHot}, ${on.step2.gpuHot}. Off: CPU ${off.step1.cpuHot}, ${off.step2.cpuHot}; GPU ${off.step1.gpuHot}, ${off.step2.gpuHot}; off, at the cells' T_s after steps 1 and 2: ${atTs(off)}`);
      } else if (on.step1) {
        verdict("c2", on.step1.cpuOutside === 0 && on.step1.gpuOutside === 0 && on.step2.cpuOutside === 0 && on.step2.gpuOutside === 0, `${st.id}, on: flame-front particles carrying a value no source gives, after step 1: CPU ${on.step1.cpuOutside} of ${on.step1.n[0]}, GPU ${on.step1.gpuOutside} of ${on.step1.n[1]}; after step 2: CPU ${on.step2.cpuOutside} of ${on.step2.n[0]}, GPU ${on.step2.gpuOutside} of ${on.step2.n[1]}; at the cells' stored T after step 2: ${JSON.stringify(on.step2.atCellT.map((a) => [a.c, a.cpu, a.gpu]))}`);
        reported("c2", `${st.id}: particles above 1e4 K after steps 1 and 2, on: CPU ${on.step1.cpuHot}, ${on.step2.cpuHot}; GPU ${on.step1.gpuHot}, ${on.step2.gpuHot}. Off: CPU ${off.step1.cpuHot}, ${off.step2.cpuHot}; GPU ${off.step1.gpuHot}, ${off.step2.gpuHot}; off, at the cells' T_s after step 2: ${JSON.stringify(off.step2.atCellT.map((a) => [a.c, a.cpuAtTs, a.gpuAtTs]))}`);
      }
      // The other bodies, reported beside the model's difference between the two orders.
      const ns = nodeStates.find((s) => s.id === st.id);
      const model = ns ? modelOrders(ns.sim) : null;
      const others = [];
      for (let c = 0; c < on.cpu.T.length; c += 1) {
        if (st.cells.includes(c)) continue;
        for (const f of ["T", "Ts"]) {
          if (f === "Ts" && on.cpu.kind[c] === 0) continue;
          const x = itemRule(on.cpu[f][c], off.cpu[f][c], on.gpu[f][c], off.gpu[f][c]);
          if (x.d > x.tol) others.push({ c, f, dCpu: x.dc, dGpu: x.dg, d: x.d, tol: x.tol, model: model ? model[2 * c + (f === "T" ? 1 : 0)] : null });
        }
      }
      others.sort((a, b) => b.d - a.d);
      reported("c2", `${st.id}: other bodies beyond (c)1's rule ${others.length}; largest ${others.slice(0, 4).map((o) => `${o.f} of ${o.c}: GPU ${ex(o.dGpu)}, CPU ${ex(o.dCpu)} (model of the two orders: GPU order ${o.model ? ex(o.model.gpu) : "?"}, CPU order ${o.model ? ex(o.model.cpu) : "?"})`).join("; ") || "none"}`);
      rows.push({ id: st.id, cells: st.cells, step1: on.step1 ?? null, step2: on.step2 ?? null, others: others.slice(0, 20) });
    }
    report.checks.c2 = rows;
  }
}

/** The item's own difference after `conduct` in each path's order (float64), from a state before a burn-out step. */
function modelOrders(state) {
  const run = (on) => {
    const s = cloneSim(state, on);
    for (const [name, fn] of F.STAGES) {
      fn(s, DT);
      if (name === "chemistry") break;
    }
    return s;
  };
  const sOn = run(1), sOff = run(0);
  const out = [];
  const cOn = conductModel(sOn, "cpu"), cOff = conductModel(sOff, "cpu"), gOn = conductModel(sOn, "gpu"), gOff = conductModel(sOff, "gpu");
  for (let b = 0; b < cOn.length; b += 1) out.push({ cpu: cOn[b] - cOff[b], gpu: gOn[b] - gOff[b] });
  return out;
}

// ------------------------------------------------------------ (c)3 the GPU check, on and off

async function checkC3() {
  console.log("\n(c)3 tools/flamescapes-gpu-check.mjs phases agreement and onestep, off and on (a copy whose DEFAULTS set burnoutHeat 1)");
  const copy = path.join(ROOT, ".burnout-check-copy");
  await rm(copy, { recursive: true, force: true });
  await mkdir(path.join(copy, "tools"), { recursive: true });
  await cp(path.join(ROOT, "tools/flamescapes-gpu-check.mjs"), path.join(copy, "tools/flamescapes-gpu-check.mjs"));
  await cp(path.join(FRONTEND, "src"), path.join(copy, "topologicpy-web-frontend/src"), { recursive: true });
  const fsrc = path.join(copy, "topologicpy-web-frontend/src/core/flamescapes.js");
  const text = await readFile(fsrc, "utf8");
  if (text.split("  burnoutHeat: 0,").length !== 2) throw new Error("the copy's DEFAULTS line was not found once");
  await writeFile(fsrc, text.replace("  burnoutHeat: 0,", "  burnoutHeat: 1,"));
  const out = {};
  try {
    for (const [label, dir] of [["off", ROOT], ["on", copy]]) {
      for (const phase of ["agreement", "onestep"]) {
        const json = path.join(copy, `gpu-check-${label}-${phase}.json`);
        const p = spawnSync(process.execPath, [path.join(dir, "tools/flamescapes-gpu-check.mjs"), "--phase", phase, "--json", json], { cwd: dir, encoding: "utf8", maxBuffer: 1 << 26 });
        if (p.status !== 0) throw new Error(`gpu-check ${label} ${phase} failed: ${p.stderr?.slice(-2000)}`);
        out[`${label}-${phase}`] = JSON.parse(await readFile(json, "utf8"));
      }
    }
  } finally {
    report.checks.c3raw = Object.fromEntries(Object.entries(out).map(([k, v]) => [k, v.agreement ?? v.onestep ?? v]));
    await rm(copy, { recursive: true, force: true });
  }
  const offA = out["off-agreement"].agreement, onA = out["on-agreement"].agreement;
  onA.runs.forEach((run, ri) => {
    run.rows.forEach((row, k) => {
      const o = offA.runs[ri].rows[k];
      for (const stat of ["max", "p99"]) {
        const lim = 2 * Math.max(o.gpu.T[stat], row.twin.T[stat]);
        verdict("c3", row.gpu.T[stat] <= lim, `agreement (${run.label ?? ri}) step ${row.step}: GPU |dT| ${stat} ${ex(row.gpu.T[stat])} K, at most 2 x max(off ${ex(o.gpu.T[stat])}, twin on ${ex(row.twin.T[stat])}) = ${ex(lim)} K`);
      }
    });
  });
  const offO = out["off-onestep"].onestep, onO = out["on-onestep"].onestep;
  onO.rows.forEach((row, k) => {
    const o = offO.rows[k];
    const limT = 2 * Math.max(o.gpu.T, row.twin.T);
    verdict("c3", row.gpu.T <= limT, `onestep step ${row.step}: GPU |dT| max ${ex(row.gpu.T)} K, at most 2 x max(off ${ex(o.gpu.T)}, twin on ${ex(row.twin.T)}) = ${ex(limT)} K`);
    const limTs = 2 * o.gpu.Ts;
    verdict("c3", row.gpu.Ts <= limTs, `onestep step ${row.step}: GPU |dT_s| max ${ex(row.gpu.Ts)} K, at most 2 x off ${ex(o.gpu.Ts)} = ${ex(limTs)} K (the twin keeps no T_s)`);
  });
}

// ------------------------------------------------------------ run

const t0 = Date.now();
if (ONLY.has("a")) checkA();
if (ONLY.has("b1")) checkB1();
if (ONLY.has("c1") || ONLY.has("c2")) await checkC(ONLY.has("c1"), ONLY.has("c2"));
if (ONLY.has("c3")) await checkC3();
if (ONLY.has("b2")) checkB2();
console.log("\nVerdicts:");
for (const [k, v] of Object.entries(verdicts)) console.log(`  (${k}) ${v ? "PASS" : "FAIL"}`);
report.verdicts = verdicts;
report.lines = lines;
report.seconds = (Date.now() - t0) / 1000;
const json = flag("--json", null);
if (json) await writeFile(json, JSON.stringify(report, null, 1));
