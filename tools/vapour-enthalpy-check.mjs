#!/usr/bin/env node
/**
 * The checks of physics item 15, the solid's vapour enters the gas with the
 * heat the solid gives up (wiki/research/fire-calibration-plan-2026-11-11.md,
 * 16.16 "Checks", read with the coordinator's decisions 16.17: enthalpy only,
 * the volume term ln(1 + dn/n0) being item 16's; no GPU tallies; (b)
 * reported, not judged; src/core/flamescapes.js vapourEnthalpy, vapourBlock,
 * vapourMix). Each judged line prints PASS or FAIL with its figure, its
 * reference and its tolerance; lines reported and not judged print REPORT.
 * No measured datum enters any of them.
 *
 *   node tools/vapour-enthalpy-check.mjs [--only a,b,c,d,d2,e,eu,eg,f,g,h,n] [--cells 0.2,0.34]
 *        [--no-gpu] [--json out.json] [--chrome path] [--headed] [--swiftshader]
 *        [--base-rev 27d52fe] [--horizon 600]
 *        [--gpu-on on.json[,...] --gpu-off off.json[,...]] (d)2 and (d)3 (part d2)
 *        [--gpu-base base1.json,base2.json --gpu-branch off1.json[,off2.json]] (e), GPU (part eg)
 *
 * Parts: d is (d)1 (Chrome's WebGPU), d2 (d)2 and (d)3 from the GPU check's
 * files; e is (e)'s fingerprints and its runs with no fuel, eu its unit
 * suite (four workers), eg its GPU check comparison; dx (not in the default)
 * the onestep phase's states, one step on and off from one state on each
 * path, reported (added after (d)2's onestep lines failed).
 *        [--bench-off off.json --bench-on on.json] (h), tools/backend-bench.mjs's files
 *
 * Every scene of (a), (c), (d)1 and (f) is a grid of cells built here by hand
 * (as flamescapes.wall.test.mjs builds its mask), its stage the chemistry
 * stage alone (flamescapes.js chemistryStage), sim.steps advanced after each
 * call, no other stage run. A box is 3 x 3 x 3 cells of stone round one open
 * cell, which holds the fuel (porous) and its gas; scene 5's is 3 x 4 x 3,
 * its fuel in a stone cell with its one open neighbour above. The gas is N2
 * (every Y 0) or air, at the stated temperature and ambient pressure (rho by
 * the gas law). "On" is vapourEnthalpy 1, "off" 0. Cells of 0.20 and 0.34 m.
 *
 * (a) A sealed, adiabatic box conserves its enthalpy: E = sum over open
 *     cells rho V cp_mix (T - Ta) + sum over fuel cells C_s (T_s - Ta) +
 *     stats.pyrolysisEndotherm + stats.evaporationHeat - stats.released, in
 *     float64; at every call |dE| <= R = 10 2^-24 sum (C_s T_s + rho V cp_mix
 *     T) over the cells the call changed, from their values before it. Each
 *     scene at dt 0.1 s for 2000 calls and 0.05 s for 4000. Scenes: 1, class
 *     A contents in N2 (fuel 0.5 and 4 times the skin, T_s 650 K, gas 400 and
 *     900 K); 2, the same in air with gasA 0; 3, a heptane pool (class B's
 *     first item, 1 m2) at 400 K in N2 at 400 K, its fuel 0.5 and 4 kg; 4, a
 *     magnesium first item (class D, 2 kg, 0.2 m2) at 500 K in air at 400 K,
 *     gasA 0; 5 (CPU only), class A fuel in a stone cell (area and water set
 *     by hand), in N2 and in air with gasA 0, gas at 400 and 900 K. Beside
 *     it, with the item off, each call's imbalance and their sum (the
 *     explicit heats read from the on twin, whose solid is the same), and,
 *     not judged, the box stepped whole with pressure zones on (sealed,
 *     adiabatic), its internal energy against its start, on and off.
 * (b) Reported, not judged (16.17, decision 6): tools/calibration/heat-
 *     closure.mjs's contents case, on and off, and its burner case.
 * (c) 1. vapourMix against the mixing of two ideal-gas streams in float64,
 *     cases i to iv of 16.16's table, within 1e-12 relative (T' only; the
 *     ln(1 + dn/n0) column is item 16's). 2. Through the stage: scene (a)1,
 *     skin full, no water, N2 at 400 and 900 K, one call: T_g within one
 *     float32 step of Ta + (H0 + E_in) / (rho' V cp_mix(Y')), E_in = c_f dPy
 *     (T_s,c - Ta), dPy = stats.vapourMass, T_s,c = fround(T_s,0 - dPy L_p /
 *     C_s,0).
 * (d) 1. Scenes (a)1 to (a)4 on 0.20 m, one chemistry pass from one state on
 *     each path, on and off (flamescapesGpu.js chemistryPass): per cell the
 *     item's change T(on) - T(off) agrees within max(1e-3 |dT_CPU|, 8 float32
 *     steps of T). 2. From tools/flamescapes-gpu-check.mjs's files (--gpu-on,
 *     --gpu-off): at every checkpoint of phases agreement and onestep the
 *     GPU's max and 99th percentile of |dT| from the CPU, item on, at most
 *     twice the larger of the same item off and the CPU's one-ulp twin's item
 *     on (onestep records the max only). 3. Phase design, reported.
 * (e) Off is off: tools/flamescapes-fingerprint.mjs gives d62b581d and
 *     29793d1a; the unit suite passes with the base's count; the GPU check's
 *     state comparisons with the base's, leaf by leaf, timings and the base's
 *     own run-to-run differences set apart (--gpu-base, --gpu-branch). With
 *     the item on and no fuel in any cell (heat-closure's burner room, 60 s on
 *     each cell, against the base solver at --base-rev; Steckler test 14 of
 *     the suite on 0.34 m for 30 s, against --solver-rev base-rev) every
 *     field and stats entry, or every recorded output, the base has is
 *     bit-identical.
 * (f) The item changes only T: scenes (a)1 to (a)5, one call on and one off
 *     from one state leave every Y, rho, T_s, fuel, water, inertC, kind and
 *     stats entry of the base bit-identical; T differs only in the cells that
 *     took mass from a solid; no expansion array is made or changed.
 * (g) The unit suite passes unbent with the default set to 1, on a copy of
 *     the working tree's src whose DEFAULTS say so (no edited default is ever
 *     in the worktree).
 * (h) Speed, reported: the chemistry stage's and a step's ms, on and off, in
 *     the fingerprint tool's two rooms (300 steps), their fingerprints on;
 *     tools/backend-bench.mjs's files if given.
 * (n) Reported: the net energy the present rule (the item off) creates in the
 *     app's design fire (the fingerprint room, class A, 600 s, stepped as
 *     runScene steps it): before each chemistry stage a copy of the state
 *     runs the stage with the item on and gasA 0, so its solids do exactly
 *     what the run's do (checked after the run's stage, cell for cell); the
 *     gas's gain under the present rule, sum over the gas cells of the change
 *     of rho V cp_mix by the solids' mass times (T_g - Ta), less E_in, what
 *     the solids gave up with it. Then the same fire with the item on, its
 *     four tallies.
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
if (typeof F.vapourMix !== "function" || typeof F.chemistryStage !== "function") throw new Error("this solver has no vapourMix or chemistryStage (item 15 is not built)");

const ONLY = new Set(flag("--only", "a,b,c,d,d2,e,eu,eg,f,g,h,n").split(","));
const CELLS = flag("--cells", "0.2,0.34").split(",").map(Number);
const GPU_ON = !args.includes("--no-gpu");
const BASE_REV = flag("--base-rev", "27d52fe");
const HORIZON = Number(flag("--horizon", 600));
const TA = F.DEFAULTS.ambient;
const NS = F.NS;
const SP = F.SPECIES;
const FP = { pilot: "d62b581d", design: "29793d1a" };
const CLASS_A = FC.FIRE_CLASSES.A.fuel;
const CLASS_B = FC.FIRE_CLASSES.B.fuel;
const CLASS_D = FC.FIRE_CLASSES.D.fuel;
// The solver's species' specific heats, read through its own mixtureCp (a unit fraction of each), and nitrogen's.
const CPK = Array.from({ length: NS }, (_, s) => F.mixtureCp(Float64Array.from({ length: NS }, (_, q) => (q === s ? 1 : 0))));
const CP_N2 = F.mixtureCp(new Float64Array(NS));

const verdicts = {};
const lines = [];
const report = { tool: "tools/vapour-enthalpy-check.mjs", plan: "wiki/research/fire-calibration-plan-2026-11-11.md 16.16, 16.17", ambient: TA, cells: CELLS, checks: {} };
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
const ex = (x, d = 3) => (Number.isFinite(x) ? x.toExponential(d) : String(x));
const fx = (x, d = 4) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const MJ = (x) => (Number.isFinite(x) ? `${(x / 1e6).toFixed(3)} MJ` : String(x));
const pct = (x) => (Number.isFinite(x) ? `${(100 * x).toFixed(2)} %` : String(x));
/** One float32 step (ulp) at |x|. */
const ulp32 = (x) => {
  const a = Math.abs(Math.fround(x));
  if (a === 0) return 2 ** -149;
  const e = Math.floor(Math.log2(a));
  return 2 ** (Math.max(e, -126) - 23);
};

// ------------------------------------------------------------ scenes

/**
 * A box solver from a spec (also run in the page for the GPU, so it holds no
 * outside helper): nx x ny x nz cells of h m, every cell stone but `open`;
 * the fuel in cell `fuelCell` as `mode` says: "contents" (porous, contents
 * fuel, its water as createSolver sets it), "ignition" (porous, a first item
 * of `area` m2, the ignition fuel) or "solid" (a stone cell whose fuel, area
 * and water are set by hand, fuel kind 0); the open cells' gas N2 or air at
 * Tg (rho by the gas law), the fuel's surface at Ts; with noWater its water 0.
 */
function buildBox(F, spec) {
  const { nx, ny, nz, h, M } = spec;
  const N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * M);
  const solid = new Uint8Array(N);
  for (let c = 0; c < N; c += 1) {
    if (spec.open.includes(c)) continue;
    solid[c] = 1;
    fraction[c * M] = 1;
  }
  const scene = {
    grid, fraction, solid,
    contents: spec.mode === "contents" ? { cells: [spec.fuelCell], masses: [spec.mass] } : { cells: [], masses: [] },
    ignition: spec.mode === "ignition" ? { cell: spec.fuelCell, mass: spec.mass, area: spec.area } : null,
    pilot: null,
  };
  const sim = F.createSolver(scene, { contentsFuel: spec.contentsFuel, ignitionFuel: spec.ignitionFuel, seed: 1, ...spec.options });
  const c0 = spec.fuelCell;
  if (spec.mode === "solid") {
    sim.fuelMass[c0] = spec.mass;
    sim.area[c0] = spec.area;
    sim.moisture[c0] = spec.water;
    sim.fuelKind[c0] = 0;
  }
  if (spec.noWater) sim.moisture[c0] = 0;
  for (const c of spec.open) {
    for (let s = 0; s < F.NS; s += 1) sim.Y[c * F.NS + s] = spec.gas === "N2" ? 0 : s === F.SPECIES.O2 ? F.Y_O2_AIR : 0;
    sim.T[c] = spec.Tg;
    sim.rho[c] = F.gasDensity(spec.Tg, sim.Y, c * F.NS);
  }
  sim.Ts[c0] = spec.Ts;
  return sim;
}

/** The (a) scenes on cells of h m, each a list of named specs (on and off differ in options.vapourEnthalpy only). */
function scenesFor(h, part = null) {
  const M = V.MATERIALS;
  const box3 = { nx: 3, ny: 3, nz: 3, h, M, open: [13], fuelCell: 13 };
  const skin = F.DEFAULTS.skinDensity * F.DEFAULTS.contentsArea * h * h;
  const out = [];
  const add = (id, spec) => out.push({ id: `(a)${id} ${h} m`, part: Number(id[0]), spec });
  for (const gas of ["N2", "air"]) {
    const n = gas === "N2" ? 1 : 2;
    for (const k of [0.5, 4]) for (const Tg of [400, 900]) {
      add(`${n} ${gas} fuel ${k} skin, gas ${Tg} K`, { ...box3, mode: "contents", mass: k * skin, Ts: 650, Tg, gas, contentsFuel: CLASS_A, ignitionFuel: CLASS_A, options: gas === "air" ? { gasA: 0 } : {} });
    }
  }
  for (const mass of [0.5, 4]) add(`3 heptane ${mass} kg (skin 1 kg), N2 400 K`, { ...box3, mode: "ignition", mass, area: FC.FIRE_CLASSES.B.item.area, Ts: 400, Tg: 400, gas: "N2", contentsFuel: CLASS_A, ignitionFuel: CLASS_B, options: {} });
  add(`4 magnesium ${FC.FIRE_CLASSES.D.item.mass} kg, air 400 K`, { ...box3, mode: "ignition", mass: FC.FIRE_CLASSES.D.item.mass, area: FC.FIRE_CLASSES.D.item.area, Ts: 500, Tg: 400, gas: "air", contentsFuel: CLASS_A, ignitionFuel: CLASS_D, options: { gasA: 0 } });
  // Scene 5: 3 x 4 x 3, the fuel in the stone cell (1, 1, 1), its open neighbour (1, 2, 1) above it.
  const box5 = { nx: 3, ny: 4, nz: 3, h, M, open: [1 + 3 * (2 + 4 * 1)], fuelCell: 1 + 3 * (1 + 4 * 1) };
  for (const gas of ["N2", "air"]) for (const k of [0.5, 4]) for (const Tg of [400, 900]) {
    add(`5 stone cell, ${gas}, fuel ${k} skin, gas ${Tg} K`, { ...box5, mode: "solid", mass: k * skin, area: F.DEFAULTS.contentsArea * h * h, water: Math.min(k, 1) * skin * F.DEFAULTS.moisture, Ts: 650, Tg, gas, contentsFuel: CLASS_A, ignitionFuel: CLASS_A, options: gas === "air" ? { gasA: 0 } : {} });
  }
  return part ? out.filter((s) => part.includes(s.part)) : out;
}
const withOpt = (spec, extra) => ({ ...spec, options: { ...spec.options, ...extra } });

// ------------------------------------------------------------ books

const fuelCp = (sim, c) => sim.fuels[sim.fuelKind[c]]?.heatCapacity ?? sim.P.fuelHeatCapacity;
/** flamescapes.js solidCapacity, from the stored fields. */
const solidCap = (sim, c) => sim.inertC[c] + F.skinMass(sim, c) * fuelCp(sim, c) + sim.moisture[c] * 4186;
const gasHeat = (sim, c) => sim.rho[c] * sim.V * F.mixtureCp(sim.Y, c * NS) * (sim.T[c] - TA);

/** E of (a): the open cells' gas, the fuel cells' solids and the explicit heats (from `sinks`, the on twin's, when given). */
function enthalpy(sim, fuelCells, sinks = sim.stats) {
  let e = 0;
  for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== F.SOLID) e += gasHeat(sim, c);
  for (const c of fuelCells) e += solidCap(sim, c) * (sim.Ts[c] - TA);
  return e + (sinks.pyrolysisEndotherm ?? 0) + (sinks.evaporationHeat ?? 0) - sim.stats.released;
}

/** The fields a call can change, copied. */
const snapshot = (sim) => ({ T: sim.T.slice(), Ts: sim.Ts.slice(), rho: sim.rho.slice(), Y: sim.Y.slice(), fuel: sim.fuelMass.slice(), moist: sim.moisture.slice(), inertC: sim.inertC.slice(), kind: sim.kind.slice() });

/**
 * R of (a): 10 2^-24 sum (C_s T_s + rho V cp T) over the cells a call
 * changed, from their values before it. A cell the call changed is one it
 * stored into: the fuel cell whose block ran and its gas cell (`stored`),
 * and any cell whose stored values differ after it. (Corrected after the
 * tool's first run, plan 16.18: that run counted only the cells whose
 * stored values differ, so a call whose every store rounded back to its
 * value, magnesium's from its fourth call on 0.34 m, had R = 0 while its
 * float64 tallies moved E by 1.6e-4 J.)
 */
function boundR(before, sim, beforeSim, fuelCells, stored = []) {
  let r = 0;
  for (let c = 0; c < sim.N; c += 1) {
    let changed = stored.includes(c) || before.T[c] !== sim.T[c] || before.Ts[c] !== sim.Ts[c] || before.rho[c] !== sim.rho[c] || before.fuel[c] !== sim.fuelMass[c] || before.moist[c] !== sim.moisture[c] || before.inertC[c] !== sim.inertC[c] || before.kind[c] !== sim.kind[c];
    for (let s = 0; s < NS && !changed; s += 1) changed = before.Y[c * NS + s] !== sim.Y[c * NS + s];
    if (!changed) continue;
    if (fuelCells.includes(c)) r += beforeSim.Cs[c] * before.Ts[c];
    if (before.kind[c] !== F.SOLID) r += before.rho[c] * sim.V * F.mixtureCp(before.Y, c * NS) * before.T[c];
  }
  return 10 * 2 ** -24 * r;
}

// ------------------------------------------------------------ (a)

function runA(sc, dt, calls) {
  const on = buildBox(F, withOpt(sc.spec, { vapourEnthalpy: 1 }));
  const off = buildBox(F, withOpt(sc.spec, { vapourEnthalpy: 0 }));
  const fuelCells = [sc.spec.fuelCell];
  let worst = 0, worstR = 0, worstCall = -1, sum = 0, offWorst = 0, offSum = 0, offFirst = null, sameSolid = true;
  const first = [];
  for (let k = 0; k < calls; k += 1) {
    const before = snapshot(on);
    const Cs = new Float64Array(on.N);
    for (const c of fuelCells) Cs[c] = solidCap(on, c);
    const e0 = enthalpy(on, fuelCells);
    const offSinks0 = { pyrolysisEndotherm: on.stats.pyrolysisEndotherm, evaporationHeat: on.stats.evaporationHeat };
    const f0 = enthalpy(off, fuelCells, offSinks0);
    const vin0 = on.stats.vapourEnthalpy, endo0 = on.stats.pyrolysisEndotherm;
    F.chemistryStage(on, dt);
    F.chemistryStage(off, dt);
    on.steps += 1;
    off.steps += 1;
    const dE = enthalpy(on, fuelCells) - e0;
    // The cells the call stored into: each fuel cell whose block ran, and its gas cell (the open cell of the box).
    const stored = fuelCells.filter((c) => before.fuel[c] > 0 && before.kind[c] !== F.GAS).flatMap((c) => [c, sc.spec.open[0]]);
    const R = boundR(before, on, { Cs }, fuelCells, stored);
    const ratio = R > 0 ? Math.abs(dE) / R : dE === 0 ? 0 : Infinity;
    if (ratio > worst) [worst, worstR, worstCall] = [ratio, R, k];
    sum += dE;
    const dOff = enthalpy(off, fuelCells, on.stats) - f0;
    offSum += dOff;
    if (Math.abs(dOff) > Math.abs(offWorst)) offWorst = dOff;
    if (k === 0) offFirst = dOff;
    if (k < 2) first.push({ Ein: on.stats.vapourEnthalpy - vin0, endotherm: on.stats.pyrolysisEndotherm - endo0, offImbalance: dOff, dE, R, Ts: on.Ts[sc.spec.fuelCell] });
    for (const c of fuelCells) if (on.Ts[c] !== off.Ts[c] || on.fuelMass[c] !== off.fuelMass[c] || on.moisture[c] !== off.moisture[c]) sameSolid = false;
  }
  return { worst, worstR, worstCall, sum, offWorst, offSum, offFirst, first, sameSolid, stats: { ...on.stats }, Ts: on.Ts[sc.spec.fuelCell], fuel: on.fuelMass[sc.spec.fuelCell] };
}

function checkA() {
  console.log("\n(a) A sealed, adiabatic box conserves its enthalpy (the chemistry stage alone)");
  const out = [];
  for (const h of CELLS) {
    for (const sc of scenesFor(h)) {
      for (const [dt, calls] of [[0.1, 2000], [0.05, 4000]]) {
        const r = runA(sc, dt, calls);
        out.push({ id: sc.id, dt, calls, ...r });
        verdict("a", r.worst <= 1, `${sc.id}, dt ${dt} s, ${calls} calls: worst |dE| / R ${fx(r.worst, 4)} (call ${r.worstCall}, R ${ex(r.worstR)} J) against at most 1; sum of dE ${ex(r.sum)} J; E_in ${fx(r.stats.vapourEnthalpy, 2)} J, endotherm ${fx(r.stats.pyrolysisEndotherm, 2)} J, latent ${fx(r.stats.evaporationHeat, 2)} J, released ${fx(r.stats.released, 2)} J`);
        reported("a", `${sc.id}, dt ${dt} s, item off: first call's imbalance ${fx(r.offFirst, 3)} J, worst ${fx(r.offWorst, 3)} J, sum ${fx(r.offSum, 2)} J; the solid the same on and off at every call: ${r.sameSolid}`);
        if (!r.sameSolid) verdict("a", false, `${sc.id}, dt ${dt} s: the off twin's solid departed from the on twin's, so its imbalance is not read with the on twin's explicit heats`);
      }
    }
  }
  // 16.16's hand figures for scene 1 on 0.20 m, fuel 0.04 kg, N2 at 900 K.
  const fig = out.find((x) => x.id.startsWith("(a)1 N2 fuel 0.5 skin, gas 900 K 0.2") && x.dt === 0.1);
  if (fig) reported("a", `16.16's size, scene 1 on 0.20 m, fuel 0.04 kg, N2 900 K, dt 0.1 s: first call E_in ${fx(fig.first[0].Ein, 1)} J (16.16: 4411 J), R ${ex(fig.first[0].R)} J (0.039 J); second call, T_s ${fx(fig.first[0].Ts, 2)} K after the water's latent heat, E_in ${fx(fig.first[1].Ein, 3)} J (16.16, at 650 K: about 5.3 J), endotherm ${fx(fig.first[1].endotherm, 3)} J (1.9 J), the present rule's imbalance ${fx(fig.first[1].offImbalance, 3)} J (4.0 J)`);
  report.checks.a = out.map(({ first, stats, ...x }) => ({ ...x, first, stats }));
  // Not judged: the box stepped whole, pressure zones on, sealed and adiabatic: its internal energy against its start.
  wholeBox();
}

/**
 * Internal energy of the box: the gas's m c_v (T - Ta), every non-gas cell's
 * heat above ambient, the explicit heats, less what was released; with
 * `cp`, the gas's m c_p (T - Ta) instead (the enthalpy form of (a)).
 */
function internalEnergy(sim, sinks, cp = false) {
  let u = 0;
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] !== F.SOLID) {
      let inv = 0, rest = 1;
      for (let s = 0; s < NS; s += 1) {
        inv += sim.Y[c * NS + s] / F.MOLAR[s];
        rest -= sim.Y[c * NS + s];
      }
      inv += Math.max(0, rest) / 0.028;
      const cv = F.mixtureCp(sim.Y, c * NS) - (cp ? 0 : F.R_GAS * inv);
      u += sim.rho[c] * sim.V * cv * (sim.T[c] - TA);
    }
    if (sim.kind[c] !== F.GAS) u += solidCap(sim, c) * (sim.Ts[c] - TA);
  }
  return u + sinks.endotherm + sinks.latent - sim.stats.released - sim.stats.pilotHeat;
}

function wholeBox() {
  const h = 0.2, steps = 200;
  const sc = scenesFor(h, [1]).find((s) => s.id.includes("fuel 0.5 skin, gas 900 K"));
  const rows = {};
  for (const [label, ve] of [["on", 1], ["off", 0]]) {
    const sim = buildBox(F, withOpt(sc.spec, { vapourEnthalpy: ve, leakage: [], wallConvection: 0, emitAbove: 1e9 }));
    const probe = ve ? null : attachProbe(sim);
    const sinks = () => (ve ? { endotherm: sim.stats.pyrolysisEndotherm, latent: sim.stats.evaporationHeat } : { endotherm: probe.totals.endotherm, latent: probe.totals.latent });
    const u0 = internalEnergy(sim, sinks()), h0 = internalEnergy(sim, sinks(), true);
    for (let s = 0; s < steps; s += 1) (probe ? probe.wrapStep(0.1) : F.step(sim, 0.1));
    const u1 = internalEnergy(sim, sinks()), h1 = internalEnergy(sim, sinks(), true);
    rows[label] = { u0, u1, change: u1 - u0, enthalpyChange: h1 - h0, zonePi: sim.zones?.pi ? Array.from(sim.zones.pi) : null, moved: ve ? sim.stats.vapourMass : probe.totals.mass, Ein: ve ? sim.stats.vapourEnthalpy : probe.totals.Ein };
    reported("a", `the box stepped whole (${sc.id}, pressure zones on, sealed, adiabatic, ${steps} steps of 0.1 s), item ${label}: internal energy ${fx(u1 - u0, 2)} J from its start, ${fx(h1 - h0, 2)} J with the gas's c_p (the solid gave its gas ${ex(rows[label].moved)} kg and ${fx(rows[label].Ein, 1)} J above ambient); not judged (a zone's compression conserves it to first order, 16.16)`);
  }
  report.checks.aWhole = rows;
}

// ------------------------------------------------------------ the probe of (a) and (n): the solids' books under the present rule

/**
 * Hooks a solver's step (sim.profile, set after each stage) so that just
 * before each chemistry stage a copy of the state runs that stage with the
 * item on and gasA 0: its solids do what the run's do (no gas cell a solid
 * trades with burns before the solid's own block), so its tallies are the
 * run's E_in, endotherm and latent heats, and its composition change is the
 * run's; the gain the present rule gives the gas is that change of rho V
 * cp_mix times (T_g - Ta) at the run's own T_g. After the run's chemistry
 * stage, its solids are compared with the copy's, cell for cell.
 */
function attachProbe(sim) {
  const totals = { Ein: 0, gain: 0, gainPyrolysate: 0, endotherm: 0, latent: 0, mass: 0, steps: 0, mismatched: 0, byStep: [] };
  let copy = null, fuelCells = null;
  const stagesBefore = "ducts";
  const before = () => {
    fuelCells = [];
    for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== F.GAS && sim.fuelMass[c] > 0) fuelCells.push(c);
    if (!fuelCells.length) {
      copy = null;
      return;
    }
    copy = { ...sim, P: { ...sim.P, vapourEnthalpy: 1, gasA: 0 }, zones: undefined, systems: null, work: {} };
    for (const k of ["T", "Ts", "Y", "rho", "fuelMass", "moisture", "kind", "inertC", "burning", "ignitedAt"]) copy[k] = sim[k].slice();
    copy.solidLoss = new Float32Array(sim.N);
    copy.fuelVapourKind = sim.fuelVapourKind ? sim.fuelVapourKind.slice() : undefined;
    copy.stats = { ...sim.stats, released: 0, burnt: 0, sootReleased: 0, vapourEnthalpy: 0, vapourMass: 0, pyrolysisEndotherm: 0, evaporationHeat: 0 };
    F.chemistryStage(copy, sim.lastDt);
    // The gas cells the solids traded with (a porous cell's own; a solid cell's first open neighbour, upward first).
    const gas = new Set();
    const { nx, ny, nz } = sim.grid;
    const order = [[0, 1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [0, -1, 0]];
    for (const c of fuelCells) {
      if (sim.kind[c] !== F.SOLID) {
        gas.add(c);
        continue;
      }
      const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
      for (const [a, b, d] of order) {
        const ii = i + a, jj = j + b, kk = k + d;
        if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) continue;
        const n = ii + nx * (jj + ny * kk);
        if (sim.kind[n] !== F.SOLID) {
          gas.add(n);
          break;
        }
      }
    }
    let gain = 0, pyro = 0;
    for (const g of gas) {
      const C0 = sim.rho[g] * sim.V * F.mixtureCp(sim.Y, g * NS);
      const C1 = copy.rho[g] * sim.V * F.mixtureCp(copy.Y, g * NS);
      gain += (C1 - C0) * (sim.T[g] - TA);
      // 16.15's measure, the pyrolysate's alone: 2051 J/(kg K) x dPy, dPy = the fuel vapour added / pyrolysisFuel (no liquid in these runs).
      const dFuel = copy.rho[g] * sim.V * copy.Y[g * NS + SP.FUEL] - sim.rho[g] * sim.V * sim.Y[g * NS + SP.FUEL];
      const dPy = dFuel / sim.P.pyrolysisFuel;
      pyro += dPy * (sim.P.pyrolysisFuel * CPK[SP.FUEL] + (1 - sim.P.pyrolysisFuel) * CPK[SP.SOOT]) * (sim.T[g] - TA);
    }
    const s = copy.stats;
    totals.Ein += s.vapourEnthalpy;
    totals.gain += gain;
    totals.gainPyrolysate += pyro;
    totals.endotherm += s.pyrolysisEndotherm;
    totals.latent += s.evaporationHeat;
    totals.mass += s.vapourMass;
    totals.steps += 1;
    totals.last = { Ein: s.vapourEnthalpy, gain };
  };
  const after = () => {
    if (!copy) return;
    for (const c of fuelCells) if (copy.Ts[c] !== sim.Ts[c] || copy.fuelMass[c] !== sim.fuelMass[c] || copy.moisture[c] !== sim.moisture[c] || copy.inertC[c] !== sim.inertC[c]) totals.mismatched += 1;
    copy = null;
  };
  const prev = sim.profile;
  sim.profile = new Proxy(prev || {}, {
    set(target, name, value) {
      target[name] = value;
      if (name === stagesBefore) before();
      else if (name === "chemistry") after();
      return true;
    },
  });
  // The step's dt, which the copy's stage needs: the run steps through wrapStep, which records it.
  sim.lastDt = sim.P.dt;
  return {
    totals,
    wrapStep: (dt) => {
      sim.lastDt = dt;
      return F.step(sim, dt);
    },
  };
}

// ------------------------------------------------------------ (c)

function checkC() {
  console.log("\n(c) Constant-pressure mixing against a closed form");
  const out = { pure: [], stage: [] };
  // 1. vapourMix against the mixing of two ideal-gas streams, float64, from the closed form here.
  const h = 0.2, Vc = h ** 3;
  const N2 = new Float64Array(NS), AIR = new Float64Array(NS);
  AIR[SP.O2] = F.Y_O2_AIR;
  const stA = F.stoichiometry(CLASS_A);
  const pyro = (m) => { const d = new Float64Array(NS); d[SP.FUEL] = 0.9 * m; d[SP.SOOT] = 0.1 * m; return d; };
  const steam = (m) => { const d = new Float64Array(NS); d[SP.H2O] = m; return d; };
  const ox = (m) => { const d = new Float64Array(NS); d[SP.O2] = -stA.o2 * m; d[SP.CO2] = stA.co2 * m; d[SP.CO] = stA.co * m; d[SP.SOOT] = stA.soot * m; d[SP.H2O] = stA.h2o * m; return d; };
  const cases = [
    { id: "i", Y: N2, T: 900, dm: pyro(1e-5), Ein: 2000 * 1e-5 * (700 - TA), table: [8.1370, 898.643, 896.080] },
    { id: "ii", Y: N2, T: 400, dm: pyro(1e-5), Ein: 2000 * 1e-5 * (700 - TA), table: [8.1370, 400.835, 399.692] },
    { id: "iii", Y: AIR, T: 400, dm: steam(1e-5), Ein: 4186 * 1e-5 * (373.15 - TA), table: [3.3488, 400.190, 399.721] },
    { id: "iv", Y: AIR, T: 800, dm: ox(1e-6), Ein: 2000 * 1e-6 * (700 - TA), table: [0.81370, 800.0069, 799.7782] },
  ];
  for (const cs of cases) {
    const m = F.gasDensity(cs.T, cs.Y) * Vc;
    // The reference: each species' mass after, the mixture's cp from the mass fractions after, and the enthalpies above Ta.
    const mk = Array.from({ length: NS }, (_, s) => m * cs.Y[s] + cs.dm[s]);
    const mN2 = m * (1 - cs.Y.reduce((a, y) => a + y, 0));
    const m1 = mk.reduce((a, x) => a + x, 0) + mN2;
    const Y1 = mk.map((x) => x / m1);
    const cp1 = Y1.reduce((a, y, s) => a + y * CPK[s], 0) + (mN2 / m1) * CP_N2;
    const cp0 = cs.Y.reduce((a, y, s) => a + y * CPK[s], 0) + (1 - cs.Y.reduce((a, y) => a + y, 0)) * CP_N2;
    const ref = TA + (m * cp0 * (cs.T - TA) + cs.Ein) / (m1 * cp1);
    const ref0 = TA + (m * cp0 * (cs.T - TA)) / (m1 * cp1);
    const got = F.vapourMix(m, cs.Y, cs.T, cs.dm, cs.Ein, TA);
    const got0 = F.vapourMix(m, cs.Y, cs.T, cs.dm, 0, TA);
    const rel = Math.abs(got - ref) / ref, rel0 = Math.abs(got0 - ref0) / ref0;
    verdict("c", rel <= 1e-12 && rel0 <= 1e-12, `1 case ${cs.id} (gas ${(m * 1000).toFixed(4)} g at ${cs.T} K, E_in ${cs.Ein.toFixed(5)} J): vapourMix ${got.toFixed(6)} K against ${ref.toFixed(6)} K (${ex(rel)} relative), with E_in 0 ${got0.toFixed(6)} K against ${ref0.toFixed(6)} K (${ex(rel0)}), within 1e-12 relative`);
    reported("c", `1 case ${cs.id} against 16.16's table: E_in ${cs.Ein.toFixed(5)} J (${cs.table[0]}), T' ${got.toFixed(4)} K (${cs.table[1]}), T' with E_in 0 ${got0.toFixed(4)} K (${cs.table[2]}); the present rule leaves ${cs.T} K. The ln(1 + dn/n0) column is item 16's (16.17, decision 2)`);
    out.pure.push({ id: cs.id, m, Ein: cs.Ein, got, ref, rel, got0, ref0, rel0 });
    if (cs.id === "i") {
      // Cross-check in absolute enthalpies: the vapour at T_in = Ta + E_in / (dm 2051 J/(kg K)).
      const dmTot = cs.dm.reduce((a, x) => a + x, 0);
      const cpv = cs.dm.reduce((a, x, s) => a + x * CPK[s], 0) / dmTot;
      const Tin = TA + cs.Ein / (dmTot * cpv);
      const abs = (m * cp0 * cs.T + dmTot * cpv * Tin) / (m * cp0 + dmTot * cpv);
      reported("c", `1 case i in absolute enthalpies: the vapour at T_in ${Tin.toFixed(2)} K (16.16: 689.88 K, cp ${cpv.toFixed(1)} J/(kg K)) gives T' ${abs.toFixed(6)} K against ${got.toFixed(6)} K`);
    }
  }
  // 2. Through the stage: scene (a)1, skin full, no water, N2 at 400 and 900 K, one call.
  for (const hh of CELLS) {
    const skin = F.DEFAULTS.skinDensity * F.DEFAULTS.contentsArea * hh * hh;
    for (const Tg of [400, 900]) {
      const sim = buildBox(F, { nx: 3, ny: 3, nz: 3, h: hh, M: V.MATERIALS, open: [13], fuelCell: 13, mode: "contents", mass: 4 * skin, Ts: 650, Tg, gas: "N2", noWater: true, contentsFuel: CLASS_A, ignitionFuel: CLASS_A, options: { vapourEnthalpy: 1 } });
      sim.work = {};
      const c = 13;
      const rho0 = sim.rho[c], Y0 = sim.Y.slice(c * NS, c * NS + NS), T0 = sim.T[c], Ts0 = sim.Ts[c], Cs0 = solidCap(sim, c);
      const H0 = rho0 * sim.V * F.mixtureCp(Y0) * (T0 - TA);
      F.chemistryStage(sim, 0.1);
      sim.steps += 1;
      const dPy = sim.stats.vapourMass;
      const Tsc = Math.fround(Ts0 - (dPy * F.DEFAULTS.pyrolysisHeat) / Cs0);
      const Ein = fuelCp(sim, c) * dPy * (Tsc - TA);
      const ref = TA + (H0 + Ein) / (sim.rho[c] * sim.V * F.mixtureCp(sim.Y, c * NS));
      const d = Math.abs(sim.T[c] - ref);
      verdict("c", d <= ulp32(ref), `2 on ${hh} m, N2 at ${Tg} K, skin full: T_g ${sim.T[c].toFixed(6)} K against Ta + (H0 + E_in) / (rho' V cp(Y')) = ${ref.toFixed(6)} K, |difference| ${ex(d)} K within one float32 step (${ex(ulp32(ref))} K); dPy ${ex(dPy)} kg, E_in ${Ein.toFixed(6)} J (the stage's tally ${sim.stats.vapourEnthalpy.toFixed(6)} J), T_s,c ${Tsc} K`);
      reported("c", `2 on ${hh} m, N2 at ${Tg} K: no expansion array was made (${sim.work.expand === undefined}); the volume term is item 16's`);
      out.stage.push({ h: hh, Tg, T: sim.T[c], ref, d, dPy, Ein, tally: sim.stats.vapourEnthalpy });
    }
  }
  report.checks.c = out;
}

// ------------------------------------------------------------ (f)

function checkF() {
  console.log("\n(f) The item changes only T (one call on and one off from one state)");
  const out = [];
  const keys = ["Y", "rho", "Ts", "fuelMass", "moisture", "inertC", "kind", "area", "fuelKind", "burning", "ignitedAt", "solidLoss"];
  for (const h of CELLS) {
    for (const sc of scenesFor(h)) {
      const on = buildBox(F, withOpt(sc.spec, { vapourEnthalpy: 1 }));
      const off = buildBox(F, withOpt(sc.spec, { vapourEnthalpy: 0 }));
      const rho0 = off.rho.slice(), Y0 = off.Y.slice();
      F.chemistryStage(on, 0.1);
      F.chemistryStage(off, 0.1);
      const diff = [];
      for (const k of keys) {
        const a = on[k], b = off[k];
        if (!a && !b) continue;
        if (!a || !b || a.length !== b.length) {
          diff.push(k);
          continue;
        }
        for (let q = 0; q < a.length; q += 1) if (!Object.is(a[q], b[q])) { diff.push(k); break; }
      }
      if ((on.fuelVapourKind || off.fuelVapourKind) && (!on.fuelVapourKind || !off.fuelVapourKind || on.fuelVapourKind.some((x, q) => x !== off.fuelVapourKind[q]))) diff.push("fuelVapourKind");
      const statDiff = Object.keys(off.stats).filter((k) => !Object.is(on.stats[k], off.stats[k]));
      // The cells that took mass from a solid: their gas changed (rho or Y) in the off call.
      const took = new Set();
      for (let c = 0; c < off.N; c += 1) {
        if (rho0[c] !== off.rho[c]) took.add(c);
        for (let s = 0; s < NS; s += 1) if (Y0[c * NS + s] !== off.Y[c * NS + s]) took.add(c);
      }
      const Tdiff = [];
      for (let c = 0; c < on.N; c += 1) if (!Object.is(on.T[c], off.T[c])) Tdiff.push(c);
      const outside = Tdiff.filter((c) => !took.has(c));
      const expand = (on.work?.expand === undefined && off.work?.expand === undefined) || (on.work?.expand && off.work?.expand && on.work.expand.every((x, q) => Object.is(x, off.work.expand[q])));
      const ok = !diff.length && !statDiff.length && !outside.length && expand;
      verdict("f", ok, `${sc.id}: fields differing on and off ${diff.length ? diff.join(", ") : "none"}; base stats entries differing ${statDiff.length ? statDiff.join(", ") : "none"} (of ${Object.keys(off.stats).length}); T differs in cells [${Tdiff.join(", ")}], the cells that took mass [${[...took].join(", ")}], ${outside.length} outside them; expansion array ${on.work?.expand === undefined ? "not made" : "made"} on, ${off.work?.expand === undefined ? "not made" : "made"} off`);
      out.push({ id: sc.id, diff, statDiff, Tdiff, took: [...took], outside, dT: Tdiff.map((c) => on.T[c] - off.T[c]) });
    }
  }
  report.checks.f = out;
}

// ------------------------------------------------------------ (d)

/** Runs in the page (serialised by Playwright): each case's one chemistry pass on the GPU, on and off. */
async function gpuSuite({ base, cases, builder }) {
  const buildBox = new Function(`return (${builder})`)();
  const F = await import(base + "flamescapes.js");
  const G = await import(base + "flamescapesGpu.js");
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) return { error: "No WebGPU adapter in this browser." };
  const runner = await G.createGpuRunner(adapter);
  if (!runner) return { error: "createGpuRunner returned null (no device, a limit missing, or the kernels failed to compile)." };
  const info = adapter.info || {};
  const out = { adapter: `${info.vendor || ""} ${info.architecture || ""} ${info.description || ""}`.trim(), cases: [] };
  for (const cs of cases) {
    const row = { id: cs.id };
    for (const [label, ve] of [["on", 1], ["off", 0]]) {
      const sim = buildBox(F, { ...cs.spec, options: { ...cs.spec.options, vapourEnthalpy: ve } });
      const gpu = runner.createSim(sim, {});
      const f = await gpu.chemistryPass({ dt: cs.dt });
      gpu.destroy();
      row[label] = { T: Array.from(f.T), Ts: Array.from(f.Ts), rho: Array.from(f.rho), fuel: Array.from(f.fuelMass), moist: Array.from(f.moisture), kind: Array.from(f.kind) };
    }
    out.cases.push(row);
  }
  return out;
}

async function inChrome(fn, payload) {
  const { chromium } = await import("playwright-core");
  const TYPES = { ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".html": "text/html", ".wasm": "application/wasm" };
  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url, "http://x");
    if (url.pathname === "/" || url.pathname === "/check.html") {
      res.writeHead(200, { "content-type": "text/html" }).end("<!doctype html><meta charset=utf-8><title>Vapour enthalpy check</title>");
      return;
    }
    const file = path.resolve(FRONTEND, "." + decodeURIComponent(url.pathname));
    if (!file.startsWith(FRONTEND)) {
      res.writeHead(403).end();
      return;
    }
    try {
      const body = readFileSync(file);
      res.writeHead(200, { "content-type": TYPES[path.extname(file)] || "application/octet-stream", "cache-control": "no-store" }).end(body);
    } catch {
      res.writeHead(404).end();
    }
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;
  const launchArgs = args.includes("--swiftshader") ? ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"] : [];
  const browser = await chromium.launch({ executablePath: flag("--chrome", "C:/Program Files/Google/Chrome/Application/chrome.exe"), headless: !args.includes("--headed"), args: launchArgs });
  try {
    const page = await browser.newPage();
    page.on("console", (msg) => console.log(`  [page] ${msg.text()}`));
    page.on("pageerror", (error) => console.log(`  [pageerror] ${error.message}`));
    await page.goto(`${origin}/check.html`);
    const r = await page.evaluate(fn, { base: `${origin}/src/core/`, ...payload });
    if (r.error) throw new Error(r.error);
    return r;
  } finally {
    await browser.close();
    server.close();
  }
}

async function checkD() {
  console.log("\n(d) CPU against GPU");
  const out = { stage: [], whole: null, design: null };
  if (GPU_ON && ONLY.has("d")) {
    // 1. One chemistry pass from one state on each path, item on and off: scenes (a)1 to (a)4 on 0.20 m.
    const scenes = scenesFor(0.2, [1, 2, 3, 4]);
    const dt = 0.1;
    let gp = null;
    try {
      gp = await inChrome(gpuSuite, { cases: scenes.map((s) => ({ id: s.id, spec: s.spec, dt })), builder: buildBox.toString() });
    } catch (error) {
      verdict("d", false, `1: the GPU part did not run: ${error.message}`);
    }
    if (gp) {
      reported("d", `1: adapter ${gp.adapter}`);
      for (const sc of scenes) {
        const on = buildBox(F, withOpt(sc.spec, { vapourEnthalpy: 1 }));
        const off = buildBox(F, withOpt(sc.spec, { vapourEnthalpy: 0 }));
        F.chemistryStage(on, dt);
        F.chemistryStage(off, dt);
        const g = gp.cases.find((x) => x.id === sc.id);
        let worst = 0, worstCell = -1, worstRel = 0, n = 0, bad = 0;
        const rows = [];
        for (let c = 0; c < on.N; c += 1) {
          if (on.kind[c] === F.SOLID) continue;
          const dCpu = on.T[c] - off.T[c];
          const dGpu = g.on.T[c] - g.off.T[c];
          const tol = Math.max(1e-3 * Math.abs(dCpu), 8 * ulp32(Math.max(Math.abs(on.T[c]), Math.abs(off.T[c]))));
          const d = Math.abs(dGpu - dCpu);
          n += 1;
          if (d > tol) bad += 1;
          if (d / tol > worst) [worst, worstCell] = [d / tol, c];
          if (dCpu !== 0) worstRel = Math.max(worstRel, d / Math.abs(dCpu));
          rows.push({ c, dCpu, dGpu, tol, TonCpu: on.T[c], TonGpu: g.on.T[c] });
        }
        verdict("d", bad === 0, `1 ${sc.id}: the item's dT on ${n} open cell(s), CPU ${rows.map((r) => fx(r.dCpu, 5)).join(", ")} K, GPU ${rows.map((r) => fx(r.dGpu, 5)).join(", ")} K; worst |GPU - CPU| / tolerance ${fx(worst, 4)} (cell ${worstCell}, tolerance max(1e-3 |dT_CPU|, 8 float32 steps of T)), worst relative ${ex(worstRel)}`);
        const c0 = sc.spec.fuelCell;
        reported("d", `1 ${sc.id}: T on CPU ${on.T[c0]} K, GPU ${g.on.T[c0]} K; T_s on CPU ${on.Ts[c0]} K, GPU ${g.on.Ts[c0]} K; fuel CPU ${on.fuelMass[c0]} kg, GPU ${g.on.fuel[c0]} kg`);
        out.stage.push({ id: sc.id, worst, worstRel, rows });
      }
    }
  } else if (ONLY.has("d")) reported("d", "1 not run (--no-gpu)");
  // 2. and 3. From tools/flamescapes-gpu-check.mjs's files.
  const onFile = flag("--gpu-on", null), offFile = flag("--gpu-off", null);
  if (!ONLY.has("d2")) {
    // Part d2 not asked for.
  } else if (onFile && offFile) {
    // Each may list several files (one a phase), merged.
    const merged = (list) => Object.assign({}, ...list.split(",").map((f) => JSON.parse(readFileSync(f, "utf8"))));
    const on = merged(onFile), off = merged(offFile);
    out.whole = [];
    for (const run of on.agreement?.runs || []) {
      const twin = off.agreement.runs.find((r) => r.label === run.label);
      for (const row of run.rows) {
        const o = twin?.rows.find((r) => r.step === row.step);
        if (!o) {
          verdict("d", false, `2 agreement (${run.label}) step ${row.step}: no row with the item off`);
          continue;
        }
        for (const q of ["max", "p99"]) {
          const ref = Math.max(o.gpu.T[q], row.twin.T[q]);
          const ok = row.gpu.T[q] <= 2 * ref;
          verdict("d", ok, `2 agreement (${run.label}) step ${row.step}: GPU's ${q} |dT| from the CPU, item on, ${ex(row.gpu.T[q])} K against at most twice ${ex(ref)} K (item off ${ex(o.gpu.T[q])} K; the one-ulp twin's, item on, ${ex(row.twin.T[q])} K)`);
          out.whole.push({ phase: "agreement", label: run.label, step: row.step, q, on: row.gpu.T[q], off: o.gpu.T[q], twin: row.twin.T[q], ok });
        }
      }
    }
    for (const row of on.onestep?.rows || []) {
      const o = off.onestep?.rows.find((r) => r.step === row.step);
      if (!o) {
        verdict("d", false, `2 onestep step ${row.step}: no row with the item off`);
        continue;
      }
      const ref = Math.max(o.gpu.T, row.twin.T);
      const ok = row.gpu.T <= 2 * ref;
      verdict("d", ok, `2 onestep from step ${row.step}: GPU's max |dT| from the CPU, item on, ${ex(row.gpu.T)} K against at most twice ${ex(ref)} K (item off ${ex(o.gpu.T)} K; the one-ulp twin's, item on, ${ex(row.twin.T)} K); the phase records the max only`);
      out.whole.push({ phase: "onestep", step: row.step, q: "max", on: row.gpu.T, off: o.gpu.T, twin: row.twin.T, ok });
    }
    // 3. Phase design (the app's design fire through runScene on both paths), reported.
    const brief = (r) => (r ? `released ${(r.released / 1e6).toFixed(2)} MJ, the item's ${r.item ? (r.item.released / 1e6).toFixed(2) : "-"} MJ, peak ${Math.max(...r.hrr).toFixed(0)} kW, head ${r.estimate ?? "-"} s, flame p50 ${r.flame?.p50 ?? "-"} K` : "-");
    for (const row of on.design || []) {
      const o = (off.design || []).find((x) => x.mode === row.mode);
      reported("d", `3 design (${row.mode}), item on: CPU ${brief(row.cpu)}; GPU ${brief(row.gpu)}. Item off: CPU ${brief(o?.cpu)}; GPU ${brief(o?.gpu)}`);
    }
    out.design = { on: on.design ?? null, off: off.design ?? null };
  } else reported("d", "2 and 3 not judged here: give --gpu-on and --gpu-off, tools/flamescapes-gpu-check.mjs --phase agreement/onestep/design --json files with the item on (a copy whose DEFAULTS set vapourEnthalpy 1) and off");
  report.checks.d = out;
}

// ------------------------------------------------------------ (d)2's onestep states, from one state on and off (reported, part dx)

/**
 * Runs in the page: the GPU check's onestep phase (its app scene, bare: no
 * particles or radiation) on the item-on trajectory, and at each checkpoint
 * one step from that one state with the item on and with it off, on the CPU,
 * its one-ulp twin and the GPU: each path's largest |dT| from the CPU and
 * its cell, and the chemistry pass alone (chemistryStage, chemistryPass)
 * at that cell. Not pre-registered: added after (d)2's onestep lines failed,
 * to read whether the item or the state parts the paths.
 */
async function onestepStates({ base, steps }) {
  const V = await import(base + "voxelize.js");
  const F = await import(base + "flamescapes.js");
  const R = await import(base + "flamescapesRun.js");
  const G = await import(base + "flamescapesGpu.js");
  const box = (x0, y0, z0, x1, y1, z1, material) => {
    const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
    const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
    return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material };
  };
  const S = V.MATERIAL.STONE, W = 5, D = 4, H = 2.7, t = 0.2;
  const meshes = [box(-t, -t, -t, W + t, 0, D + t, S), box(-t, H, -t, W + t, H + t, D + t, S), box(-t, 0, -t, W + t, H, 0, S), box(-t, 0, D, W + t, H, D + t, S), box(-t, 0, 0, 0, H, D, S), box(W, 0, 0, W + t, H, 1.5, S), box(W, 0, 2.4, W + t, H, D, S), box(W, 2.0, 1.5, W + t, H, 2.4, S)];
  // The GPU check's own class A fuel and app scene (tools/flamescapes-gpu-check.mjs, appScene and bare).
  const classA = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: true, ignitionTemperature: 300 };
  const scene = R.buildScene({ floors: [meshes[0]], roofs: [meshes[1]], walls: meshes.slice(2) }, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 400000, contentsFuel: classA, ignitionFuel: classA, ventilation: null });
  const sim0 = F.createSolver(scene, { contentsFuel: classA, ignitionFuel: classA, dt: 0.1, maxParticles: 0, emitAbove: 1e9, vapourEnthalpy: 1 });
  const cloneSim = (sim, P) => {
    const c = { ...sim, P: { ...P, seed: 1 }, topo: null, random: V.rng(1), stats: { ...sim.stats }, parts: { ...sim.parts } };
    for (const key of Object.keys(sim)) if (ArrayBuffer.isView(sim[key])) c[key] = sim[key].slice();
    for (const key of Object.keys(sim.parts)) if (ArrayBuffer.isView(sim.parts[key])) c.parts[key] = sim.parts[key].slice();
    for (const k of ["wall", "zones"]) if (sim[k]) {
      c[k] = { ...sim[k] };
      for (const key of Object.keys(sim[k])) if (ArrayBuffer.isView(sim[k][key])) c[k][key] = sim[k][key].slice();
    }
    c.work = {};
    return c;
  };
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) return { error: "No WebGPU adapter in this browser." };
  const runner = await G.createGpuRunner(adapter);
  if (!runner) return { error: "createGpuRunner returned null." };
  const rows = [];
  let s = 0;
  for (const target of steps) {
    while (s < target) { F.step(sim0, 0.1); s += 1; }
    const row = { step: target };
    for (const [label, ve] of [["on", 1], ["off", 0]]) {
      const P = { ...sim0.P, vapourEnthalpy: ve };
      const a = cloneSim(sim0, P), tw = cloneSim(sim0, P);
      for (let c = 0; c < tw.N; c += 1) if (tw.kind[c] !== 2) tw.T[c] = Math.fround(tw.T[c] * (1 + 2 ** -23));
      const gpu = runner.createSim(cloneSim(sim0, P), {});
      F.step(a, 0.1);
      F.step(tw, 0.1);
      gpu.step(0.1);
      const g = await gpu.readFields();
      gpu.destroy();
      let worst = 0, wc = -1, twin = 0;
      for (let c = 0; c < a.N; c += 1) {
        if (a.kind[c] === 2) continue;
        const d = Math.abs(a.T[c] - g.T[c]);
        if (d > worst) [worst, wc] = [d, c];
        twin = Math.max(twin, Math.abs(a.T[c] - tw.T[c]));
      }
      const ca = cloneSim(sim0, P);
      F.chemistryStage(ca, 0.1);
      const gc = runner.createSim(cloneSim(sim0, P), {});
      const fc = await gc.chemistryPass({ dt: 0.1 });
      gc.destroy();
      row[label] = { worst, cell: wc, twin, T: [a.T[wc], g.T[wc]], Ts0: sim0.Ts[wc], Ts: [a.Ts[wc], g.Ts[wc]], fuel0: sim0.fuelMass[wc], chemTs: [ca.Ts[wc], fc.Ts[wc]], chemT: [ca.T[wc], fc.T[wc]] };
    }
    rows.push(row);
  }
  return { cells: scene.grid.cells, rows };
}

async function checkDx() {
  console.log("\n(d) 2, the onestep states: one step from one state, item on and off, on each path (reported, not judged; added after (d)2 failed)");
  const r = await inChrome(onestepStates, { steps: [100, 300, 450, 500, 550, 590] });
  for (const row of r.rows) {
    const f = (x) => `GPU - CPU max ${ex(x.worst)} K in cell ${x.cell} (twin ${ex(x.twin)} K; T CPU ${fx(x.T[0], 3)}, GPU ${fx(x.T[1], 3)} K; T_s before ${fx(x.Ts0, 2)}, after CPU ${fx(x.Ts[0], 2)}, GPU ${fx(x.Ts[1], 2)} K; fuel ${ex(x.fuel0)} kg; the chemistry pass alone T_s CPU ${fx(x.chemTs[0], 4)}, GPU ${fx(x.chemTs[1], 4)} K, T CPU ${fx(x.chemT[0], 4)}, GPU ${fx(x.chemT[1], 4)} K)`;
    reported("d", `2 onestep state at step ${row.step} of the item-on run (${r.cells} cells): item on, ${f(row.on)}; item off from the same state, ${f(row.off)}`);
  }
  report.checks.dx = r;
}

// ------------------------------------------------------------ helpers for (e), (g), (h)

const tmpRoot = mkdtempSync(path.join(os.tmpdir(), "vapour-check-"));
const junction = (target, at) => {
  if (!existsSync(target)) return;
  try {
    symlinkSync(target, at, "junction");
  } catch {
    // An existing link is fine.
  }
};
/** A copy of the working tree's frontend src (and the fingerprint tool), its DEFAULTS' vapourEnthalpy set to `value`. */
function treeCopy(value) {
  const dir = path.join(tmpRoot, `tree-${value}`);
  if (existsSync(dir)) return dir;
  mkdirSync(path.join(dir, "topologicpy-web-frontend"), { recursive: true });
  mkdirSync(path.join(dir, "tools"), { recursive: true });
  cpSync(path.join(FRONTEND, "src"), path.join(dir, "topologicpy-web-frontend/src"), { recursive: true });
  cpSync(path.join(FRONTEND, "package.json"), path.join(dir, "topologicpy-web-frontend/package.json"));
  cpSync(path.join(ROOT, "tools/flamescapes-fingerprint.mjs"), path.join(dir, "tools/flamescapes-fingerprint.mjs"));
  junction(path.join(FRONTEND, "node_modules"), path.join(dir, "topologicpy-web-frontend/node_modules"));
  const file = path.join(dir, "topologicpy-web-frontend/src/core/flamescapes.js");
  const text = readFileSync(file, "utf8");
  const from = "  vapourEnthalpy: 0,";
  if (text.split(from).length !== 2) throw new Error("the DEFAULTS line of vapourEnthalpy was not found once");
  writeFileSync(file, text.replace(from, `  vapourEnthalpy: ${value},`));
  return dir;
}
/** The base revision's tree (git archive), with the worktree's node_modules linked in. */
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
/** The unit suite in a frontend directory, with at most four workers: its counts. */
function unitSuite(frontendDir) {
  const t0 = performance.now();
  const r = spawnSync(process.execPath, ["--test", "--test-concurrency=4", "src/core/*.test.mjs"], { cwd: frontendDir, encoding: "utf8", maxBuffer: 256 * 2 ** 20 });
  const text = `${r.stdout}\n${r.stderr}`;
  // The summary as the tap reporter ("# pass N") or the spec reporter ("ℹ pass N", Node's default) prints it.
  const num = (k) => Number((text.match(new RegExp(`^(?:#|\\u2139) ${k} (\\d+)`, "m")) || [])[1] ?? NaN);
  const failed = [...text.matchAll(/^not ok \d+ - (.+)$/gm), ...text.matchAll(/^\s*✖ (.+)$/gm)].map((m) => m[1]);
  return { tests: num("tests"), pass: num("pass"), fail: num("fail"), failed, seconds: (performance.now() - t0) / 1000 };
}

// ------------------------------------------------------------ (e)

/** heat-closure.mjs's burner room (no contents, the adiabatic walls), as a scene for cells of h m. */
function burnerScene(Vx, FCx, h) {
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
  return {
    scene: { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner: { cells: cellsOf, hrr: [[0, 0], [RAMP, Q], [1e6, Q]], radiantFraction: 0, fuel: FCx.fuelsFor("A").ignitionFuel }, fuels: { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL } },
    fuel: INERT_FUEL,
  };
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
/**
 * A timing leaf of the GPU check: its wall times in ms (a leaf named
 * compileMs, ms, cpuMs, gpuMs, encodeMsPerStep or gpuGridOnlyMs, anything
 * under an `ms` object, as phase full's ms.cpu and ms.gpu) and every leaf of
 * a phase's `timing` list (walls, soot and zones: ms a step on and off).
 */
const TIMING = /(^|\.)(compileMs|ms|cpuMs|gpuMs|encodeMsPerStep|gpuGridOnlyMs)$|(^|\.)ms\.|(^|\.)timing(\[|\.|$)/;

async function checkE() {
  console.log("\n(e) Off is off");
  const out = report.checks.e || {};
  // The fingerprints with the item off (the committed default).
  if (ONLY.has("e")) {
    const fp = spawnSync(process.execPath, [path.join(ROOT, "tools/flamescapes-fingerprint.mjs")], { cwd: ROOT, encoding: "utf8" });
    const got = { pilot: (fp.stdout.match(/pilot: .*fingerprint (\w+)/) || [])[1], design: (fp.stdout.match(/design fire: .*fingerprint (\w+)/) || [])[1] };
    verdict("e", got.pilot === FP.pilot && got.design === FP.design, `tools/flamescapes-fingerprint.mjs (300 steps, item off): ${got.pilot} and ${got.design} against the base's ${FP.pilot} and ${FP.design}`);
    out.fingerprints = got;
  }
  // The unit suite, item off, against the base's count (part eu).
  if (ONLY.has("eu")) {
    const branch = unitSuite(FRONTEND);
    const base = unitSuite(path.join(baseTree(), "topologicpy-web-frontend"));
    verdict("e", branch.fail === 0 && branch.pass === base.pass && branch.tests === base.tests, `the unit suite, item off: ${branch.pass} of ${branch.tests} pass, ${branch.fail} fail, against the base (${BASE_REV}) ${base.pass} of ${base.tests}, ${base.fail} fail${branch.failed.length ? `; failed: ${branch.failed.join("; ")}` : ""}${base.failed.length ? `; base failed: ${base.failed.join("; ")}` : ""} (four workers, ${branch.seconds.toFixed(0)} s and ${base.seconds.toFixed(0)} s)`);
    out.unit = { branch, base };
  }
  // With the item on and no fuel in any cell: heat-closure's burner room, 60 s, every field and stats entry against the base solver.
  if (ONLY.has("e")) await noFuel(out);
  // The GPU check's state comparisons (part eg).
  if (ONLY.has("eg")) gpuOff(out);
  report.checks.e = out;
}

async function noFuel(out) {
  const B = baseTree();
  const Fb = await imp(path.join(B, "topologicpy-web-frontend/src/core"), "flamescapes.js");
  out.burner = [];
  for (const h of [0.2, 0.27, 0.34]) {
    const sims = [];
    for (const [Fx, opts] of [[Fb, {}], [F, { vapourEnthalpy: 1 }]]) {
      const { scene, fuel } = burnerScene(V, FC, h);
      sims.push(Fx.createSolver(scene, { contentsFuel: fuel, ignitionFuel: fuel, seed: 1, wallConvection: 0, emitAbove: 1e9, ...opts }));
    }
    const [base, on] = sims;
    let firstDiff = null;
    let substeps = F.substepsFor(on.P, h, 0, on.P.dt), next = 1;
    while (on.time < 60 - 1e-9) {
      const dt = Math.min(on.P.dt / substeps, next - on.time);
      Fb.step(base, dt);
      F.step(on, dt);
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
    verdict("e", !d.length && !firstDiff, `item on, no fuel: heat-closure's burner room on ${h} m, 60 s (${on.steps} steps), against the base solver (${BASE_REV}) each second and at the end: ${d.length ? `differs in ${d.join(", ")}` : `all ${keys} fields and stats entries bit-identical`}${firstDiff ? `; first difference at ${firstDiff.t} s in ${firstDiff.fields.join(", ")}` : ""}; the item's tallies ${on.stats.vapourEnthalpy} J, ${on.stats.vapourMass} kg`);
    out.burner.push({ h, differ: d, firstDiff, steps: on.steps });
  }
  // With the item on and no fuel: one Steckler test of the suite, against the base solver (--solver-rev). Its full
  // 300 s: at 30 s (--horizon-cap 30, 16.16's length) the suite's Steckler reduction stops the run with "no readings
  // after 200 s" on both sides, and keeps none of its outputs.
  const suite = (extra, file) => spawnSync(process.execPath, [path.join(ROOT, "tools/calibration/validation-suite.mjs"), "--datasets", "steckler", "--cells", "0.34", "--tests", "steckler/14$", "--jobs", "1", "--json", file, ...extra], { cwd: ROOT, encoding: "utf8", maxBuffer: 64 * 2 ** 20 });
  const fBase = path.join(tmpRoot, "steckler-base.json"), fOn = path.join(tmpRoot, "steckler-on.json");
  const rb = suite(["--solver-rev", BASE_REV], fBase);
  const ro = suite(["--vapour-enthalpy"], fOn);
  if (rb.status !== 0 || ro.status !== 0 || !existsSync(fBase) || !existsSync(fOn)) {
    verdict("e", false, `the Steckler runs did not finish: base ${rb.status} ${rb.stderr?.slice(-300)}; on ${ro.status} ${ro.stderr?.slice(-300)}`);
  } else {
    const jb = JSON.parse(readFileSync(fBase, "utf8")), jo = JSON.parse(readFileSync(fOn, "utf8"));
    const lb = leaves(jb.runs), lo = leaves(jo.runs);
    const skip = /(^|\.)(wallSeconds|buildSeconds)$/;
    const differ = [...lb.keys()].filter((k) => !skip.test(k) && !Object.is(lb.get(k), lo.get(k)));
    const ledger = jo.runs[0]?.ledger?.at(-1);
    verdict("e", differ.length === 0 && jb.runs.length === 1 && jb.runs[0].health?.ok === true && jo.runs[0].health?.ok === true, `item on, no fuel: steckler/14 on 0.34 m, 300 s, through the suite with --vapour-enthalpy against --solver-rev ${BASE_REV}: ${lb.size} recorded outputs of the base, ${differ.length} differ${differ.length ? ` (${differ.slice(0, 8).join(", ")})` : ""}, wall times aside (health base ${JSON.stringify(jb.runs[0].health)}, on ${JSON.stringify(jo.runs[0].health)}); the ledger's tallies at ${ledger?.t} s: vapourEnthalpy ${ledger?.vapourEnthalpy} MJ, vapourMassKg ${ledger?.vapourMassKg}, pyrolysisEndotherm ${ledger?.pyrolysisEndotherm} MJ, evaporationHeat ${ledger?.evaporationHeat} MJ`);
    out.steckler = { outputs: lb.size, differ };
  }
}

/** The GPU check's state comparisons, leaf by leaf, timings and the base's own run-to-run differences apart. */
function gpuOff(out) {
  const gb = flag("--gpu-base", null), gr = flag("--gpu-branch", null);
  if (gb && gr) {
    const bases = gb.split(",").map((f) => leaves(JSON.parse(readFileSync(f, "utf8"))));
    const branches = gr.split(",").map((f) => leaves(JSON.parse(readFileSync(f, "utf8"))));
    const timing = (k) => TIMING.test(k);
    const baseOwn = new Set();
    for (let i = 0; i < bases.length; i += 1) for (let j = i + 1; j < bases.length; j += 1) for (const k of new Set([...bases[i].keys(), ...bases[j].keys()])) if (!timing(k) && !Object.is(bases[i].get(k), bases[j].get(k))) baseOwn.add(k);
    const own = new Set(), any = [];
    branches.forEach((br, q) => {
      const d = new Set();
      for (const b of bases) for (const k of new Set([...b.keys(), ...br.keys()])) if (!timing(k) && !Object.is(b.get(k), br.get(k))) d.add(k);
      any.push(d.size);
      for (const k of d) if (!baseOwn.has(k)) own.add(k);
    });
    const total = [...bases[0].keys()].filter((k) => !timing(k)).length;
    verdict("e", own.size === 0, `tools/flamescapes-gpu-check.mjs, item off: ${bases.length} base runs differ from each other in ${baseOwn.size} of ${total} leaves (timings apart); the branch's ${branches.length} run(s) differ from the base runs in ${any.join(", ")} leaves, ${own.size} of them outside the base's own${own.size ? `: ${[...own].slice(0, 10).join(", ")}` : ""}`);
    out.gpu = { baseOwn: [...baseOwn], own: [...own], total, branchDiffers: any };
  } else reported("e", "the GPU check's comparison not judged here: give --gpu-base (two runs of the base) and --gpu-branch (the branch's runs, item off)");
}

// ------------------------------------------------------------ (g)

function checkG() {
  console.log("\n(g) The unit suite with the default set to 1 (a copy of the working tree's src)");
  const dir = treeCopy(1);
  const r = unitSuite(path.join(dir, "topologicpy-web-frontend"));
  verdict("g", r.fail === 0 && r.pass === r.tests, `the unit suite with DEFAULTS.vapourEnthalpy 1: ${r.pass} of ${r.tests} pass, ${r.fail} fail${r.failed.length ? `: ${r.failed.join("; ")}` : ""} (four workers, ${r.seconds.toFixed(0)} s)`);
  report.checks.g = r;
}

// ------------------------------------------------------------ (h)

/** The fingerprint tool's two rooms, 300 steps, with the given solver options: fingerprint and per-stage ms a step. */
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
    out[name] = { fingerprint: fp, ms, chemistry: sim.profile.chemistry / 300, cells: scene.grid.cells, stats: { vapourEnthalpy: sim.stats.vapourEnthalpy, vapourMass: sim.stats.vapourMass, pyrolysisEndotherm: sim.stats.pyrolysisEndotherm, evaporationHeat: sim.stats.evaporationHeat, released: sim.stats.released } };
  }
  return out;
}

function checkH() {
  console.log("\n(h) Speed (reported, not judged; measured on a loaded machine)");
  const runs = [];
  for (const [label, opts] of [["off", {}], ["on", { vapourEnthalpy: 1 }], ["off", {}], ["on", { vapourEnthalpy: 1 }]]) runs.push({ label, ...fingerprintRooms(opts) });
  for (const room of ["pilot", "design"]) {
    const pick = (label) => runs.filter((r) => r.label === label).map((r) => r[room]);
    const [o1, o2] = pick("off"), [n1, n2] = pick("on");
    reported("h", `the fingerprint tool's ${room === "pilot" ? "200 kW pilot room" : "design-fire room"} (${o1.cells} cells, 300 steps), two runs each: chemistry ${fx(o1.chemistry, 3)} and ${fx(o2.chemistry, 3)} ms a step off, ${fx(n1.chemistry, 3)} and ${fx(n2.chemistry, 3)} ms on; the step ${fx(o1.ms, 2)} and ${fx(o2.ms, 2)} ms off, ${fx(n1.ms, 2)} and ${fx(n2.ms, 2)} ms on`);
    reported("e", `with the item on and fuel, the fingerprint of the ${room} room is ${n1.fingerprint} (off ${o1.fingerprint}, the base's ${FP[room]}); the item's tallies over 300 steps: E_in ${fx(n1.stats.vapourEnthalpy, 1)} J, ${ex(n1.stats.vapourMass)} kg, endotherm ${fx(n1.stats.pyrolysisEndotherm, 1)} J, latent ${fx(n1.stats.evaporationHeat, 1)} J`);
  }
  report.checks.h = { runs };
  // tools/backend-bench.mjs's files, if given.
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

// ------------------------------------------------------------ (n)

/** The app's design fire in the fingerprint room, stepped as runScene steps it, for `horizon` s, with the given options and a probe when off. */
function designFire(options, probeOn) {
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
  const scene = R.buildScene(geometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 30000, contentsFuel, ignitionFuel, item, designFire: FC.designFireFor("A", "class"), fireLoad: 780e6, seed: 1 });
  const sim = F.createSolver(scene, { contentsFuel: scene.fuels.contentsFuel, ignitionFuel: scene.fuels.ignitionFuel, embers: false, dt: F.DEFAULTS.dt, seed: 1, ...options });
  const probe = probeOn ? attachProbe(sim) : null;
  const stepFn = probe ? probe.wrapStep : (dt) => F.step(sim, dt);
  const frameSeconds = 5, K = Math.round(HORIZON / frameSeconds), dt = sim.P.dt;
  let speed = 0, health = null;
  const frames = [];
  let prev = { released: 0, gain: 0, Ein: 0 };
  const t0 = performance.now();
  for (let k = 0; k < K; k += 1) {
    const end = (k + 1) * frameSeconds;
    const substeps = F.substepsFor(sim.P, sim.grid.h, speed, dt);
    while (sim.time < end - 1e-9) stepFn(Math.min(dt / substeps, end - sim.time));
    const reading = F.healthReadings(sim, sim.grid, sim.P, sim.V);
    speed = reading.maxSpeed;
    const v = F.healthVerdict(reading, sim.stats.released + sim.stats.pilotHeat);
    if (!v.ok) {
      health = { ...v, time: end };
      break;
    }
    const put = sim.stats.released + sim.stats.pilotHeat;
    if (probe) {
      const T = probe.totals;
      frames.push({ t: end, released: put - prev.released, gain: T.gain - prev.gain, Ein: T.Ein - prev.Ein });
      prev = { released: put, gain: T.gain, Ein: T.Ein };
    }
  }
  return { sim, probe, frames, health, seconds: (performance.now() - t0) / 1000, cells: scene.grid.cells };
}

function checkN() {
  console.log(`\n(n) The energy the present rule creates in the app's design fire (fingerprint room, class A, ${HORIZON} s; reported)`);
  const off = designFire({}, true);
  const T = off.probe.totals;
  const put = off.sim.stats.released + off.sim.stats.pilotHeat;
  const net = T.gain - T.Ein;
  const shares = off.frames.filter((f) => f.released > 0).map((f) => (f.gain - f.Ein) / f.released).sort((a, b) => a - b);
  const gainShares = off.frames.filter((f) => f.released > 0).map((f) => f.gain / f.released).sort((a, b) => a - b);
  const med = (a) => (a.length ? a[a.length >> 1] : NaN);
  const contentsHeat = off.sim.stats.released - (off.sim.burner?.released ?? 0);
  verdict("n", T.mismatched === 0, `the probe's copy did what the run's solids did: ${T.mismatched} cell-steps differ in T_s, fuel, water or inertC, of ${T.steps} chemistry stages`);
  reported("n", `item off, ${off.cells} cells, ${off.health ? `stopped at ${off.health.time} s (${off.health.reason})` : `${HORIZON} s`}, ${off.sim.steps} steps (${off.seconds.toFixed(0)} s): released ${MJ(put)} (the contents' own ${MJ(contentsHeat)})`);
  reported("n", `the gas's gain under the present rule (the solids' mass at the gas's temperature) ${MJ(T.gain)} (${pct(T.gain / put)} of the heat released, ${pct(T.gain / contentsHeat)} of the contents' own); the pyrolysate's alone, 2051 dPy (T_g - Ta), ${MJ(T.gainPyrolysate)} (${pct(T.gainPyrolysate / put)}; 16.15: 37.1 MJ, 5.8 %); per 5 s frame, gain median ${pct(med(gainShares))}, at most ${pct(gainShares.at(-1))}`);
  reported("n", `what the solids gave up with that mass, E_in, ${MJ(T.Ein)} (${pct(T.Ein / put)}), destroyed by the present rule`);
  reported("n", `the net energy the present rule creates, gain less E_in: ${MJ(net)} (${pct(net / put)} of the heat released, ${pct(net / contentsHeat)} of the contents' own); per 5 s frame, median ${pct(med(shares))}, from ${pct(shares[0])} to ${pct(shares.at(-1))}; the mass ${ex(T.mass)} kg, endotherm ${MJ(T.endotherm)}, latent heats ${MJ(T.latent)}. Not counted: the gas the vapour displaces in an open region, removed with its heat at the density stage (item 16's)`);
  const on = designFire({ vapourEnthalpy: 1 }, false);
  const so = on.sim.stats;
  const putOn = so.released + so.pilotHeat;
  reported("n", `item on, the same fire: ${on.health ? `stopped at ${on.health.time} s (${on.health.reason})` : `${HORIZON} s`}, ${on.sim.steps} steps (${on.seconds.toFixed(0)} s): released ${MJ(putOn)}; the four tallies: vapourEnthalpy ${MJ(so.vapourEnthalpy)}, vapourMass ${so.vapourMass.toFixed(3)} kg, pyrolysisEndotherm ${MJ(so.pyrolysisEndotherm)}, evaporationHeat ${MJ(so.evaporationHeat)}`);
  report.checks.n = { off: { cells: off.cells, steps: off.sim.steps, seconds: off.seconds, health: off.health, released: put, contents: contentsHeat, totals: { ...T, byStep: undefined, last: undefined }, net, frames: off.frames }, on: { steps: on.sim.steps, seconds: on.seconds, health: on.health, released: putOn, stats: { vapourEnthalpy: so.vapourEnthalpy, vapourMass: so.vapourMass, pyrolysisEndotherm: so.pyrolysisEndotherm, evaporationHeat: so.evaporationHeat } } };
}

// ------------------------------------------------------------ (b)

function checkB() {
  console.log("\n(b) Energy closure in the solver's ledger (heat-closure.mjs's contents case; reported, not judged: 16.17, decision 6)");
  const run = (extra, file) => spawnSync(process.execPath, [path.join(ROOT, "tools/calibration/heat-closure.mjs"), "--cells", "0.20,0.27,0.34", "--json", file, ...extra], { cwd: ROOT, encoding: "utf8", maxBuffer: 64 * 2 ** 20 });
  const fOn = path.join(tmpRoot, "closure-on.json"), fOff = path.join(tmpRoot, "closure-off.json");
  const a = run(["--cases", "burner,contents"], fOn);
  const b = run(["--cases", "contents", "--solver", "vapourEnthalpy=0"], fOff);
  if (a.status !== 0 || b.status !== 0) {
    reported("b", `heat-closure did not finish: ${a.stderr?.slice(-300)} ${b.stderr?.slice(-300)}`);
    return;
  }
  const on = JSON.parse(readFileSync(fOn, "utf8")).results, off = JSON.parse(readFileSync(fOff, "utf8")).results;
  for (const h of [0.2, 0.27, 0.34]) {
    const c = on.find((r) => r.case === "contents" && Math.abs(r.cell - h) < 1e-9), bu = on.find((r) => r.case === "burner" && Math.abs(r.cell - h) < 1e-9), o = off.find((r) => r.case === "contents" && Math.abs(r.cell - h) < 1e-9);
    for (const t of ["30", "60"]) {
      const r = c?.rows[t], q = bu?.rows[t], s = o?.rows[t];
      if (!r) continue;
      reported("b", `${h} m at ${t} s, item on: closure ${r.closure} (gas ${r.gas}, contents ${r.contents}, left ${r.left}, endotherm and latent heats ${r.sinks}; released ${r.releasedMJ} MJ, the contents' ${r.contentsReleasedMJ} MJ; E_in ${r.vapourEnthalpyMJ} MJ with ${r.vapourMassKg} kg), against the band 0.9 to 1.0, not judged; the burner case ${q?.closure}; item off, without the two sinks, ${s?.closure} (gas ${s?.gas}, contents ${s?.contents}); soot budget on ${r.soot.closure}, off ${s?.soot.closure}`);
    }
  }
  report.checks.b = { on, off };
}

// ------------------------------------------------------------ run

const t0 = performance.now();
console.log(`Item 15 checks: ambient ${TA} K, cells ${CELLS.join(", ")} m, base ${BASE_REV}; species cp ${CPK.join(", ")} J/(kg K), nitrogen ${CP_N2}`);
try {
  if (ONLY.has("c")) checkC();
  if (ONLY.has("f")) checkF();
  if (ONLY.has("a")) checkA();
  if (ONLY.has("d") || ONLY.has("d2")) await checkD();
  if (ONLY.has("dx")) await checkDx();
  if (ONLY.has("b")) checkB();
  if (ONLY.has("h")) checkH();
  if (ONLY.has("e") || ONLY.has("eu") || ONLY.has("eg")) await checkE();
  if (ONLY.has("g")) checkG();
  if (ONLY.has("n")) checkN();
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
console.log(`\nVerdicts (16.16's checks as 16.17 reads them; (b), (h) and (n) reported): ${counts.pass} PASS, ${counts.fail} FAIL, ${counts.reported} reported`);
for (const [k, v] of Object.entries(verdicts)) console.log(`  (${k}) ${v ? "PASS" : "FAIL"}`);
console.log(`${report.seconds.toFixed(1)} s`);
const json = flag("--json", null);
if (json) writeFileSync(json, JSON.stringify(report, null, 1));
