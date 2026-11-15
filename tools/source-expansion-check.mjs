#!/usr/bin/env node
/**
 * Item 16's checks (wiki/research/fire-calibration-plan-2026-11-11.md 16.19,
 * read with the coordinator's decisions 16.20): the gas a source adds pushes
 * out the gas it displaces (flamescapes.js sourceExpansion, moleChange,
 * expansionEnd). Every judged line prints PASS or FAIL with its figure, its
 * reference and its tolerance; REPORT lines are reported and not judged. No
 * measured datum enters any check: the references are closed forms in
 * float64 from the solver's own constants, or the base read from git.
 *
 *   (a) a closed box: the pressure is set by the added mass, on and off; with
 *       pressureZones 0 reported.
 *   (b) an open box: the outflow through its opening equals the source's
 *       volume flow, with the projection at 1000 sweeps and tolerance 0 (16.20,
 *       decision 3); the solver's own 30 sweeps and 1e-3 m/s reported beside,
 *       and the item off.
 *   (c) the moles of each source: moleChange and changeGas's term against the
 *       closed forms; gas-phase combustion through the chemistry stage; the
 *       burner.
 *   (d) mass and energy closure in (b)'s box; the item off reported.
 *       heat-closure.mjs's cases (d)4 are run apart, with --solver
 *       sourceExpansion=1.
 *   (e) CPU against GPU, in Chrome (playwright-core, as
 *       flamescapes-gpu-check.mjs): (e)1 the item's change of the expansion
 *       after one step from one state in four scenes; (e)2 the GPU check's
 *       agreement and onestep phases, the item on beside off, the largest and
 *       99th percentile |dT|. Its design phase is reported from the GPU check
 *       itself (16.20, decision 4).
 *   (f) off is off: a validation burner box (and a sooty fuel beside it), 300
 *       steps, every field and stats entry against the base read from git;
 *       sourceExpansion 1 with expansion 0 against the base with expansion 0;
 *       heat-closure's mix box (no source) with the item on against the base,
 *       on the CPU here and on the GPU in Chrome. The fingerprints, the unit
 *       suite and the GPU check's comparison are run apart.
 *   (h) speed, reported: the fingerprint tool's two rooms, on and off, by stage.
 *   (i) with item 15, when the solver has it (vapourMix): one chemistry stage in
 *       item 15's scenes (a)1 to (a)4 (16.16) in the four settings of the two
 *       switches (16.20, decision 5: judged).
 *
 *   node tools/source-expansion-check.mjs [--only a,b,c,d,e,f,h,i] [--base-rev 22c163f]
 *        [--json out.json] [--chrome path] [--swiftshader] [--headed]
 */
import { execFileSync } from "node:child_process";
import http from "node:http";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..");
const FRONTEND = path.join(ROOT, "topologicpy-web-frontend");
const CORE = path.join(FRONTEND, "src", "core");
const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
};
const ONLY = new Set(flag("--only", "a,b,c,d,e,f,h,i").split(","));
const BASE_REV = flag("--base-rev", "22c163f");
const imp = (dir, f) => import(pathToFileURL(path.join(dir, f)).href);
const F = await imp(CORE, "flamescapes.js");
const V = await imp(CORE, "voxelize.js");
const FC = await imp(CORE, "fireClasses.js");
const { NS, SPECIES, MOLAR, SOLID, R_GAS, P_AMBIENT, DEFAULTS } = F;
const MOLAR_N2 = 0.028; // flamescapes.js MOLAR_N2 (not exported)
const CP_GAS = 1040; // CP[CO] and CP_N2: the checks' gas is N2 and CO
const TA = DEFAULTS.ambient;
const t0 = Date.now();

// ---------------------------------------------------------------- output

const lines = [];
let passed = 0, failed = 0;
const fmt = (x) => (typeof x !== "number" ? String(x) : x === 0 ? "0" : !Number.isFinite(x) ? String(x) : Math.abs(x) >= 1e5 || Math.abs(x) < 1e-3 ? x.toExponential(4) : +x.toPrecision(6) + "");
function judge(check, label, ok, figure, reference, tolerance, extra = {}) {
  lines.push({ check, label, verdict: ok ? "PASS" : "FAIL", figure, reference, tolerance, ...extra });
  if (ok) passed += 1;
  else failed += 1;
  console.log(`${ok ? "PASS" : "FAIL"} (${check}) ${label}: ${fmt(figure)}; reference ${fmt(reference)}; tolerance ${fmt(tolerance)}`);
}
function report(check, label, text, data = {}) {
  lines.push({ check, label, verdict: "REPORT", text, ...data });
  console.log(`REPORT (${check}) ${label}: ${text}`);
}

// ---------------------------------------------------------------- scenes by hand

const at = (g, i, j, k) => i + g.nx * (j + g.ny * k);
const uAt = (g, i, j, k) => i + (g.nx + 1) * (j + g.ny * k);
const ijk = (g, c) => [c % g.nx, Math.floor(c / g.nx) % g.ny, Math.floor(c / (g.nx * g.ny))];
const INERT_FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
// 16.19's common settings: no buoyancy, no confinement, no radiation, no exchange between cells but by the flow.
const COMMON = { dt: 0.1, seed: 1, gravity: 0, vorticity: 0, emitAbove: 1e9, wallConvection: 0, conductivity: 0, diffusivity: 0 };

/** A grid of nx x ny x nz cells of h m, stone (INERT[0]) where solidAt(i, j, k). */
function handScene(nx, ny, nz, h, solidAt = () => false, extra = {}) {
  const N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * V.MATERIALS);
  const solid = new Uint8Array(N);
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    if (!solidAt(i, j, k)) continue;
    const c = at(grid, i, j, k);
    solid[c] = 1;
    fraction[c * V.MATERIALS] = 1;
  }
  return { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, ...extra };
}

/** Every open cell at T with mass fractions Y (null: nitrogen), its density the gas law's at ambient pressure. */
function setGas(sim, T, Y = null, keep = () => true) {
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === SOLID || !keep(c)) continue;
    sim.T[c] = T;
    for (let q = 0; q < NS; q += 1) sim.Y[c * NS + q] = Y ? Y[q] ?? 0 : 0;
    sim.rho[c] = F.gasDensity(sim.T[c], sim.Y, c * NS);
  }
}

/** A gas cell's moles from its stored state, the closed form of 16.19 point 2. */
function cellMoles(sim, c) {
  const m = sim.rho[c] * sim.V;
  let n = 0, rest = m;
  for (let q = 0; q < NS; q += 1) {
    const mq = sim.Y[c * NS + q] * m;
    n += mq / MOLAR[q];
    rest -= mq;
  }
  return n + Math.max(0, rest) / MOLAR_N2;
}

/** Moles a kilogram of fuel burnt adds: products less its oxygen (and less the vapour itself when `vapour`). */
const molesPerKg = (st, vapour) => (vapour ? -1 / MOLAR[SPECIES.FUEL] : 0) - st.o2 / MOLAR[SPECIES.O2] + st.co2 / MOLAR[SPECIES.CO2] + st.co / MOLAR[SPECIES.CO] + st.soot / MOLAR[SPECIES.SOOT] + st.h2o / MOLAR[SPECIES.H2O];

// ---------------------------------------------------------------- (a) a closed box

function checkA() {
  const gamma = CP_GAS / (CP_GAS - R_GAS / MOLAR_N2);
  report("a", "gamma", `${gamma.toFixed(6)} from c_p 1040 J/(kg K) and M 0.028 kg/mol (plan: 1.399627)`);
  for (const h of [0.2, 0.34]) {
    const runs = {};
    for (const [label, on, zones] of [["on", 1, 1], ["off", 0, 1], ["on, pressureZones 0", 1, 0], ["off, pressureZones 0", 0, 0]]) {
      const scene = handScene(8, 8, 8, h, (i, j, k) => i === 0 || i === 7 || k === 0 || k === 7 || j === 7);
      const sim = F.createSolver(scene, { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, ...COMMON, pressureZones: zones, leakage: [], sourceExpansion: on });
      setGas(sim, TA);
      const g = sim.grid;
      const src = at(g, 3, 3, 3);
      const Ta = sim.T[src]; // the stored ambient, float32
      const open = [];
      for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== SOLID) open.push(c);
      const Z = zones ? F.zoneState(sim) : null;
      let M0 = 0;
      for (const c of open) M0 += sim.rho[c] * sim.V;
      if (Z) M0 = Z.mass[0];
      const d = 5e-5 * M0;
      const delta = new Float64Array(NS);
      delta[SPECIES.CO] = d;
      const r = { M0, d, cells: open.length, pi: [], e1: 0, e2: 0, e2at: 0, e3: 0, massRatio: [], vanished: 0 };
      for (let k = 1; k <= 1000; k += 1) {
        F.changeGas(sim, src, delta);
        F.step(sim, 0.1);
        const Mk = M0 + k * d;
        const Rk = 4 * k * 2 ** -24;
        // 3: what the projection is asked, summed over the region, against the sum of |D|.
        const D = sim.work.expand, used = sim.work.expandUsed;
        let su = 0, sd = 0;
        for (const c of open) {
          su += used[c];
          sd += Math.abs(D[c]);
        }
        r.e3 = Math.max(r.e3, sd > 0 ? Math.abs(su) / sd : Math.abs(su) > 0 ? Infinity : 0);
        if (Z) {
          r.e1 = Math.max(r.e1, Math.abs(sim.zones.mass[0] - Mk) / M0);
          const pik = (Mk / M0) ** gamma, Tk = Ta * (Mk / M0) ** (gamma - 1);
          let e = Math.abs(sim.zones.pi[0] / pik - 1);
          for (const c of open) e = Math.max(e, Math.abs(sim.T[c] / Tk - 1));
          if (e / Rk > r.e2 / (r.e2at || 1)) {
            r.e2 = e;
            r.e2at = Rk;
          }
          r.pi.push(sim.zones.pi[0]);
          if (k === 1000) Object.assign(r, { piEnd: sim.zones.pi[0], piRef: pik, TEnd: sim.T[at(g, 1, 0, 1)], TRef: Tk, TSrc: sim.T[src] });
        } else {
          let m = 0, law = 0;
          for (const c of open) {
            m += sim.rho[c] * sim.V;
            law += F.gasDensity(sim.T[c], sim.Y, c * NS) * sim.V;
          }
          r.massRatio.push(m / law);
          if (k === 1000) Object.assign(r, { massEnd: m, injected: 1000 * d, TEnd: sim.T[src] });
        }
      }
      runs[label] = r;
    }
    const on = runs.on, off = runs.off;
    for (const [label, r] of [["on", on], ["off", off]]) {
      judge("a1", `${h} m, item ${label}: |Z.mass - (M0 + k d)| / M0, worst of 1000 steps (M0 ${r.M0.toFixed(4)} kg)`, r.e1 <= 1e-12, r.e1, 0, 1e-12);
      judge("a2", `${h} m, item ${label}: pi and every cell's T against the rigid vessel, worst relative error over R_k (at its R_k)`, r.e2 <= r.e2at, r.e2, 0, r.e2at, { piEnd: r.piEnd, piRef: r.piRef, TEnd: r.TEnd, TRef: r.TRef });
      report("a2", `${h} m, item ${label}, step 1000`, `pi ${r.piEnd.toFixed(6)} (reference ${r.piRef.toFixed(6)}, ${((r.piEnd - 1) * P_AMBIENT).toFixed(1)} Pa above ambient); T ${r.TEnd.toFixed(3)} K (reference ${r.TRef.toFixed(3)} K; the source cell ${r.TSrc.toFixed(3)} K)`);
      judge("a3", `${h} m, item ${label}: |sum over the region of expandUsed| / sum |D|, worst step`, r.e3 <= 1e-12, r.e3, 0, 1e-12);
    }
    let e4 = 0, e4at = 0;
    for (let k = 1; k <= 1000; k += 1) {
      const Rk = 4 * k * 2 ** -24, e = Math.abs(on.pi[k - 1] / off.pi[k - 1] - 1);
      if (e / Rk > e4 / (e4at || 1)) {
        e4 = e;
        e4at = Rk;
      }
    }
    judge("a4", `${h} m: pi on against pi off, worst relative difference over R_k (at its R_k)`, e4 <= e4at, e4, 0, e4at);
    for (const label of ["on, pressureZones 0", "off, pressureZones 0"]) {
      const r = runs[label];
      const lo = Math.min(...r.massRatio), hi = Math.max(...r.massRatio);
      report("a", `${h} m, item ${label}`, `the region's gas mass over the gas law's at ambient pressure: ${lo.toFixed(9)} to ${hi.toFixed(9)}; ${r.injected.toExponential(4)} kg injected, the region holds ${r.massEnd.toFixed(6)} kg at step 1000 (${r.M0.toFixed(6)} at the start): the source's mass vanished; |sum used| / sum |D| at most ${fmt(r.e3)}`);
    }
  }
}

// ---------------------------------------------------------------- (b) and (d): the open box

/** 16.19 (b)'s room: 12 x 8 x 10 cells, a room of 6 x 5 x 6 open cells in walls one cell thick, an opening 2 cells wide and 3 high in its x-high wall. */
function openBox(h) {
  const solidAt = (i, j, k) => {
    const inX = i >= 1 && i <= 8, inZ = k >= 1 && k <= 8, inY = j <= 5;
    let s = ((i === 1 || i === 8) && inY && inZ) || ((k === 1 || k === 8) && inY && inX) || (j === 5 && inX && inZ);
    if (i === 8 && j <= 2 && (k === 4 || k === 5)) s = false;
    return s;
  };
  return handScene(12, 8, 10, h, solidAt);
}

function runOpenBox(h, x, on, { T0 = TA, own = false } = {}) {
  const scene = openBox(h);
  const projection = own ? {} : { projection: 1000, projectionTolerance: 0 };
  const sim = F.createSolver(scene, { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, ...COMMON, sourceExpansion: on, ...projection });
  setGas(sim, T0);
  if (T0 !== TA) for (let c = 0; c < sim.N; c += 1) sim.Ts[c] = T0;
  const g = sim.grid;
  const room = [], src = [], faces = [];
  for (let k = 2; k <= 7; k += 1) for (let j = 0; j <= 4; j += 1) for (let i = 2; i <= 7; i += 1) room.push(at(g, i, j, k));
  for (const k of [4, 5]) for (const j of [1, 2]) for (const i of [4, 5]) src.push(at(g, i, j, k));
  for (const k of [4, 5]) for (const j of [0, 1, 2]) faces.push({ f: uAt(g, 8, j, k), c: at(g, 7, j, k) });
  const isSrc = new Set(src);
  const V3 = sim.V, A = h * h, dt = 0.1;
  const r = { b1: 0, b2: 0, b3: 0, d1: 0, d1mass: 0, d2: 0, d2heat: 0, flow: [], massOut: [], deleted: [], deletedHeat: [] };
  let mass300 = 0, heat300 = 0;
  const roomMass = () => room.reduce((s, c) => s + sim.rho[c] * V3, 0);
  const roomHeat = () => room.reduce((s, c) => s + sim.rho[c] * V3 * F.mixtureCp(sim.Y, c * NS) * (sim.T[c] - TA), 0);
  for (let s = 1; s <= 400; s += 1) {
    // The tool's steady source: a share x of each source cell's moles, as CO, at the cell's temperature.
    const inj = new Map();
    let injected = 0, injectedHeat = 0;
    const before = roomMass();
    for (const c of src) {
      const n = cellMoles(sim, c);
      const d = x * n * MOLAR[SPECIES.CO];
      const delta = new Float64Array(NS);
      delta[SPECIES.CO] = d;
      inj.set(c, { n, d, xc: d / MOLAR[SPECIES.CO] / n, T: sim.T[c] });
      F.changeGas(sim, c, delta);
      injected += d;
      injectedHeat += d * CP_GAS * (sim.T[c] - TA);
    }
    F.step(sim, dt);
    const D = sim.work.expand;
    let Q = 0, massOut = 0, heatOut = 0;
    for (const { f, c } of faces) {
      Q += sim.u[f] * A;
      massOut += sim.rho[c] * sim.u[f] * A * dt;
      heatOut += sim.rho[c] * F.mixtureCp(sim.Y, c * NS) * (sim.T[c] - TA) * sim.u[f] * A * dt;
    }
    let DV = 0, Vdot = 0, refMass = 0, refHeat = 0;
    for (const c of room) DV += D[c] * V3;
    for (const [, q] of inj) {
      Vdot += ((q.d / dt) * R_GAS * q.T) / (P_AMBIENT * MOLAR[SPECIES.CO]);
      refMass += q.n * MOLAR[SPECIES.CO] * Math.log1p(q.xc);
      refHeat += q.d * CP_GAS * (q.T - TA) * (Math.log1p(q.xc) / q.xc);
    }
    if (s === 300) {
      mass300 = roomMass();
      heat300 = roomHeat();
    }
    r.flow.push(Q);
    r.deleted.push(before + injected - roomMass() - massOut);
    r.deletedHeat.push(injectedHeat - heatOut);
    if (s <= 300) continue;
    for (const c of room) {
      const ref = isSrc.has(c) ? Math.log1p(inj.get(c).xc) : 0;
      r.b1 = Math.max(r.b1, Math.abs(D[c] * dt - ref));
    }
    r.b2 = Math.max(r.b2, Math.abs(Q - DV) / Math.abs(DV || 1e-300));
    r.b3 = Math.max(r.b3, Math.abs(Q - Vdot) / Vdot);
    r.d1 = Math.max(r.d1, Math.abs(massOut - refMass) / refMass);
    r.d1mass = Math.max(r.d1mass, Math.abs(roomMass() / mass300 - 1));
    if (T0 !== TA) {
      r.d2 = Math.max(r.d2, Math.abs(heatOut - refHeat) / refHeat);
      r.d2heat = Math.max(r.d2heat, Math.abs(roomHeat() / heat300 - 1));
    }
    if (s === 400) Object.assign(r, { Q, Vdot, DV, massOut, refMass, heatOutW: heatOut / dt, refHeatW: refHeat / dt, mdot: injected / dt, sweeps: sim.stats.sweeps });
  }
  return r;
}

function checkBD() {
  for (const h of [0.2, 0.34]) {
    for (const x of [1e-3, 1e-2]) {
      const tag = `${h} m, x ${x}`;
      const on = runOpenBox(h, x, 1);
      judge("b1", `${tag}: every room cell's D dt against ln(1 + x_c) (0 off the sources), worst absolute error, steps 301 to 400`, on.b1 <= 2 ** -23, on.b1, 0, 2 ** -23);
      judge("b2", `${tag}: the opening's flow against the room's sum of D V, worst relative error (flow ${on.Q.toExponential(4)} m^3/s at step 400)`, on.b2 <= 1e-4, on.b2, 0, 1e-4);
      judge("b3", `${tag}: the opening's flow against V-dot = m-dot R T / (p M_CO) (${on.Vdot.toExponential(4)} m^3/s; m-dot ${(on.mdot / 8).toExponential(4)} kg/s a cell), worst relative error`, on.b3 <= x / 2 + 2e-4, on.b3, 0, x / 2 + 2e-4);
      report("b", `${tag}`, `step 400: flow out ${on.Q.toExponential(4)} m^3/s, asked ${on.DV.toExponential(4)}, V-dot ${on.Vdot.toExponential(4)}; mean speed in the opening ${(on.Q / (6 * h * h)).toFixed(4)} m/s; ${on.sweeps} sweeps`);
      judge("d1", `${tag}: the mass carried out against sum n0 M_CO ln(1 + x_c), worst relative error`, on.d1 <= 1e-4, on.d1, 0, 1e-4);
      judge("d1", `${tag}: the room's gas mass against its step-300 value, worst relative change`, on.d1mass <= 1e-6, on.d1mass, 0, 1e-6);
      const hot = runOpenBox(h, x, 1, { T0: 600 });
      judge("d2", `${tag}, 600 K: the sensible heat carried out against m-dot dt c_p (600 - Ta) ln(1 + x)/x (${hot.refHeatW.toFixed(1)} W), worst relative error`, hot.d2 <= 1e-4, hot.d2, 0, 1e-4);
      judge("d2", `${tag}, 600 K: the room's sensible heat against its step-300 value, worst relative change`, hot.d2heat <= 1e-6, hot.d2heat, 0, 1e-6);
      report("d2", `${tag}, 600 K`, `step 400: heat carried out ${hot.heatOutW.toFixed(2)} W against ${hot.refHeatW.toFixed(2)} W; m-dot ${hot.mdot.toExponential(4)} kg/s`);
      const own = runOpenBox(h, x, 1, { own: true });
      report("b", `${tag}, the solver's own projection (30 sweeps, 1e-3 m/s)`, `D dt worst error ${fmt(own.b1)}; flow against sum D V ${fmt(own.b2)}; against V-dot ${fmt(own.b3)}; mass carried out ${fmt(own.d1)}; ${own.sweeps} sweeps at step 400`);
      const off = runOpenBox(h, x, 0);
      const offHot = runOpenBox(h, x, 0, { T0: 600 });
      const mx = (a) => Math.max(...a.slice(300).map(Math.abs));
      const mean = (a) => a.slice(300).reduce((s, v) => s + v, 0) / 100;
      report("b", `${tag}, item off`, `largest |flow out| over steps 301 to 400 ${fmt(mx(off.flow))} m^3/s; the reset deleted ${mean(off.deleted).toExponential(4)} kg a step, against ${(off.mdot * 0.1).toExponential(4)} kg injected`);
      report("d3", `${tag}, item off`, `largest |flow out| ${fmt(mx(off.flow))} m^3/s, mass deleted a step ${mean(off.deleted).toExponential(4)} kg; at 600 K largest |flow| ${fmt(mx(offHot.flow))} m^3/s and the heat deleted a step ${mean(offHot.deletedHeat).toExponential(4)} J (the injected mass's sensible heat ${(offHot.mdot * 0.1 * CP_GAS * (600 - TA)).toExponential(4)} J)`);
    }
  }
}

// ---------------------------------------------------------------- (c) the moles of each source

function checkC() {
  const classA = FC.FIRE_CLASSES.A.fuel, classB = FC.FIRE_CLASSES.B.fuel;
  const stM = F.stoichiometry(F.METHANE), stA = F.stoichiometry(classA), stB = F.stoichiometry(classB);
  const products = (st, dm, vapour) => {
    const d = new Float64Array(NS);
    d[SPECIES.O2] = -st.o2 * dm;
    d[SPECIES.CO2] = st.co2 * dm;
    d[SPECIES.CO] = st.co * dm;
    d[SPECIES.SOOT] = st.soot * dm;
    d[SPECIES.H2O] = st.h2o * dm;
    if (vapour) d[SPECIES.FUEL] = -dm;
    return d;
  };
  const only = (pairs) => {
    const d = new Float64Array(NS);
    for (const [s, v] of pairs) d[s] = v;
    return d;
  };
  const air = { [SPECIES.O2]: 0.232 };
  const cases = [
    ["i", "air, 1000 K: the burner's products of 10 mg of METHANE", 1000, air, products(stM, 1e-5, false), [0.097493, 5.9521e-4, 6.0866e-3]],
    ["ii", "Y_F 0.02, Y_O2 0.20, 1200 K: 1 mg of class A vapour burnt", 1200, { [SPECIES.FUEL]: 0.02, [SPECIES.O2]: 0.2 }, products(stA, 1e-6, true), [0.081244, 4.8906e-6, 6.0195e-5]],
    ["iii", "the same: 1 mg of class B vapour burnt", 1200, { [SPECIES.FUEL]: 0.02, [SPECIES.O2]: 0.2 }, products(stB, 1e-6, true), [0.081244, 1.4851e-5, 1.8278e-4]],
    ["iv", "N2, 600 K: 9 mg of vapour and 1 mg of soot", 600, {}, only([[SPECIES.FUEL, 9e-6], [SPECIES.SOOT, 1e-6]]), [0.16249, 3.8333e-4, 2.3564e-3]],
    ["v", "air, 400 K: 10 mg of steam", 400, air, only([[SPECIES.H2O, 1e-5]]), [0.24373, 5.5556e-4, 2.2768e-3]],
    ["vi", "Y_soot 0.01, Y_O2 0.22, 500 K: 1 mg of soot deposited", 500, { [SPECIES.SOOT]: 0.01, [SPECIES.O2]: 0.22 }, only([[SPECIES.SOOT, -1e-6]]), [0.19499, -8.3333e-5, -4.2747e-4]],
    ["vii", "Y_O2 1e-4, 800 K: class A's products of 1 mg oxidised, O2 clamped", 800, { [SPECIES.O2]: 1e-4 }, products(stA, 1e-6, false), [0.12187, 7.0726e-5, 5.8019e-4]],
  ];
  for (const h of [0.2, 0.34]) {
    for (const [id, label, T, Yset, delta, plan] of cases) {
      const scene = handScene(3, 3, 3, h);
      const sim = F.createSolver(scene, { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, ...COMMON, sourceExpansion: 1 });
      const Y = new Array(NS).fill(0);
      for (const [s, v] of Object.entries(Yset)) Y[s] = v;
      setGas(sim, T, Y);
      const c = at(sim.grid, 1, 1, 1);
      const mass = sim.rho[c] * sim.V;
      // The references, point 2's closed forms in float64 from the mass the cell holds (its stored density
      // times V): n its mass times the gas law's moles a kg, sum Y_q/M_q and the nitrogen the rest; dn from
      // the changes with changeGas's clamp. The gas law's own n, pV/(RT) at the stored T, is reported beside:
      // it differs by the float32 rounding of the stored density.
      let inv = 0, rest = 1;
      for (let q = 0; q < NS; q += 1) {
        inv += sim.Y[c * NS + q] / MOLAR[q];
        rest -= sim.Y[c * NS + q];
      }
      const nRef = mass * (inv + Math.max(0, rest) / MOLAR_N2);
      const nLaw = (P_AMBIENT * sim.V) / (R_GAS * sim.T[c]);
      let dnRef = 0;
      for (let q = 0; q < NS; q += 1) {
        const m = sim.Y[c * NS + q] * mass;
        dnRef += Math.max(delta[q], -m) / MOLAR[q];
      }
      const lnRef = Math.log1p(dnRef / nRef);
      const got = F.moleChange(mass, sim.Y, c * NS, delta);
      F.changeGas(sim, c, delta);
      const A = sim.sourceExpand[c];
      const rel = (a, b) => Math.abs(a - b) / Math.abs(b);
      const e = Math.max(rel(got.n, nRef), rel(got.dn, dnRef), rel(A, lnRef));
      judge("c1", `${h} m, case ${id} (${label}): n ${got.n.toPrecision(5)} mol, dn ${got.dn.toExponential(4)} mol, changeGas's term ${A.toExponential(4)}; worst relative error of the three`, e <= 1e-12, e, 0, 1e-12, { n: got.n, dn: got.dn, ln: A });
      report("c1", `${h} m, case ${id}`, `${h === 0.2 ? `the plan's rounded figures n ${plan[0]}, dn ${plan[1]}, ln ${plan[2]}; here ${got.n.toPrecision(5)}, ${got.dn.toPrecision(5)}, ${A.toPrecision(5)}; ` : ""}n against the gas law's pV/(RT) ${fmt(rel(got.n, nLaw))} relative (the stored density's float32 rounding)`);
    }
    // 2. Gas-phase combustion through the chemistry stage.
    for (const [cls, fuel] of [["A", classA], ["B", classB]]) {
      const scene = handScene(3, 3, 3, h);
      const sim = F.createSolver(scene, { contentsFuel: fuel, ignitionFuel: fuel, ...COMMON, sourceExpansion: 1 });
      setGas(sim, TA, [0, 0.232]);
      const c = at(sim.grid, 1, 1, 1);
      sim.T[c] = 1200;
      for (let q = 0; q < NS; q += 1) sim.Y[c * NS + q] = 0;
      sim.Y[c * NS + SPECIES.FUEL] = 0.02;
      sim.Y[c * NS + SPECIES.O2] = 0.2;
      sim.rho[c] = F.gasDensity(sim.T[c], sim.Y, c * NS);
      const n0 = cellMoles(sim, c), T = sim.T[c], b0 = sim.stats.burnt;
      const S = F.expansionStages;
      S.expansionStart(sim);
      S.expansionBeforeAdvect(sim);
      S.expansionAfterAdvect(sim);
      F.chemistryStage(sim, 0.1);
      const A = sim.sourceExpand[c];
      S.expansionEnd(sim, 0.1);
      const dF = sim.stats.burnt - b0;
      const nu = molesPerKg(sim.stoich[0], true);
      const ref = Math.log1p((nu * dF) / n0);
      const Tp = sim.T[c];
      const lnV = Math.log(((n0 + nu * dF) * Tp) / (n0 * T));
      const Ddt = sim.work.expand[c] * 0.1;
      const e = Math.max(Math.abs(A - ref) / Math.abs(ref), Math.abs(Ddt - lnV) / Math.abs(lnV), Math.abs(sim.stats.sourceMoles - nu * dF) / Math.abs(nu * dF));
      judge("c2", `${h} m, class ${cls} vapour burnt (dF ${dF.toExponential(4)} kg, nu ${nu.toFixed(4)} mol/kg): A ${A.toExponential(5)}, D dt ${Ddt.toExponential(5)} against ln(V'/V) ${lnV.toExponential(5)}, sourceMoles; worst relative error`, dF > 0 && e <= 1e-12, e, 0, 1e-12);
    }
    // 3. The burner.
    {
      const scene = handScene(3, 3, 3, h);
      const mid = at(scene.grid, 1, 1, 1);
      scene.burner = { cells: [mid], hrr: [[0, 50e3], [1e6, 50e3]], radiantFraction: 0, fuel: F.METHANE, rays: 0 };
      const sim = F.createSolver(scene, { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, ...COMMON, sourceExpansion: 1 });
      setGas(sim, TA, [0, 0.232]);
      const n0 = cellMoles(sim, mid), T = sim.T[mid];
      const S = F.expansionStages;
      S.expansionStart(sim);
      F.burnerStep(sim, 0.1);
      const Tp = sim.T[mid];
      S.expansionBeforeAdvect(sim);
      S.expansionAfterAdvect(sim);
      F.chemistryStage(sim, 0.1);
      const A = sim.sourceExpand[mid];
      S.expansionEnd(sim, 0.1);
      const burnt = sim.burner.released / sim.burner.stoich.heat;
      const nu = molesPerKg(sim.burner.stoich, false);
      const ref = Math.log1p((nu * burnt) / n0);
      const lnV = Math.log(((n0 + nu * burnt) * Tp) / (n0 * T));
      const Ddt = sim.work.expand[mid] * 0.1;
      const e = Math.max(Math.abs(A - ref) / ref, Math.abs(Ddt - lnV) / lnV, Math.abs(sim.stats.sourceMoles - nu * burnt) / (nu * burnt));
      judge("c3", `${h} m, the burner (${(burnt * 1e3).toFixed(4)} g of METHANE, nu ${nu.toFixed(3)} mol/kg, n0 ${n0.toFixed(5)} mol): A ${A.toFixed(6)} (plan 0.017739 on 0.20 m), D dt ${Ddt.toFixed(6)} against ln(V'/V) ${lnV.toFixed(6)}; worst relative error`, e <= 1e-12, e, 0, 1e-12);
    }
  }
}

// ---------------------------------------------------------------- (f) off is off, against the base

let baseDir = null;
async function baseModules() {
  if (!baseDir) {
    baseDir = mkdtempSync(path.join(os.tmpdir(), "source-expansion-base-"));
    const tar = execFileSync("git", ["archive", "--format=tar", BASE_REV, "topologicpy-web-frontend/src/core"], { cwd: ROOT, maxBuffer: 1 << 28 });
    execFileSync("tar", ["-x", "-C", baseDir], { input: tar });
    writeFileSync(path.join(baseDir, "package.json"), JSON.stringify({ type: "module" }));
  }
  const core = path.join(baseDir, "topologicpy-web-frontend", "src", "core");
  return { core, F: await imp(core, "flamescapes.js") };
}

/** Every typed array, number and stats entry of two solvers, bit for bit: the names that differ, and those only one has. */
function sameState(a, b, { skip = new Set() } = {}) {
  const diff = [], onlyA = [], onlyB = [];
  const bits = (x, y) => {
    if (x.length !== y.length) return false;
    const u = new Uint8Array(x.buffer, x.byteOffset, x.byteLength), v = new Uint8Array(y.buffer, y.byteOffset, y.byteLength);
    for (let i = 0; i < u.length; i += 1) if (u[i] !== v[i]) return false;
    return true;
  };
  const walk = (x, y, name, depth) => {
    if (skip.has(name)) return;
    if (ArrayBuffer.isView(x) || ArrayBuffer.isView(y)) {
      if (!(ArrayBuffer.isView(x) && ArrayBuffer.isView(y) && x.constructor === y.constructor && bits(x, y))) diff.push(name);
      return;
    }
    if (typeof x === "function" || typeof y === "function") return;
    if (x && y && typeof x === "object" && typeof y === "object") {
      if (depth > 4) return;
      for (const k of new Set([...Object.keys(x), ...Object.keys(y)])) {
        if (!(k in y)) onlyA.push(`${name}.${k}`);
        else if (!(k in x)) onlyB.push(`${name}.${k}`);
        else walk(x[k], y[k], `${name}.${k}`, depth + 1);
      }
      return;
    }
    if (!Object.is(x, y)) diff.push(name);
  };
  walk(a, b, "sim", 0);
  return { diff, onlyA, onlyB };
}

/** The validation burner box of 16.10's check (i): 8 x 8 x 8 cells of 0.2 m, closed, one burner cell on its floor at (3, 0, 3), 20 kW held, radiant fraction 0.2, 16 rays. */
function burnerBox(fuel) {
  const scene = handScene(8, 8, 8, 0.2, (i, j, k) => i === 0 || i === 7 || k === 0 || k === 7 || j === 7);
  scene.burner = { cells: [at(scene.grid, 3, 0, 3)], hrr: [[0, 20e3], [1e6, 20e3]], radiantFraction: 0.2, rays: 16, fuel };
  return scene;
}

/** heat-closure.mjs's mix box on h m cells: a sealed stone box, no fire, its lowest metre at ambient + 300 K. */
function mixBox(h, Vm = V) {
  const box = (x0, y0, z0, x1, y1, z1) => {
    const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
    const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
    return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: Vm.MATERIAL.STONE };
  };
  const W = 3, H = 2.5, D = 3, t = 0.4;
  const boxes = [box(-t, -t, -t, W + t, 0, D + t), box(-t, H, -t, W + t, H + t, D + t), box(-t, 0, -t, W + t, H, 0), box(-t, 0, D, W + t, H, D + t), box(-t, 0, 0, 0, H, D), box(W, 0, 0, W + t, H, D)];
  const lo = [-t - h, -t, -t - h], hi = [W + t + h, H + t + h, D + t + h];
  const n = [0, 1, 2].map((d) => Math.ceil((hi[d] - lo[d]) / h - 1e-6));
  const grid = { nx: n[0], ny: n[1], nz: n[2], h, origin: lo, axes: [0, 1, 2], upAxis: "y", cells: n[0] * n[1] * n[2] };
  const fraction = Vm.volumeFractions(grid, boxes, { rays: Vm.raysFor(grid) });
  const solid = Vm.occupancy(grid, fraction);
  const scene = { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, fuels: { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL } };
  const warm = (sim) => {
    for (let c = 0; c < sim.N; c += 1) {
      if (sim.kind[c] === SOLID) continue;
      const i = c % grid.nx, j = Math.floor(c / grid.nx) % grid.ny, k = Math.floor(c / (grid.nx * grid.ny));
      const x = lo[0] + (i + 0.5) * h, y = lo[1] + (j + 0.5) * h, z = lo[2] + (k + 0.5) * h;
      if (x > 0 && x < W && y > 0 && y < H && z > 0 && z < D && y < 1.0) sim.T[c] = TA + 300;
    }
  };
  return { scene, warm, options: { wallConvection: 0, emitAbove: 1e9, leakage: [] } };
}

async function checkF() {
  const { F: Fb } = await baseModules();
  report("f", "base", `the solver of ${BASE_REV}, read from git (git archive)`);
  const stepN = (sim, n) => {
    for (let s = 0; s < n; s += 1) F.step(sim, 0.1);
    return sim;
  };
  const stepB = (sim, n) => {
    for (let s = 0; s < n; s += 1) Fb.step(sim, 0.1);
    return sim;
  };
  const fuels = [["methane", F.METHANE], ["class A's sooty fuel", FC.FIRE_CLASSES.A.fuel]];
  for (const [name, fuel] of fuels) {
    const opts = { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, seed: 1 };
    // 1. Off, every option at its default.
    const branch = stepN(F.createSolver(burnerBox(fuel), opts), 300);
    const base = stepB(Fb.createSolver(burnerBox(fuel), opts), 300);
    const s = sameState(branch, base, { skip: new Set(["sim.P"]) });
    const extra = s.onlyA.filter((k) => k !== "sim.sourceExpand");
    judge("f", `the validation burner box (${name}, 20 kW, radiant fraction 0.2, 16 rays), 300 steps, sourceExpansion 0 against the base: fields and stats that differ (${Object.keys(branch.stats).length} stats entries)`, s.diff.length === 0 && extra.length === 0 && s.onlyB.length === 0, s.diff.length + extra.length + s.onlyB.length, 0, 0, { diff: s.diff, onlyBranch: s.onlyA, onlyBase: s.onlyB });
    if (s.diff.length) report("f", `${name}: differing`, s.diff.slice(0, 20).join(", "));
    // With the item on, the same box differs (reported).
    const on = stepN(F.createSolver(burnerBox(fuel), { ...opts, sourceExpansion: 1 }), 300);
    const so = sameState(on, base, { skip: new Set(["sim.P"]) });
    report("f", `the burner box (${name}), item on, against the base`, `${so.diff.length} differ (${so.diff.slice(0, 12).join(", ")}${so.diff.length > 12 ? ", ..." : ""}); sourceMoles ${on.stats.sourceMoles.toExponential(4)} mol, sourceVolume ${on.stats.sourceVolume.toExponential(4)} m^3`);
    // 2. sourceExpansion 1 with expansion 0, against the base with expansion 0.
    const e0 = stepN(F.createSolver(burnerBox(fuel), { ...opts, expansion: 0, sourceExpansion: 1 }), 300);
    const b0 = stepB(Fb.createSolver(burnerBox(fuel), { ...opts, expansion: 0 }), 300);
    const s0 = sameState(e0, b0, { skip: new Set(["sim.P"]) });
    const extra0 = s0.onlyA.filter((k) => k !== "sim.sourceExpand");
    judge("f", `the burner box (${name}), sourceExpansion 1 with expansion 0 against the base with expansion 0, 300 steps: fields and stats that differ`, s0.diff.length === 0 && extra0.length === 0 && s0.onlyB.length === 0 && e0.sourceExpand === null, s0.diff.length + extra0.length + s0.onlyB.length, 0, 0, { diff: s0.diff, onlyBranch: s0.onlyA });
  }
  // 3. No source: heat-closure's mix box, the item on, against the base.
  for (const h of [0.2, 0.34]) {
    const mk = (Fm, extra) => {
      const m = mixBox(h);
      const sim = Fm.createSolver(m.scene, { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, seed: 1, ...m.options, ...extra });
      m.warm(sim);
      return sim;
    };
    const on = stepN(mk(F, { sourceExpansion: 1 }), 300);
    const base = stepB(mk(Fb, {}), 300);
    const s = sameState(on, base, { skip: new Set(["sim.P"]) });
    const branchOnly = s.onlyA.filter((k) => !["sim.sourceExpand", "sim.stats.sourceMoles", "sim.stats.sourceVolume"].includes(k));
    let A = 0;
    for (const a of on.sourceExpand) A = Math.max(A, Math.abs(a));
    judge("f", `heat-closure's mix box on ${h} m (sealed, no fire, no soot; ${on.N} cells), 300 steps, sourceExpansion 1 against the base, CPU: fields and stats the base has that differ`, s.diff.length === 0 && branchOnly.length === 0 && s.onlyB.length === 0, s.diff.length + branchOnly.length + s.onlyB.length, 0, 0, { diff: s.diff });
    report("f", `the mix box on ${h} m, item on`, `sourceMoles ${on.stats.sourceMoles}, sourceVolume ${on.stats.sourceVolume}, largest |A| ${A}; branch-only names: ${s.onlyA.join(", ")}`);
  }
}

// ---------------------------------------------------------------- (h) speed, reported

async function checkH() {
  const R = await imp(CORE, "flamescapesRun.js");
  const { fingerprint } = await imp(CORE, "runCache.js");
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
  const cases = {
    "room 200 kW pilot": () => {
      const s = R.buildScene(geometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 30000, contentsFuel, ignitionFuel, item, designFire: null, fireLoad: 780e6, seed: 1 });
      s.pilot = { ...s.pilot, power: 200000, temperature: undefined, duration: 60 };
      return s;
    },
    "room design fire": () => R.buildScene(geometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 30000, contentsFuel, ignitionFuel, item, designFire: FC.designFireFor("A", "class"), fireLoad: 780e6, seed: 1 }),
  };
  const STEPS = 300;
  for (const [name, make] of Object.entries(cases)) {
    for (const on of [0, 1]) {
      const scene = make();
      const sim = F.createSolver(scene, { contentsFuel: scene.fuels.contentsFuel, ignitionFuel: scene.fuels.ignitionFuel, embers: false, seed: 1, sourceExpansion: on });
      sim.profile = {};
      const t1 = performance.now();
      for (let s = 0; s < STEPS; s += 1) F.step(sim, 0.1);
      const ms = (performance.now() - t1) / STEPS;
      const fp = fingerprint([sim.T, sim.Ts, sim.Y, sim.u, sim.v, sim.w, sim.rho, sim.p, sim.fuelMass, sim.moisture, sim.parts.x.subarray(0, sim.parts.n * 3), Float64Array.of(sim.stats.released, sim.stats.radiated, sim.parts.n)]);
      const st = ["pilot", "chemistry", "spray", "deposition", "expansionEnd"].map((k) => `${k} ${((sim.profile[k] || 0) / STEPS).toFixed(3)}`).join(", ");
      report("h", `${name}, item ${on ? "on" : "off"}`, `fingerprint ${fp}, released ${(sim.stats.released / 1e6).toFixed(4)} MJ, ${ms.toFixed(2)} ms a step; ms a step by stage: ${st}${on ? `; sourceMoles ${sim.stats.sourceMoles.toExponential(4)} mol, sourceVolume ${sim.stats.sourceVolume.toExponential(4)} m^3` : ""}`, { fingerprint: fp, ms, profile: Object.fromEntries(Object.entries(sim.profile).map(([k, v]) => [k, v / STEPS])) });
    }
  }
}

// ---------------------------------------------------------------- (i) with item 15

function checkI() {
  if (typeof F.vapourMix !== "function") {
    report("i", "not run", "this solver has no item 15 (no vapourMix)");
    return;
  }
  const { A: clsA, B: clsB, D: clsD } = FC.FIRE_CLASSES;
  // Item 15's scenes (a)1 to (a)4 (16.16), gas combustion off (gasA 0 where there is air), one porous cell in a 3 x 3 x 3 grid of open cells.
  const scenes = [];
  for (const T of [400, 900]) for (const share of [0.5, 4]) scenes.push({ id: `(a)1 N2 ${T} K, fuel ${share} x skin`, gas: null, T, Ts: 650, contents: share, fuel: clsA.fuel });
  for (const share of [0.5, 4]) scenes.push({ id: `(a)2 air, gasA 0, fuel ${share} x skin`, gas: [0, 0.232], T: 400, Ts: 650, contents: share, fuel: clsA.fuel, gasA: 0 });
  for (const share of [0.5, 4]) scenes.push({ id: `(a)3 heptane pool, N2 400 K, fuel ${share} x skin`, gas: null, T: 400, Ts: 400, item: share, fuel: clsB.fuel });
  scenes.push({ id: "(a)4 magnesium, air, gasA 0", gas: [0, 0.232], T: 400, Ts: 500, item: 0.5, fuel: clsD.fuel, gasA: 0 });
  for (const h of [0.2, 0.34]) {
    for (const sc of scenes) {
      const make = (v15, v16) => {
        const scene = handScene(3, 3, 3, h);
        const mid = at(scene.grid, 1, 1, 1);
        const area = sc.contents ? DEFAULTS.contentsArea * h * h : DEFAULTS.itemArea;
        const mass = (sc.contents ?? sc.item) * DEFAULTS.skinDensity * area;
        if (sc.contents) scene.contents = { cells: [mid], masses: [mass] };
        else scene.ignition = { cell: mid, mass };
        const sim = F.createSolver(scene, { contentsFuel: sc.contents ? sc.fuel : INERT_FUEL, ignitionFuel: sc.fuel, ...COMMON, ...(sc.gasA === 0 ? { gasA: 0 } : {}), vapourEnthalpy: v15, sourceExpansion: v16 });
        setGas(sim, sc.T, sc.gas);
        sim.Ts[mid] = sc.Ts;
        return { sim, mid };
      };
      const runs = {};
      for (const v15 of [0, 1]) for (const v16 of [0, 1]) {
        const { sim, mid } = make(v15, v16);
        F.chemistryStage(sim, 0.1);
        runs[`${v15}${v16}`] = { sim, mid };
      }
      const bitsEqual = (x, y) => Buffer.compare(Buffer.from(x.buffer, x.byteOffset, x.byteLength), Buffer.from(y.buffer, y.byteOffset, y.byteLength)) === 0;
      const A11 = runs["11"].sim.sourceExpand, A01 = runs["01"].sim.sourceExpand;
      const sameA = bitsEqual(A11, A01);
      const mid = runs["11"].mid;
      judge("i", `${h} m, ${sc.id}: item 16's A with item 15 on against off (A ${A11[mid].toExponential(4)} in the fuel's gas cell)`, sameA && A11[mid] !== 0, sameA ? 0 : 1, 0, 0);
      for (const v15 of [0, 1]) {
        const a = runs[`${v15}1`].sim, b = runs[`${v15}0`].sim;
        const fields = ["T", "Y", "rho", "Ts"].filter((k) => !bitsEqual(a[k], b[k]));
        judge("i", `${h} m, ${sc.id}, item 15 ${v15 ? "on" : "off"}: T, Y, rho and T_s with item 16 on against off, fields that differ`, fields.length === 0, fields.length, 0, 0, { fields });
      }
    }
  }
}

// ---------------------------------------------------------------- (e) and (f) on the GPU, in Chrome

/** Runs in the page (serialised by Playwright): every helper is its own. */
async function gpuSuite({ branch, base, only }) {
  const V = await import(branch + "voxelize.js");
  const F = await import(branch + "flamescapes.js");
  const R = await import(branch + "flamescapesRun.js");
  const G = await import(branch + "flamescapesGpu.js");
  const K = await import(branch + "flamescapesGpu/kernels.js");
  const S = await import(branch + "suppression.js");
  const FC = await import(branch + "fireClasses.js");
  const log = (...a) => console.log(...a);
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) return { error: "No WebGPU adapter in this browser." };
  const runner = await G.createGpuRunner(adapter);
  if (!runner) return { error: "createGpuRunner returned null." };
  const info = adapter.info || {};
  const out = { adapter: { vendor: info.vendor, architecture: info.architecture, description: info.description }, e1: [], e2: [], f: [] };

  // The GPU check's room (tools/flamescapes-gpu-check.mjs), its fuels and helpers.
  function box(x0, y0, z0, x1, y1, z1, material) {
    const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
    const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
    return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material };
  }
  const ST = V.MATERIAL.STONE;
  const W = 5, D = 4, H = 2.7, t = 0.2;
  const meshes = [box(-t, -t, -t, W + t, 0, D + t, ST), box(-t, H, -t, W + t, H + t, D + t, ST), box(-t, 0, -t, W + t, H, 0, ST), box(-t, 0, D, W + t, H, D + t, ST), box(-t, 0, 0, 0, H, D, ST), box(W, 0, 0, W + t, H, 1.5, ST), box(W, 0, 2.4, W + t, H, D, ST), box(W, 2.0, 1.5, W + t, H, 2.4, ST)];
  const classA = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: true, ignitionTemperature: 300 };
  function room(cell, maxCells) {
    const grid = V.gridFor(meshes, { upAxis: "y", cell, margin: 3, headroom: 3, maxCells });
    const fraction = V.volumeFractions(grid, meshes, { rays: V.raysFor(grid) });
    const solid = V.occupancy(grid, fraction);
    const cells = V.interiorCells(grid, fraction, { ceiling: 5, layers: 2 });
    const fuel = V.interiorFuel(grid, cells, { fireLoad: 780e6, heatOfCombustion: 17.5e6, spread: 0.3, layers: 2, seed: 3 });
    const atp = (a, b, c) => Math.floor((a - grid.origin[0]) / grid.h) + grid.nx * (Math.floor((b - grid.origin[1]) / grid.h) + grid.ny * Math.floor((c - grid.origin[2]) / grid.h));
    const ign = atp(2.5, 0.1, 2.0);
    return { grid, fraction, solid, contents: { cells, masses: fuel.masses }, ignition: { cell: ign, mass: 2 }, pilot: { cells: [ign], power: 30000, duration: 60 }, fuels: { contentsFuel: classA, ignitionFuel: classA }, atp };
  }
  const solverOf = (scene, options, Fm = F) => Fm.createSolver(scene, { contentsFuel: classA, ignitionFuel: classA, ...options });
  const bare = { maxParticles: 0, emitAbove: 1e9 };
  const cloneSim = (sim, P = sim.P) => {
    const c = { ...sim, P: { ...P }, topo: null, random: V.rng(P.seed), stats: { ...sim.stats }, parts: { ...sim.parts } };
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
    if (sim.burner) c.burner = { ...sim.burner, dir: sim.burner.dir.slice() };
    if (sim.suppression) {
      const s = sim.suppression;
      c.suppression = { ...s, tau: s.tau.slice(), tAct: s.tAct.slice(), rate: s.rate.slice(), density: s.density.slice(), columns: s.columns.map((x) => ({ ...x })), stats: { ...s.stats } };
    }
    c.work = {};
    return c;
  };
  // The same state with the item on or off.
  const withItem = (sim, on) => {
    const c = cloneSim(sim, { ...sim.P, sourceExpansion: on ? 1 : 0 });
    c.sourceExpand = on && c.P.expansion > 0 ? new Float64Array(sim.N) : null;
    if (on) Object.assign(c.stats, { sourceMoles: 0, sourceVolume: 0 });
    else {
      delete c.stats.sourceMoles;
      delete c.stats.sourceVolume;
    }
    return c;
  };
  const absDiffs = (a, b, pick) => {
    const d = [];
    for (let c = 0; c < a.length; c += 1) if (pick(c)) d.push(Math.abs(a[c] - b[c]));
    d.sort((x, y) => x - y);
    return { max: d.length ? d[d.length - 1] : 0, p99: d.length ? d[Math.floor(d.length * 0.99)] : 0, n: d.length };
  };
  const tDiff = (A, B) => absDiffs(A.T, B.T, (c) => A.kind[c] !== 2);
  async function readD(gpu) {
    const N = gpu.dims.N;
    const staging = gpu.device.createBuffer({ size: N * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = gpu.device.createCommandEncoder();
    enc.copyBufferToBuffer(gpu.buf.cf, K.CF.D * N * 4, staging, 0, N * 4);
    gpu.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const d = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return d;
  }
  const ulp32 = (x) => {
    const a = Math.abs(Math.fround(x));
    if (a === 0) return 2 ** -149;
    return 2 ** (Math.max(Math.floor(Math.log2(a)), -126) - 23);
  };

  // ---- (e)1: the item's change of D after one step from one state
  async function e1(label, sim0, gpuOpts = {}, after = null) {
    const cOff = withItem(sim0, false), cOn = withItem(sim0, true);
    F.step(cOff, 0.1);
    F.step(cOn, 0.1);
    const gOff = runner.createSim(withItem(sim0, false), gpuOpts), gOn = runner.createSim(withItem(sim0, true), gpuOpts);
    if (after) {
      after(gOff);
      after(gOn);
    }
    gOff.step(0.1);
    gOn.step(0.1);
    const dOff = await readD(gOff), dOn = await readD(gOn);
    const fOff = await gOff.readFields();
    gOff.destroy();
    gOn.destroy();
    let worst = 0, worstAt = -1, sources = 0, largest = 0, gpuSources = 0;
    // Diagnosis, not judged: the cells beyond the tolerance, how many of them the CPU's term left at 0, and the largest such difference.
    const beyond = [];
    for (let c = 0; c < sim0.N; c += 1) {
      if (sim0.kind[c] === 2) continue;
      const dc = cOn.work.expand[c] - cOff.work.expand[c];
      const dg = dOn[c] - dOff[c];
      if (dc !== 0) sources += 1;
      if (dg !== 0) gpuSources += 1;
      largest = Math.max(largest, Math.abs(dc));
      const tol = Math.max(1e-3 * Math.abs(dc), 8 * ulp32(dOff[c]));
      const ratio = Math.abs(dg - dc) / tol;
      if (ratio > 1) {
        // The coldest solid face beside the cell, as deposition reads it (lumped walls: the solid's Ts).
        let Tw = Infinity;
        const [i, j, k] = [c % sim0.grid.nx, Math.floor(c / sim0.grid.nx) % sim0.grid.ny, Math.floor(c / (sim0.grid.nx * sim0.grid.ny))];
        for (const [a, b, e] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
          const ii = i + a, jj = j + b, kk = k + e;
          if (ii < 0 || jj < 0 || kk < 0 || ii >= sim0.grid.nx || jj >= sim0.grid.ny || kk >= sim0.grid.nz) continue;
          const n = ii + sim0.grid.nx * (jj + sim0.grid.ny * kk);
          if (sim0.kind[n] === 2) Tw = Math.min(Tw, fOff.Ts[n]);
        }
        beyond.push({ cell: c, dCpu: dc, dGpu: dg, dOffCpu: cOff.work.expand[c], dOffGpu: dOff[c], sootCpu: cOff.Y[c * 6 + 4], sootGpu: fOff.Y[c * 6 + 4], sootStart: sim0.Y[c * 6 + 4], T: cOff.T[c], TGpu: fOff.T[c], TwGpu: Tw, kind: sim0.kind[c] });
      }
      if (ratio > worst) {
        worst = ratio;
        worstAt = c;
      }
    }
    beyond.sort((a, b) => Math.abs(b.dGpu - b.dCpu) - Math.abs(a.dGpu - a.dCpu));
    const w = worstAt >= 0 ? { cell: worstAt, dCpu: cOn.work.expand[worstAt] - cOff.work.expand[worstAt], dGpu: dOn[worstAt] - dOff[worstAt], dOffGpu: dOff[worstAt] } : null;
    const row = { label, cells: sim0.N, h: sim0.grid.h, sources, gpuSources, largest, worst, at: w, sourceMoles: cOn.stats.sourceMoles, beyond: beyond.length, beyondCpuZero: beyond.filter((b) => b.dCpu === 0).length, beyondGpuZero: beyond.filter((b) => b.dGpu === 0).length, beyondCells: beyond.slice(0, 6) };
    out.e1.push(row);
    log(`(e)1 ${label}: ${sources} cells with a change on the CPU (${gpuSources} on the GPU), largest |dD| ${largest.toExponential(3)} /s; worst |dD_GPU - dD_CPU| / tolerance ${worst.toExponential(3)}`);
  }
  if (only.includes("e")) {
    const geometry = { floors: [meshes[0]], roofs: [meshes[1]], walls: meshes.slice(2), stairs: [], obstacles: [] };
    const fc = FC.fuelsFor("A");
    // (i) the room with the app's design fire, 10 s into its ramp.
    {
      const sc = R.buildScene(geometry, { upAxis: "y", fire: [2.5, 0, 2.0], minCell: 0.2, maxCell: 0.2 - 1e-3, maxCells: 400000, contentsFuel: fc.contentsFuel, ignitionFuel: fc.ignitionFuel, item: fc.item, designFire: FC.designFireFor("A", "class"), fireLoad: 780e6, seed: 1 });
      const sim = F.createSolver(sc, { contentsFuel: sc.fuels.contentsFuel, ignitionFuel: sc.fuels.ignitionFuel, dt: 0.1, seed: 1, ...bare });
      for (let s = 0; s < 100; s += 1) F.step(sim, 0.1);
      await e1("(i) the room, the app's design fire 10 s into its ramp", sim);
    }
    const emptyRoom = () => {
      const sc = room(0.2, 400000);
      return { ...sc, contents: { cells: [], masses: [] }, ignition: null, pilot: null };
    };
    const gasTo = (sim, T, keep = () => true, set = null) => {
      for (let c = 0; c < sim.N; c += 1) {
        if (sim.kind[c] === 2 || !keep(c)) continue;
        sim.T[c] = T;
        if (set) set(c);
        sim.rho[c] = F.gasDensity(sim.T[c], sim.Y, c * 6);
      }
    };
    // (ii) class A contents on the floor at 700 K under gas at 900 K.
    {
      const sc = { ...room(0.2, 400000), pilot: null };
      const sim = solverOf(sc, { dt: 0.1, seed: 1, ...bare });
      gasTo(sim, 900);
      let porous = 0;
      for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] === 1) {
        sim.Ts[c] = 700;
        porous += 1;
      }
      await e1(`(ii) class A contents (${porous} porous cells) at 700 K under gas at 900 K`, sim);
    }
    // (iii) one open sprinkler's column through gas at 600 K.
    {
      const sc = emptyRoom();
      const sim = solverOf(sc, { dt: 0.1, seed: 1, ...bare });
      gasTo(sim, 600);
      const g = sim.grid;
      const i = Math.floor((2.5 - g.origin[0]) / g.h), k = Math.floor((2.0 - g.origin[2]) / g.h);
      let j = Math.floor((0.1 - g.origin[1]) / g.h);
      const bottom = j;
      while (j + 1 < g.ny && sim.kind[i + g.nx * (j + 1 + g.ny * k)] !== 2) j += 1;
      const top = i + g.nx * (j + g.ny * k);
      const sup = S.createSuppression(sim.N, { mode: "spray" });
      sup.columns.push({ top, count: j - bottom + 1, flux: 85 / 60 });
      sim.suppression = sup;
      await e1(`(iii) one sprinkler column of ${j - bottom + 1} cells, 85 L/min, through gas at 600 K`, sim, { suppression: { columns: 1, eta: sup.eta, wet: sup.wet } }, (gpu) => gpu.applySuppression(sup, { touched: [] }));
    }
    // (iv) a layer at 600 K with Y_soot 0.01 beside walls at ambient, deposition on.
    {
      const sc = emptyRoom();
      const sim = solverOf(sc, { dt: 0.1, seed: 1, ...bare });
      const g = sim.grid;
      const inLayer = (c) => {
        const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
        const x = g.origin[0] + (i + 0.5) * g.h, y = g.origin[1] + (j + 0.5) * g.h, z = g.origin[2] + (k + 0.5) * g.h;
        return x > 0 && x < W && z > 0 && z < D && y > 1.35 && y < H;
      };
      gasTo(sim, 600, inLayer, (c) => {
        for (let q = 0; q < 6; q += 1) sim.Y[c * 6 + q] = 0;
        sim.Y[c * 6 + 1] = 0.22;
        sim.Y[c * 6 + 4] = 0.01;
      });
      await e1("(iv) a layer at 600 K, Y_soot 0.01, beside walls at ambient, deposition on", sim);
    }

    // ---- (e)2: the GPU check's agreement and onestep phases, the item on beside off
    for (const on of [0, 1]) {
      const scene = room(0.25, 200000);
      for (const [label, extra] of [["radiation and particles off", { maxParticles: 0 }], ["flame-front particles on, radiation off", {}]]) {
        const opts = { emitAbove: 1e9, embers: false, dt: 0.1, sourceExpansion: on, ...extra };
        const cpu = solverOf(scene, opts), twin = solverOf(scene, opts);
        for (let c = 0; c < twin.N; c += 1) if (twin.kind[c] !== 2) twin.T[c] = Math.fround(twin.T[c] * (1 + 2 ** -23));
        const gpu = runner.createSim(solverOf(scene, opts), {});
        const rows = [];
        for (let s = 1; s <= 200; s += 1) {
          F.step(cpu, 0.1);
          F.step(twin, 0.1);
          gpu.step(0.1);
          if (![1, 10, 50, 100, 200].includes(s)) continue;
          const g = await gpu.readFields();
          rows.push({ step: s, gpu: tDiff(cpu, g), twin: tDiff(cpu, twin) });
        }
        gpu.destroy();
        out.e2.push({ phase: "agreement", label, on, rows });
        log(`(e)2 agreement (${label}), item ${on ? "on" : "off"}: step 200 max |dT| GPU ${rows.at(-1).gpu.max.toExponential(3)}, twin ${rows.at(-1).twin.max.toExponential(3)}`);
      }
      const appScene = R.buildScene({ floors: [meshes[0]], roofs: [meshes[1]], walls: meshes.slice(2) }, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 400000, contentsFuel: classA, ignitionFuel: classA, ventilation: null });
      const sim0 = solverOf(appScene, { dt: 0.1, sourceExpansion: on, ...bare });
      const rows = [];
      let s = 0;
      for (const target of [100, 300, 450, 500, 550, 590]) {
        while (s < target) {
          F.step(sim0, 0.1);
          s += 1;
        }
        const a = cloneSim(sim0), tw = cloneSim(sim0);
        for (let c = 0; c < tw.N; c += 1) if (tw.kind[c] !== 2) tw.T[c] = Math.fround(tw.T[c] * (1 + 2 ** -23));
        const gpu = runner.createSim(cloneSim(sim0), {});
        F.step(a, 0.1);
        F.step(tw, 0.1);
        gpu.step(0.1);
        const g = await gpu.readFields();
        gpu.destroy();
        const row = { step: target, gpu: tDiff(a, g), twin: tDiff(a, tw) };
        // A diagnosis, not judged: from this same state, one step with the item off on both paths; the
        // largest |dT| GPU - CPU, and whether each path's T is bit for bit the same on and off.
        if (on) {
          const aOff = withItem(sim0, false);
          F.step(aOff, 0.1);
          const gOff = runner.createSim(withItem(sim0, false), {});
          gOff.step(0.1);
          const go = await gOff.readFields();
          gOff.destroy();
          const same = (x, y) => x.length === y.length && x.every((v, i) => Object.is(v, y[i]));
          row.sameState = { offGpu: tDiff(aOff, go), cpuTSame: same(a.T, aOff.T), gpuTSame: same(g.T, go.T) };
        }
        rows.push(row);
      }
      out.e2.push({ phase: "onestep", label: "the app's scene", on, cells: sim0.N, rows });
      log(`(e)2 onestep, item ${on ? "on" : "off"}: step 590 max |dT| GPU ${rows.at(-1).gpu.max.toExponential(3)}, twin ${rows.at(-1).twin.max.toExponential(3)}`);
    }
  }

  // ---- (f): heat-closure's mix box (no source) on the GPU, the item on, against off and the base
  if (only.includes("f")) {
    const Vb = await import(base + "voxelize.js");
    const Fb = await import(base + "flamescapes.js");
    const Gb = await import(base + "flamescapesGpu.js");
    // The base's own device, from an adapter of its own (an adapter gives one device).
    const runnerB = await Gb.createGpuRunner(await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }));
    if (!runnerB) return { ...out, error: "the base's createGpuRunner returned null." };
    const mix = (h, Vm) => {
      const bx = (x0, y0, z0, x1, y1, z1) => box(x0, y0, z0, x1, y1, z1, Vm.MATERIAL.STONE);
      const Wm = 3, Hm = 2.5, Dm = 3, tm = 0.4;
      const boxes = [bx(-tm, -tm, -tm, Wm + tm, 0, Dm + tm), bx(-tm, Hm, -tm, Wm + tm, Hm + tm, Dm + tm), bx(-tm, 0, -tm, Wm + tm, Hm, 0), bx(-tm, 0, Dm, Wm + tm, Hm, Dm + tm), bx(-tm, 0, 0, 0, Hm, Dm), bx(Wm, 0, 0, Wm + tm, Hm, Dm)];
      const lo = [-tm - h, -tm, -tm - h], hi = [Wm + tm + h, Hm + tm + h, Dm + tm + h];
      const n = [0, 1, 2].map((d) => Math.ceil((hi[d] - lo[d]) / h - 1e-6));
      const grid = { nx: n[0], ny: n[1], nz: n[2], h, origin: lo, axes: [0, 1, 2], upAxis: "y", cells: n[0] * n[1] * n[2] };
      const fraction = Vm.volumeFractions(grid, boxes, { rays: Vm.raysFor(grid) });
      const solid = Vm.occupancy(grid, fraction);
      const scene = { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, fuels: { contentsFuel: classA, ignitionFuel: classA } };
      const warm = (sim) => {
        for (let c = 0; c < sim.N; c += 1) {
          if (sim.kind[c] === 2) continue;
          const i = c % grid.nx, j = Math.floor(c / grid.nx) % grid.ny, k = Math.floor(c / (grid.nx * grid.ny));
          const x = lo[0] + (i + 0.5) * h, y = lo[1] + (j + 0.5) * h, z = lo[2] + (k + 0.5) * h;
          if (x > 0 && x < Wm && y > 0 && y < Hm && z > 0 && z < Dm && y < 1.0) sim.T[c] = 293.15 + 300;
        }
      };
      return { scene, warm };
    };
    const fieldsOf = async (Fm, Vm, run, h, extra) => {
      const m = mix(h, Vm);
      const sim = Fm.createSolver(m.scene, { contentsFuel: classA, ignitionFuel: classA, seed: 1, wallConvection: 0, emitAbove: 1e9, leakage: [], ...extra });
      m.warm(sim);
      const gpu = run.createSim(sim, {});
      for (let s = 0; s < 300; s += 1) gpu.step(0.1);
      const f = await gpu.readFields();
      gpu.destroy();
      return f;
    };
    const differ = (a, b) => {
      const names = [];
      for (const k of Object.keys(a)) {
        const x = a[k], y = b[k];
        if (ArrayBuffer.isView(x)) {
          const u = new Uint8Array(x.buffer, x.byteOffset, x.byteLength), v = y && ArrayBuffer.isView(y) ? new Uint8Array(y.buffer, y.byteOffset, y.byteLength) : null;
          let same = v && u.length === v.length;
          for (let i = 0; same && i < u.length; i += 1) if (u[i] !== v[i]) same = false;
          if (!same) names.push(k);
        } else if (x && typeof x === "object") {
          for (const kk of Object.keys(x)) {
            const xa = x[kk], ya = y?.[kk];
            const u = new Uint8Array(xa.buffer, xa.byteOffset, xa.byteLength), v = ya ? new Uint8Array(ya.buffer, ya.byteOffset, ya.byteLength) : null;
            let same = v && u.length === v.length;
            for (let i = 0; same && i < u.length; i += 1) if (u[i] !== v[i]) same = false;
            if (!same) names.push(`${k}.${kk}`);
          }
        } else if (!Object.is(x, y)) names.push(k);
      }
      return names;
    };
    for (const h of [0.2, 0.34]) {
      const on = await fieldsOf(F, V, runner, h, { sourceExpansion: 1 });
      const off = await fieldsOf(F, V, runner, h, {});
      const b1 = await fieldsOf(Fb, Vb, runnerB, h, {});
      const b2 = await fieldsOf(Fb, Vb, runnerB, h, {});
      out.f.push({ h, onOff: differ(on, off), onBase: differ(on, b1), offBase: differ(off, b1), baseBase: differ(b1, b2), cells: on.T.length });
      log(`(f) mix box ${h} m on the GPU: on/off ${differ(on, off).length}, on/base ${differ(on, b1).length}, base/base ${differ(b1, b2).length} fields differ`);
    }
  }
  return out;
}

async function checkGpu() {
  const { chromium } = await import("playwright-core");
  const { core: baseCore } = await baseModules();
  const baseFront = path.resolve(baseCore, "..", "..");
  const TYPES = { ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".html": "text/html", ".wasm": "application/wasm" };
  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url, "http://x");
    if (url.pathname === "/" || url.pathname === "/check.html") {
      res.writeHead(200, { "content-type": "text/html" });
      res.end("<!doctype html><meta charset=utf-8><title>Item 16 check</title>");
      return;
    }
    const [, root, ...rest] = decodeURIComponent(url.pathname).split("/");
    const dir = root === "branch" ? FRONTEND : root === "base" ? baseFront : null;
    const file = dir ? path.resolve(dir, rest.join("/")) : null;
    if (!file || !file.startsWith(dir)) {
      res.writeHead(404).end();
      return;
    }
    try {
      const body = readFileSync(file);
      res.writeHead(200, { "content-type": TYPES[path.extname(file)] || "application/octet-stream", "cache-control": "no-store" });
      res.end(body);
    } catch {
      res.writeHead(404).end();
    }
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;
  const launchArgs = args.includes("--swiftshader") ? ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"] : [];
  const browser = await chromium.launch({ executablePath: flag("--chrome", "C:/Program Files/Google/Chrome/Application/chrome.exe"), headless: !args.includes("--headed"), args: launchArgs });
  const page = await browser.newPage();
  page.on("console", (msg) => console.log(`  [page] ${msg.text()}`));
  page.on("pageerror", (error) => console.log(`  [pageerror] ${error.message}`));
  await page.goto(`${origin}/check.html`);
  page.setDefaultTimeout(0);
  const r = await page.evaluate(gpuSuite, { branch: `${origin}/branch/src/core/`, base: `${origin}/base/src/core/`, only: [...ONLY] });
  await browser.close();
  server.close();
  if (r.error) {
    judge("e", "the GPU", false, r.error, "an adapter", "-");
    return;
  }
  report("e", "adapter", `${r.adapter.vendor} ${r.adapter.architecture} ${r.adapter.description ?? ""}`);
  for (const row of r.e1) {
    judge("e1", `${row.label} (${row.cells} cells of ${row.h} m; ${row.sources} cells with dD on the CPU, ${row.gpuSources} on the GPU, largest |dD| ${row.largest.toExponential(3)} /s): worst |dD_GPU - dD_CPU| over max(1e-3 |dD_CPU|, 8 float32 steps of D(off))`, row.sources > 0 && row.worst <= 1, row.worst, 0, 1, { at: row.at });
    if (row.at) report("e1", `${row.label}, the worst cell`, `cell ${row.at.cell}: dD CPU ${row.at.dCpu.toExponential(5)}, GPU ${row.at.dGpu.toExponential(5)}, D(off) on the GPU ${row.at.dOffGpu.toExponential(5)} /s`);
    if (row.beyond) {
      report("e1", `${row.label}, the cells beyond the tolerance (a diagnosis)`, `${row.beyond} cells; in ${row.beyondCpuZero} the CPU's term is 0, in ${row.beyondGpuZero} the GPU's; the largest |dD_GPU - dD_CPU| among them ${Math.abs(row.beyondCells[0].dGpu - row.beyondCells[0].dCpu).toExponential(3)} /s, against a largest |dD_CPU| of ${row.largest.toExponential(3)} /s`, { cells: row.beyondCells });
      for (const b of row.beyondCells) report("e1", `${row.label}, cell ${b.cell}`, `dD CPU ${b.dCpu.toExponential(4)}, GPU ${b.dGpu.toExponential(4)}; D(off) CPU ${b.dOffCpu.toExponential(4)}, GPU ${b.dOffGpu.toExponential(4)} /s; Y_soot at the start ${b.sootStart.toExponential(3)}, after the step CPU ${b.sootCpu.toExponential(3)}, GPU ${b.sootGpu.toExponential(3)}; gas T after the step CPU ${b.T.toFixed(5)} K, GPU ${b.TGpu.toFixed(5)} K (GPU - CPU ${(b.TGpu - b.T).toExponential(3)} K); the coldest solid beside it on the GPU ${b.TwGpu.toFixed(5)} K; kind ${b.kind}`);
    }
  }
  const pairs = {};
  for (const run of r.e2) (pairs[`${run.phase}|${run.label}`] ||= {})[run.on ? "on" : "off"] = run;
  for (const [key, { on, off }] of Object.entries(pairs)) {
    const [phase, label] = key.split("|");
    let worst = 0, worstRow = null;
    for (let q = 0; q < on.rows.length; q += 1) {
      const a = on.rows[q], b = off.rows[q];
      for (const stat of ["max", "p99"]) {
        const bound = 2 * Math.max(b.gpu[stat], a.twin[stat]);
        const ratio = bound > 0 ? a.gpu[stat] / bound : a.gpu[stat] > 0 ? Infinity : 0;
        if (ratio > worst) {
          worst = ratio;
          worstRow = { step: a.step, stat, on: a.gpu[stat], off: b.gpu[stat], twin: a.twin[stat] };
        }
      }
      report("e2", `${phase} (${label}), step ${a.step}`, `|dT| GPU on max ${a.gpu.max.toExponential(3)} / p99 ${a.gpu.p99.toExponential(3)}; off ${b.gpu.max.toExponential(3)} / ${b.gpu.p99.toExponential(3)}; twin on ${a.twin.max.toExponential(3)} / ${a.twin.p99.toExponential(3)} K${a.sameState ? `; from the item-on run's own state with the item off (a diagnosis): GPU max ${a.sameState.offGpu.max.toExponential(3)} / p99 ${a.sameState.offGpu.p99.toExponential(3)} K, a step's T on and off bit for bit the same on the CPU ${a.sameState.cpuTSame}, on the GPU ${a.sameState.gpuTSame}` : ""}`);
    }
    judge("e2", `${phase} (${label}): the GPU's largest and 99th percentile |dT| with the item on over twice the larger of the same off and the twin's on, worst checkpoint (step ${worstRow?.step}, ${worstRow?.stat}: ${worstRow?.on.toExponential(3)} K against off ${worstRow?.off.toExponential(3)}, twin ${worstRow?.twin.toExponential(3)})`, worst <= 1, worst, 0, 1);
  }
  for (const row of r.f) {
    judge("f", `heat-closure's mix box on ${row.h} m on the GPU (${row.cells} cells), 300 steps: fields that differ with the item on against off`, row.onOff.length === 0, row.onOff.length, 0, 0, { names: row.onOff });
    judge("f", `the mix box on ${row.h} m on the GPU: fields that differ with the item on against the base, beyond the base's own run-to-run differences (${row.baseBase.length})`, row.onBase.filter((k) => !row.baseBase.includes(k)).length === 0, row.onBase.filter((k) => !row.baseBase.includes(k)).length, 0, 0, { onBase: row.onBase, offBase: row.offBase, baseBase: row.baseBase });
  }
}

// ---------------------------------------------------------------- run

console.log(`Item 16's checks (plan 16.19, 16.20) at ${execFileSync("git", ["rev-parse", "--short", "HEAD"], { cwd: ROOT, encoding: "utf8" }).trim()}${execFileSync("git", ["status", "--porcelain", "--", "topologicpy-web-frontend/src", "tools/source-expansion-check.mjs"], { cwd: ROOT, encoding: "utf8" }).trim() ? " (with uncommitted changes)" : ""}`);
try {
  if (ONLY.has("a")) checkA();
  if (ONLY.has("b") || ONLY.has("d")) checkBD();
  if (ONLY.has("c")) checkC();
  if (ONLY.has("f")) await checkF();
  if (ONLY.has("i")) checkI();
  if ((ONLY.has("e") || ONLY.has("f")) && !args.includes("--no-gpu")) await checkGpu();
  if (ONLY.has("h")) await checkH();
} finally {
  if (baseDir) rmSync(baseDir, { recursive: true, force: true });
}
console.log(`\n${passed} passed, ${failed} failed, ${lines.filter((l) => l.verdict === "REPORT").length} reported; ${((Date.now() - t0) / 1000).toFixed(0)} s`);
const json = flag("--json", null);
if (json) writeFileSync(json, JSON.stringify({ base: BASE_REV, passed, failed, lines }, null, 1));
if (failed) process.exitCode = 1;
