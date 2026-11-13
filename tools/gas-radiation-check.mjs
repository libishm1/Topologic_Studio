#!/usr/bin/env node
/**
 * The checks of physics item 8, radiation from the gas's CO2 and H2O
 * (wiki/research/fire-calibration-plan-2026-11-11.md, 13.19, "Acceptance";
 * src/core/flamescapes.js WSGG, radiationBands, marchBands, burnerBands), on
 * the CPU solver. No measured data enters any of them.
 *
 *   node tools/gas-radiation-check.mjs [--fds radi.f90] [--radcal values.json]
 *        [--only a,b,c,d,e,f,g,h,i,k] [--steps 200] [--b-json out.json]
 *        [--base DIR] [--json out.json]
 *
 * (a) Constants and functions. --fds is FDS 6.11.1's Source/radi.f90 (tag
 *     FDS-6.11.1, commit ff928db), which is not in this repository. The 170
 *     numbers of its MAKE_WSGG_ARRAYS block (lines 3231 to 3269) against the
 *     solver's WSGG: as numbers, and as the text of their literals in
 *     flamescapes.js, digit for digit. Then the solver's wsggWeight and
 *     wsggKappa against this tool's own transcription of A_WSGG and
 *     KAPPA_WSGG (below, FDS's loops in FDS's order, on the constants parsed
 *     from radi.f90), within 1e-12 relative, at T from 293.15 to 2493.15 K in
 *     50 K steps and Mr in {0, 0.005, 0.01, 0.5, 1, 1.25, 1.9, 3.99, 4, 4.01,
 *     10}. Also, judged alike, the radiation stage's own working of them: its
 *     first pass's coefficients (bandKappa) and each cell's emission
 *     (bandCellEmit) on a row of cells at those ratios against the
 *     transcription's. Without --fds, (a) is not run.
 * (b) Emissivity and absorptivity against RadCal. Always writes the solver's
 *     72 values to --b-json (default: gas-radiation-b-solver.json in the
 *     system's temporary folder): 48 emissivities, sum over j of a_j(T, Mr)
 *     (1 - exp(-kappa_j L)), and 24 absorptivities of black radiation from
 *     1173.15 K (FDS's RADTMP), sum over j of a_j(1173.15 K, Mr) (1 -
 *     exp(-kappa_j L)), for a homogeneous isothermal column at 1 atm, no soot,
 *     X_CO2 + X_H2O in {0.03, 0.15}, Mr in {1.25, 1.90}, L in {0.3, 1, 3} m;
 *     the emissivities at T in {400, 600, 900, 1200} K, the absorptivities at
 *     the gas's T in {400, 600} K. Each case's entry gives its composition
 *     (O2 and N2 the rest in the solver's air: 0.232 O2 by mass) for setting
 *     up RadCal. Also the optically thin limit, sum of a_j k_j (atm^-1 m^-1),
 *     at each T and Mr (reported, not judged).
 *     (b) is judged only with --radcal FILE: a JSON object of RadCal's values,
 *     one number per case keyed as in the written file, e.g.
 *       { "eps-T400-X0.03-Mr1.25-L0.3": 0.0412, ..., "abs-T600-X0.15-Mr1.9-L3": 0.21, ...,
 *         "planck-T400-X0.15-Mr1.25": 1.93 }
 *     (or that object under "values"): an emissivity is pi I / (sigma T^4),
 *     I the radiance leaving the column with TWALL at 0 K (or the lowest
 *     RadCal takes), over 50 to 10 000 cm^-1; an absorptivity is 1 - [I(TWALL
 *     1173.15 K) - I(TWALL 0 K)] / (sigma 1173.15^4 / pi); a "planck-" entry,
 *     optional, is RadCal's Planck mean absorption coefficient (m^-1) for
 *     that column, divided here by its p_a for the thin limit. A case passes
 *     within 25 % of RadCal's value or 0.01, whichever is larger; a case with
 *     no RadCal value fails (b).
 * (c) Gray transport in a cube: soot only, 1000 K, a 3.0 m cube of gas in
 *     black walls at ambient (lumped, eps 1), 0.2 and 0.3 m cells, kappa L in
 *     {0.1, 0.5, 1, 2, 5}. The walls' power, the mean over the steps, against
 *     4 kappa sigma (T^4 - Ta^4) V P(kappa L), P the exact escape fraction of
 *     a uniform cube by reciprocity, P(tau) = (6 / 4 tau) <1 - exp(-tau l)>
 *     over one face with cosine-weighted directions, l the chord of the unit
 *     cube, by a midpoint quadrature doubled until doubling moves no P by
 *     0.05 %. Within 2 %.
 * (d) Band transport in a cube: as (c), X_CO2 0.05 and X_H2O 0.10 (Mr 2), no
 *     soot, 600 and 1000 K, 1.2 and 3.0 m cubes, 0.2 and 0.3 m cells; the
 *     reference sum over j of 4 kappa_j sigma [a_j(T) T^4 - a_j(Ta) Ta^4] V
 *     P(kappa_j L). Within 2 %.
 * (e) A soot-free layer heats a surface it does not touch: a 3.0 x 2.4 x
 *     3.0 m box (the whole cells nearest) on 0.2, 0.27 and 0.34 m cells, its
 *     upper 1.2 m (the whole rows nearest) gas at 600 K with X_CO2 0.05 and
 *     X_H2O 0.10, air at ambient below, black walls at ambient. The floor's
 *     and the ceiling's power against sum over j of sigma [a_j(T) T^4 -
 *     a_j(Ta) Ta^4] times the integral over the surface and its hemisphere of
 *     (1 - exp(-kappa_j l)) cos / pi, l the chord through the layer as the
 *     grid holds it, by quadrature as in (c). Within 3 %, on lumped walls
 *     and on one-dimensional walls (a 16 mm gypsum board, read from their
 *     ends' deposits). Reported: the same with the item off (no emission),
 *     and the ceiling's convective gain at wallConvection beside its
 *     radiative one.
 * (f) Energy: in (c) to (e) and in the two burner runs below, in every step,
 *     what was emitted (gas, surfaces, burner) against what the gas, the
 *     solids and the walls' ends took plus what left the grid
 *     (stats.radiatedOut), within 1e-9 of the emission (float64 sums).
 * (g) The radiant fraction counted once, in both burner runs, in every step:
 *     the cells the burner burnt in emit nothing (bandCellEmit) and absorb
 *     nothing (bandGas, burnerGas), and its rays carry its radiant fraction
 *     of the heat burnt within 1e-12 relative. stats.flameSilenced reported.
 * (h) An isothermal box stays isothermal: (d)'s 3.0 m cube, soot 1e-3 added,
 *     its black walls at 600 K like its gas, 0.2 and 0.3 m cells: over the
 *     steps the gas's net radiative gain within 2 % of its emission.
 * (i) Off is off, with --base DIR (a src/core directory of the build before,
 *     e.g. from `git archive 99520c4 topologicpy-web-frontend/src/core`): the
 *     two burner runs, on lumped and on gypsum walls, and the app's design
 *     fire, with the flow on and gasRadiation 0 here, give the base's state
 *     bit for bit (T, Ts, Y, u, v, w, rho, p, the walls' nodes, the
 *     particles, the stats the base has). The unit suite and the GPU's phases
 *     are run apart (npm test; tools/flamescapes-gpu-check.mjs).
 * (k) The ledger: both burner runs with the item on and off, at the
 *     validation suite's ledger times (every 12 s): the remainder released +
 *     pilot - (gas + walls + shell + leak + radiatedOut) no larger in
 *     magnitude on than off, plus 1 % of the heat released.
 *
 * The burner runs of (f), (g) and (k): a 100 kW burner, 0.3 m square (the
 * validation suite's burner over 0.09 m2: lib/fds.mjs's base column,
 * flamescapesRun itemBurner, 16 rays), at the centre of (e)'s box's floor, the
 * box on 0.2 m cells with a door 0.8 x 2.0 m in one wall to 1.0 m of open
 * cells beyond, the solver's stone walls, 120 s with the flow on (the suite's
 * substeps): methane at a radiant fraction of 0.2, and the class A fuel (soot
 * yield 0.015) at 0.2.
 *
 * The radiation-stage checks build each scene, set its temperatures and
 * gases, and call the stage alone (flamescapes.js radiation) --steps times
 * (the plan's 200) of 0.05 s, seed 1, the step's number advanced each time so
 * that each casts new rays, every temperature set back after each. Reported
 * in every case, not judged: radFloor, radNegative, radCapped,
 * radShareNegative, surfaceFloor and the mean crossings a ray.
 */
import { readFileSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
};
const CORE = path.resolve(HERE, "../topologicpy-web-frontend/src/core");
const imp = (dir, f) => import(pathToFileURL(path.join(dir, f)).href);
const F = await imp(CORE, "flamescapes.js");
const V = await imp(CORE, "voxelize.js");
const R = await imp(CORE, "flamescapesRun.js");
const FC = await imp(CORE, "fireClasses.js");

const ONLY = new Set((flag("--only", "a,b,c,d,e,f,g,h,i,k") || "").split(","));
const STEPS = Number(flag("--steps", 200));
const DT = 0.05;
const TA = F.DEFAULTS.ambient;
const SIGMA = F.SIGMA;
const NS = F.NS, S = F.SPECIES;
const MOLAR = F.MOLAR;
const MOLAR_N2 = 0.028;
const verdicts = {};
const report = { tool: "tools/gas-radiation-check.mjs", plan: "wiki/research/fire-calibration-plan-2026-11-11.md 13.19", steps: STEPS, checks: {} };
const pct = (x) => `${(100 * x).toFixed(3)} %`;
const sum = (a) => {
  let s = 0;
  for (let q = 0; q < a.length; q += 1) s += a[q];
  return s;
};
function verdict(check, ok, line) {
  verdicts[check] = (verdicts[check] ?? true) && ok;
  console.log(`  ${ok ? "pass" : "FAIL"}  ${line}`);
}

// ------------------------------------------------------------- (a) FDS's text

/** The MAKE_WSGG_ARRAYS block of radi.f90: each array's literals as written, `_EB` dropped, and its line. */
function parseFds(file) {
  const lines = readFileSync(file, "utf8").split(/\r?\n/);
  const a = lines.findIndex((l) => l.startsWith("MAKE_WSGG_ARRAYS:"));
  const b = lines.findIndex((l) => l.startsWith("ENDIF MAKE_WSGG_ARRAYS"));
  if (a < 0 || b < a) throw new Error(`${file}: no MAKE_WSGG_ARRAYS block`);
  const arrays = {};
  for (let q = a; q < b; q += 1) {
    const m = lines[q].match(/^\s*(WSGG_\w+)\(([^)]*)\)\s*=\s*\(\/(.*)\/\)/);
    if (!m) continue;
    arrays[`${m[1]}(${m[2].replace(/\s/g, "")})`] = { line: q + 1, text: m[3].split(",").map((s) => s.trim().replace(/_EB$/, "")) };
  }
  return { arrays, block: [a + 1, b + 1] };
}

/** The 170 literals in the solver's order (flamescapes.js WSGG), from FDS's arrays. */
function fdsInSolverOrder(arrays) {
  const get = (k) => {
    if (!arrays[k]) throw new Error(`radi.f90 has no ${k}`);
    return arrays[k];
  };
  const rows = (name) => [1, 2, 3, 4].flatMap((j) => get(`${name}(${j},0:4)`).text);
  const lines = [];
  const out = {
    b1: rows("WSGG_B1_ARRAY"),
    b2: rows("WSGG_B2_ARRAY"),
    c: [1, 2, 3, 4].flatMap((j) => [0, 1, 2, 3, 4].flatMap((m) => get(`WSGG_C_ARRAY(${j},${m},0:4)`).text)),
    kp1: get("WSGG_KAPPAP1_ARRAY(1:5)").text,
    kp2: get("WSGG_KAPPAP2_ARRAY(1:5)").text,
    d: rows("WSGG_D_ARRAY"),
  };
  for (const v of Object.values(arrays)) lines.push(v.line);
  return { out, lines: [Math.min(...lines), Math.max(...lines)] };
}

/** The literals of flamescapes.js's WSGG, as text. */
function solverLiterals() {
  const src = readFileSync(path.join(CORE, "flamescapes.js"), "utf8");
  const a = src.indexOf("export const WSGG = Object.freeze({");
  const b = src.indexOf("\n});", a);
  const block = src.slice(a, b);
  const out = {};
  for (const name of ["b1", "b2", "c", "kp1", "kp2", "d"]) {
    const m = block.match(new RegExp(`\\n\\s*${name}: Object\\.freeze\\(\\[([^\\]]*)\\]\\)`));
    out[name] = m ? m[1].split(",").map((s) => s.trim()).filter(Boolean) : [];
  }
  return out;
}

/** This tool's transcription of FDS 6.11.1's KAPPA_WSGG (radi.f90 5010 to 5049), on FDS's numbers; JWSGG 1 to 5. */
function kappaWsgg(T, xH2O, xCO2, molRatio, partialPressure, jw) {
  const EPS20 = 20 * Number.EPSILON;
  if (xH2O <= EPS20 && xCO2 <= EPS20) return 0;
  let sumKappa;
  if (molRatio < 0.01) sumKappa = T.kp1[jw - 1];
  else if (molRatio > 4) sumKappa = T.kp2[jw - 1];
  else if (jw === 5) sumKappa = 0;
  else {
    sumKappa = 0;
    for (let nn = 0; nn <= 4; nn += 1) sumKappa = sumKappa + T.d[jw - 1][nn] * molRatio ** nn;
  }
  return sumKappa * partialPressure;
}

/** This tool's transcription of FDS 6.11.1's A_WSGG (radi.f90 5054 to 5105); JWSGG 1 to 5. */
function aWsgg(T, ttmp, molRatio, jw) {
  const TREF = 1200;
  if (jw === 5) {
    let sumA = 0;
    for (let mm = 1; mm <= 4; mm += 1) sumA = sumA + aWsgg(T, ttmp, molRatio, mm);
    return 1 - sumA;
  }
  let sumB = 0;
  if (molRatio < 0.01) {
    for (let mm = 0; mm <= 4; mm += 1) sumB = sumB + T.b1[jw - 1][mm] * (ttmp / TREF) ** mm;
  } else if (molRatio > 4) {
    for (let mm = 0; mm <= 4; mm += 1) sumB = sumB + T.b2[jw - 1][mm] * (ttmp / TREF) ** mm;
  } else {
    for (let mm = 0; mm <= 4; mm += 1) {
      let sumC = 0;
      for (let nn = 0; nn <= 4; nn += 1) sumC = sumC + T.c[jw - 1][mm][nn] * molRatio ** nn;
      sumB = sumB + sumC * (ttmp / TREF) ** mm;
    }
  }
  return sumB;
}

/** FDS's arrays as numbers, indexed as FDS indexes them (from 0 here). */
function fdsTables(arrays) {
  const num = (s) => Number(s.replace(/[dD]/, "e"));
  const rows = (name) => [1, 2, 3, 4].map((j) => arrays[`${name}(${j},0:4)`].text.map(num));
  return {
    b1: rows("WSGG_B1_ARRAY"),
    b2: rows("WSGG_B2_ARRAY"),
    c: [1, 2, 3, 4].map((j) => [0, 1, 2, 3, 4].map((m) => arrays[`WSGG_C_ARRAY(${j},${m},0:4)`].text.map(num))),
    d: rows("WSGG_D_ARRAY"),
    kp1: arrays["WSGG_KAPPAP1_ARRAY(1:5)"].text.map(num),
    kp2: arrays["WSGG_KAPPAP2_ARRAY(1:5)"].text.map(num),
  };
}

const relDiff = (x, ref) => (x === ref ? 0 : Math.abs(x - ref) / Math.max(Math.abs(ref), 1e-300));

function checkA() {
  console.log("\n(a) constants and functions against FDS 6.11.1's radi.f90");
  const file = flag("--fds", null);
  if (!file) {
    console.log("  not run: --fds radi.f90 (FDS 6.11.1, tag FDS-6.11.1) not given");
    report.checks.a = { run: false };
    return;
  }
  const { arrays, block } = parseFds(file);
  const { out: fdsText, lines } = fdsInSolverOrder(arrays);
  const lits = solverLiterals();
  let n = 0, numBad = 0, textBad = 0;
  const bad = [];
  for (const name of ["b1", "b2", "c", "kp1", "kp2", "d"]) {
    const fds = fdsText[name], mine = F.WSGG[name], text = lits[name];
    if (fds.length !== mine.length || text.length !== mine.length) bad.push(`${name}: ${fds.length} in FDS, ${mine.length} in the solver, ${text.length} literals`);
    for (let q = 0; q < fds.length; q += 1) {
      n += 1;
      if (Number(fds[q]) !== mine[q]) {
        numBad += 1;
        bad.push(`${name}[${q}] ${fds[q]} vs ${mine[q]}`);
      }
      if (fds[q] !== text[q]) {
        textBad += 1;
        bad.push(`${name}[${q}] text ${fds[q]} vs ${text[q]}`);
      }
    }
  }
  console.log(`  MAKE_WSGG_ARRAYS at radi.f90 lines ${block[0]} to ${block[1]}, its arrays on lines ${lines[0]} to ${lines[1]}`);
  for (const b of bad.slice(0, 10)) console.log(`    ${b}`);
  verdict("a", n === 170 && numBad === 0 && textBad === 0 && !bad.length, `${n} constants: ${numBad} differ in value, ${textBad} in their digits (170 expected, none differing)`);

  const T = fdsTables(arrays);
  const temps = [];
  for (let t = 293.15; t <= 2493.15 + 1e-9; t += 50) temps.push(+t.toFixed(2));
  const ratios = [0, 0.005, 0.01, 0.5, 1, 1.25, 1.9, 3.99, 4, 4.01, 10];
  let worstA = 0, worstK = 0, at = "", atK = "";
  for (const Mr of ratios) {
    for (let j = 1; j <= 5; j += 1) {
      // k_j: KAPPA_WSGG at a partial pressure of 1 atm, with both gases present.
      const k = kappaWsgg(T, 0.1, 0.1, Mr, 1, j);
      const dk = relDiff(F.wsggKappa(Mr, j - 1), k);
      if (dk > worstK) [worstK, atK] = [dk, `Mr ${Mr} j ${j}`];
      for (const t of temps) {
        const d = relDiff(F.wsggWeight(t, Mr, j - 1), aWsgg(T, t, Mr, j));
        if (d > worstA) [worstA, at] = [d, `T ${t} Mr ${Mr} j ${j}`];
      }
    }
  }
  verdict("a", worstA <= 1e-12, `a_j: ${temps.length} temperatures x ${ratios.length} ratios x 5, worst relative difference ${worstA.toExponential(2)}${at ? ` (${at})` : ""} (at most 1e-12)`);
  verdict("a", worstK <= 1e-12, `k_j: ${ratios.length} ratios x 5, worst relative difference ${worstK.toExponential(2)}${atK ? ` (${atK})` : ""} (at most 1e-12)`);

  // The radiation stage's own working: a row of open cells, one a ratio, at T = 1200 K, then each at a temperature of the list.
  const row = ratios.length;
  const sc = boxScene({ inner: [row, 1, 1], h: 0.1, material: BLACK });
  const sim = solver(sc, { gasRadiation: 1 });
  const gas = openCells(sim);
  const X = 0.1;
  gas.forEach((c, q) => {
    const Mr = ratios[q];
    const xc = X / (1 + Mr), xw = X - xc;
    setGas(sim, c, 1200, mixture({ xc, xw }));
  });
  // A short step (0.1 ms), so that no cell's emission reaches the cap of half its heat and every band's weight shows.
  const dtA = 1e-4;
  let worstKap = 0, worstE = 0, atE = "", compared = 0;
  for (const t of temps) {
    for (const c of gas) sim.T[c] = t;
    const before = sim.T.slice();
    F.radiation(sim, dtA);
    const kap = sim.work.bandKappa, mr = sim.work.bandMr;
    for (const c of gas) {
      const fr = fractionsOf(sim, c);
      const ratio = fr.xw / (fr.xc + 20 * Number.EPSILON);
      if (mr[c] !== ratio) worstKap = Math.max(worstKap, relDiff(mr[c], ratio));
      const pa = (F.P_AMBIENT * (fr.xw + fr.xc)) / 101325;
      let E = 0;
      for (let j = 1; j <= 5; j += 1) {
        const kg = kappaWsgg(T, fr.xw, fr.xc, ratio, pa, j);
        if (j < 5) worstKap = Math.max(worstKap, relDiff(kap[4 * c + j - 1], kg));
        const e = 4 * kg * SIGMA * (aWsgg(T, before[c], ratio, j) * before[c] ** 4 - aWsgg(T, TA, ratio, j) * TA ** 4) * sim.V * dtA;
        if (e > 0) E += e;
      }
      const Cg = sim.rho[c] * F.mixtureCp(sim.Y, c * NS) * sim.V;
      E = Math.min(E, 0.5 * Cg * (before[c] - TA));
      if (!(before[c] > TA + sim.P.gasEmitRise)) E = 0;
      if (E > 0) compared += 1;
      const d = relDiff(sim.work.bandCellEmit[c], E);
      if (d > worstE) [worstE, atE] = [d, `T ${t} Mr ${ratios[gas.indexOf(c)]}`];
    }
    sim.T.set(before);
    sim.steps += 1;
  }
  verdict("a", worstKap <= 1e-12, `the stage's first pass (bandMr, bandKappa) against KAPPA_WSGG: worst relative difference ${worstKap.toExponential(2)} (at most 1e-12)`);
  verdict("a", worstE <= 1e-12, `the stage's emission by cell (bandCellEmit) against the transcription's, ${compared} cells that emit: worst relative difference ${worstE.toExponential(2)}${atE ? ` (${atE})` : ""} (at most 1e-12)`);
  report.checks.a = { run: true, constants: n, valueMismatches: numBad, textMismatches: textBad, worstWeight: worstA, worstKappa: worstK, worstStageKappa: worstKap, worstStageEmission: worstE, pass: verdicts.a };
}

// ------------------------------------------------------------- scenes

const BLACK = { name: "black", rho: 2700, c: 800, k: 2.5, eps: 1 };
const BOARD = { thickness: 0.016, rho: 1440, c: 840, k: 0.48 };
const gypsum = (h) => ({ name: "gypsum", rho: (BOARD.rho * BOARD.thickness) / h, c: BOARD.c, k: BOARD.k, eps: 1, layers: [BOARD] });
const INERT_FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };

/**
 * A box of inner[0] x inner[1] x inner[2] open cells (y up) in walls one cell
 * thick at the grid's edge, of `material` (null: the solver's stone); with
 * `beyond`, that many open cells past its x+ wall, and a door through that
 * wall of `door` = [width, height] cells from the floor, centred in z.
 */
function boxScene({ inner, h, material = null, beyond = 0, door = null }) {
  const [ni, nj, nk] = inner;
  const nx = ni + 2 + beyond, ny = nj + 2, nz = nk + 2;
  const N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * V.MATERIALS);
  const solid = new Uint8Array(N);
  const k0 = door ? 1 + Math.floor((nk - door[0]) / 2) : 0;
  for (let c = 0; c < N; c += 1) {
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    if (i > ni + 1) continue;
    if (!(i === 0 || j === 0 || k === 0 || i === ni + 1 || j === ny - 1 || k === nz - 1)) continue;
    if (door && i === ni + 1 && j >= 1 && j <= door[1] && k >= k0 && k < k0 + door[0]) continue;
    solid[c] = 1;
    fraction[c * V.MATERIALS] = 1;
  }
  return { grid, fraction, solid, material, contents: { cells: [], masses: [] }, ignition: null, pilot: null };
}

function solver(scene, options) {
  const inert = scene.material ? { inert: [scene.material, scene.material, scene.material] } : {};
  return F.createSolver(scene, { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, seed: 1, ...inert, ...options });
}

const openCells = (sim) => {
  const out = [];
  for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== F.SOLID) out.push(c);
  return out;
};

/** Mass fractions for mole fractions of CO2 and H2O, soot's mass fraction ys, and air (0.232 O2 by mass) the rest. */
function mixture({ xc = 0, xw = 0, ys = 0 }) {
  const airO2 = 0.232 / 0.032 / (0.232 / 0.032 + 0.768 / MOLAR_N2);
  const rest = 1 - xc - xw;
  const xo = rest * airO2, xn = rest - xo;
  const m = xc * MOLAR[S.CO2] + xw * MOLAR[S.H2O] + xo * MOLAR[S.O2] + xn * MOLAR_N2;
  const Y = new Float64Array(NS);
  Y[S.CO2] = ((xc * MOLAR[S.CO2]) / m) * (1 - ys);
  Y[S.H2O] = ((xw * MOLAR[S.H2O]) / m) * (1 - ys);
  Y[S.O2] = ((xo * MOLAR[S.O2]) / m) * (1 - ys);
  Y[S.SOOT] = ys;
  return Y;
}

function setGas(sim, c, T, Y) {
  for (let s = 0; s < NS; s += 1) sim.Y[c * NS + s] = Y[s];
  sim.T[c] = T;
  sim.rho[c] = F.gasDensity(T, sim.Y, c * NS);
}

/** A cell's mole fractions of CO2 and H2O as the solver takes them (gasDensity's sums). */
function fractionsOf(sim, c) {
  let inv = 0, rest = 1;
  for (let s = 0; s < NS; s += 1) {
    const y = sim.Y[c * NS + s];
    inv += y / MOLAR[s];
    rest -= y;
  }
  inv += Math.max(0, rest) / MOLAR_N2;
  return { xc: sim.Y[c * NS + S.CO2] / MOLAR[S.CO2] / inv, xw: sim.Y[c * NS + S.H2O] / MOLAR[S.H2O] / inv };
}

/** The solid cell's group in a box: floor, ceiling, x-, x+, z-, z+ (floor and ceiling first). */
function groupOf(sim, c) {
  const { nx, ny } = sim.grid;
  const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
  if (j === 0) return "floor";
  if (j === ny - 1) return "ceiling";
  if (i === 0) return "x-";
  if (k === 0) return "z-";
  if (k === sim.grid.nz - 1) return "z+";
  return "x+";
}

/** One step's radiation tallies (J): emitted by the gas, the surfaces and the burner; taken by the gas, by each group of solids (walls' ends included), and out. */
function readStep(sim, outBefore, groups = true) {
  const w = sim.work;
  const gasEmit = sum(w.bandEmit.subarray(0, 5)), surfEmit = sum(w.bandEmit.subarray(5, 10));
  const burnerEmit = w.burnerEmit ? sum(w.burnerEmit) : 0;
  const lists = [[w.bandGas, w.bandSolid, w.bandWallLo, w.bandWallHi]];
  if (w.burnerEmit) lists.push([w.burnerGas, w.burnerSolid, w.burnerWallLo, w.burnerWallHi]);
  let gas = 0, solid = 0;
  const byGroup = {};
  for (const [G, Sd, Lo, Hi] of lists) {
    gas += sum(G);
    for (let c = 0; c < sim.N; c += 1) {
      if (!Sd[c]) continue;
      solid += Sd[c];
      if (groups) {
        const g = groupOf(sim, c);
        byGroup[g] = (byGroup[g] || 0) + Sd[c];
      }
    }
    if (sim.wall) {
      for (let q = 0; q < sim.wall.cells.length; q += 1) {
        const e = (Lo ? Lo[q] : 0) + (Hi ? Hi[q] : 0);
        if (!e) continue;
        solid += e;
        if (groups) {
          const g = groupOf(sim, sim.wall.cells[q]);
          byGroup[g] = (byGroup[g] || 0) + e;
        }
      }
    }
  }
  const out = sim.stats.radiatedOut - outBefore;
  const emitted = gasEmit + surfEmit + burnerEmit;
  return { gasEmit, surfEmit, burnerEmit, emitted, gas, solid, out, byGroup, imbalance: emitted - (gas + solid + out) };
}

/**
 * The radiation stage alone, `steps` times from the same temperatures (each
 * set back after), the step's number advanced each time; the mean tallies a
 * step (J) and the worst energy imbalance relative to the step's emission.
 */
function runStage(sim, steps = STEPS) {
  const T0 = sim.T.slice(), Ts0 = sim.Ts.slice();
  const W0 = sim.wall ? sim.wall.T.slice() : null, L0 = sim.wall ? sim.wall.last.slice() : null;
  const acc = { gasEmit: 0, surfEmit: 0, gas: 0, solid: 0, out: 0, byGroup: {} };
  let worst = 0;
  const st0 = { ...sim.stats };
  for (let s = 0; s < steps; s += 1) {
    const out0 = sim.stats.radiatedOut ?? 0;
    F.radiation(sim, DT);
    if (sim.P.gasRadiation > 0) {
      const r = readStep(sim, out0);
      for (const k of ["gasEmit", "surfEmit", "gas", "solid", "out"]) acc[k] += r[k];
      for (const [g, e] of Object.entries(r.byGroup)) acc.byGroup[g] = (acc.byGroup[g] || 0) + e;
      if (r.emitted > 0) worst = Math.max(worst, Math.abs(r.imbalance) / r.emitted);
    }
    sim.T.set(T0);
    sim.Ts.set(Ts0);
    if (W0) {
      sim.wall.T.set(W0);
      sim.wall.last.set(L0);
    }
    sim.steps += 1;
    sim.time += DT;
  }
  const mean = { gasEmit: acc.gasEmit / steps, surfEmit: acc.surfEmit / steps, gas: acc.gas / steps, solid: acc.solid / steps, out: acc.out / steps, byGroup: Object.fromEntries(Object.entries(acc.byGroup).map(([g, e]) => [g, e / steps])) };
  const tallies = {};
  for (const k of Object.keys(F.BAND_STATS)) tallies[k] = (sim.stats[k] ?? 0) - (st0[k] ?? 0);
  return { mean, worst, tallies };
}

const talliesLine = (t) =>
  `radFloor ${(t.radFloor / STEPS).toExponential(2)} J, radNegative ${(t.radNegative / STEPS).toExponential(2)} J, radCapped ${(t.radCapped / STEPS).toExponential(2)} J, radShareNegative ${(t.radShareNegative / STEPS).toExponential(2)} J, surfaceFloor ${(t.surfaceFloor / STEPS).toExponential(2)} J a step; ${t.radRays ? (t.radCrossings / t.radRays).toFixed(2) : "-"} crossings a ray`;

// ------------------------------------------------------------- quadrature

/**
 * For rays leaving a rectangle's points (uniform over it) in one direction,
 * the mean of 1 - exp(-c d), d the part of the height between lo and hi that
 * the ray climbs inside the box before it leaves by a side: the height Y at
 * which a ray leaves by a side has P(Y > y) = (1 - A y)+ (1 - B y)+ (A, B the
 * direction's horizontal run per unit height over the box's widths), so the
 * mean over the rectangle is a one-dimensional integral, worked in closed
 * form: of (1 - exp(-c s)) times the density (A + B) - 2 A B y from lo to
 * min(hi, 1 / A, 1 / B), plus 1 - exp(-c (hi - lo)) for the rays that reach hi.
 */
function slabMean(c, A, B, lo, hi) {
  const yStar = Math.min(A > 0 ? 1 / A : Infinity, B > 0 ? 1 / B : Infinity);
  const top = Math.min(hi, yStar);
  let mean = 0;
  const S = top - lo;
  if (S > 0) {
    const alpha = A + B - 2 * A * B * lo, beta = 2 * A * B;
    const e = Math.exp(-c * S);
    // The integral from 0 to S of (1 - exp(-c s)) (alpha - beta s) ds.
    mean += alpha * (S + Math.expm1(-c * S) / c) - beta * ((S * S) / 2 - (-Math.expm1(-c * S) - c * S * e) / (c * c));
  }
  if (hi > lo) mean += -Math.expm1(-c * (hi - lo)) * Math.max(0, 1 - A * hi) * Math.max(0, 1 - B * hi);
  return mean;
}

/**
 * The cosine-weighted mean over a hemisphere of f(dy, a, b) (dy the normal's
 * component, a and b the horizontal components' magnitudes over dy), a
 * midpoint rule in u = dy^2 and the azimuth over a quarter (the boxes being
 * symmetric), doubled until doubling moves no value by 0.05 % (the plan's
 * criterion). Returns the values, the last change and the grid.
 */
function hemisphere(f, count, start = 64) {
  const at = (n) => {
    const out = new Float64Array(count);
    for (let p = 0; p < n; p += 1) {
      const mu = Math.sqrt((p + 0.5) / n), st = Math.sqrt(1 - mu * mu);
      for (let q = 0; q < n; q += 1) {
        const phi = (Math.PI / 2) * ((q + 0.5) / n);
        f(mu, (st * Math.cos(phi)) / mu, (st * Math.sin(phi)) / mu, out);
      }
    }
    for (let t = 0; t < count; t += 1) out[t] /= n * n;
    return out;
  };
  let n = start, prev = at(n);
  for (let r = 0; r < 8; r += 1) {
    n *= 2;
    const next = at(n);
    let change = 0;
    for (let t = 0; t < count; t += 1) change = Math.max(change, Math.abs(next[t] - prev[t]) / Math.abs(next[t]));
    if (change < 5e-4) return { values: next, change, grid: n };
    prev = next;
  }
  throw new Error("the quadrature did not converge");
}

/** The exact escape fractions of a uniform unit cube at optical sides `taus`: (6 / 4 tau) <1 - exp(-tau l)> over a face (reciprocity). */
function cubeEscape(taus) {
  const r = hemisphere((dy, a, b, out) => {
    for (let t = 0; t < taus.length; t += 1) out[t] += slabMean(taus[t] / dy, a, b, 0, 1);
  }, taus.length);
  return { P: Array.from(r.values, (v, t) => (6 / (4 * taus[t])) * v), change: r.change, grid: `${r.grid} x ${r.grid} directions` };
}

/**
 * Over a box Lx x H x Lz's floor (from below) or ceiling (from above), the
 * integral over the surface of the cosine-weighted mean of (1 - exp(-kappa
 * l)) for each kappa, l the chord through the layer from y0 to H: m^2.
 */
function layerIntegrals(kappas, Lx, H, Lz, y0, ceiling) {
  const r = hemisphere((dy, a, b, out) => {
    for (let t = 0; t < kappas.length; t += 1) out[t] += ceiling ? slabMean(kappas[t] / dy, a / Lx, b / Lz, 0, H - y0) : slabMean(kappas[t] / dy, a / Lx, b / Lz, y0, H);
  }, kappas.length);
  return { values: Array.from(r.values, (v) => v * Lx * Lz), change: r.change, grid: `${r.grid} x ${r.grid} directions` };
}

/** Band j's source sigma [a_j(T) T^4 - a_j(Ta) Ta^4] (W/m2) and absorption coefficient for a cell's gas. */
function bandsOf(sim, c, T) {
  const { xc, xw } = fractionsOf(sim, c);
  const Mr = xw / (xc + 20 * Number.EPSILON);
  const pa = (F.P_AMBIENT * (xw + xc)) / 101325;
  const ks = sim.P.sootAbsorption * sim.Y[c * NS + S.SOOT];
  return [0, 1, 2, 3, 4].map((j) => ({ kappa: (xw <= 20 * Number.EPSILON && xc <= 20 * Number.EPSILON ? 0 : F.wsggKappa(Mr, j) * pa) + ks, source: SIGMA * (F.wsggWeight(T, Mr, j) * T ** 4 - F.wsggWeight(TA, Mr, j) * TA ** 4) }));
}

// ------------------------------------------------------------- (b)

function checkB() {
  console.log("\n(b) emissivity and absorptivity: the solver's values for RadCal");
  const sums = [0.03, 0.15], ratiosB = [1.25, 1.9], lengths = [0.3, 1, 3];
  const RADTMP = 1173.15;
  const airO2 = 0.232 / 0.032 / (0.232 / 0.032 + 0.768 / MOLAR_N2);
  const cases = [];
  const column = (X, Mr) => {
    const xc = X / (1 + Mr), xw = X - xc;
    const ratio = xw / (xc + 20 * Number.EPSILON);
    return { xc, xw, ratio, pa: (F.P_AMBIENT * (xw + xc)) / 101325, xo: (1 - X) * airO2, xn: (1 - X) * (1 - airO2) };
  };
  const value = (Tw, col, L) => {
    let e = 0;
    for (let j = 0; j < 4; j += 1) e += F.wsggWeight(Tw, col.ratio, j) * (1 - Math.exp(-F.wsggKappa(col.ratio, j) * col.pa * L));
    return e;
  };
  for (const kind of ["eps", "abs"]) {
    for (const T of kind === "eps" ? [400, 600, 900, 1200] : [400, 600]) {
      for (const X of sums) {
        for (const Mr of ratiosB) {
          for (const L of lengths) {
            const col = column(X, Mr);
            const key = `${kind}-T${T}-X${X}-Mr${Mr}-L${L}`;
            cases.push({ key, kind: kind === "eps" ? "emissivity" : "absorptivity", T_K: T, ...(kind === "abs" ? { source_K: RADTMP } : {}), pressure_atm: 1, X_CO2: col.xc, X_H2O: col.xw, X_O2: col.xo, X_N2: col.xn, Mr, L_m: L, solver: value(kind === "eps" ? T : RADTMP, col, L) });
          }
        }
      }
    }
  }
  const planck = [];
  for (const T of [400, 600, 900, 1200]) {
    for (const X of sums) {
      for (const Mr of ratiosB) {
        const col = column(X, Mr);
        let k = 0;
        for (let j = 0; j < 4; j += 1) k += F.wsggWeight(T, col.ratio, j) * F.wsggKappa(col.ratio, j);
        planck.push({ key: `planck-T${T}-X${X}-Mr${Mr}`, T_K: T, X_CO2: col.xc, X_H2O: col.xw, pa_atm: col.pa, solverThin_perAtm_perM: k });
      }
    }
  }
  const out = flag("--b-json", path.join(os.tmpdir(), "gas-radiation-b-solver.json"));
  writeFileSync(out, JSON.stringify({ tool: report.tool, check: "13.19 (b)", radcal: "github.com/firemodels/radcal at abe2a8f, built from its source, run from its own input file", count: cases.length, cases, thinLimit: planck }, null, 1));
  console.log(`  ${cases.filter((c) => c.kind === "emissivity").length} emissivities and ${cases.filter((c) => c.kind === "absorptivity").length} absorptivities written to ${out}`);
  for (const c of cases) console.log(`    ${c.key.padEnd(30)} ${c.solver.toFixed(5)}`);
  console.log("  the optically thin limit, sum of a_j k_j (atm^-1 m^-1), reported:");
  for (const p of planck.filter((q) => q.key.includes("X0.15"))) console.log(`    T ${p.T_K} K, Mr ${p.key.split("Mr")[1]}: ${p.solverThin_perAtm_perM.toFixed(3)}`);
  const file = flag("--radcal", null);
  report.checks.b = { cases: cases.length, file: out };
  if (!file) {
    console.log("  not judged: no --radcal file (the plan's reference is RadCal; no other is taken)");
    return;
  }
  const raw = JSON.parse(readFileSync(file, "utf8"));
  const ref = raw.values ?? raw;
  let worst = 0, failed = 0;
  for (const c of cases) {
    const r = ref[c.key];
    const ok = Number.isFinite(r) && Math.abs(c.solver - r) <= Math.max(0.25 * Math.abs(r), 0.01);
    if (!ok) failed += 1;
    if (Number.isFinite(r)) worst = Math.max(worst, Math.abs(c.solver - r) / Math.max(0.25 * Math.abs(r), 0.01));
    verdict("b", ok, `${c.key.padEnd(30)} solver ${c.solver.toFixed(5)}, RadCal ${Number.isFinite(r) ? r.toFixed(5) : "missing"} (within 25 % or 0.01)`);
  }
  for (const p of planck) {
    const r = ref[p.key];
    if (Number.isFinite(r)) console.log(`  reported: ${p.key}: solver ${p.solverThin_perAtm_perM.toFixed(3)}, RadCal ${(r / p.pa_atm).toFixed(3)} atm^-1 m^-1`);
  }
  report.checks.b = { ...report.checks.b, radcal: file, failed, worstOfTolerance: worst, pass: verdicts.b };
}

// ------------------------------------------------------------- (c), (d), (h)

function cube(L, h, T, Y, wallsAt = TA) {
  const n = Math.round(L / h);
  const sim = solver(boxScene({ inner: [n, n, n], h, material: BLACK }), { gasRadiation: 1 });
  for (const c of openCells(sim)) setGas(sim, c, T, Y);
  for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] === F.SOLID) sim.Ts[c] = wallsAt;
  return { sim, n, gasCell: openCells(sim)[0] };
}

function checkC() {
  console.log("\n(c) gray transport in a cube: soot only, 1000 K, a 3.0 m cube, black walls at ambient");
  const taus = [0.1, 0.5, 1, 2, 5];
  const esc = cubeEscape(taus);
  console.log(`  P(tau) by quadrature (${esc.grid}; last doubling moved it ${pct(esc.change)}): ${esc.P.map((p, t) => `${taus[t]}: ${p.toFixed(5)}`).join(", ")}`);
  const L = 3.0, T = 1000;
  const rows = [];
  for (const h of [0.2, 0.3]) {
    for (let t = 0; t < taus.length; t += 1) {
      const kappa = taus[t] / L;
      const { sim } = cube(L, h, T, mixture({ ys: kappa / F.DEFAULTS.sootAbsorption }));
      const r = runStage(sim);
      const power = r.mean.solid / DT;
      const ref = 4 * kappa * SIGMA * (T ** 4 - TA ** 4) * L ** 3 * esc.P[t];
      const ratio = power / ref;
      verdict("c", Math.abs(ratio - 1) <= 0.02, `h ${h} m, kappa L ${taus[t]}: walls ${(power / 1e3).toFixed(3)} kW, reference ${(ref / 1e3).toFixed(3)} kW, ratio ${ratio.toFixed(4)} (within 2 %)`);
      verdict("f", r.worst <= 1e-9, `(c) h ${h}, kappa L ${taus[t]}: worst step imbalance ${r.worst.toExponential(2)} of its emission (at most 1e-9)`);
      console.log(`        ${talliesLine(r.tallies)}`);
      rows.push({ h, tau: taus[t], power, ref, ratio, imbalance: r.worst, tallies: r.tallies });
    }
  }
  report.checks.c = { P: esc, rows, pass: verdicts.c };
}

function checkD() {
  console.log("\n(d) band transport in a cube: X_CO2 0.05, X_H2O 0.10, no soot, black walls at ambient");
  const Y = mixture({ xc: 0.05, xw: 0.1 });
  const rows = [];
  for (const L of [1.2, 3.0]) {
    const probe = cube(L, 0.3, 600, Y);
    const kap = bandsOf(probe.sim, probe.gasCell, 600).map((b) => b.kappa);
    const esc = cubeEscape(kap.slice(0, 4).map((k) => k * L));
    console.log(`  L ${L} m: kappa_j ${kap.map((k) => k.toFixed(4)).join(", ")} m^-1; P ${esc.P.map((p) => p.toFixed(5)).join(", ")} (last doubling ${pct(esc.change)})`);
    for (const T of [600, 1000]) {
      for (const h of [0.2, 0.3]) {
        const { sim, gasCell } = cube(L, h, T, Y);
        const bands = bandsOf(sim, gasCell, T);
        let ref = 0;
        for (let j = 0; j < 4; j += 1) ref += 4 * bands[j].kappa * bands[j].source * L ** 3 * esc.P[j];
        const r = runStage(sim);
        const power = r.mean.solid / DT;
        const ratio = power / ref;
        verdict("d", Math.abs(ratio - 1) <= 0.02, `L ${L} m, ${T} K, h ${h} m: walls ${(power / 1e3).toFixed(3)} kW, reference ${(ref / 1e3).toFixed(3)} kW, ratio ${ratio.toFixed(4)} (within 2 %)`);
        verdict("f", r.worst <= 1e-9, `(d) L ${L}, ${T} K, h ${h}: worst step imbalance ${r.worst.toExponential(2)} of its emission (at most 1e-9)`);
        console.log(`        ${talliesLine(r.tallies)}`);
        rows.push({ L, T, h, power, ref, ratio, imbalance: r.worst, tallies: r.tallies });
      }
    }
  }
  report.checks.d = { rows, pass: verdicts.d };
}

function checkH() {
  console.log("\n(h) an isothermal box stays isothermal: (d)'s 3.0 m cube, soot 1e-3, gas and black walls at 600 K");
  const Y = mixture({ xc: 0.05, xw: 0.1, ys: 1e-3 });
  const rows = [];
  for (const h of [0.2, 0.3]) {
    const { sim } = cube(3.0, h, 600, Y, 600);
    const r = runStage(sim);
    const net = r.mean.gas - r.mean.gasEmit;
    const rel = net / r.mean.gasEmit;
    verdict("h", Math.abs(rel) <= 0.02, `h ${h} m: gas emits ${(r.mean.gasEmit / DT / 1e3).toFixed(2)} kW, absorbs ${(r.mean.gas / DT / 1e3).toFixed(2)} kW, net ${pct(rel)} of its emission (within 2 %)`);
    // Where the walls' rays went: the gas, other solids, or out of the grid.
    console.log(`        walls emit ${(r.mean.surfEmit / DT / 1e3).toFixed(2)} kW; solids take ${(r.mean.solid / DT / 1e3).toFixed(2)} kW, ${(r.mean.out / DT / 1e3).toFixed(2)} kW leaves the grid; ${talliesLine(r.tallies)}`);
    verdict("f", r.worst <= 1e-9, `(h) h ${h}: worst step imbalance ${r.worst.toExponential(2)} of its emission (at most 1e-9)`);
    rows.push({ h, gasEmit: r.mean.gasEmit / DT, gasAbsorbed: r.mean.gas / DT, wallEmit: r.mean.surfEmit / DT, solid: r.mean.solid / DT, out: r.mean.out / DT, rel, tallies: r.tallies });
  }
  report.checks.h = { rows, pass: verdicts.h };
}

// ------------------------------------------------------------- (e)

function checkE() {
  console.log("\n(e) a soot-free layer at 600 K heats the floor it does not touch: 3.0 x 2.4 x 3.0 m, black walls at ambient");
  const Y = mixture({ xc: 0.05, xw: 0.1 });
  const air = mixture({});
  const rows = [];
  for (const h of [0.2, 0.27, 0.34]) {
    const ni = Math.round(3.0 / h), nj = Math.round(2.4 / h), nk = Math.round(3.0 / h), nl = Math.round(1.2 / h);
    const Lx = ni * h, H = nj * h, Lz = nk * h, y0 = (nj - nl) * h;
    let refs = null;
    for (const walls of ["lumped", "gypsum"]) {
      for (const on of [1, 0]) {
        if (walls === "gypsum" && !on) continue;
        const sim = solver(boxScene({ inner: [ni, nj, nk], h, material: walls === "lumped" ? BLACK : gypsum(h) }), { gasRadiation: on });
        if (walls === "gypsum" && !(sim.wall && sim.wall.cells.length)) throw new Error("the gypsum box has no one-dimensional walls");
        let layerCell = -1;
        for (const c of openCells(sim)) {
          const j = Math.floor(c / sim.grid.nx) % sim.grid.ny;
          if (j > nj - nl) {
            setGas(sim, c, 600, Y);
            layerCell = c;
          } else setGas(sim, c, TA, air);
        }
        if (!refs) {
          const bands = bandsOf(sim, layerCell, 600);
          const fl = layerIntegrals(bands.slice(0, 4).map((b) => b.kappa), Lx, H, Lz, y0, false);
          const ce = layerIntegrals(bands.slice(0, 4).map((b) => b.kappa), Lx, H, Lz, y0, true);
          refs = {
            floor: bands.slice(0, 4).reduce((s, b, j) => s + b.source * fl.values[j], 0),
            ceiling: bands.slice(0, 4).reduce((s, b, j) => s + b.source * ce.values[j], 0),
            change: Math.max(fl.change, ce.change),
          };
          console.log(`  h ${h} m: box ${Lx.toFixed(2)} x ${H.toFixed(2)} x ${Lz.toFixed(2)} m, layer ${nl} rows (${(nl * h).toFixed(2)} m); reference floor ${(refs.floor / 1e3).toFixed(3)} kW, ceiling ${(refs.ceiling / 1e3).toFixed(3)} kW (last doubling ${pct(refs.change)})`);
        }
        const r = runStage(sim);
        const floor = (r.mean.byGroup.floor || 0) / DT, ceiling = (r.mean.byGroup.ceiling || 0) / DT;
        if (!on) {
          console.log(`        item off: floor ${floor.toFixed(1)} W, ceiling ${ceiling.toFixed(1)} W (the gas emits nothing)`);
          rows.push({ h, walls, on: false, floor, ceiling });
          continue;
        }
        const rf = floor / refs.floor, rc = ceiling / refs.ceiling;
        verdict("e", Math.abs(rf - 1) <= 0.03, `h ${h} m, ${walls} walls: floor ${(floor / 1e3).toFixed(3)} kW, ratio ${rf.toFixed(4)} (within 3 %)`);
        verdict("e", Math.abs(rc - 1) <= 0.03, `h ${h} m, ${walls} walls: ceiling ${(ceiling / 1e3).toFixed(3)} kW, ratio ${rc.toFixed(4)} (within 3 %)`);
        verdict("f", r.worst <= 1e-9, `(e) h ${h}, ${walls}: worst step imbalance ${r.worst.toExponential(2)} of its emission (at most 1e-9)`);
        const convective = sim.P.wallConvection * (600 - TA) * Lx * Lz;
        console.log(`        reported: the ceiling's radiative gain ${(ceiling / 1e3).toFixed(2)} kW beside its convective ${(convective / 1e3).toFixed(2)} kW at ${sim.P.wallConvection} W/m2K; ${talliesLine(r.tallies)}`);
        rows.push({ h, walls, on: true, floor, ceiling, refFloor: refs.floor, refCeiling: refs.ceiling, rf, rc, convective, imbalance: r.worst, tallies: r.tallies });
      }
    }
  }
  report.checks.e = { rows, pass: verdicts.e };
}

// ------------------------------------------------------------- burner runs

/** (e)'s box on 0.2 m cells with a door 0.8 x 2.0 m to 1.0 m of open cells, a 100 kW burner of 0.09 m2 at the floor's centre (the suite's: lib/fds.mjs burnerBase, itemBurner). */
function burnerScene(fuel, walls = null) {
  const h = 0.2;
  const sc = boxScene({ inner: [15, 12, 15], h, material: walls === "gypsum" ? gypsum(h) : null, beyond: 5, door: [4, 10] });
  const { nx, ny } = sc.grid;
  const cell0 = 8 + nx * (1 + ny * 8);
  const spec = R.itemBurner(sc.grid, sc.solid, cell0, { alpha: 0.0117, item: { area: 0.09, mass: 1 }, fuel });
  spec.hrr = [[0, 100e3]];
  spec.design = null;
  spec.radiantFraction = 0.2;
  spec.rays = 16;
  return { ...sc, burner: spec, fuels: { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL } };
}

const FUELS = {
  methane: { ...F.METHANE, embers: false, ignitionTemperature: 300 },
  "class A": FC.fuelsFor("A").ignitionFuel,
};

/** A burner run of `seconds` with the flow on, the validation suite's substeps; `each(sim)` after every step; the ledger at every 12 s (J). */
function burnerRun(fuel, options, seconds, each = null, walls = null) {
  const scene = burnerScene(fuel, walls);
  const sim = solver(scene, options);
  const h = scene.grid.h;
  const ledger = [];
  let speed = 0;
  const dt = sim.P.dt;
  for (let k = 0; k < seconds; k += 1) {
    const end = k + 1;
    const substeps = F.substepsFor(sim.P, h, speed, dt);
    while (sim.time < end - 1e-9) {
      F.step(sim, Math.min(dt / substeps, end - sim.time));
      if (each) each(sim);
    }
    const reading = F.healthReadings(sim, sim.grid, sim.P, sim.V);
    speed = reading.maxSpeed;
    if (end % 12 === 0 || end === seconds) {
      let wallHeat = 0;
      for (let c = 0; c < sim.N; c += 1) if (sim.inertC[c] > 0) wallHeat += sim.inertC[c] * (sim.Ts[c] - TA);
      const st = sim.stats;
      const out = st.radiatedOut ?? 0;
      const remainder = st.released + st.pilotHeat - (reading.gasHeat + wallHeat + st.shellHeat + (st.leakEnthalpy || 0) + out);
      // Reported, not judged: the gas's heat at each open cell's own c_p, below ambient too (the ledger's is the health guard's, at 1005 J/(kg K) over the cells above ambient).
      let gasOwn = 0;
      for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== F.SOLID) gasOwn += sim.rho[c] * sim.V * F.mixtureCp(sim.Y, c * NS) * (sim.T[c] - TA);
      const remainderOwn = remainder + reading.gasHeat - gasOwn;
      ledger.push({ t: end, released: st.released, pilot: st.pilotHeat, gas: reading.gasHeat, walls: wallHeat, shell: st.shellHeat, leak: st.leakEnthalpy || 0, radiatedOut: st.radiatedOut ?? null, radiated: st.radiated, surfaceFloor: st.surfaceFloor ?? null, remainder, gasOwn, remainderOwn });
    }
  }
  return { sim, ledger };
}

function checkBurners() {
  console.log("\n(f), (g), (k) the burner runs: 100 kW, 0.3 m square, radiant fraction 0.2, 120 s with the flow on");
  const out = {};
  for (const [name, fuel] of Object.entries(FUELS)) {
    let worstF = 0, worstG = 0, silencedEmit = 0, silencedTook = 0, steps = 0, silencedCells = 0;
    let released0 = 0, outBefore = 0;
    const each = (sim) => {
      const b = sim.burner;
      const r = readStep(sim, outBefore, false);
      outBefore = sim.stats.radiatedOut;
      steps += 1;
      if (r.emitted > 0) worstF = Math.max(worstF, Math.abs(r.imbalance) / r.emitted);
      const burnt = b.released - released0;
      released0 = b.released;
      const want = b.radiantFraction * burnt;
      if (want > 0) worstG = Math.max(worstG, Math.abs(r.burnerEmit - want) / want);
      else if (r.burnerEmit !== 0) worstG = Infinity;
      const flame = sim.work.bandFlame;
      for (let c = 0; c < sim.N; c += 1) {
        if (flame[c] !== sim.steps) continue;
        silencedCells += 1;
        if (sim.work.bandCellEmit[c] !== 0) silencedEmit += 1;
        if (sim.work.bandGas[c] !== 0 || sim.work.burnerGas[c] !== 0) silencedTook += 1;
      }
    };
    const t0 = performance.now();
    const on = burnerRun(fuel, { gasRadiation: 1 }, 120, each);
    const off = burnerRun(fuel, {}, 120);
    const st = on.sim.stats;
    console.log(`  ${name}: ${steps} steps (${((performance.now() - t0) / 1e3).toFixed(0)} s for both runs); released ${(st.released / 1e6).toFixed(2)} MJ`);
    verdict("f", worstF <= 1e-9, `${name}: worst step imbalance ${worstF.toExponential(2)} of the step's emission (at most 1e-9)`);
    verdict("g", silencedEmit === 0 && silencedTook === 0 && silencedCells > 0, `${name}: ${silencedCells} burning cell-steps; ${silencedEmit} emitted and ${silencedTook} absorbed (none of either)`);
    verdict("g", worstG <= 1e-12, `${name}: the burner's rays carry its radiant fraction of the heat burnt within ${worstG.toExponential(2)} relative (at most 1e-12)`);
    console.log(`        reported: flameSilenced ${(st.flameSilenced / 1e6).toFixed(4)} MJ, the burner's radiant part ${(on.sim.burner.radiant / 1e6).toFixed(4)} MJ, radiated ${(st.radiated / 1e6).toFixed(4)} MJ, radiatedOut ${(st.radiatedOut / 1e6).toFixed(4)} MJ, surfaceFloor ${(st.surfaceFloor / 1e6).toFixed(4)} MJ, radFloor ${(st.radFloor / 1e6).toFixed(5)} MJ, radNegative ${(st.radNegative / 1e6).toExponential(2)} MJ, radCapped ${(st.radCapped / 1e6).toExponential(2)} MJ, radShareNegative ${(st.radShareNegative / 1e6).toExponential(2)} MJ; ${(st.radCrossings / st.radRays).toFixed(2)} crossings a ray, ${(st.radEmitters / steps).toFixed(0)} emitting gas cells a step`);
    console.log(`        the ledger (MJ):   t   released  remainder on   off   |on| - |off| - 1 % released`);
    for (let q = 0; q < on.ledger.length; q += 1) {
      const a = on.ledger[q], b = off.ledger[q];
      const margin = Math.abs(a.remainder) - Math.abs(b.remainder) - 0.01 * a.released;
      verdict("k", margin <= 0, `${name} t ${String(a.t).padStart(3)} s: released ${(a.released / 1e6).toFixed(3)}, remainder on ${(a.remainder / 1e6).toFixed(4)}, off ${(b.remainder / 1e6).toFixed(4)}; ${(margin / 1e6).toFixed(5)} (at most 0)`);
      console.log(`        reported: with each cell's own c_p, remainder on ${(a.remainderOwn / 1e6).toFixed(4)}, off ${(b.remainderOwn / 1e6).toFixed(4)} MJ`);
    }
    out[name] = { steps, worstF, worstG, silencedCells, silencedEmit, silencedTook, stats: st, burnerRadiant: on.sim.burner.radiant, ledgerOn: on.ledger, ledgerOff: off.ledger };
  }
  report.checks.burners = out;
}

// ------------------------------------------------------------- (i)

async function checkI() {
  console.log("\n(i) off is off: this build with gasRadiation 0 against the build before, the flow on");
  const base = flag("--base", null);
  if (!base) {
    console.log("  not run: --base DIR (the build before's src/core) not given");
    report.checks.i = { run: false };
    return;
  }
  const B = await imp(path.resolve(base), "flamescapes.js");
  const BR = await imp(path.resolve(base), "flamescapesRun.js");
  const hashOf = (sim) => {
    const parts = [sim.T, sim.Ts, sim.Y, sim.u, sim.v, sim.w, sim.rho, sim.p, sim.fuelMass, sim.moisture, sim.parts.x.subarray(0, sim.parts.n * 3)];
    if (sim.wall) parts.push(sim.wall.T, sim.wall.last);
    let h = 2166136261 >>> 0;
    for (const a of parts) {
      const bytes = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
      for (let q = 0; q < bytes.length; q += 1) h = Math.imul(h ^ bytes[q], 16777619) >>> 0;
    }
    return h.toString(16).padStart(8, "0");
  };
  const runOn = (Fm, scene, options, steps) => {
    const sim = Fm.createSolver(scene, { contentsFuel: scene.fuels.contentsFuel, ignitionFuel: scene.fuels.ignitionFuel, seed: 1, ...options });
    for (let s = 0; s < steps; s += 1) Fm.step(sim, 0.05);
    return sim;
  };
  const cases = [
    ["methane burner, stone walls", () => burnerScene(FUELS.methane), {}],
    ["class A burner, stone walls", () => burnerScene(FUELS["class A"]), {}],
    ["class A burner, gypsum boards", () => burnerScene(FUELS["class A"], "gypsum"), {}],
  ];
  const out = [];
  for (const [name, make, options] of cases) {
    const sc = make();
    const inert = sc.material ? { inert: [sc.material, sc.material, sc.material] } : {};
    const a = runOn(F, make(), { ...inert, ...options, gasRadiation: 0 }, 600);
    const b = runOn(B, sc, { ...inert, ...options }, 600);
    const ha = hashOf(a), hb = hashOf(b);
    const sa = JSON.stringify(Object.fromEntries(Object.keys(b.stats).map((k) => [k, a.stats[k]]))), sb = JSON.stringify(b.stats);
    verdict("i", ha === hb && sa === sb, `${name}, 600 steps of 0.05 s: state ${ha} here, ${hb} before; stats ${sa === sb ? "equal" : "differ"}`);
    out.push({ name, here: ha, before: hb, statsEqual: sa === sb });
  }
  // The app's design fire (the fingerprint tool's room) through buildScene, both builds' own.
  const box = (x0, y0, z0, x1, y1, z1) => ({ positions: Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1]), indices: Uint32Array.from([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3]), material: V.MATERIAL.STONE });
  const W = 5, D = 4, H = 2.7, t = 0.2;
  const geometry = { floors: [box(-t, -t, -t, W + t, 0, D + t)], roofs: [box(-t, H, -t, W + t, H + t, D + t)], walls: [box(-t, 0, -t, W + t, H, 0), box(-t, 0, D, W + t, H, D + t), box(-t, 0, 0, 0, H, D), box(W, 0, 0, W + t, H, 1.5), box(W, 0, 2.4, W + t, H, D), box(W, 2.0, 1.5, W + t, H, 2.4)], stairs: [], obstacles: [] };
  const { contentsFuel, ignitionFuel, item } = FC.fuelsFor("A");
  const design = (Rm) => Rm.buildScene(geometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 8000, contentsFuel, ignitionFuel, item, designFire: FC.designFireFor("A", "class"), fireLoad: 780e6, seed: 1 });
  const a = runOn(F, design(R), { gasRadiation: 0 }, 400), b = runOn(B, design(BR), {}, 400);
  const ha = hashOf(a), hb = hashOf(b);
  verdict("i", ha === hb, `the app's design fire (buildScene, 400 steps of 0.05 s): state ${ha} here, ${hb} before`);
  out.push({ name: "design fire", here: ha, before: hb });
  report.checks.i = { run: true, base, cases: out, pass: verdicts.i };
}

// ------------------------------------------------------------- main

if (ONLY.has("a")) checkA();
if (ONLY.has("b")) checkB();
if (ONLY.has("c")) checkC();
if (ONLY.has("d")) checkD();
if (ONLY.has("e")) checkE();
if (ONLY.has("h")) checkH();
if (ONLY.has("f") || ONLY.has("g") || ONLY.has("k")) checkBurners();
if (ONLY.has("i")) await checkI();
if (STEPS !== 200) console.log(`\nnote: ${STEPS} steps, not the plan's 200`);
console.log("\nverdicts:", Object.entries(verdicts).map(([k, v]) => `(${k}) ${v ? "pass" : "FAIL"}`).join(", ") || "none");
report.verdicts = verdicts;
const jsonOut = flag("--json", null);
if (jsonOut) writeFileSync(jsonOut, JSON.stringify(report, (k, v) => (v instanceof Float64Array ? Array.from(v) : v), 1));
