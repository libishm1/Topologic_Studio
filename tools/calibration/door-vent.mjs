/**
 * The sub-grid vent's check: the calibration plan's 13.17 (items 4 and 3,
 * attempt 2), which uses no measured data. Attempt 1's tool
 * (tools/calibration/door-exchange.mjs at 97d5be9, branch
 * flamescapes/door-attempt1) with its reads changed as 13.17 "What the check
 * reads" fixes them, written before the first run (2026-11-13): a vent has no
 * faces, so the outflow is the vent's own transfer from the hot side over 2
 * to 6 s, and the neutral plane at each read the lowest zero of the vent's
 * dp(z). Its reference (Emmons' vent integral on each box's own layered
 * profile at least 0.4 m from the dividing wall, dp0 from volume balance, C_d
 * 0.68), its reads (every 0.05 s from 2 to 6 s), the hot box's mass and its
 * criteria are 13.13's.
 *
 *   (a) to (c): six cases, two sealed boxes 3.0 x 2.4 x 3.0 m on 0.2 m cells,
 *       a door 2.0 m high and 0.4, 0.5 or 0.6 m wide, centred in the dividing
 *       wall, the hot box at 400 K or 600 K; radiation, the walls' exchange
 *       and deposition off; no leakage. Pass if the mean outflow is within 10 %
 *       of the reference's, the mean neutral plane within 10 %, and the hot
 *       box's change of mass over 2 to 6 s equals the vent's net flow into it
 *       within 1 % of the mass exchanged (the outflow's).
 *   (d) energy: each box's change of gas heat above ambient, sum of rho V c_p
 *       (T - T_a), over 2 to 6 s equals the vent's net heat into it, sum of m
 *       c_p,d (T_d - T_a), within 1 % of the heat carried through the vent
 *       (judged against the larger way's; both ways' ratios reported).
 *   (e) the hot box alone, its 0.5 m door opening onto open cells that reach
 *       the domain's sides (the second box's walls and ceiling taken away),
 *       400 K and 600 K: (a) to (c), the reference's outside at ambient density.
 *   (f) the six cases on 0.27 m and 0.34 m cells, each box the whole cells
 *       nearest 3.0 x 2.4 x 3.0 m, the door 2.0 m high: (a) to (d); the
 *       reference integrates over the door's true height, its top row in part
 *       (13.13's reference extended, disclosed in 13.17).
 *   (g) three sealed boxes in a row on 0.2 m and 0.34 m cells, two doors 0.5
 *       m wide, the first box at 600 K, for 6 s: each box's change of mass
 *       over the run equals its vents' net transfers within 1 % of the mass
 *       it sent out; every step every zone's pressure agrees with its mass
 *       within 0.01 Pa (stats.ventAgree); and in the one-vent cases of (a) to
 *       (e) the joint solve's sill difference equals a bisection's within
 *       0.01 Pa at every step (ventBisection).
 *
 * Reported, not judged: attempt 1's uniform-room formulas (the boxes' mean
 * temperatures, z_n = H / (1 + (Tc / Th)^(1/3)), the outflow (2/3) C_d w
 * sqrt(2 g (Th - Tc) / Tc) (H - z_n)^(3/2) by volume, here against the
 * vent's own flow by volume, each row's mass over its donor's density); the
 * reference with dp0 from the solver's own pressures; stats.ventResidual and
 * stats.ventClamped.
 *
 *   node tools/calibration/door-vent.mjs [--checks abc,e,f,g] [--hot 400,600] [--widths 0.4,0.5,0.6] [--cells 0.27,0.34] [--solver key=value,...] [--json out.json]
 *
 * First run (2026-11-13, solver 2948f2d): fails. (c) closes to 1e-5 % and
 * the solve matches a bisection within 4e-7 Pa, but (a) is +11.6 to +17.6 %
 * in every 600 K case (-0.5 to +3.9 % at 400 K), (d) is off by 37 to 52 %
 * (hot box) and -18 to -34 % (cold box) of the larger way's heat in every
 * case, and (g)'s zones' pressures disagree with their masses by up to 217 Pa
 * (the first step's capped transfers) and 1.9 to 2.6 Pa on other steps.
 * On 0.2 m cells, Emmons on the vent's own band rows by volume balance is
 * within 2.1 % of the reference; at the vent's own sill difference it is
 * +3.8 to +17.6 %: the profiles are close, the joint solve's sill difference
 * is not.
 */
import { writeFile } from "node:fs/promises";
import path from "node:path";
import { DEFAULTS, NS, SOLID, createSolver, gasDensity, mixtureCp, step, substepsFor, ventBisection } from "../../topologicpy-web-frontend/src/core/flamescapes.js";
import { MATERIALS } from "../../topologicpy-web-frontend/src/core/voxelize.js";

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : fallback;
};
const CHECKS = flag("--checks", "abc,e,f,g").split(",");
const HOT = flag("--hot", "400,600").split(",").map(Number);
const WIDTHS = flag("--widths", "0.4,0.5,0.6").split(",").map(Number);
const COARSE = flag("--cells", "0.27,0.34").split(",").map(Number);
const SOLVER = Object.fromEntries((flag("--solver", "") || "").split(",").filter(Boolean).map((kv) => kv.split("=")).map(([k, v]) => [k, Number(v)]));
const jsonOut = flag("--json", null);
const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
const TA = DEFAULTS.ambient, G = 9.81, CD = 0.68, H = 2.0;

/**
 * Boxes 3.0 x 2.4 x 3.0 m (the whole cells nearest) side by side along x on
 * cells of h, each wall one cell thick, the domain's outermost cells the
 * outer walls; `boxes` 2 or 3; `open` takes the last box's walls and ceiling
 * away (its cells then reach the domain's sides). A door H high from the
 * floor, `width` wide, centred, in each dividing wall, listed in
 * scene.openings; its cells are left open as a voxeliser would (centres
 * inside it). The first box at Th.
 */
function scene({ h, width, Th, boxes = 2, open = false }) {
  const bx = Math.round(3.0 / h), by = Math.round(2.4 / h), bz = Math.round(3.0 / h);
  const nx = boxes * bx + boxes + 1, ny = by + 2, nz = bz + 2, N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * MATERIALS);
  const solid = new Uint8Array(N);
  const walls = Array.from({ length: boxes - 1 }, (_, q) => (q + 1) * (bx + 1));
  const zc = h + (bz * h) / 2, lo = zc - width / 2, hi = zc + width / 2, sill = h, soffit = h + H;
  const last = walls[walls.length - 1];
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    const c = i + nx * (j + ny * k);
    let shell = i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1;
    if (open && i > last && j > 0) shell = false;
    const yc = (j + 0.5) * h, zcell = (k + 0.5) * h;
    const door = yc > sill && yc < soffit && zcell > lo && zcell < hi;
    if (shell || (walls.includes(i) && !door)) {
      solid[c] = 1;
      fraction[c * MATERIALS] = 1;
    }
  }
  const openings = walls.map((wi) => ({ axis: 0, plane: (wi + 0.5) * h, sill, soffit, lo, hi, kind: "door" }));
  const sim = createSolver({ grid, fraction, solid, contents: { cells: [], masses: [] }, openings }, { contentsFuel: FUEL, ignitionFuel: FUEL, emitAbove: 1e9, wallConvection: 0, sootDeposition: 0, leakage: [], subgridVents: 1, ...SOLVER });
  for (let c = 0; c < N; c += 1) {
    if (sim.kind[c] === SOLID || c % nx >= walls[0]) continue;
    sim.T[c] = Th;
    sim.rho[c] = gasDensity(Th, sim.Y, c * NS);
  }
  if (!sim.vents || sim.vents.list.length !== walls.length) throw new Error(`expected ${walls.length} vents, got ${sim.vents?.list.length ?? 0} (kept: ${JSON.stringify(sim.ventsKept)})`);
  return { sim, nx, ny, nz, walls, bx, by, bz };
}

/**
 * Emmons' vent integral over the door (height H, width w) between two
 * layered profiles (rows of height h from the floor, the top one in part when
 * H is not a whole number of rows; densities rh and rc), dp(z) = dp0 - g
 * int_0^z (rh - rc): the outflow (kg/s), the neutral plane (the lowest zero;
 * NaN if none) and the zeros. With dp0 null, dp0 from volume balance
 * (bisection). Attempt 1's, its rows' heights generalised.
 */
function emmons(rh, rc, w, h, dp0 = null) {
  const rows = Math.ceil(H / h - 1e-9), sub = 40;
  const height = (r) => Math.min(h, H - r * h);
  const profile = (d0) => {
    const z = [], dp = [], hot = [], cold = [], dz = [];
    let p = d0;
    for (let r = 0; r < rows; r += 1) {
      const d = height(r) / sub;
      for (let s = 0; s < sub; s += 1) {
        const mid = p - G * (rh[r] - rc[r]) * 0.5 * d;
        z.push(r * h + (s + 0.5) * d);
        dp.push(mid);
        hot.push(rh[r]);
        cold.push(rc[r]);
        dz.push(d);
        p -= G * (rh[r] - rc[r]) * d;
      }
    }
    return { z, dp, hot, cold, dz };
  };
  const volume = (d0) => {
    const P = profile(d0);
    let v = 0;
    for (let q = 0; q < P.dp.length; q += 1) v += (P.dp[q] > 0 ? Math.sqrt((2 * P.dp[q]) / P.hot[q]) : -Math.sqrt((-2 * P.dp[q]) / P.cold[q])) * P.dz[q];
    return v;
  };
  if (dp0 === null) {
    let lo = -200, hi = 200;
    for (let it = 0; it < 100; it += 1) {
      const mid = 0.5 * (lo + hi);
      if (volume(mid) > 0) hi = mid;
      else lo = mid;
    }
    dp0 = 0.5 * (lo + hi);
  }
  const P = profile(dp0);
  let out = 0;
  for (let q = 0; q < P.dp.length; q += 1) if (P.dp[q] > 0) out += CD * w * Math.sqrt(2 * P.hot[q] * P.dp[q]) * P.dz[q];
  const edges = [dp0];
  for (let r = 0; r < rows; r += 1) edges.push(edges[r] - G * (rh[r] - rc[r]) * height(r));
  let zn = NaN, zeros = 0;
  for (let r = 0; r < rows; r += 1) {
    const a = edges[r], b = edges[r + 1];
    if ((a < 0 && b >= 0) || (a > 0 && b <= 0)) {
      zeros += 1;
      if (Number.isNaN(zn)) zn = r * h + (a / (a - b)) * height(r);
    }
  }
  return { out, zn, zeros, dp0 };
}

/** The vent's lowest zero of dp(z) over its rows' ends (m from the floor at y = h), NaN if none. */
function ventPlane(v, h) {
  for (let r = 0; r + 1 < v.dp.length; r += 1) {
    const a = v.dp[r], b = v.dp[r + 1];
    if ((a < 0 && b >= 0) || (a > 0 && b <= 0)) return v.zEnds[r] + (a / (a - b)) * (v.zEnds[r + 1] - v.zEnds[r]) - h;
  }
  return NaN;
}

const sum = (sim, test, f) => {
  let s = 0;
  for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== SOLID && test(c)) s += f(c);
  return s;
};
const massOf = (sim, test) => sum(sim, test, (c) => sim.rho[c] * sim.V);
const heatOf = (sim, test) => sum(sim, test, (c) => sim.rho[c] * sim.V * mixtureCp(sim.Y, c * NS) * (sim.T[c] - TA));

/** One case of (a) to (f): the hot box (x below the first wall) against the cold box or the open cells. */
function run({ h, width, Th, open = false }) {
  const { sim, nx, ny, nz, walls } = scene({ h, width, Th, open });
  const wall = walls[0], v = sim.vents.list[0];
  const rows = Math.ceil(H / h - 1e-9);
  const away = 1 + Math.ceil(0.4 / h - 1e-9);
  const hotBox = (c) => c % nx < wall, coldBox = (c) => c % nx > wall;
  let reads = 0, next = 2, start = null;
  let refOut = 0, refPlane = 0, refZeros = 0, refReads = 0, ownOut = 0, ownPlane = 0, ownReads = 0, plane = 0, planeReads = 0, bisect = 0, bisectSteps = 0;
  let volOut = 0, hotT = 0, coldT = 0, bandOut = 0, ownSill = 0, cappedSteps = 0, agreeUncapped = 0, firstCap = null, lastCap = null;
  while (sim.time < 6 - 1e-9) {
    let speed = 0;
    for (const a of [sim.u, sim.v, sim.w]) for (const x of a) speed = Math.max(speed, Math.abs(x));
    const clamped = sim.stats.ventClamped ?? 0;
    step(sim, DEFAULTS.dt / substepsFor(sim.P, h, speed, DEFAULTS.dt, sim.ventSpeed));
    if (sim.stats.ventClamped > clamped) {
      cappedSteps += 1;
      firstCap ??= sim.steps;
      lastCap = sim.steps;
    } else agreeUncapped = Math.max(agreeUncapped, sim.vents.agree);
    const b = ventBisection(sim);
    if (b !== null) {
      bisect = Math.max(bisect, Math.abs(b - v.dps));
      bisectSteps += 1;
    }
    if (sim.time < next - 1e-9) continue;
    next += 0.05;
    reads += 1;
    if (!start) start = { ab: v.massAB, ba: v.massBA, qab: v.heatAB, qba: v.heatBA, mass: massOf(sim, hotBox), coldMass: open ? 0 : massOf(sim, coldBox), heat: heatOf(sim, hotBox), coldHeat: open ? 0 : heatOf(sim, coldBox) };
    // Each box's mean density per row at least 0.4 m from the dividing wall (the outside at ambient density); the solver's pressure in the lowest row.
    const rh = new Float64Array(rows), rc = new Float64Array(rows);
    let ph = 0, pc = 0, nh = 0, nc = 0;
    for (let j = 1; j <= rows; j += 1) {
      let sh = 0, sc = 0, ch = 0, cc = 0;
      for (let k = 1; k < nz - 1; k += 1) {
        for (let i = 1; i < nx - 1; i += 1) {
          const c = i + nx * (j + ny * k);
          if (sim.kind[c] === SOLID) continue;
          if (i <= wall - away) {
            sh += sim.rho[c];
            ch += 1;
            if (j === 1) {
              ph += sim.p[c];
              nh += 1;
            }
          } else if (i >= wall + away && (!open || i <= 2 * wall)) {
            sc += sim.rho[c];
            cc += 1;
            if (j === 1) {
              pc += sim.p[c];
              nc += 1;
            }
          }
        }
      }
      rh[j - 1] = sh / ch;
      rc[j - 1] = open ? sim.rho0 : sc / cc;
    }
    const ref = emmons(rh, rc, width, h);
    refOut += ref.out;
    if (!Number.isNaN(ref.zn)) {
      refPlane += ref.zn;
      refReads += 1;
    }
    refZeros = Math.max(refZeros, ref.zeros);
    // Reported: dp0 from the solver's own pressures, the lowest row's centres taken down to the floor (the outside: its own).
    const own = emmons(rh, rc, width, h, ph / nh - pc / nc + G * (rh[0] - rc[0]) * 0.5 * h);
    ownOut += own.out;
    if (!Number.isNaN(own.zn)) {
      ownPlane += own.zn;
      ownReads += 1;
    }
    // Reported: Emmons' integral on the vent's own band rows, dp0 by volume balance (the profiles' share of (a)) and at the vent's own sill difference (its pressure's).
    if (Math.abs(h * Math.round(H / h) - H) < 1e-9) {
      bandOut += emmons(v.rhoA, v.rhoB, width, h).out;
      ownSill += emmons(v.rhoA, v.rhoB, width, h, v.dps).out;
    }
    // The vent's neutral plane: the lowest zero of its dp(z).
    const zn = ventPlane(v, h);
    if (!Number.isNaN(zn)) {
      plane += zn;
      planeReads += 1;
    }
    // Reported: the vent's outflow by volume (each row's mass over its donor's density), the boxes' mean T.
    for (let r = 0; r < v.L.length; r += 1) volOut += v.ab[r] / v.rhoA[r];
    let th = 0, tc = 0, mh = 0, mc = 0;
    for (let c = 0; c < sim.N; c += 1) {
      if (sim.kind[c] === SOLID) continue;
      if (hotBox(c)) {
        th += sim.T[c];
        mh += 1;
      } else if (coldBox(c)) {
        tc += sim.T[c];
        mc += 1;
      }
    }
    hotT += th / mh;
    coldT += tc / mc;
  }
  const seconds = 4;
  const outMass = v.massAB - start.ab, inMass = v.massBA - start.ba;
  const outflow = outMass / seconds;
  const reference = refOut / reads, refZn = refPlane / refReads;
  const solverZn = plane / planeReads;
  const dm = massOf(sim, hotBox) - start.mass;
  const closure = (dm - (inMass - outMass)) / outMass;
  const flowError = outflow / reference - 1, planeError = solverZn / refZn - 1;
  // (d): each box's heat above ambient against the vent's net heat into it.
  const qOut = v.heatAB - start.qab, qIn = v.heatBA - start.qba;
  const energy = [];
  energy.push({ box: "hot", change: heatOf(sim, hotBox) - start.heat, net: qIn - qOut });
  if (!open) energy.push({ box: "cold", change: heatOf(sim, coldBox) - start.coldHeat, net: qOut - qIn });
  const carried = Math.max(Math.abs(qOut), Math.abs(qIn));
  for (const e of energy) {
    e.error = e.change - e.net;
    e.ofLarger = e.error / carried;
    e.ofOut = e.error / Math.abs(qOut);
    e.ofIn = e.error / Math.abs(qIn);
    e.ofBoth = e.error / (Math.abs(qOut) + Math.abs(qIn));
  }
  hotT /= reads;
  coldT /= reads;
  volOut /= reads;
  const tc = open ? TA : coldT;
  const znUniform = H / (1 + (tc / hotT) ** (1 / 3));
  const outUniform = (2 / 3) * CD * width * Math.sqrt((2 * G * (hotT - tc)) / tc) * (H - znUniform) ** 1.5;
  return {
    h, door: width, hotStart: Th, open, reads,
    outflow, reference, flowError,
    neutralPlane: solverZn, planeReads, referencePlane: refZn, referencePlaneReads: refReads, planeError, referenceZerosMax: refZeros,
    massExchanged: outMass, massIn: inMass, hotBoxChange: dm, closure,
    heatOut: qOut, heatIn: qIn, energy,
    bisectionGap: bisect, bisectionSteps: bisectSteps, cappedSteps, firstCap, lastCap, agreeUncapped,
    bandReference: bandOut / reads, bandAtOwnSill: ownSill / reads,
    ventResidual: sim.stats.ventResidual, ventAgree: sim.stats.ventAgree, ventClamped: sim.stats.ventClamped, ventNewton: sim.stats.ventNewton, ventSolves: sim.stats.ventSolves, steps: sim.steps, massFloor: sim.stats.massFloor,
    pass: { a: Math.abs(flowError) <= 0.1, b: Math.abs(planeError) <= 0.1, c: Math.abs(closure) <= 0.01, d: energy.every((e) => Math.abs(e.ofLarger) <= 0.01), g: bisect <= 0.01 },
    reported: {
      ownPressure: { outflow: ownOut / reads, plane: ownPlane / Math.max(1, ownReads), planeReads: ownReads },
      uniform: { boxes: [hotT, tc], volumeOut: volOut, predicted: outUniform, flowError: volOut / outUniform - 1, plane: solverZn, planePredicted: znUniform, planeError: solverZn / znUniform - 1 },
    },
  };
}

/** (g): three boxes, two doors, the first box at 600 K, 6 s. */
function three(h) {
  const { sim, nx, walls } = scene({ h, width: 0.5, Th: 600, boxes: 3 });
  const box = (q) => (c) => {
    const i = c % nx;
    return q === 0 ? i < walls[0] : q === 1 ? i > walls[0] && i < walls[1] : i > walls[1];
  };
  const before = [0, 1, 2].map((q) => massOf(sim, box(q)));
  let mostAgree = 0, agreeUncapped = 0, cappedSteps = 0, lastCap = null;
  while (sim.time < 6 - 1e-9) {
    let speed = 0;
    for (const a of [sim.u, sim.v, sim.w]) for (const x of a) speed = Math.max(speed, Math.abs(x));
    const clamped = sim.stats.ventClamped;
    step(sim, DEFAULTS.dt / substepsFor(sim.P, h, speed, DEFAULTS.dt, sim.ventSpeed));
    mostAgree = Math.max(mostAgree, sim.vents.agree);
    if (sim.stats.ventClamped > clamped) {
      cappedSteps += 1;
      lastCap = sim.steps;
    } else agreeUncapped = Math.max(agreeUncapped, sim.vents.agree);
  }
  const [v1, v2] = sim.vents.list;
  // Each box's vents' net transfer into it, and what it sent out.
  const net = [v1.massBA - v1.massAB, v1.massAB - v1.massBA + v2.massBA - v2.massAB, v2.massAB - v2.massBA];
  const out = [v1.massAB, v1.massBA + v2.massAB, v2.massBA];
  const boxes = [0, 1, 2].map((q) => {
    const change = massOf(sim, box(q)) - before[q];
    return { box: q + 1, change, net: net[q], sentOut: out[q], closure: (change - net[q]) / out[q] };
  });
  return { h, boxes, agreeMax: mostAgree, agreeUncapped, cappedSteps, lastCap, statsAgree: sim.stats.ventAgree, ventResidual: sim.stats.ventResidual, ventClamped: sim.stats.ventClamped, steps: sim.steps, pass: { mass: boxes.every((b) => Math.abs(b.closure) <= 0.01), agree: mostAgree <= 0.01 } };
}

const pct = (x) => `${(100 * x).toFixed(2)} %`;
const results = { abc: [], e: [], f: [], g: [] };
const say = (r) => {
  console.log(
    `  h ${r.h} m, door ${r.door} m, hot box ${r.hotStart} K${r.open ? ", onto open cells" : ""}: (a) outflow ${r.outflow.toFixed(5)} kg/s against Emmons' ${r.reference.toFixed(5)} (${pct(r.flowError)}); ` +
      `(b) plane ${r.neutralPlane.toFixed(4)} m (${r.planeReads} of ${r.reads} reads) against ${r.referencePlane.toFixed(4)} (${pct(r.planeError)}); ` +
      `(c) hot box ${r.hotBoxChange.toFixed(6)} kg against the vent's net ${(r.massIn - r.massExchanged).toFixed(6)}, ${pct(r.closure)} of ${r.massExchanged.toFixed(4)} kg; ` +
      `(d) ${r.energy.map((e) => `${e.box} ${e.change.toFixed(0)} J against ${e.net.toFixed(0)} J (${pct(e.ofLarger)} of the larger way's ${Math.max(Math.abs(r.heatOut), Math.abs(r.heatIn)).toFixed(0)} J)`).join(", ")}; ` +
      `bisection gap ${r.bisectionGap.toExponential(2)} Pa over ${r.bisectionSteps} steps; residual ${r.ventResidual.toExponential(2)} Pa, agree ${r.ventAgree.toExponential(2)} Pa (${r.agreeUncapped.toExponential(2)} on steps with no cap), clamped ${r.ventClamped} in ${r.cappedSteps} steps (${r.firstCap} to ${r.lastCap}); ` +
      `reported: Emmons on the band rows ${r.bandReference.toFixed(5)} kg/s by volume balance, ${r.bandAtOwnSill.toFixed(5)} at the vent's sill difference`,
  );
};
if (CHECKS.includes("abc")) {
  console.log("(a) to (d), 0.2 m cells:");
  for (const Th of HOT) for (const w of WIDTHS) {
    const r = run({ h: 0.2, width: w, Th });
    results.abc.push(r);
    say(r);
  }
}
if (CHECKS.includes("e")) {
  console.log("(e) a zone against an open region, 0.2 m cells:");
  for (const Th of HOT) {
    const r = run({ h: 0.2, width: 0.5, Th, open: true });
    results.e.push(r);
    say(r);
  }
}
if (CHECKS.includes("f")) {
  console.log("(f) the six cases on coarser cells:");
  for (const h of COARSE) for (const Th of HOT) for (const w of WIDTHS) {
    const r = run({ h, width: w, Th });
    results.f.push(r);
    say(r);
  }
}
if (CHECKS.includes("g")) {
  console.log("(g) three boxes:");
  for (const h of [0.2, 0.34]) {
    const r = three(h);
    results.g.push(r);
    console.log(`  h ${h} m: ${r.boxes.map((b) => `box ${b.box} ${b.change.toFixed(6)} kg against its vents' ${b.net.toFixed(6)} (${pct(b.closure)} of ${b.sentOut.toFixed(4)} kg sent out)`).join("; ")}; zones' pressures against their masses at most ${r.agreeMax.toExponential(2)} Pa (${r.agreeUncapped.toExponential(2)} on steps with no cap; ${r.cappedSteps} capped steps, the last step ${r.lastCap}); residual ${r.ventResidual.toExponential(2)} Pa; clamped ${r.ventClamped}`);
  }
}
const all = [...results.abc, ...results.e, ...results.f];
const verdict = {
  abc: results.abc.length ? results.abc.every((r) => r.pass.a && r.pass.b && r.pass.c) : null,
  d: results.abc.length || results.f.length ? [...results.abc, ...results.f].every((r) => r.pass.d) : null,
  e: results.e.length ? results.e.every((r) => r.pass.a && r.pass.b && r.pass.c) : null,
  f: results.f.length ? results.f.every((r) => r.pass.a && r.pass.b && r.pass.c && r.pass.d) : null,
  g: results.g.length ? results.g.every((r) => r.pass.mass && r.pass.agree) && [...results.abc, ...results.e].every((r) => r.pass.g) : null,
};
console.log(`13.17 verdicts: ${JSON.stringify(verdict)}; bisection gap at most ${Math.max(0, ...all.map((r) => r.bisectionGap)).toExponential(2)} Pa`);
if (jsonOut) {
  await writeFile(path.resolve(jsonOut), JSON.stringify({ generated: new Date().toISOString(), solver: SOLVER, results, verdict }, null, 1));
  console.log(`wrote ${jsonOut}`);
}
