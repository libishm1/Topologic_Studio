/**
 * The exchange flow through a door between a hot and a cold sealed box: the
 * check of the calibration plan's 13.13 (items 4 and 3, attempt 1), which
 * uses no measured data. Fixed before its first run (2026-11-12):
 *
 *   Six cases: two boxes 3.0 x 2.4 x 3.0 m on 0.2 m cells, side by side
 *   along x, sealed (their walls are the domain's outermost cells), a wall
 *   one cell thick between them with a door 2.0 m high from the floor,
 *   centred, 0.4, 0.5 or 0.6 m wide (2, 2.5 or 3 cells; the half cell is an
 *   aperture, scene.apertures); the hot box starts at 400 K or 600 K, the
 *   other at ambient. Gravity on; radiation, the walls' exchange and soot
 *   deposition off; no leakage. Read every 0.05 s from 2 to 6 s.
 *
 *   Measured: the mass the transport moves across the hot box's door faces,
 *   each way (sim.faceTally); the door's mean velocity per cell row on those
 *   faces (by open area), whose lowest change from inflow to outflow is the
 *   solver's neutral plane; each box's mean density per cell row over its
 *   cells at least 0.4 m from the dividing wall; the hot box's gas mass.
 *
 *   Reference at each read: Emmons' vent integral on the two layered profiles
 *   (the slab form CFAST's vent flow uses). dp(z) = dp0 - g int_0^z (rho_hot
 *   - rho_cold) dz', the rows' means as piecewise-constant profiles; dp0 from
 *   volume balance (with no heat source gas mixing at constant pressure keeps
 *   its volume, so the net volume through the door is nil; C_d cancels, and
 *   the neutral plane follows from each side's own hydrostatics); the outflow
 *   m_out = C_d w int_{dp > 0} sqrt(2 rho_hot dp) dz, C_d 0.68 (Prahl and
 *   Emmons 1975, Combustion and Flame 25:369; independent of Steckler); the
 *   neutral plane dp's lowest zero (the zeros counted).
 *
 *   Passes if in all six cases (a) the mean outflow (the tally's over 2 to 6
 *   s) is within 10 % of the reference's mean; (b) the mean neutral plane
 *   (over the reads that have one, counted) within 10 % of the reference's
 *   mean; (c) the hot box's
 *   change of mass over 2 to 6 s equals the net flow through its door faces
 *   within 1 % of the mass exchanged (the outflow's).
 *
 *   Reported, not judged: the uniform-room formulas the 13.4 / 13.8 checks
 *   used (the boxes' mean temperatures, z_n = H / (1 + (Tc / Th)^(1/3)),
 *   outflow (2/3) C_d w sqrt(2 g (Th - Tc) / Tc) (H - z_n)^(3/2) by volume
 *   through the cold side), and the reference with dp0 taken from the
 *   solver's own pressures in each box's lowest row away from the door.
 *   Disclosed (13.13): this reference was drafted after item 4's first check
 *   found the boxes layered; it tests the door's flow law given the rooms'
 *   states, not how the rooms layer.
 *
 * The solver must have apertures (sim.open) for the 0.5 m door, and the
 * face tally (sim.faceTally) for the outflow and (c).
 *
 *   node tools/calibration/door-exchange.mjs [--hot 400,600] [--doors 2,2.5,3] [--solver densityProjection=0] [--json out.json]
 */
import { writeFile } from "node:fs/promises";
import path from "node:path";
import { DEFAULTS, NS, SOLID, createSolver, gasDensity, step, substepsFor } from "../../topologicpy-web-frontend/src/core/flamescapes.js";
import { MATERIALS } from "../../topologicpy-web-frontend/src/core/voxelize.js";

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : fallback;
};
const HOT = flag("--hot", "400,600").split(",").map(Number);
const DOORS = flag("--doors", "2,2.5,3").split(",").map(Number);
const SOLVER = Object.fromEntries((flag("--solver", "") || "").split(",").filter(Boolean).map((kv) => kv.split("=")).map(([k, v]) => [k, Number(v)]));
const jsonOut = flag("--json", null);
const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
const TA = DEFAULTS.ambient, G = 9.81, CD = 0.68, H = 2.0, h = 0.2;
// Cells at least 0.4 m (two cells) from the dividing wall: their centres 0.5 m from its faces.
const AWAY = 3;

/** The two boxes with a door `cells` cells wide; the hot box (x below the dividing wall) at Th. */
function boxes(cells, Th) {
  const nx = 33, ny = 14, nz = 17, N = nx * ny * nz, wall = 16;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * MATERIALS);
  const solid = new Uint8Array(N);
  const full = Math.floor(cells + 1e-9), part = cells - full;
  const span = full + (part > 1e-9 ? 1 : 0);
  const k0 = Math.floor((nz - span) / 2);
  const apertures = { cells: [], open: [] };
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    const c = i + nx * (j + ny * k);
    const shell = i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1;
    const door = i === wall && j >= 1 && j <= H / h && k >= k0 && k < k0 + span;
    if (door && k === k0 + full) {
      apertures.cells.push(c);
      apertures.open.push(part);
    }
    if (shell || (i === wall && !door)) {
      solid[c] = 1;
      fraction[c * MATERIALS] = 1;
    }
  }
  const scene = { grid, fraction, solid, contents: { cells: [], masses: [] }, apertures };
  const sim = createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, emitAbove: 1e9, wallConvection: 0, sootDeposition: 0, leakage: [], ...SOLVER });
  for (let c = 0; c < N; c += 1) {
    if (solid[c] || c % nx >= wall) continue;
    sim.T[c] = Th;
    sim.rho[c] = gasDensity(Th, sim.Y, c * NS);
  }
  if (apertures.cells.length && !sim.open) throw new Error("this solver has no apertures: doors must be whole cells");
  // The hot box's door faces (its only openings), tallied by the transport.
  const uAt = (i, j, k) => i + (nx + 1) * (j + ny * k);
  sim.faceTally = { u: new Uint8Array((nx + 1) * ny * nz), pos: 0, neg: 0 };
  for (let j = 1; j <= H / h; j += 1) for (let k = k0; k < k0 + span; k += 1) sim.faceTally.u[uAt(wall, j, k)] = 1;
  return { sim, nx, ny, nz, k0, wall, span, uAt };
}

/**
 * Emmons' vent integral over the door (height H, width w) between two
 * layered profiles (rows of height h from the floor, densities rh and rc),
 * dp(z) = dp0 - g int_0^z (rh - rc): the outflow (kg/s), the neutral plane
 * (the lowest zero; NaN if none) and the zeros. With dp0 null, dp0 from
 * volume balance (bisection).
 */
function emmons(rh, rc, w, dp0 = null) {
  const rows = Math.round(H / h), sub = 40, dz = h / sub;
  const profile = (d0) => {
    const z = [], dp = [], hot = [], cold = [];
    let p = d0;
    for (let r = 0; r < rows; r += 1) {
      for (let s = 0; s < sub; s += 1) {
        const mid = p - G * (rh[r] - rc[r]) * 0.5 * dz;
        z.push(r * h + (s + 0.5) * dz);
        dp.push(mid);
        hot.push(rh[r]);
        cold.push(rc[r]);
        p -= G * (rh[r] - rc[r]) * dz;
      }
    }
    return { z, dp, hot, cold };
  };
  const volume = (d0) => {
    const P = profile(d0);
    let v = 0;
    for (let q = 0; q < P.dp.length; q += 1) v += P.dp[q] > 0 ? Math.sqrt((2 * P.dp[q]) / P.hot[q]) : -Math.sqrt((-2 * P.dp[q]) / P.cold[q]);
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
  for (let q = 0; q < P.dp.length; q += 1) if (P.dp[q] > 0) out += CD * w * Math.sqrt(2 * P.hot[q] * P.dp[q]) * dz;
  // dp at the row boundaries, for the zeros.
  const edges = [dp0];
  for (let r = 0; r < rows; r += 1) edges.push(edges[r] - G * (rh[r] - rc[r]) * h);
  let zn = NaN, zeros = 0;
  for (let r = 0; r < rows; r += 1) {
    const a = edges[r], b = edges[r + 1];
    if ((a < 0 && b >= 0) || (a > 0 && b <= 0)) {
      zeros += 1;
      if (Number.isNaN(zn)) zn = (r + a / (a - b)) * h;
    }
  }
  return { out, zn, zeros, dp0 };
}

function run(cells, Th) {
  const { sim, nx, ny, nz, k0, wall, span, uAt } = boxes(cells, Th);
  const w = cells * h, rows = Math.round(H / h);
  const T = sim.faceTally;
  const open = (f) => (sim.open ? sim.open.u[f] : 1);
  let reads = 0, next = 2, start = null;
  let refOut = 0, refPlane = 0, refZeros = 0, ownOut = 0, ownPlane = 0, ownReads = 0, plane = 0, planeReads = 0;
  // The uniform-room formulas' readings (reported only): volume flows through the cold side, the mean profile, the boxes' mean T.
  const profile = new Float64Array(rows);
  let volOut = 0, hotT = 0, coldT = 0;
  const hotMass = () => {
    let m = 0;
    for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== SOLID && c % nx < wall) m += sim.rho[c] * sim.V;
    return m;
  };
  while (sim.time < 6 - 1e-9) {
    let speed = 0;
    for (const a of [sim.u, sim.v, sim.w]) for (const x of a) speed = Math.max(speed, Math.abs(x));
    step(sim, DEFAULTS.dt / substepsFor(sim.P, h, speed, DEFAULTS.dt));
    if (sim.time < next - 1e-9) continue;
    next += 0.05;
    reads += 1;
    if (!start) start = { pos: T.pos, neg: T.neg, mass: hotMass() };
    // Each box's mean density per row, away from the dividing wall; and the solver's pressure in the lowest row.
    const rh = new Float64Array(rows), rc = new Float64Array(rows);
    let ph = 0, pc = 0, nh = 0, nc = 0;
    for (let j = 1; j <= rows; j += 1) {
      let sh = 0, sc = 0, ch = 0, cc = 0;
      for (let k = 1; k < nz - 1; k += 1) {
        for (let i = 1; i < nx - 1; i += 1) {
          const c = i + nx * (j + ny * k);
          if (sim.kind[c] === SOLID) continue;
          if (i <= wall - AWAY) {
            sh += sim.rho[c];
            ch += 1;
            if (j === 1) {
              ph += sim.p[c];
              nh += 1;
            }
          } else if (i >= wall + AWAY) {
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
      rc[j - 1] = sc / cc;
    }
    const ref = emmons(rh, rc, w);
    refOut += ref.out;
    refPlane += ref.zn;
    refZeros = Math.max(refZeros, ref.zeros);
    // The same with dp0 from the solver's own pressures, the lowest row's centres taken down to the floor.
    const own = emmons(rh, rc, w, ph / nh - pc / nc + G * (rh[0] - rc[0]) * 0.5 * h);
    ownOut += own.out;
    if (!Number.isNaN(own.zn)) {
      ownPlane += own.zn;
      ownReads += 1;
    }
    // The door's mean velocity per row on the hot box's faces, by open area; its lowest turn from inflow to outflow.
    const u = new Float64Array(rows);
    for (let j = 1; j <= rows; j += 1) {
      let s = 0, a = 0;
      for (let k = k0; k < k0 + span; k += 1) {
        const f = uAt(wall, j, k);
        s += sim.u[f] * open(f);
        a += open(f);
      }
      u[j - 1] = s / a;
    }
    let zn = NaN;
    for (let q = 0; q + 1 < rows && Number.isNaN(zn); q += 1) if (u[q] <= 0 && u[q + 1] > 0) zn = (q + 0.5 + -u[q] / (u[q + 1] - u[q])) * h;
    if (!Number.isNaN(zn)) {
      plane += zn;
      planeReads += 1;
    }
    // The uniform-room readings.
    for (let j = 1; j <= rows; j += 1) {
      for (let k = k0; k < k0 + span; k += 1) {
        const f = uAt(wall + 1, j, k);
        const v = sim.u[f] * open(f);
        profile[j - 1] += v / cells;
        if (v > 0) volOut += v * h * h;
      }
    }
    let th = 0, tc = 0, mh = 0, mc = 0;
    for (let c = 0; c < sim.N; c += 1) {
      if (sim.kind[c] === SOLID) continue;
      if (c % nx < wall) {
        th += sim.T[c];
        mh += 1;
      } else if (c % nx > wall) {
        tc += sim.T[c];
        mc += 1;
      }
    }
    hotT += th / mh;
    coldT += tc / mc;
  }
  const seconds = 4;
  const outMass = T.pos - start.pos, inMass = T.neg - start.neg;
  const outflow = outMass / seconds;
  const reference = refOut / reads, refZn = refPlane / reads;
  const solverZn = plane / planeReads;
  const dm = hotMass() - start.mass;
  // (c): the hot box's change against the net flow through its door faces (in less out), over the mass exchanged.
  const closure = (dm - (inMass - outMass)) / outMass;
  const flowError = outflow / reference - 1, planeError = solverZn / refZn - 1;
  // Reported only: the uniform-room formulas.
  hotT /= reads;
  coldT /= reads;
  volOut /= reads;
  for (let q = 0; q < rows; q += 1) profile[q] /= reads;
  let znMean = NaN;
  for (let q = 0; q + 1 < rows && Number.isNaN(znMean); q += 1) if (profile[q] <= 0 && profile[q + 1] > 0) znMean = (q + 0.5 + -profile[q] / (profile[q + 1] - profile[q])) * h;
  const znUniform = H / (1 + (coldT / hotT) ** (1 / 3));
  const outUniform = (2 / 3) * CD * w * Math.sqrt((2 * G * (hotT - coldT)) / coldT) * (H - znUniform) ** 1.5;
  return {
    door: +w.toFixed(2), hotStart: Th, reads,
    outflow: +outflow.toFixed(5), reference: +reference.toFixed(5), flowError: +flowError.toFixed(4),
    neutralPlane: +solverZn.toFixed(4), planeReads, referencePlane: +refZn.toFixed(4), planeError: +planeError.toFixed(4), referenceZerosMax: refZeros,
    massExchanged: +outMass.toFixed(4), massIn: +inMass.toFixed(4), hotBoxChange: +dm.toFixed(5), closure: +closure.toFixed(5),
    pass: { a: Math.abs(flowError) <= 0.1, b: Math.abs(planeError) <= 0.1, c: Math.abs(closure) <= 0.01 },
    reported: {
      ownPressure: { outflow: +(ownOut / reads).toFixed(5), plane: +(ownPlane / Math.max(1, ownReads)).toFixed(4), planeReads: ownReads },
      uniform: { boxes: [+hotT.toFixed(1), +coldT.toFixed(1)], volumeOut: +volOut.toFixed(4), predicted: +outUniform.toFixed(4), flowError: +(volOut / outUniform - 1).toFixed(4), plane: +znMean.toFixed(3), planePredicted: +znUniform.toFixed(3), planeError: +(znMean / znUniform - 1).toFixed(4) },
    },
  };
}

const results = [];
for (const Th of HOT) {
  for (const cells of DOORS) {
    const r = run(cells, Th);
    results.push(r);
    const ok = r.pass.a && r.pass.b && r.pass.c;
    console.log(
      `door ${r.door} m, hot box ${Th} K: (a) outflow ${r.outflow} kg/s against Emmons' ${r.reference} (${(100 * r.flowError).toFixed(1)} %); ` +
        `(b) neutral plane ${r.neutralPlane} m (${r.planeReads} of ${r.reads} reads) against ${r.referencePlane} (${(100 * r.planeError).toFixed(1)} %; the reference's zeros at most ${r.referenceZerosMax}); ` +
        `(c) hot box ${r.hotBoxChange} kg against the door's net ${(r.massIn - r.massExchanged).toFixed(5)} kg, ${(100 * r.closure).toFixed(3)} % of the ${r.massExchanged} kg exchanged: ${ok ? "passes" : "fails"}`,
    );
    const o = r.reported.ownPressure, u = r.reported.uniform;
    console.log(`   reported: with the solver's own floor pressures ${o.outflow} kg/s, plane ${o.plane} m; uniform rooms (${u.boxes.join(" / ")} K) ${u.volumeOut} m3/s against ${u.predicted} (${(100 * u.flowError).toFixed(1)} %), plane ${u.plane} m against ${u.planePredicted} (${(100 * u.planeError).toFixed(1)} %)`);
  }
}
console.log(`13.13 items 4 and 3, attempt 1, every case passing (a), (b) and (c): ${results.every((r) => r.pass.a && r.pass.b && r.pass.c) ? "passes" : "fails"}`);
if (jsonOut) {
  await writeFile(path.resolve(jsonOut), JSON.stringify({ generated: new Date().toISOString(), solver: SOLVER, results }, null, 1));
  console.log(`wrote ${jsonOut}`);
}
