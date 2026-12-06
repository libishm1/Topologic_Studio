/**
 * The verification suite of calibration plan 16.61, "Items 2 and 7": ten
 * analytical cases for the Flamescapes solver (src/core/flamescapes.js),
 * taken from the descriptions in the FDS Verification Guide (its text only;
 * no FDS code or table is copied). Tests only: nothing in the solver is
 * changed, and no case is tuned to pass.
 *
 * Every pass mark below is the plan's and was written here before any case
 * was run. A case returns { id, name, guide, setup, expected, got, error,
 * mark, verdict, details }, the verdict "pass", "fail" or "recorded" (a
 * measurement with no pass mark). Called with { recorded: false } a case
 * leaves out what is only recorded beside its judged part (the unit test
 * does; the runner computes everything): the judged numbers are the same.
 *
 * Where the guide's setup cannot be made in this solver, the nearest setup is
 * used and the exact answer for that setup is the expected one; `setup` says
 * which. What the solver lacks, for these cases:
 *   - a boundary that blows gas in or draws it out, and a periodic boundary:
 *     the domain's sides are open to still ambient air, its ground is closed,
 *     and its outermost open cells are set back to ambient air every step;
 *   - a velocity held fixed: the flow is the solver's own unless a case sets
 *     the faces again before each step (case 3's scalar part does, as the
 *     guide holds its field);
 *   - a boundary that injects mass or heat: mass is put into cells by the
 *     solver's own changeGas, heat by its own pilot or burner;
 *   - a thermocouple bead: a lumped solid cell stands for it;
 *   - walls that reflect, and gas radiation without soot: the layer of hot
 *     gas is sooty gas, its absorption coefficient 500 Y_soot per metre.
 *
 * The scalar marker of cases 2 and 3 is the solver's CO in place of nitrogen
 * at a fixed oxygen fraction: CO has nitrogen's molar mass and specific heat
 * here, so the gas's density and temperature do not change with it and the
 * marker is passive. The marker is Y_CO / 0.768, 0 in air and 1 where CO has
 * taken all the nitrogen's place.
 */
import { DEFAULTS, METHANE, NS, P_AMBIENT, R_GAS, SIGMA, SOLID, SPECIES, changeGas, createSolver, flameHeight, gasDensity, mixtureCp, radiationStage, solidCapacity, step, substepsFor, wallStack, walls } from "../../../topologicpy-web-frontend/src/core/flamescapes.js";
import { MATERIALS } from "../../../topologicpy-web-frontend/src/core/voxelize.js";

const TA = DEFAULTS.ambient;
const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
/** Nitrogen's share of air by mass in the solver (1 - Y_O2_AIR): the marker's full value as Y_CO. */
const MARK = 0.768;
/** A propane-like burner fuel: 46.0 MJ/kg, CO2 2.85, CO 0.005, soot 0.024 kg per kg (handbook values, assumed; the guide gives none). */
const PROPANE = Object.freeze({ heatOfCombustion: 46.0e6, yields: Object.freeze({ co2: 2.85, co: 0.005, soot: 0.024 }) });

/** The plan's pass marks (16.61), fixed before any run. */
export const MARKS = Object.freeze({
  // Case 1: the stopping bound projectionTolerance (m/s) over the cell (m), in 1/s.
  divergenceBound: (P, h) => P.projectionTolerance / h,
  // Case 2: the marker in [0, 1] (to float32 round-off of 0.768), its total within 0.1 %.
  slugRange: 1e-6,
  slugTotal: 1e-3,
  // Cases 4 and 5: within 2 %.
  pressure: 0.02,
  // Case 6: 1 kg found within 1 %; mass fractions within 1e-6 of [0, 1] and of a sum of 1.
  speciesFound: 0.01,
  fractions: 1e-6,
  // Case 7: each species' residual under 1 % of what is generated.
  balance: 0.01,
  // Case 8: within 5 %.
  enthalpy: 0.05,
  // Case 9: within 5 %, the bead within 5 K.
  radiation: 0.05,
  beadK: 5,
  // Case 10: within 1 %.
  plate: 0.01,
});

// ------------------------------------------------------------------ helpers

const round = (x, digits = 6) => (Number.isFinite(x) ? Number(x.toPrecision(digits)) : x);

/** A solver on a grid of n = [nx, ny, nz] cells of h m; solidOf(i, j, k) gives 0 (gas) or 1 + the inert material's index. */
function makeSim(n, h, solidOf, options = {}, extra = {}) {
  const [nx, ny, nz] = n;
  const N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * MATERIALS);
  const solid = new Uint8Array(N);
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    const m = solidOf(i, j, k);
    if (!m) continue;
    const c = i + nx * (j + ny * k);
    solid[c] = 1;
    fraction[c * MATERIALS + (m - 1)] = 1;
  }
  const scene = { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: extra.pilot ?? null };
  if (extra.burner) scene.burner = extra.burner;
  return createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, seed: 1, ...options });
}

const cellAt = (g, i, j, k) => i + g.nx * (j + g.ny * k);
const uAt = (g, i, j, k) => i + (g.nx + 1) * (j + g.ny * k);
const vAt = (g, i, j, k) => i + g.nx * (j + (g.ny + 1) * k);
const wAt = (g, i, j, k) => i + g.nx * (j + g.ny * k);

function maxSpeed(sim) {
  let m = 0;
  for (const a of [sim.u, sim.v, sim.w]) for (let q = 0; q < a.length; q += 1) {
    const x = Math.abs(a[q]);
    if (x > m) m = x;
  }
  return m;
}

/**
 * Run to `until` s as the app's runs do (flamescapesRun.js): frames of the
 * solver's step, each cut by substepsFor from the largest speed at its start.
 * hooks.before(sim, dt) and hooks.after(sim, dt) are called round every step.
 */
function advance(sim, until, hooks = {}) {
  const dt = sim.P.dt, h = sim.grid.h;
  while (sim.time < until - 1e-9) {
    const end = Math.min(until, (Math.floor(sim.time / dt + 1e-6) + 1) * dt);
    const substeps = substepsFor(sim.P, h, maxSpeed(sim), dt);
    while (sim.time < end - 1e-9) {
      const d = Math.min(dt / substeps, end - sim.time);
      hooks.before?.(sim, d);
      step(sim, d);
      hooks.after?.(sim, d);
    }
  }
}

/**
 * Call fn(name) after each of the solver's stages, through its own profiling
 * switch (step() writes sim.profile[stage] after every stage): a way to read
 * or add to the state between two stages without touching the solver.
 */
function afterStage(sim, fn) {
  sim.profile = new Proxy({}, {
    set(target, name, value) {
      target[name] = value;
      fn(name);
      return true;
    },
  });
}

/**
 * The divergence the pressure step left: each open cell's div u (1/s, from
 * its six faces) less the expansion the step asked of it (project's
 * expandUsed; none in an isothermal flow). Returns the largest magnitude,
 * its cell, and the sum over the cells times their volume (m^3/s).
 */
function divergenceLeft(sim, perI = null) {
  const g = sim.grid;
  const { nx, ny, nz, h } = g;
  const asked = sim.P.expansion > 0 ? sim.work?.expandUsed : null;
  let max = 0, where = -1, sum = 0, sumAsked = 0;
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    const c = cellAt(g, i, j, k);
    if (sim.kind[c] === SOLID) continue;
    const div = (sim.u[uAt(g, i + 1, j, k)] - sim.u[uAt(g, i, j, k)] + sim.v[vAt(g, i, j + 1, k)] - sim.v[vAt(g, i, j, k)] + sim.w[wAt(g, i, j, k + 1)] - sim.w[wAt(g, i, j, k)]) / h;
    const a = asked ? asked[c] : 0;
    const left = div - a;
    sum += left * sim.V;
    sumAsked += a * sim.V;
    const m = Math.abs(left);
    if (perI && m > perI[i]) perI[i] = m;
    if (m > max) {
      max = m;
      where = c;
    }
  }
  return { max, where, sum, sumAsked };
}

const median = (list) => {
  const s = list.slice().sort((a, b) => a - b);
  return s.length ? s[Math.floor(s.length / 2)] : NaN;
};

/** The gas's species masses over the open cells `keep` accepts (kg): the six tracked, then nitrogen (the rest). */
function speciesMasses(sim, keep = null) {
  const m = new Float64Array(NS + 1);
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === SOLID || (keep && !keep(c))) continue;
    const mass = sim.rho[c] * sim.V;
    let rest = 1;
    for (let s = 0; s < NS; s += 1) {
      m[s] += mass * sim.Y[c * NS + s];
      rest -= sim.Y[c * NS + s];
    }
    m[NS] += mass * rest;
  }
  return m;
}

// ------------------------------------------------- case 1: the pressure step

/** Air set moving at 1 m/s through a 1 m cube of 16 cells a side, a few fixed blocks in it or none, for 1 s. */
function throughFlow(blocks) {
  const n = 16, h = 1 / 16;
  const sim = makeSim([n, n, n], h, (i, j, k) => (blocks.some((b) => i >= b[0] && i <= b[1] && j >= b[2] && j <= b[3] && k >= b[4] && k <= b[5]) ? 1 : 0));
  sim.u.fill(1);
  const each = [], sweeps = [];
  advance(sim, 1, {
    after: (s) => {
      each.push(divergenceLeft(s).max);
      sweeps.push(s.stats.sweeps);
    },
  });
  let mean = 0;
  for (let q = 0; q < sim.u.length; q += 1) mean += sim.u[q];
  return {
    steps: each.length,
    largest: Math.max(...each),
    first: each[0],
    last: each[each.length - 1],
    median: median(each),
    meanSweeps: sweeps.reduce((a, b) => a + b, 0) / sweeps.length,
    stepsAtSweepCap: sweeps.filter((s) => s >= sim.P.projection).length,
    meanSpeedAtEnd: mean / sim.u.length,
    bound: MARKS.divergenceBound(sim.P, h),
  };
}

/**
 * The recorded measurement of case 1: a corridor 50 cells long (0.34 m cells:
 * 17 m, 2.04 m wide, 2.72 m high), closed at one end with a 100 kW burner
 * there (methane, no radiant part, risen over 10 s), open at the other; 60 s.
 * The divergence left after each pressure step, with the pressure settings
 * given.
 */
function corridor(settings) {
  const h = 0.34, nx = 52, ny = 9, nz = 8;
  const burnerCells = [];
  const g0 = { nx, ny, nz };
  for (const i of [2, 3]) for (const k of [3, 4]) for (const j of [0, 1]) burnerCells.push(cellAt(g0, i, j, k));
  const sim = makeSim([nx, ny, nz], h, (i, j, k) => (i === 0 || k === 0 || k === nz - 1 || j === ny - 1 ? 1 : 0), settings, {
    burner: { cells: burnerCells, hrr: [[0, 0], [10, 100e3], [1e6, 100e3]], radiantFraction: 0, rays: 0, fuel: METHANE },
  });
  const g = sim.grid;
  const each = [], sweeps = [], sums = [], asked = [], outflow = [];
  const perI = new Float64Array(nx), meanI = new Float64Array(nx), maxI = new Float64Array(nx);
  const arrival = { mid: null, far: null };
  const top = ny - 2;
  const t0 = performance.now();
  advance(sim, 60, {
    after: (s) => {
      perI.fill(0);
      const d = divergenceLeft(s, perI);
      each.push(d.max);
      sums.push(d.sum);
      asked.push(d.sumAsked);
      sweeps.push(s.stats.sweeps);
      for (let i = 0; i < nx; i += 1) {
        meanI[i] += perI[i];
        if (perI[i] > maxI[i]) maxI[i] = perI[i];
      }
      let out = 0;
      for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) out += s.u[uAt(g, nx, j, k)] * h * h;
      outflow.push(out);
      // The gas under the ceiling 10 K above ambient, half way (cell 25) and near the open end (cell 45), on the middle line.
      if (arrival.mid === null && s.T[cellAt(g, 25, top, 3)] - TA >= 10) arrival.mid = s.time;
      if (arrival.far === null && s.T[cellAt(g, 45, top, 3)] - TA >= 10) arrival.far = s.time;
    },
  });
  const steps = each.length;
  const meanOf = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const late = (a) => meanOf(a.slice(Math.floor(a.length / 2)));
  return {
    projection: sim.P.projection,
    projectionTolerance: sim.P.projectionTolerance,
    bound: MARKS.divergenceBound(sim.P, h),
    steps,
    wallSeconds: round((performance.now() - t0) / 1000, 3),
    largest: round(Math.max(...each)),
    median: round(median(each)),
    meanSweeps: round(meanOf(sweeps), 4),
    stepsAtSweepCap: sweeps.filter((s) => s >= sim.P.projection).length,
    // Over the run's second half (30 to 60 s), means: the expansion asked of the flow, the flow out of the open end, and the sum of what was left (m^3/s).
    askedM3PerS: round(late(asked)),
    outflowM3PerS: round(late(outflow)),
    leftM3PerS: round(late(sums)),
    leftMagnitudeM3PerS: round(late(sums.map(Math.abs))),
    arrival10K: { cell25: arrival.mid === null ? null : round(arrival.mid, 4), cell45: arrival.far === null ? null : round(arrival.far, 4) },
    // Along the corridor (cell 0 the closed end's wall, 51 the open end): each cell's largest |divergence left| over its section, mean and largest over the steps (1/s).
    alongMean: Array.from(meanI, (x) => round(x / steps, 4)),
    alongLargest: Array.from(maxI, (x) => round(x, 4)),
  };
}

export function case1({ recorded = true } = {}) {
  const blocks = [[5, 6, 0, 5, 3, 5], [9, 10, 5, 10, 8, 12], [3, 4, 8, 11, 10, 13]];
  const empty = throughFlow([]);
  const blocked = throughFlow(blocks);
  const corridorRecorded = recorded ? { default: corridor({}), tight: corridor({ projection: 500, projectionTolerance: 1e-5 }) } : null;
  const worst = Math.max(empty.largest, blocked.largest);
  return {
    id: 1,
    name: "Isothermal through-flow: divergence after the pressure step",
    guide: "Checking the divergence constraint, Isothermal Flow (divergence_test_1)",
    setup: "No inlet or outlet boundary: air at 20 C set moving at 1 m/s through a 1 m cube of 16 cells a side, open on its four sides and top, for 1 s, with no obstruction and with three fixed blocks (the guide's blocks come and go; a cell here cannot change kind in a test). Exact answer: 0. Solver defaults.",
    expected: 0,
    got: round(worst),
    error: round(worst),
    unit: "1/s",
    mark: `largest |div u| of every step at or under projectionTolerance / h = ${round(blocked.bound)} 1/s, with and without the blocks`,
    verdict: worst <= blocked.bound ? "pass" : "fail",
    details: {
      largestEmpty: empty.largest,
      largestWithBlocks: blocked.largest,
      medianWithBlocks: blocked.median,
      bound: blocked.bound,
      empty: Object.fromEntries(Object.entries(empty).map(([k, v]) => [k, round(v)])),
      blocks: Object.fromEntries(Object.entries(blocked).map(([k, v]) => [k, round(v)])),
      // A sweep that stops because no pressure moved the flow by more than the tolerance leaves each cell at most (its links) x tolerance / h: 6 x the bound.
      sixLinkBound: round(6 * blocked.bound),
      ...(corridorRecorded ? { corridorRecorded } : {}),
    },
  };
}

// ------------------------------------------------------ case 2: the slugs

/** A layer of gas one cell deep between the ground and a solid lid, N x N cells of h m, open on its four sides. */
function plane(N, h, options = {}) {
  return makeSim([N, 2, N], h, (i, j) => (j === 1 ? 1 : 0), options);
}

function slugRun(courant) {
  const N = 160, h = 1 / 80;
  const sim = plane(N, h, { diffusivity: 0 });
  const g = sim.grid;
  const slug = (x, z) => (x > 0.125 && x < 0.375 && z > 0.125 && z < 0.375 ? 1 : x > 0.5 && x < 0.75 && z > 0.5 && z < 0.75 ? 0.5 : 0);
  for (let k = 0; k < N; k += 1) for (let i = 0; i < N; i += 1) sim.Y[cellAt(g, i, 0, k) * NS + SPECIES.CO] = MARK * slug((i + 0.5) * h, (k + 0.5) * h);
  for (let k = 0; k < N; k += 1) for (let i = 0; i <= N; i += 1) sim.u[uAt(g, i, 0, k)] = 1;
  for (let k = 0; k <= N; k += 1) for (let i = 0; i < N; i += 1) sim.w[wAt(g, i, 0, k)] = 1;
  const total = () => {
    let m = 0;
    for (let k = 0; k < N; k += 1) for (let i = 0; i < N; i += 1) {
      const c = cellAt(g, i, 0, k);
      m += sim.rho[c] * sim.V * sim.Y[c * NS + SPECIES.CO];
    }
    return m;
  };
  const start = total();
  const steps = Math.round(1 / (courant * h));
  const dt = 1 / steps;
  let lo = Infinity, hi = -Infinity;
  for (let s = 0; s < steps; s += 1) {
    step(sim, dt);
    for (let k = 0; k < N; k += 1) for (let i = 0; i < N; i += 1) {
      const y = sim.Y[cellAt(g, i, 0, k) * NS + SPECIES.CO] / MARK;
      if (y < lo) lo = y;
      if (y > hi) hi = y;
    }
  }
  let l2 = 0, peak1 = 0, peak2 = 0;
  for (let k = 0; k < N; k += 1) for (let i = 0; i < N; i += 1) {
    const x = (i + 0.5) * h, z = (k + 0.5) * h;
    const y = sim.Y[cellAt(g, i, 0, k) * NS + SPECIES.CO] / MARK;
    const exact = slug(x - 1, z - 1);
    l2 += (y - exact) ** 2;
    if (exact === 1) peak1 = Math.max(peak1, y);
    if (exact === 0.5) peak2 = Math.max(peak2, y);
  }
  return { courant, steps, min: lo, max: hi, total: total() / start, l2: Math.sqrt(l2 / (N * N)), peakOfSlug1: peak1, peakOfSlug2: peak2 };
}

export function case2({ recorded = true } = {}) {
  const judged = slugRun(0.25);
  const inRange = judged.min >= -MARKS.slugRange && judged.max <= 1 + MARKS.slugRange;
  const kept = Math.abs(judged.total - 1) <= MARKS.slugTotal;
  return {
    id: 2,
    name: "A block carried by a uniform velocity",
    guide: "Scalar Transport, Uniform Velocity Field (move_slug)",
    setup: "No periodic boundary: the guide's two slugs (1 on [0.125, 0.375]^2, 1/2 on [0.5, 0.75]^2), cells of 1/80 m, velocity (1, 1) m/s in the plan, Courant number 0.25, diffusivity 0, in a through-flow box 2 m square (one cell deep under a lid); after 1 s each slug should stand 1 m on in x and z, unchanged. Marker: CO in nitrogen's place. Solver defaults otherwise.",
    expected: "marker in [0, 1], total 1.000, L2 error 0",
    got: `min ${round(judged.min, 4)}, max ${round(judged.max, 7)}, total ${round(judged.total, 7)}, L2 ${round(judged.l2, 4)}`,
    error: `total ${round(judged.total - 1, 3)}; L2 ${round(judged.l2, 4)} (recorded)`,
    mark: "values in [0, 1] within 1e-6 and the total within 0.1 %; the L2 error is recorded",
    verdict: inRange && kept ? "pass" : "fail",
    details: { l2: judged.l2, courant025: mapRound(judged), ...(recorded ? { courant05Recorded: mapRound(slugRun(0.5)) } : {}) },
  };
}

const mapRound = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, typeof v === "number" ? round(v, 7) : v]));

// -------------------------------------------- case 3: solid-body rotation

const cosine = (r) => (r >= 0.25 && r <= 0.75 ? 0.5 * (1 + Math.cos(4 * Math.PI * r)) : 0);

/** The scalar: the guide's cosine ring turned for pi/2 s by u = z, w = -x about the middle of a 2 m square, the velocity set again before every step. */
function rotationScalar(perMetre, courant = 0.25) {
  const N = 2 * perMetre, h = 1 / perMetre;
  const sim = plane(N, h, { diffusivity: 0 });
  const g = sim.grid;
  const setFlow = () => {
    sim.v.fill(0);
    for (let k = 0; k < N; k += 1) for (let i = 0; i <= N; i += 1) sim.u[uAt(g, i, 0, k)] = (k + 0.5) * h - 1;
    for (let k = 0; k <= N; k += 1) for (let i = 0; i < N; i += 1) sim.w[wAt(g, i, 0, k)] = -((i + 0.5) * h - 1);
  };
  const exact = (i, k) => cosine(Math.hypot((i + 0.5) * h - 1, (k + 0.5) * h - 1));
  for (let k = 0; k < N; k += 1) for (let i = 0; i < N; i += 1) sim.Y[cellAt(g, i, 0, k) * NS + SPECIES.CO] = MARK * exact(i, k);
  const T = Math.PI / 2;
  const steps = Math.ceil(T / (courant * h) - 1e-9);
  for (let s = 0; s < steps; s += 1) {
    setFlow();
    step(sim, T / steps);
  }
  let l2 = 0, linf = 0, peak = 0;
  for (let k = 0; k < N; k += 1) for (let i = 0; i < N; i += 1) {
    const y = sim.Y[cellAt(g, i, 0, k) * NS + SPECIES.CO] / MARK;
    const e = Math.abs(y - exact(i, k));
    l2 += e * e;
    linf = Math.max(linf, e);
    peak = Math.max(peak, y);
  }
  return { cellsPerMetre: perMetre, steps, l2: Math.sqrt(l2 / (N * N)), linf, peak };
}

/**
 * The velocity: a ring vortex whose speed is the cosine profile (1 m/s at r =
 * 0.5 m, turning as u = z, w = -x), a steady flow of an ideal fluid, left to
 * the solver for pi/2 s. Its faces come from a stream function at the cells'
 * corners, so the start is free of divergence to round-off and each face
 * holds the exact mean of the profile over it.
 */
function rotationVelocity(perMetre, courant) {
  const N = 2 * perMetre, h = 1 / perMetre;
  const sim = plane(N, h, { diffusivity: 0 });
  const g = sim.grid;
  const psi = (i, k) => {
    const r = Math.hypot(i * h - 1, k * h - 1);
    return r <= 0.25 ? 0 : r >= 0.75 ? 0.25 : 0.5 * (r - 0.25) + Math.sin(4 * Math.PI * r) / (8 * Math.PI);
  };
  const u0 = new Float64Array(sim.u.length), w0 = new Float64Array(sim.w.length);
  for (let k = 0; k < N; k += 1) for (let i = 0; i <= N; i += 1) u0[uAt(g, i, 0, k)] = (psi(i, k + 1) - psi(i, k)) / h;
  for (let k = 0; k <= N; k += 1) for (let i = 0; i < N; i += 1) w0[wAt(g, i, 0, k)] = -(psi(i + 1, k) - psi(i, k)) / h;
  sim.u.set(u0);
  sim.w.set(w0);
  const energy = () => {
    let e = 0;
    for (let q = 0; q < sim.u.length; q += 1) e += sim.u[q] ** 2;
    for (let q = 0; q < sim.w.length; q += 1) e += sim.w[q] ** 2;
    return e;
  };
  const e0 = energy();
  const T = Math.PI / 2;
  const steps = Math.ceil(T / (courant * h) - 1e-9);
  let sweepCap = 0;
  for (let s = 0; s < steps; s += 1) {
    step(sim, T / steps);
    if (sim.stats.sweeps >= sim.P.projection) sweepCap += 1;
  }
  let l2 = 0, linf = 0;
  for (let k = 0; k < N; k += 1) for (let i = 0; i <= N; i += 1) {
    const e = Math.abs(sim.u[uAt(g, i, 0, k)] - u0[uAt(g, i, 0, k)]);
    l2 += e * e;
    linf = Math.max(linf, e);
  }
  for (let k = 0; k <= N; k += 1) for (let i = 0; i < N; i += 1) {
    const e = Math.abs(sim.w[wAt(g, i, 0, k)] - w0[wAt(g, i, 0, k)]);
    l2 += e * e;
    linf = Math.max(linf, e);
  }
  return { cellsPerMetre: perMetre, courant, steps, l2: Math.sqrt(l2 / (N * N)), linf, energyKept: energy() / e0, stepsAtSweepCap: sweepCap };
}

const order = (coarse, fine) => Math.log2(coarse / fine);

export function case3({ recorded = true } = {}) {
  const sizes = [16, 32, 64];
  const scalar = sizes.map((n) => rotationScalar(n));
  const velocity = sizes.map((n) => rotationVelocity(n, 0.25));
  const velocityAtOne = recorded ? sizes.map((n) => rotationVelocity(n, 1)) : null;
  const orders = (rows) => [order(rows[0].l2, rows[1].l2), order(rows[1].l2, rows[2].l2)];
  const so = orders(scalar), vo = orders(velocity);
  return {
    id: 3,
    name: "Solid-body rotation of a cosine profile: observed order",
    guide: "Scalar Transport, Solid Body Rotation Velocity Field (soborot, cosine wave)",
    setup: "No inflow boundary that carries a profile: the guide's ring, (1 + cos 4 pi r) / 2 on 0.25 <= r <= 0.75, whole and centred in a 2 m square (one cell deep under a lid), cells of 1/16, 1/32 and 1/64 m, turned for pi/2 s; the exact answer is the starting field. Scalar: u = z, w = -x set again before every step, Courant number 0.25, diffusivity 0. Velocity: rigid rotation is not steady in a box open to still air, so a ring vortex with the same cosine profile of speed, left to the solver (advection and pressure step; the confinement force does not act in a layer one cell deep), at Courant numbers 0.25 and 1.",
    expected: "FDS reports order 2 for its CHARM scheme on the scalar; no pass mark here",
    got: `scalar order ${round(so[0], 3)} (16 to 32), ${round(so[1], 3)} (32 to 64); velocity order ${round(vo[0], 3)}, ${round(vo[1], 3)}`,
    error: `L2 scalar ${scalar.map((r) => round(r.l2, 3)).join(", ")}; L2 velocity ${velocity.map((r) => round(r.l2, 3)).join(", ")} m/s`,
    mark: "none: a measurement",
    verdict: "recorded",
    details: {
      scalar: scalar.map(mapRound),
      scalarOrder: so.map((x) => round(x, 4)),
      velocityCourant025: velocity.map(mapRound),
      velocityOrderCourant025: vo.map((x) => round(x, 4)),
      ...(velocityAtOne ? { velocityCourant1: velocityAtOne.map(mapRound), velocityOrderCourant1: orders(velocityAtOne).map((x) => round(x, 4)) } : {}),
    },
  };
}

// ---------------------------------------- case 4: heat into a sealed box

/** A sealed box: gas cells n a side inside a shell of solid cells one cell thick, adiabatic, no radiation, no leak. */
function sealedBox(n, h, options = {}, extra = {}) {
  const [nx, ny, nz] = n.map((x) => x + 2);
  return makeSim([nx, ny, nz], h, (i, j, k) => (i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1 ? 1 : 0), { wallConvection: 0, emitAbove: 1e9, leakage: [], ...options }, extra);
}

const gasMass = (sim, keep = null) => {
  let m = 0;
  for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== SOLID && (!keep || keep(c))) m += sim.rho[c] * sim.V;
  return m;
};

const meanTemperature = (sim, keep = null) => {
  let m = 0, mt = 0;
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === SOLID || (keep && !keep(c))) continue;
    m += sim.rho[c] * sim.V;
    mt += sim.rho[c] * sim.V * sim.T[c];
  }
  return mt / m;
};

/** 16 kW for 30 s into the gas cells `pick(i, j, k)` accepts of a sealed 2 m cube of 0.2 m cells: its pressure rise, Pa. */
function heatedBoxRise(pick) {
  const g0 = { nx: 12, ny: 12, nz: 12 };
  const cells = [];
  for (let k = 1; k <= 10; k += 1) for (let j = 1; j <= 10; j += 1) for (let i = 1; i <= 10; i += 1) if (pick(i, j, k)) cells.push(cellAt(g0, i, j, k));
  const sim = sealedBox([10, 10, 10], 0.2, {}, { pilot: { cells, power: 16e3, duration: 30 } });
  advance(sim, 30);
  return (sim.zones.pi[0] - 1) * P_AMBIENT;
}

export function case4({ recorded = true } = {}) {
  const h = 0.2;
  const g0 = { nx: 12, ny: 12, nz: 12 };
  const cells = [];
  for (const i of [5, 6]) for (const k of [5, 6]) cells.push(cellAt(g0, i, 1, k));
  const sim = sealedBox([10, 10, 10], h, {}, { pilot: { cells, power: 16e3, duration: 30 } });
  const volume = 1000 * sim.V;
  let c0 = 0;
  while (sim.kind[c0] === SOLID) c0 += 1;
  const cp = mixtureCp(sim.Y, c0 * NS);
  const Rm = P_AMBIENT / (gasDensity(TA, sim.Y, c0 * NS) * TA);
  const gamma = cp / (cp - Rm);
  const rho = gasDensity(TA, sim.Y, c0 * NS);
  advance(sim, 30);
  const rise = (sim.zones.pi[0] - 1) * P_AMBIENT;
  const heat = sim.stats.pilotHeat;
  const guide = ((1.4 - 1) * 16e3 * 30) / 8;
  const own = ((gamma - 1) * heat) / volume;
  const dT = meanTemperature(sim) - TA;
  const dTExact = (heat + volume * own) / (cp * rho * volume);
  const error = rise / guide - 1;
  return {
    id: 4,
    name: "16 kW into a sealed adiabatic 8 m^3 box",
    guide: "Specified Heat Flux Boundary Conditions (adiabatic_con_flux)",
    setup: "No heat-flux boundary: the solver's own heat source (its pilot, 16 kW for 30 s) in the four gas cells over a 0.4 m square of the floor of a sealed 2 m cube of 0.2 m cells; adiabatic walls, no radiation, no leak. Expected (gamma - 1) Q t / V with the guide's gamma 1.4: 24 kPa.",
    expected: guide,
    got: round(rise),
    error: `${round(100 * error, 3)} %`,
    unit: "Pa",
    mark: "within 2 % of 24 kPa at 30 s",
    verdict: Math.abs(error) <= MARKS.pressure ? "pass" : "fail",
    details: {
      errorPercent: round(100 * error, 4),
      heatJ: round(heat, 8),
      volumeM3: round(volume),
      solverGamma: round(gamma),
      expectedWithSolverGammaPa: round(own),
      errorAgainstSolverGammaPercent: round(100 * (rise / own - 1), 3),
      meanTemperatureRiseK: round(dT),
      // The guide's energy equation, Q t = c_p rho V dT - V dp, with the solver's c_p and density.
      expectedMeanTemperatureRiseK: round(dTExact),
      // Recorded beside it, not judged (added after the first run, which failed): the same heat spread over the whole floor's layer of cells, and over every gas cell.
      ...(recorded ? { spreadRecorded: { wholeFloorLayerPa: round(heatedBoxRise((i, j) => j === 1)), everyGasCellPa: round(heatedBoxRise(() => true)) } } : {}),
    },
  };
}

// ------------------------------------- case 5: gas injected into a sealed box

/** 0.2 kg of nitrogen (as CO, the same gas here) at 500 C into a sealed 1 m^3 box of nitrogen over `duration` s. */
function injection(duration, everywhere = false) {
  const h = 0.1, TIN = 773.15, total = 0.2, CP_IN = 1040;
  const sim = sealedBox([10, 10, 10], h);
  const g = sim.grid;
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === SOLID) continue;
    sim.Y[c * NS + SPECIES.O2] = 0;
    sim.rho[c] = gasDensity(sim.T[c], sim.Y, c * NS);
  }
  const rho0 = gasMass(sim) / (1000 * sim.V);
  const cells = [];
  if (everywhere) {
    for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== SOLID) cells.push(c);
  } else for (const j of [5, 6]) for (const k of [5, 6]) cells.push(cellAt(g, 1, j, k));
  const delta = new Float64Array(NS);
  let injected = 0, dtNow = 0;
  // The gas enters where the solver's own sources act, after the step's first stage: mass by changeGas, mixed with the cell's gas at constant pressure with its enthalpy at 500 C.
  afterStage(sim, (name) => {
    if (name !== "expansionStart") return;
    const dm = Math.min((total * dtNow) / duration, total - injected) / cells.length;
    if (!(dm > 0)) return;
    for (const c of cells) {
      const o = c * NS;
      const m = sim.rho[c] * sim.V, cp0 = mixtureCp(sim.Y, o);
      delta.fill(0);
      delta[SPECIES.CO] = dm;
      changeGas(sim, c, delta);
      sim.T[c] = (m * cp0 * sim.T[c] + dm * CP_IN * TIN) / ((m + dm) * mixtureCp(sim.Y, o));
      injected += dm;
    }
  });
  advance(sim, duration + 1, { before: (s, d) => (dtNow = d) });
  return {
    seconds: duration,
    injectedKg: injected,
    pressureRisePa: (sim.zones.pi[0] - 1) * P_AMBIENT,
    densityKgM3: gasMass(sim) / (1000 * sim.V),
    startDensityKgM3: rho0,
    temperatureC: meanTemperature(sim) - 273.15,
  };
}

export function case5({ recorded = true } = {}) {
  const guide = { pressureRisePa: 64253, densityKgM3: 1.365, temperatureC: 135.7 };
  const runs = [injection(10), injection(50)];
  const errors = runs.map((r) => Object.fromEntries(Object.keys(guide).map((k) => [k, r[k] / guide[k] - 1])));
  const worst = Math.max(...errors.flatMap((e) => Object.values(e).map(Math.abs)));
  // The solver's own gas: nitrogen of c_p 1040 J/(kg K) and 0.028 kg/mol.
  const Rm = R_GAS / 0.028, gamma = 1040 / (1040 - Rm);
  return {
    id: 5,
    name: "Gas injected into a sealed box",
    guide: "Gas Injection via a Non-Isentropic Process (isentropic2)",
    setup: "No vent that blows gas in: 0.2 kg of nitrogen at 500 C put into the four cells beside a 0.2 m square of one wall of a sealed, adiabatic 1 m^3 box of nitrogen (0.1 m cells), in 10 s and in 50 s, by the solver's changeGas, mixed with the cell's gas at constant pressure with its enthalpy. The solver's nitrogen cannot be added as a species, so its CO is (the same molar mass and specific heat here).",
    expected: "+64,253 Pa, 1.365 kg/m^3, 135.7 C",
    got: runs.map((r) => `${r.seconds} s: +${round(r.pressureRisePa, 6)} Pa, ${round(r.densityKgM3, 5)} kg/m^3, ${round(r.temperatureC, 5)} C`).join("; "),
    error: `largest ${round(100 * worst, 3)} %`,
    mark: "each of the three within 2 % (the temperature in C), in both injections",
    verdict: worst <= MARKS.pressure ? "pass" : "fail",
    details: {
      runs: runs.map(mapRound),
      errorsPercent: errors.map((e) => Object.fromEntries(Object.entries(e).map(([k, v]) => [k, round(100 * v, 3)]))),
      solverGamma: round(gamma),
      expectedWithSolverGammaPa: round((gamma * 0.2 * Rm * 773.15) / 1),
      // Recorded beside it, not judged (added after the first run, which failed): the same gas in 10 s shared evenly among all the box's cells.
      ...(recorded ? { spreadOverEveryCellRecorded: mapRound(injection(10, true)) } : {}),
    },
  };
}

// --------------------------------------------- case 6: a species injected

function speciesInjection(everywhere = false) {
  const h = 0.1, rate = 0.04, duration = 25;
  // Two 1 m^3 chambers side by side with a solid partition between them.
  const nx = 23, ny = 12, nz = 12;
  const sim = makeSim([nx, ny, nz], h, (i, j, k) => (i === 0 || i === 11 || i === nx - 1 || j === 0 || j === ny - 1 || k === 0 || k === nz - 1 ? 1 : 0), { wallConvection: 0, emitAbove: 1e9, leakage: [] });
  const g = sim.grid;
  const inA = (c) => c % nx < 11, inB = (c) => c % nx > 11;
  const cells = [];
  if (everywhere) {
    for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== SOLID && inA(c)) cells.push(c);
  } else for (const j of [5, 6]) for (const k of [5, 6]) cells.push(cellAt(g, 1, j, k));
  const startA = speciesMasses(sim, inA), startB = speciesMasses(sim, inB);
  const delta = new Float64Array(NS);
  let injected = 0, dtNow = 0, excess = 0, lowest = 0;
  afterStage(sim, (name) => {
    if (name !== "expansionStart") return;
    const dm = Math.min(rate * dtNow, rate * duration - injected) / cells.length;
    if (!(dm > 0)) return;
    for (const c of cells) {
      delta.fill(0);
      delta[SPECIES.CO2] = dm;
      changeGas(sim, c, delta);
      injected += dm;
    }
  });
  advance(sim, duration + 1, {
    before: (s, d) => (dtNow = d),
    after: (s) => {
      for (let c = 0; c < s.N; c += 1) {
        if (s.kind[c] === SOLID) continue;
        let sum = 0;
        for (let q = 0; q < NS; q += 1) {
          const y = s.Y[c * NS + q];
          sum += y;
          if (y < lowest) lowest = y;
        }
        if (sum - 1 > excess) excess = sum - 1;
      }
    },
  });
  const endA = speciesMasses(sim, inA), endB = speciesMasses(sim, inB);
  const found = endA[SPECIES.CO2] - startA[SPECIES.CO2];
  const sum = (m) => m.reduce((a, b) => a + b, 0);
  return { sim, cells, injected, found, excess, lowest, startA, startB, endA, endB, sum };
}

export function case6({ recorded = true } = {}) {
  const { sim, cells, injected, found, excess, lowest, startA, startB, endA, endB, sum } = speciesInjection();
  const spread = recorded ? speciesInjection(true) : null;
  const foundOk = Math.abs(found / injected - 1) <= MARKS.speciesFound;
  const fractionsOk = excess <= MARKS.fractions && lowest >= -MARKS.fractions;
  return {
    id: 6,
    name: "1 kg of a species injected is 1 kg found; mass fractions sum to 1",
    guide: "Specified Species Mass Flux, Case 2 (species_conservation_2); Realizability of Species Mass Fractions",
    setup: "No vent that blows gas in, and the solver cannot tell injected air from the air there: 1 kg of CO2 at 20 C in 25 s (the guide's 1 kg/(m^2 s) over 0.04 m^2) put by changeGas into the four cells beside a 0.2 m square of the wall of one of two sealed 1 m^3 chambers (0.1 m cells) parted by a solid wall. Nitrogen is the remainder of the six tracked fractions, so the sum's check is that they never sum past 1 nor fall below 0.",
    expected: "1 kg of CO2 found in the chamber; fractions within 1e-6",
    got: `${round(found, 5)} kg of ${round(injected, 6)} kg; fractions' largest excess ${round(excess, 3)}, lowest ${round(lowest, 3)}`,
    error: `${round(100 * (found / injected - 1), 3)} % of the species`,
    mark: "the species found within 1 % of 1 kg; the mass fractions within 1e-6",
    verdict: foundOk && fractionsOk ? "pass" : "fail",
    details: {
      injectedKg: round(injected, 8),
      foundKg: round(found),
      foundOk,
      fractionsOk,
      fractionsLargestExcess: excess,
      fractionsLowest: lowest,
      // The chamber's whole gas, and each of its other species, which should not have changed.
      chamberGasGainKg: round(sum(endA) - sum(startA)),
      zoneMassGainKg: round(sim.zones.mass[sim.zones.cell[cells[0]]] - sum(startA)),
      oxygenChangeKg: round(endA[SPECIES.O2] - startA[SPECIES.O2]),
      nitrogenChangeKg: round(endA[NS] - startA[NS]),
      otherChamberCo2Kg: round(endB[SPECIES.CO2] - startB[SPECIES.CO2]),
      otherChamberGasGainKg: round(sum(endB) - sum(startB)),
      pressureOfAmbient: round(sim.zones.pi[sim.zones.cell[cells[0]]]),
      // Recorded beside it, not judged (added after the first run, which failed): the same 1 kg shared evenly among all the chamber's cells.
      ...(spread ? { spreadOverEveryCellRecorded: { injectedKg: round(spread.injected, 8), foundKg: round(spread.found) } } : {}),
    },
  };
}

// ------------------------------------------ case 7: a reacting flow's species

const SPECIES_NAMES = ["fuel", "o2", "co2", "h2o", "soot", "co", "n2"];

/** What burning `burnt` kg of a burner's fuel generates of each species (kg; oxygen negative), nitrogen none. */
function generated(st, burnt) {
  const gen = new Float64Array(NS + 1);
  gen[SPECIES.O2] = -st.o2 * burnt;
  gen[SPECIES.CO2] = st.co2 * burnt;
  gen[SPECIES.H2O] = st.h2o * burnt;
  gen[SPECIES.SOOT] = st.soot * burnt;
  gen[SPECIES.CO] = st.co * burnt;
  return gen;
}

/** The guide's burner (0.25 m^2, to 500 kW in 10 s, held 10 s) in a sealed, adiabatic room 10 x 10 x 5 m of 0.5 m cells. */
function reactingSealed() {
  const h = 0.5, nx = 22, ny = 11, nz = 22;
  const layers = Math.max(1, Math.round(flameHeight(500e3, Math.sqrt((4 * 0.25) / Math.PI)) / h));
  const cells = [];
  for (let j = 0; j < layers; j += 1) cells.push(cellAt({ nx, ny, nz }, 10, j, 10));
  const sim = makeSim([nx, ny, nz], h, (i, j, k) => (i === 0 || i === nx - 1 || k === 0 || k === nz - 1 || j === ny - 1 ? 1 : 0), { wallConvection: 0, emitAbove: 1e9, leakage: [] }, {
    burner: { cells, hrr: [[0, 0], [10, 500e3], [1e6, 500e3]], radiantFraction: 0, rays: 0, fuel: PROPANE },
  });
  const start = speciesMasses(sim);
  advance(sim, 20);
  const end = speciesMasses(sim);
  const b = sim.burner;
  const burnt = b.released / b.stoich.heat;
  const gen = generated(b.stoich, burnt);
  const change = Array.from(end, (m, s) => m - start[s]);
  change[SPECIES.SOOT] += sim.stats.sootDeposited;
  return { layers, burntKg: burnt, releasedMJ: b.released / 1e6, pendingMJ: b.pending / 1e6, gen, change, products: (1 + b.stoich.o2) * burnt, sootDepositedKg: sim.stats.sootDeposited, pressureOfAmbient: sim.zones.pi[0] };
}

/** The same burner in the open (6 x 5 x 6 m of 0.25 m cells): the products found in the domain and what its outermost cells held when they were set back to ambient. */
function reactingOpen() {
  const h = 0.25, nx = 24, ny = 20, nz = 24;
  const layers = Math.max(1, Math.round(flameHeight(500e3, Math.sqrt((4 * 0.25) / Math.PI)) / h));
  const cells = [];
  for (const i of [11, 12]) for (const k of [11, 12]) for (let j = 0; j < layers; j += 1) cells.push(cellAt({ nx, ny, nz }, i, j, k));
  const sim = makeSim([nx, ny, nz], h, () => 0, { emitAbove: 1e9 }, {
    burner: { cells, hrr: [[0, 0], [10, 500e3], [1e6, 500e3]], radiantFraction: 0, rays: 0, fuel: PROPANE },
  });
  const shell = (c) => {
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    return i === 0 || k === 0 || i === nx - 1 || k === nz - 1 || j === ny - 1;
  };
  const left = new Float64Array(NS + 1);
  let before = null;
  // What the boundaries stage takes away: the outermost cells' gas before it, less the ambient air it leaves there.
  afterStage(sim, (name) => {
    if (name === "expansionEnd") before = speciesMasses(sim, shell);
    else if (name === "boundaries") {
      const after = speciesMasses(sim, shell);
      for (let s = 0; s <= NS; s += 1) left[s] += before[s] - after[s];
    }
  });
  const start = speciesMasses(sim);
  advance(sim, 20);
  const end = speciesMasses(sim);
  const b = sim.burner;
  const burnt = b.released / b.stoich.heat;
  const gen = generated(b.stoich, burnt);
  const change = Array.from(end, (m, s) => m - start[s] + left[s]);
  change[SPECIES.SOOT] += sim.stats.sootDeposited;
  return { layers, burntKg: burnt, releasedMJ: b.released / 1e6, pendingMJ: b.pending / 1e6, gen, change, left, products: (1 + b.stoich.o2) * burnt, sootLeftBySolverKg: sim.stats.sootLeft, sootLeftByHookKg: left[SPECIES.SOOT], massFloorKg: sim.stats.massFloor, courantClamped: sim.stats.courantClamped };
}

export function case7() {
  // Nothing here is only recorded: both runs are judged.
  const sealed = reactingSealed();
  const open = reactingOpen();
  // Each species' residual over what was generated of it; nitrogen and the fuel (none generated or left in the gas) over all the products.
  const residuals = (r, which) => Object.fromEntries(which.map((s) => {
    const over = r.gen[s] !== 0 ? Math.abs(r.gen[s]) : r.products;
    return [SPECIES_NAMES[s], (r.change[s] - r.gen[s]) / over];
  }));
  const all = [SPECIES.FUEL, SPECIES.O2, SPECIES.CO2, SPECIES.H2O, SPECIES.SOOT, SPECIES.CO, NS];
  const productsOnly = [SPECIES.CO2, SPECIES.H2O, SPECIES.SOOT, SPECIES.CO];
  const rs = residuals(sealed, all), ro = residuals(open, productsOnly);
  const worstS = Math.max(...Object.values(rs).map(Math.abs)), worstO = Math.max(...Object.values(ro).map(Math.abs));
  const worst = Math.max(worstS, worstO);
  const pct = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, round(100 * v, 4)]));
  const kg = (a) => Object.fromEntries(Array.from(a, (v, s) => [SPECIES_NAMES[s], round(v)]));
  return {
    id: 7,
    name: "A reacting flow: each species' balance closes",
    guide: "Mass Balance for Species in a Reacting Flow (mass_balance_reac)",
    setup: "The guide's burner (0.25 m^2, to 500 kW in 10 s, held 10 s; a propane-like fuel, its yields assumed) run twice. Sealed: in a sealed adiabatic room 10 x 10 x 5 m (0.5 m cells), where nothing flows in or out and all seven species can be closed. Open: on the ground in the open (6 x 5 x 6 m, 0.25 m cells), the products only (the solver gives no flux through the domain's sides, so oxygen and nitrogen cannot be closed there): what is in the domain plus what its outermost cells held when set back to ambient air, read between the solver's stages. Soot on surfaces is counted from the solver's tally.",
    expected: "residual 0 for each species",
    got: `largest residual ${round(100 * worstS, 3)} % sealed, ${round(100 * worstO, 3)} % open`,
    error: `${round(100 * worst, 3)} % of what is generated`,
    mark: "every residual under 1 % of what is generated (nitrogen and fuel vapour, of which none is generated, under 1 % of the products)",
    verdict: worst < MARKS.balance ? "pass" : "fail",
    details: {
      worstSealedPercent: round(100 * worstS, 4),
      worstOpenPercent: round(100 * worstO, 4),
      sealed: { layers: sealed.layers, burntKg: round(sealed.burntKg), releasedMJ: round(sealed.releasedMJ), pendingMJ: round(sealed.pendingMJ), pressureOfAmbient: round(sealed.pressureOfAmbient), generatedKg: kg(sealed.gen), foundKg: kg(sealed.change), residualPercent: pct(rs) },
      open: { layers: open.layers, burntKg: round(open.burntKg), releasedMJ: round(open.releasedMJ), pendingMJ: round(open.pendingMJ), generatedKg: kg(open.gen), foundAndLeftKg: kg(open.change), leftKg: kg(open.left), residualPercent: pct(ro), sootLeftBySolverKg: round(open.sootLeftBySolverKg), sootLeftByHookKg: round(open.sootLeftByHookKg), massFloorKg: round(open.massFloorKg), courantClamped: open.courantClamped },
    },
  };
}

// --------------------------------- case 8: a fire in a room with adiabatic walls

export function case8({ recorded = true } = {}) {
  const h = 0.5, nx = 26, ny = 14, nz = 22, Q = 1200e3, RAMP = 30, FROM = 120, TO = 180;
  const door = (j, k) => j <= 3 && k >= 9 && k <= 12;
  const vent = (i, k) => i >= 5 && i <= 6 && k >= 5 && k <= 6;
  const solidOf = (i, j, k) => {
    if (i > 21 || j > 10) return 0;
    if (j === 10) return vent(i, k) ? 0 : 1;
    if (i === 21 && door(j, k)) return 0;
    return i === 0 || i === 21 || k === 0 || k === 21 ? 1 : 0;
  };
  const layers = Math.max(1, Math.round(flameHeight(Q, Math.sqrt(4 / Math.PI)) / h));
  const cells = [];
  for (const i of [10, 11]) for (const k of [10, 11]) for (let j = 0; j < layers; j += 1) cells.push(cellAt({ nx, ny, nz }, i, j, k));
  const sim = makeSim([nx, ny, nz], h, solidOf, { wallConvection: 0, emitAbove: 1e9 }, {
    burner: { cells, hrr: [[0, 0], [RAMP, Q], [1e6, Q]], radiantFraction: 0, rays: 0, fuel: PROPANE },
  });
  const g = sim.grid;
  const A = h * h;
  const inRoom = (c) => {
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    return i >= 1 && i <= 20 && j <= 9 && k >= 1 && k <= 20;
  };
  const excess = (c) => sim.rho[c] * mixtureCp(sim.Y, c * NS) * (sim.T[c] - TA);
  const roomHeat = () => {
    let e = 0;
    for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== SOLID && inRoom(c)) e += excess(c) * sim.V;
    return e;
  };
  // The net enthalpy flow (W) out through the door's outer plane and the vent's top plane, the upwind cell's gas on each face.
  const flows = () => {
    let outDoor = 0, outVent = 0;
    for (let k = 9; k <= 12; k += 1) for (let j = 0; j <= 3; j += 1) {
      const u = sim.u[uAt(g, 22, j, k)];
      outDoor += excess(u > 0 ? cellAt(g, 21, j, k) : cellAt(g, 22, j, k)) * u * A;
    }
    for (let k = 5; k <= 6; k += 1) for (let i = 5; i <= 6; i += 1) {
      const v = sim.v[vAt(g, i, 11, k)];
      outVent += excess(v > 0 ? cellAt(g, i, 10, k) : cellAt(g, i, 11, k)) * v * A;
    }
    return { outDoor, outVent };
  };
  let sumDoor = 0, sumVent = 0, time = 0, at0 = null;
  advance(sim, TO, {
    after: (s, d) => {
      if (at0 === null && s.time >= FROM - 1e-9) at0 = { released: s.stats.released, room: roomHeat(), shell: s.stats.shellHeat, time: s.time };
      if (s.time > FROM + 1e-9) {
        const f = flows();
        sumDoor += f.outDoor * d;
        sumVent += f.outVent * d;
        time += d;
      }
    },
  });
  const span = sim.time - at0.time;
  const hrr = (sim.stats.released - at0.released) / span;
  const out = (sumDoor + sumVent) / time;
  const stored = (roomHeat() - at0.room) / span;
  const error = out / hrr - 1;
  const judgedEnd = { shell: sim.stats.shellHeat, pending: sim.burner.pending, maxT: sim.stats.maxT };
  // Recorded beside it, not judged (added after the first run, which failed with the room still warming): the same run carried on, read over 300 to 360 s.
  let lateOut = 0, lateTime = 0, late0 = null, later = null;
  if (recorded) {
  advance(sim, 360, {
    after: (s, d) => {
      if (late0 === null && s.time >= 300 - 1e-9) late0 = { released: s.stats.released, room: roomHeat(), time: s.time };
      if (s.time > 300 + 1e-9) {
        const f = flows();
        lateOut += (f.outDoor + f.outVent) * d;
        lateTime += d;
      }
    },
  });
  const lateSpan = sim.time - late0.time;
  later = { window: [300, 360], heatReleasedKW: round((sim.stats.released - late0.released) / lateSpan / 1000), outKW: round(lateOut / lateTime / 1000), storedInRoomKW: round((roomHeat() - late0.room) / lateSpan / 1000) };
  later.outOverReleased = round(later.outKW / later.heatReleasedKW);
  }
  return {
    id: 8,
    name: "A fire in a room with adiabatic walls: enthalpy out equals heat released",
    guide: "Energy Conservation, The Heat from a Fire (energy_budget_adiabatic_walls)",
    setup: "The guide's room, 10 x 10 x 5 m with a door and a vent in its ceiling (their sizes are not in the guide: a 2 x 2 m door and a 1 x 1 m vent here), 0.5 m cells, a 1200 kW fire over 1 m^2 risen over 30 s (a propane-like fuel, no radiant part), adiabatic walls, radiation off. The mean over 120 to 180 s of the net enthalpy above ambient carried out through the door and the vent, each face carrying its upwind cell's gas, against the heat released over the same time.",
    expected: round(hrr / 1000, 6),
    got: round(out / 1000, 6),
    error: `${round(100 * error, 3)} %`,
    unit: "kW",
    mark: "the mean enthalpy flow out within 5 % of the heat released",
    verdict: Math.abs(error) <= MARKS.enthalpy ? "pass" : "fail",
    details: {
      errorPercent: round(100 * error, 4),
      window: [FROM, TO],
      heatReleasedKW: round(hrr / 1000),
      outDoorKW: round(sumDoor / time / 1000),
      outVentKW: round(sumVent / time / 1000),
      // Still warming: the heat stored in the room's gas over the window, and what left the whole domain (the solver's shell tally).
      storedInRoomKW: round(stored / 1000),
      outPlusStoredOverReleased: round((out + stored) / hrr),
      leftDomainKW: round((judgedEnd.shell - at0.shell) / span / 1000),
      burnerLayers: layers,
      pendingMJ: round(judgedEnd.pending / 1e6),
      maxTemperatureK: round(judgedEnd.maxT),
      ...(later ? { laterWindowRecorded: later } : {}),
    },
  };
}

// ------------------------------------------------------ case 9: radiation

/**
 * The configuration factor from a plane element to a parallel unit square at
 * distance 1, the element opposite the point (y, z) of the square: four
 * corner rectangles (Siegel and Howell's element-to-rectangle formula).
 */
export function boxFactor(y, z) {
  const corner = (a, b) => (a / Math.sqrt(1 + a * a) * Math.atan(b / Math.sqrt(1 + a * a)) + b / Math.sqrt(1 + b * b) * Math.atan(a / Math.sqrt(1 + b * b))) / (2 * Math.PI);
  return corner(y, z) + corner(1 - y, z) + corner(y, 1 - z) + corner(1 - y, 1 - z);
}

/** The guide's table of the box's factors on the diagonal, as printed (four decimals). */
export const GUIDE_BOX_FACTORS = Object.freeze([[0.025, 0.1457], [0.075, 0.1603], [0.125, 0.1748], [0.175, 0.1888], [0.225, 0.2018], [0.275, 0.2135], [0.325, 0.2233], [0.375, 0.2311], [0.425, 0.2364], [0.475, 0.2391]]);

/** The third exponential integral, E3(t) = integral over 0 < mu <= 1 of mu exp(-t / mu). */
export function expIntegral3(t) {
  const n = 200000;
  let s = 0;
  for (let q = 0; q < n; q += 1) {
    const mu = (q + 0.5) / n;
    s += mu * Math.exp(-t / mu);
  }
  return s / n;
}

const BLACK = [{ name: "black stone", rho: 2700, c: 800, k: 2.5, eps: 1 }, { name: "bead", rho: 100, c: 785, k: 2.5, eps: 1 }, { name: "black stone", rho: 2700, c: 800, k: 2.5, eps: 1 }];

/** A cube of n gas cells a side inside walls two cells thick (the outer layer stays at ambient and casts nothing), black. */
function radiationBox(n, h, options) {
  const N = n + 4;
  return makeSim([N, N, N], h, (i, j, k) => {
    const inside = (x) => x >= 2 && x < N - 2;
    return inside(i) && inside(j) && inside(k) ? 0 : 1;
  }, { inert: BLACK, ...options });
}

/** (a) The box's configuration factors: one wall at 1273.15 K, the others at ambient; the factor read on the diagonal of the wall opposite. */
function boxFactors(rays, surfaceRayStart, steps = 600) {
  const n = 20, h = 0.05, dt = DEFAULTS.dt, TH = 1273.15;
  const sim = radiationBox(n, h, { rays, surfaceRayStart });
  const g = sim.grid, N = g.nx;
  const Ts0 = new Float32Array(sim.N).fill(TA);
  for (let k = 2; k < N - 2; k += 1) for (let j = 2; j < N - 2; j += 1) Ts0[cellAt(g, 1, j, k)] = TH;
  const got = new Float64Array(10);
  for (let s = 0; s < steps; s += 1) {
    sim.Ts.set(Ts0);
    sim.T.fill(TA);
    radiationStage(sim, dt);
    const dep = sim.work.radSolid;
    for (let m = 0; m < 10; m += 1) {
      for (const [a, b] of [[m, m], [19 - m, m], [m, 19 - m], [19 - m, 19 - m]]) {
        const c = cellAt(g, N - 2, 2 + a, 2 + b);
        got[m] += dep[c] * Math.max(solidCapacity(sim, c), 1e-6);
      }
    }
    sim.steps += 1;
  }
  const unit = SIGMA * (TH ** 4 - TA ** 4) * h * h * dt * steps * 4;
  const rows = Array.from(got, (e, m) => {
    const y = (m + 0.5) * h, exact = boxFactor(y, y);
    return { y: round(y, 4), exact: round(exact, 5), got: round(e / unit, 5), error: round(e / unit / exact - 1, 4) };
  });
  return { rays, surfaceRayStart, steps, meanAbsError: rows.reduce((a, r) => a + Math.abs(r.error), 0) / rows.length, largestAbsError: Math.max(...rows.map((r) => Math.abs(r.error))), meanError: rows.reduce((a, r) => a + r.error, 0) / rows.length, rows };
}

/** (b) A bead between walls at 20 and 500 C: a lumped solid cell at the middle of a 1 m cube of 21 cells a side, radiation only. */
function bead(rays, surfaceRayStart, settle = 800, average = 2000) {
  const n = 21, h = 1 / 21, dt = DEFAULTS.dt, T1 = 293.15, T2 = 773.15;
  const N = n + 4, mid = 2 + 10;
  const sim = makeSim([N, N, N], h, (i, j, k) => {
    const inside = (x) => x >= 2 && x < N - 2;
    if (i === mid && j === mid && k === mid) return 2;
    return inside(i) && inside(j) && inside(k) ? 0 : 1;
  }, { inert: BLACK, rays, surfaceRayStart, ambient: T1 });
  const g = sim.grid;
  const beadCell = cellAt(g, mid, mid, mid);
  // The walls' inner layer: cold where x < 0.5 m, hot where x > 0.5 m; the column the middle plane cuts emits the mean of the two.
  const TM = ((T1 ** 4 + T2 ** 4) / 2) ** 0.25;
  const Ts0 = new Float32Array(sim.N).fill(T1);
  for (let k = 1; k < N - 1; k += 1) for (let j = 1; j < N - 1; j += 1) for (let i = 1; i < N - 1; i += 1) {
    const c = cellAt(g, i, j, k);
    if (sim.kind[c] !== SOLID || c === beadCell) continue;
    Ts0[c] = i > mid ? T2 : i < mid ? T1 : TM;
  }
  let Tb = 600, sum = 0;
  for (let s = 0; s < settle + average; s += 1) {
    sim.Ts.set(Ts0);
    sim.Ts[beadCell] = Tb;
    sim.T.fill(T1);
    radiationStage(sim, dt);
    Tb = sim.Ts[beadCell];
    if (s >= settle) sum += Tb;
    sim.steps += 1;
  }
  const exact = TM - 273.15;
  return { rays, surfaceRayStart, steps: settle + average, gotC: sum / average - 273.15, exactC: exact, errorK: sum / average - 273.15 - exact };
}

/**
 * (c) A layer of hot sooty gas 1 m thick (10 cells of 0.1 m) between cold
 * black walls, 6 m square, open at its sides: the flux on the walls' middle
 * square metre against the exact flux of that finite layer at each cell's
 * centre (by quadrature), with the infinite layer's 1 - 2 E3(tau) beside it.
 */
function planeLayer(tau, rays, dt = 0.01, steps = 10) {
  const h = 0.1, W = 60, L = 10, T = 1273.15, kappa = tau / (L * h);
  const sim = makeSim([W, L + 2, W], h, (i, j) => (j === 0 || j === L + 1 ? 1 : 0), { inert: BLACK, rays });
  const g = sim.grid;
  const T0 = new Float32Array(sim.N).fill(TA);
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === SOLID) continue;
    T0[c] = T;
    sim.Y[c * NS + SPECIES.SOOT] = kappa / sim.P.sootAbsorption;
    sim.T[c] = T;
    sim.rho[c] = gasDensity(T, sim.Y, c * NS);
  }
  let got = 0, radiated = 0;
  const lo = 25, hi = 34;
  for (let s = 0; s < steps; s += 1) {
    sim.Ts.fill(TA);
    sim.T.set(T0);
    const before = sim.stats.radiated;
    radiationStage(sim, dt);
    radiated += sim.stats.radiated - before;
    const dep = sim.work.radSolid;
    for (let k = lo; k <= hi; k += 1) for (let i = lo; i <= hi; i += 1) for (const j of [0, L + 1]) {
      const c = cellAt(g, i, j, k);
      got += dep[c] * Math.max(solidCapacity(sim, c), 1e-6);
    }
    sim.steps += 1;
  }
  const cellsRead = 2 * (hi - lo + 1) ** 2;
  const fraction = got / (SIGMA * (T ** 4 - TA ** 4) * h * h * dt * steps * cellsRead);
  // The exact flux fraction of the finite layer at a point of a wall: (1 / pi) integral over the hemisphere of (1 - exp(-kappa s)) cos(theta), s the path in the layer.
  const exactAt = (x0, z0) => {
    const nMu = 300, nPhi = 360, width = W * h, depth = L * h;
    let sum = 0;
    for (let a = 0; a < nMu; a += 1) {
      const mu = (a + 0.5) / nMu, sin = Math.sqrt(1 - mu * mu);
      for (let b = 0; b < nPhi; b += 1) {
        const phi = ((b + 0.5) / nPhi) * 2 * Math.PI;
        const dx = sin * Math.cos(phi), dz = sin * Math.sin(phi);
        let path = depth / mu;
        if (dx > 0) path = Math.min(path, (width - x0) / dx);
        else if (dx < 0) path = Math.min(path, x0 / -dx);
        if (dz > 0) path = Math.min(path, (width - z0) / dz);
        else if (dz < 0) path = Math.min(path, z0 / -dz);
        sum += (1 - Math.exp(-kappa * path)) * mu;
      }
    }
    return (sum / (nMu * nPhi)) * 2;
  };
  // The middle square's quarter (the rest by symmetry).
  let exact = 0;
  for (let k = lo; k <= 29; k += 1) for (let i = lo; i <= 29; i += 1) exact += exactAt((i + 0.5) * h, (k + 0.5) * h);
  exact /= 25;
  // Whether the stage's cap (half a cell's heat above ambient a step) held any emission back.
  const uncapped = 4 * kappa * SIGMA * (T ** 4 - TA ** 4) * sim.V * dt * steps * (W * W * L);
  return { tau, rays, dt, steps, got: fraction, exactFinite: exact, exactInfinite: 1 - 2 * expIntegral3(tau), error: fraction / exact - 1, emittedOverUncapped: radiated / uncapped };
}

export function case9({ recorded = true } = {}) {
  // The expected answers, checked against the guide's text before any ray is cast.
  const tableGap = Math.max(...GUIDE_BOX_FACTORS.map(([y, f]) => Math.abs(boxFactor(y, y) - f)));
  const beadExact = ((293.15 ** 4 + 773.15 ** 4) / 2) ** 0.25 - 273.15;
  const rayCounts = [2, 8, 32, 128];
  const box = rayCounts.map((r) => boxFactors(r, 0));
  const boxOnFaces = recorded ? boxFactors(8, 1) : null;
  const bead8 = bead(8, 0);
  const beadOnFaces = recorded ? bead(8, 1) : null;
  const taus = [0.01, 0.1, 0.5, 1, 10];
  const layerRays = [2, 8, 32];
  const layers = layerRays.map((r) => taus.map((t) => planeLayer(t, r)));
  const layerAtRunStep = recorded ? planeLayer(10, 8, DEFAULTS.dt) : null;
  const at8 = { box: box[1].meanAbsError, bead: bead8.errorK, layer: Math.max(...layers[1].map((r) => Math.abs(r.error))) };
  const layerErr = layers.map((rows) => Math.max(...rows.map((r) => Math.abs(r.error))));
  const falls = { box: box[box.length - 1].meanAbsError < box[0].meanAbsError, layer: layerErr[layerErr.length - 1] < layerErr[0] };
  const ok = { box: at8.box <= MARKS.radiation, bead: Math.abs(at8.bead) <= MARKS.beadK, layer: at8.layer <= MARKS.radiation, falls: falls.box && falls.layer };
  const short = (r) => ({ rays: r.rays, surfaceRayStart: r.surfaceRayStart, meanAbsErrorPercent: round(100 * r.meanAbsError, 4), largestAbsErrorPercent: round(100 * r.largestAbsError, 4), meanErrorPercent: round(100 * r.meanError, 4) });
  return {
    id: 9,
    name: "Radiation: the box's configuration factors, a bead, a plane layer",
    guide: "Radiation inside a Box (radiation_box); Radiation and Thermocouples (TC_view_factor); Radiation from a Layer of Hot Gas (radiation_plane_layer)",
    setup: "The radiation stage alone, every temperature set back after each step, black surfaces, the solver's default rays (8 a cell and step, cast from the cell's centre: surfaceRayStart 0). Box: the guide's 1 m cube of 20 cells a side, one wall at 1273.15 K, the factor on the opposite wall's diagonal from 600 steps of 0.1 s. Bead: no thermocouple model, so a lumped solid cell at the middle of a 1 m cube of 21 cells a side, half its walls at 20 C and half at 500 C, its mean temperature over 2000 steps (at 8 rays only: the runs at 2 and 32 rays, recorded in the first run as 371.97 and 371.46 C, were dropped for their cost). Layer: no gas radiation without soot and no infinite layer, so sooty gas at 1273.15 K, 1 m thick and 6 m square between walls at ambient, optical depths 0.01, 0.1, 0.5, 1 and 10 (the guide's table is not in its text), against the exact flux of that finite layer; steps of 0.01 s so the stage's cap on emission does not act.",
    expected: `factors ${GUIDE_BOX_FACTORS[0][1]} to ${GUIDE_BOX_FACTORS[9][1]}; bead ${round(beadExact, 4)} C; layer (1 - 2 E3(tau)) sigma T^4`,
    got: `factors' mean error ${round(100 * at8.box, 3)} %; bead ${round(bead8.gotC, 4)} C; layer's largest error ${round(100 * at8.layer, 3)} %`,
    error: `box ${round(100 * at8.box, 3)} %, bead ${round(at8.bead, 3)} K, layer ${round(100 * at8.layer, 3)} %`,
    mark: "at 8 rays: the factors' mean absolute error within 5 %, the bead within 5 K, the layer's flux within 5 % at every optical depth; and the box's and the layer's errors smaller at the most rays than at the fewest",
    verdict: ok.box && ok.bead && ok.layer && ok.falls ? "pass" : "fail",
    details: {
      parts: ok,
      at8Rays: { boxMeanAbsErrorPercent: round(100 * at8.box, 4), beadErrorK: round(at8.bead, 4), layerLargestErrorPercent: round(100 * at8.layer, 4) },
      guideTableLargestGap: round(tableGap, 3),
      box: box.map(short),
      boxRowsAt8Rays: box[1].rows,
      ...(boxOnFaces ? { boxRaysFromFacesRecorded: { ...short(boxOnFaces), rows: boxOnFaces.rows } } : {}),
      bead: mapRound(bead8),
      ...(beadOnFaces ? { beadRaysFromFacesRecorded: mapRound(beadOnFaces) } : {}),
      layer: layers.map((rows, q) => ({ rays: layerRays[q], largestAbsErrorPercent: round(100 * layerErr[q], 4), rows: rows.map(mapRound) })),
      ...(layerAtRunStep ? { layerOpticalDepth10AtTheRunsStepRecorded: mapRound(layerAtRunStep) } : {}),
    },
  };
}

// --------------------------------------------- case 10: an insulated steel plate

export function case10() {
  const h = 0.2, dt = DEFAULTS.dt, hours = 10;
  const insulation = { thickness: 0.02, k: 0.2, rho: 200, c: 1000 };
  const steel = { thickness: 0.01, k: 50, rho: 7500, c: 500 };
  const layers = [insulation, steel, insulation];
  const material = { name: "insulated steel", rho: 2000, c: 800, k: 1, eps: 0.9, layers };
  // A wall one cell thick across the grid, gas on each side: hot at the low side, cold at the high.
  const sim = makeSim([3, 3, 3], h, (i) => (i === 1 ? 1 : 0), { inert: [material, material, material], emitAbove: 1e9, wallConvection: 10 }); // the case's h, 10 W/(m2 K) (its 1/10 terms), named since the default is FDS's natural convection (2026-12-06)
  const g = sim.grid, W = sim.wall;
  const TH = 480 + 273.15, TC = 20 + 273.15, hc = sim.P.wallConvection;
  const hold = () => {
    for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== SOLID) sim.T[c] = c % 3 === 0 ? TH : TC;
  };
  const steps = Math.round((hours * 3600) / dt);
  for (let s = 0; s < steps; s += 1) {
    hold();
    walls(sim, dt);
  }
  const w = W.index[cellAt(g, 1, 1, 1)];
  const nodes = Array.from(W.T.subarray(w * W.n, (w + 1) * W.n));
  // The heat the wall's cold end gave its gas and its hot end took in the last step (W/m^2): direction 0 is up the axis (the high end), 1 down it.
  const A = h * h;
  const fluxCold = W.Q[w * 6] / (A * dt), fluxHot = -W.Q[w * 6 + 1] / (A * dt);
  const stack = wallStack(layers, W.n, sim.P.wallStretch);
  const resistance = 1 / hc + 0.02 / 0.2 + 0.01 / 50 + 0.02 / 0.2 + 1 / hc;
  const q = (TH - TC) / resistance;
  // The exact steady profile, in C, at depth x from the hot face.
  const exactAt = (x) => {
    let T = 480 - q / hc, at = 0;
    for (const l of layers) {
      const d = Math.min(Math.max(x - at, 0), l.thickness);
      T -= (q * d) / l.k;
      at += l.thickness;
    }
    return T;
  };
  // Node 0 is the wall's low end (the hot side here); a wall in the grid's lower half holds its stack reversed, which this plate, alike from both sides, does not show.
  const rows = nodes.map((T, n) => ({ depthM: round(stack.x[n], 5), exactC: round(exactAt(stack.x[n]), 6), gotC: round(T - 273.15, 6) }));
  const surfaces = [0, 0.02, 0.03, 0.05].map((x) => {
    const n = rows.reduce((best, r, q2) => (Math.abs(r.depthM - x) < Math.abs(rows[best].depthM - x) ? q2 : best), 0);
    return { depthM: x, exactC: rows[n].exactC, gotC: rows[n].gotC, error: rows[n].gotC / rows[n].exactC - 1 };
  });
  const worstT = Math.max(...rows.map((r) => Math.abs(r.gotC / r.exactC - 1)));
  const fluxError = Math.max(Math.abs(fluxCold / q - 1), Math.abs(fluxHot / q - 1));
  return {
    id: 10,
    name: "A steady insulated steel plate",
    guide: "Heat Conduction through Insulated Steel (insulated_steel_plate)",
    setup: "The solver's one-dimensional wall (its walls stage alone, 20 nodes by default, heat transfer coefficient 10 W/(m^2 K) named here since the default is FDS's natural convection): 2 cm of insulation, 1 cm of steel and 2 cm of insulation with the guide's properties, the gas held at 480 C on one side and 20 C on the other, for 10 h of 0.1 s steps.",
    expected: `${round(q, 6)} W/m^2; surfaces ${surfaces.map((s) => round(s.exactC, 5)).join(", ")} C`,
    got: `${round(fluxCold, 6)} W/m^2 out, ${round(fluxHot, 6)} in; surfaces ${surfaces.map((s) => round(s.gotC, 5)).join(", ")} C`,
    error: `flux ${round(100 * fluxError, 3)} %, temperatures ${round(100 * worstT, 3)} %`,
    mark: "the flux at both faces and every node's temperature (in C) within 1 %",
    verdict: fluxError <= MARKS.plate && worstT <= MARKS.plate ? "pass" : "fail",
    details: { fluxErrorPercent: round(100 * fluxError, 4), temperatureErrorPercent: round(100 * worstT, 4), exactFluxWm2: round(q, 8), fluxOutWm2: round(fluxCold, 8), fluxInWm2: round(fluxHot, 8), nodes: W.n, surfaces: surfaces.map(mapRound), profile: rows },
  };
}

export const CASES = [case1, case2, case3, case4, case5, case6, case7, case8, case9, case10];
