/**
 * What plan 13.18 (item 6, attempt 4: FDS's extinction model 1) reports and
 * does not judge, on the CPU:
 *
 *   box   the attempt's case (flamescapes.extinction.test.mjs: a 20 kW
 *         methane burner over every open cell of a sealed box whose walls
 *         cool it, no leakage, no radiation, steps of 0.1 s; the stop the
 *         first step whose flame rate is below 1 % of 20 kW, within 3000 s)
 *         on 0.25 m cells as the test has it, and on 0.20 and 0.34 m cells:
 *         the same open box, 2.0 x 1.75 x 2.0 m, to the nearest whole cells
 *         (10 x 9 x 10 open cells on 0.20 m, 6 x 5 x 6 on 0.34 m). Its
 *         (a), (b) and (c) as the test reads them.
 *   pool  the class B scene of "every fire class burns" (flamescapes.test.mjs),
 *         its run as runScene makes it (stepped here, so the stage before the
 *         gas reaction can be read; its heat released is checked against
 *         runScene's own): the heat released by 10 s with extinction on and
 *         off, and the largest fuel vapour mass fraction of a cell the
 *         criterion puts out, read at the start of each step's chemistry.
 *   room  the burner's sealed-room test (flamescapes.burner.test.mjs, "a
 *         burner's fuel burns only with oxygen"), its setup as there: the
 *         heat released over the heat its table asks by 150 s, with
 *         extinction on and off, with the default leaks and with none.
 *
 *   node tools/calibration/extinction-report.mjs [--parts box,pool,room] [--json out.json]
 */
import path from "node:path";
import { writeFileSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";

const core = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../topologicpy-web-frontend/src/core");
const imp = (f) => import(pathToFileURL(path.join(core, f)).href);
const V = await imp("voxelize.js");
const F = await imp("flamescapes.js");
const R = await imp("flamescapesRun.js");
const FC = await imp("fireClasses.js");
const { NS, SPECIES, MOLAR } = F;

const args = process.argv.slice(2);
const flag = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const PARTS = flag("--parts", "box,pool,room").split(",");
const JSON_OUT = flag("--json", null);
const report = {};

const TA = F.DEFAULTS.ambient;
const FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
// Methane's values in FDS's data.f90, and FDS's free-burn temperature (K): the test's reference.
const METHANE_FDS = { x: 0.139, t: 1507 };
const T_FB = 600 + 273.15;
const yOI = (x) => (x * 0.032) / (x * 0.032 + (1 - x) * 0.028);
const limit = ({ x, t }, T) => (T < T_FB ? (yOI(x) * (t + 273.15 - T)) / (t + 273.15 - TA) : 0);

function oxygenByVolume(Y, o) {
  let n = 0, rest = 1;
  for (let q = 0; q < NS; q += 1) {
    n += Y[o + q] / MOLAR[q];
    rest -= Y[o + q];
  }
  n += Math.max(0, rest) / 0.028;
  return Y[o + SPECIES.O2] / MOLAR[SPECIES.O2] / n;
}

function box(x0, y0, z0, x1, y1, z1, material = V.MATERIAL.STONE) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material };
}

// ---- box: the attempt's case on three cell sizes
if (PARTS.includes("box")) {
  report.box = [];
  const Q = 20e3;
  for (const [h, open] of [[0.25, [8, 7, 8]], [0.2, [10, 9, 10]], [0.34, [6, 5, 6]]]) {
    const [nx, ny, nz] = open.map((n) => n + 2);
    const run = (extinction) => {
      const N = nx * ny * nz;
      const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
      const fraction = new Float32Array(N * V.MATERIALS);
      const solid = new Uint8Array(N);
      const cells = [];
      for (let c = 0; c < N; c += 1) {
        const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
        if (i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1) {
          solid[c] = 1;
          fraction[c * V.MATERIALS] = 1;
        } else cells.push(c);
      }
      const scene = { grid, fraction, solid, contents: { cells: [], masses: [] }, burner: { cells, hrr: [[0, Q], [1e6, Q]], radiantFraction: 0, rays: 0, fuel: F.METHANE } };
      const sim = F.createSolver(scene, { contentsFuel: FUEL, ignitionFuel: FUEL, seed: 1, emitAbove: 1e9, leakage: [], extinction });
      const b = sim.burner;
      const threshold = (c) => {
        const y = limit(METHANE_FDS, sim.T[c]);
        return y > 0 ? (oxygenByVolume(sim.Y, c * NS) * y) / sim.Y[c * NS + SPECIES.O2] : 0;
      };
      let stopped = null, lastBurning = [];
      while (sim.time < 3000 - 1e-9 && !stopped) {
        const copy = { ...sim, Y: sim.Y.slice(), rho: sim.rho.slice(), T: sim.T.slice(), stats: { ...sim.stats }, zones: sim.zones && { ...sim.zones, source: sim.zones.source.slice() }, burner: { ...b } };
        F.burnerStep(copy, 0.1);
        const burning = cells.filter((c) => copy.Y[c * NS + SPECIES.O2] < sim.Y[c * NS + SPECIES.O2]);
        F.step(sim, 0.1);
        if (b.flameRate < 0.01 * Q) stopped = { time: sim.time, released: sim.stats.released };
        else lastBurning = burning;
      }
      let m = 0, x = 0, xStar = 0, Tm = 0;
      for (const c of cells) {
        const w = sim.rho[c] * sim.V;
        m += w;
        x += w * oxygenByVolume(sim.Y, c * NS);
        xStar += w * threshold(c);
        Tm += w * sim.T[c];
      }
      const worst = lastBurning.reduce((a, c) => Math.max(a, Math.abs(oxygenByVolume(sim.Y, c * NS) - threshold(c))), 0);
      return { stopped, x: x / m, xStar: xStar / m, T: Tm / m, burned: lastBurning.length, worst };
    };
    const on = run(1), off = run(0);
    const row = { h, open, on, off };
    report.box.push(row);
    console.log(`box on ${h} m cells (${open.join(" x ")} open, ${open.map((n) => (n * h).toFixed(2)).join(" x ")} m): with extinction stopped at ${on.stopped?.time.toFixed(1)} s after ${(on.stopped?.released / 1e6).toFixed(4)} MJ, box ${on.T.toFixed(0)} K; (a) ${(100 * on.x).toFixed(3)} % against ${(100 * on.xStar).toFixed(3)} % (${(100 * (on.x - on.xStar)).toFixed(3)} %); (b) ${on.burned} cells, worst ${(100 * on.worst).toFixed(3)} %; (c) without, stopped at ${off.stopped?.time.toFixed(1)} s after ${(off.stopped?.released / 1e6).toFixed(4)} MJ`);
  }
}

// The 5 x 4 x 2.7 m room with a door (flamescapes.test.mjs room()).
const t = 0.2, W = 5, D = 4, H = 2.7;
const room = () => ({
  walls: [box(-t, 0, -t, W + t, H, 0), box(-t, 0, D, W + t, H, D + t), box(-t, 0, 0, 0, H, D), box(W, 0, 0, W + t, H, 1.5), box(W, 0, 2.4, W + t, H, D), box(W, 2.0, 1.5, W + t, H, 2.4)],
  floors: [box(-t, -t, -t, W + t, 0, D + t)],
  roofs: [box(-t, H, -t, W + t, H + t, D + t)],
  stairs: [],
  obstacles: [],
});

// ---- pool: class B over 10 s, extinction on and off
if (PARTS.includes("pool")) {
  report.pool = [];
  const { contentsFuel, ignitionFuel, item } = FC.fuelsFor("B");
  const make = () => R.buildScene(room(), { fire: [2.5, 0.75, 2], maxCells: 20000, minCell: 0.3, maxCell: 0.3, contentsFuel, ignitionFuel, item });
  for (const extinction of [1, 0]) {
    const viaRun = R.runScene(make(), { nodes: Float32Array.from([2.5, 0.75, 2]), horizon: 10, frameSeconds: 5, particles: 0, solverOptions: { extinction } });
    // runScene's steps (its frames' substeps), with the state read just before each step's chemistry.
    const scene = make();
    const sim = F.createSolver(scene, { contentsFuel: scene.fuels.contentsFuel, ignitionFuel: scene.fuels.ignitionFuel, embers: false, dt: F.DEFAULTS.dt, seed: 1, extinction });
    let largest = 0, outSteps = 0, cellsOut = 0;
    const seen = new Set();
    sim.profile = new Proxy({}, {
      get(target, name) {
        if (name === "ducts" && sim.P.extinction > 0) {
          let any = false;
          for (let c = 0; c < sim.N; c += 1) {
            if (sim.kind[c] === F.SOLID) continue;
            const yF = sim.Y[c * NS + SPECIES.FUEL], yO = sim.Y[c * NS + SPECIES.O2];
            if (yF > 1e-7 && yO > 1e-6 && !F.flameSustained(sim, c, sim.stoich[sim.fuelVapourKind?.[c] ?? 0])) {
              largest = Math.max(largest, yF);
              seen.add(c);
              any = true;
            }
          }
          if (any) outSteps += 1;
        }
        return target[name];
      },
    });
    let speed = 0;
    for (let k = 0; k < 2; k += 1) {
      const end = (k + 1) * 5;
      const substeps = F.substepsFor(sim.P, sim.grid.h, speed, F.DEFAULTS.dt);
      while (sim.time < end - 1e-9) F.step(sim, Math.min(F.DEFAULTS.dt / substeps, end - sim.time));
      speed = F.healthReadings(sim, sim.grid, sim.P, sim.V).maxSpeed;
    }
    cellsOut = seen.size;
    const row = { extinction, released: viaRun.stats.released, releasedStepped: sim.stats.released, largestVapourOut: largest, cellsOut, stepsWithOut: outSteps };
    report.pool.push(row);
    console.log(`pool (class B), extinction ${extinction ? "on" : "off"}: released by 10 s ${(viaRun.stats.released / 1e3).toFixed(1)} kJ (runScene; stepped here ${(sim.stats.released / 1e3).toFixed(1)} kJ)${extinction ? `; ${cellsOut} cells put out in ${outSteps} steps, the largest vapour share of one ${largest.toFixed(4)} by mass` : ""}`);
  }
}

// ---- room: the burner's sealed-room test, four ways
if (PARTS.includes("room")) {
  report.room = [];
  const h = 0.25, Wr = 2, Dr = 1.5, Hr = 1.5, burnerAt = [1, 0.75], layers = 2;
  const meshes = [box(-h, -h, -h, Wr + h, 0, Dr + h), box(-h, Hr, -h, Wr + h, Hr + h, Dr + h), box(-h, 0, -h, Wr + h, Hr, 0), box(-h, 0, Dr, Wr + h, Hr, Dr + h), box(-h, 0, 0, 0, Hr, Dr), box(Wr, 0, 0, Wr + h, Hr, Dr)];
  const hrr = [[0, 0], [5, 200e3], [150, 200e3]];
  const scene = () => {
    const grid = V.gridFor(meshes, { upAxis: "y", cell: h, margin: 2, headroom: 0, maxCells: 1e6 });
    const fraction = V.volumeFractions(grid, meshes, { rays: V.raysFor(grid) });
    const solid = V.occupancy(grid, fraction);
    const at = (a, b, c) => Math.floor((a - grid.origin[0]) / h) + grid.nx * (Math.floor((b - grid.origin[1]) / h) + grid.ny * Math.floor((c - grid.origin[2]) / h));
    const cells = [];
    for (const dx of [-h / 2, h / 2]) for (const dz of [-h / 2, h / 2]) for (let l = 0; l < layers; l += 1) cells.push(at(burnerAt[0] + dx, (l + 0.5) * h, burnerAt[1] + dz));
    return { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner: { cells, hrr, radiantFraction: 0.2, fuel: undefined } };
  };
  for (const [leaks, leakage] of [["default leaks", undefined], ["no leaks", []]]) {
    for (const extinction of [1, 0]) {
      const options = { contentsFuel: FUEL, ignitionFuel: FUEL, extinction };
      if (leakage) options.leakage = leakage;
      const sim = F.createSolver(scene(), options);
      let o2 = 0;
      for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== 2) o2 += sim.rho[c] * sim.V * sim.Y[c * NS + SPECIES.O2];
      let hottest = 0;
      while (sim.time < 150 - 1e-9) {
        F.step(sim, 0.05);
        for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== 2 && sim.T[c] > hottest) hottest = sim.T[c];
      }
      const asked = F.burnerEnergy(sim.burner, 150);
      const row = { leaks, extinction, released: sim.burner.released, asked, share: sim.burner.released / asked, oxygenHeat: o2 * F.HEAT_PER_O2, ofOxygen: sim.burner.released / (o2 * F.HEAT_PER_O2), closes: Math.abs(sim.burner.released + sim.burner.pending - asked) / asked, hottest, leakMass: sim.stats.leakMass ?? null };
      report.room.push(row);
      console.log(`room (test 2), ${leaks}, extinction ${extinction ? "on" : "off"}: released ${(row.released / 1e6).toFixed(3)} MJ of ${(asked / 1e6).toFixed(3)} MJ asked, share ${row.share.toFixed(4)} (test: below 0.8); ${row.ofOxygen.toFixed(4)} of the room's oxygen at the start (test: at most 1.001); hottest gas ${hottest.toFixed(0)} K (test: below 2300); released + pending off the table by ${row.closes.toExponential(2)}`);
    }
  }
}

if (JSON_OUT) writeFileSync(JSON_OUT, JSON.stringify({ generated: new Date().toISOString(), tool: "tools/calibration/extinction-report.mjs", ...report }, null, 1));
