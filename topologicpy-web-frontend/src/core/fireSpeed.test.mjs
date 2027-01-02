/**
 * The faster stages of the CPU fire solver and of its voxeliser give the same
 * numbers as the general code, bit for bit: node --test src/core/fireSpeed.test.mjs
 *
 * The general transport and projection still run whenever the scene has a
 * smoke fan, so a fan that never starts is the same fire on the other code.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { NS, STAGES, createSolver, step } from "./flamescapes.js";
import { buildScene } from "./flamescapesRun.js";
import { designFireFor, fuelsFor } from "./fireClasses.js";
import { MATERIALS, gridFor, volumeFractions } from "./voxelize.js";

const box = (x0, y0, z0, x1, y1, z1, material = 0) => ({
  positions: Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1]),
  indices: Uint32Array.from([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3]),
  material,
});
/** Two rooms 3 x 3 x 2.5 m with a doorway between them and, unless closed, one out of the first. */
const rooms = (open) => ({
  floors: [box(-0.2, -0.2, -0.2, 6.3, 0, 3.2)],
  roofs: [box(-0.2, 2.5, -0.2, 6.3, 2.7, 3.2)],
  walls: [
    box(-0.2, 0, -0.2, 6.3, 2.5, 0), box(-0.2, 0, 0, 0, 2.5, 3), box(6.1, 0, 0, 6.3, 2.5, 3), box(3, 0, 0, 3.1, 2.5, 1), box(3, 0, 2, 3.1, 2.5, 3), box(3, 2, 1, 3.1, 2.5, 2),
    ...(open ? [box(-0.2, 0, 3, 1, 2.5, 3.2), box(1, 2, 3, 2, 2.5, 3.2), box(2, 0, 3, 6.3, 2.5, 3.2)] : [box(-0.2, 0, 3, 6.3, 2.5, 3.2)]),
  ],
});
const FIELDS = ["T", "Ts", "Y", "rho", "u", "v", "w", "p", "fuelMass", "moisture", "kind", "burning", "sootDeposit"];

/** The same fire with and without a fan that never starts: [the general code, the faster code]. */
function pair({ fireClass = "A", fireLoad = 780e6, open = true, solver = {} } = {}) {
  const { contentsFuel, ignitionFuel, item } = fuelsFor(fireClass);
  return [true, false].map((fan) => {
    const scene = buildScene(rooms(open), {
      fire: [1.5, 0.75, 1.5], maxCells: 2400, maxCell: 0.6, contentsFuel, ignitionFuel, item, fireLoad, designFire: solver.design ?? null,
      ...(fan ? { smokeExhaust: { fans: [{ id: 1, position: [4.6, 2.3, 1.5], flow: 0.2, start: 1e9 }] } } : {}),
    });
    const sim = createSolver(scene, { contentsFuel, ignitionFuel, seed: 1, burnerVapour: 1, ...solver.options });
    assert.equal(Boolean(sim.fans), fan);
    return sim;
  });
}
function same(a, b, when) {
  for (const f of FIELDS) {
    let differ = 0;
    for (let q = 0; q < a[f].length; q += 1) if (!Object.is(a[f][q], b[f][q])) differ += 1;
    assert.equal(differ, 0, `${f} differs in ${differ} values ${when}`);
  }
  for (const key of ["released", "sootReleased", "sootDeposited", "sootLeft", "massFloor", "courantClamped", "sweeps", "maxT", "shellHeat"]) assert.ok(Object.is(a.stats[key], b.stats[key]), `${key} ${when}`);
}

const FIRES = {
  "a design fire over the rooms' contents": { solver: { design: designFireFor("A", "class") } },
  "contents that burn out": { fireLoad: 2e6 },
  "closed rooms": { open: false },
  "no slowing in the contents": { solver: { options: { porousVelocity: 1 } } },
  "a battery": { fireClass: "L" },
};
for (const [name, options] of Object.entries(FIRES)) {
  test(`the faster stages give the general code's fire: ${name}`, () => {
    const [a, b] = pair(options);
    for (let s = 1; s <= 150; s += 1) {
      step(a, 0.1);
      step(b, 0.1);
      if (s % 50 === 0) same(a, b, `after ${s} steps`);
    }
    if (name === "contents that burn out") assert.ok(b.kindVersion > 0, "no cell burnt out");
  });
}

test("the same where gas leaves cells faster than the grid holds it, and where a value is no number", () => {
  const [a, b] = pair();
  // A made-up flow far past a cell a step, over uneven gas: cells empty (the mass floor) and faces clamp.
  let seed = 7;
  const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
  for (const f of ["u", "v", "w"]) for (let q = 0; q < a[f].length; q += 1) a[f][q] = b[f][q] = random() < 0.2 ? 0 : 14 * (random() - 0.5);
  // The fan's own faces stay still, as it never starts.
  for (const { axis, faceIdx } of a.fans.list) faceIdx.forEach((f, q) => (a["uvw"[axis[q]]][f] = b["uvw"[axis[q]]][f] = 0));
  for (let c = 0; c < a.N; c += 1) {
    a.T[c] = b.T[c] = 293 + 900 * random() ** 3;
    for (let q = 0; q < NS; q += 1) a.Y[c * NS + q] = b.Y[c * NS + q] = random() < 0.3 ? 0 : random() / 8;
  }
  const stage = (name) => STAGES.find(([n]) => n === name)[1];
  for (const steps of [0, 1]) {
    a.steps = b.steps = steps;
    for (const name of ["advect", "project"]) for (const sim of [a, b]) stage(name)(sim, 0.1);
    same(a, b, `after transport ${steps}`);
  }
  assert.ok(b.stats.massFloor > 0 && b.stats.courantClamped > 0);
  const c = a.kind.indexOf(0, Math.floor(a.N / 2));
  a.Y[c * NS] = b.Y[c * NS] = NaN;
  for (const sim of [a, b]) stage("advect")(sim, 0.1);
  same(a, b, "with a value that is no number");
  assert.ok(b.Y.some((y) => Number.isNaN(y)));
});

/** The volume fractions with each ray's crossings in lists of their own, as they were found before. */
function plainFractions(grid, meshes, rays) {
  const { nx, ny, nz, h, origin: o } = grid;
  const out = new Float32Array(grid.cells * MATERIALS);
  const at = (q, d) => o[d] + (Math.floor(q / rays) + ((q % rays) + 0.5) / rays + 0.0137 / rays) * h;
  for (const { positions: P, indices: ix, material } of meshes) {
    const hits = new Map();
    for (let t = 0; t < ix.length; t += 3) {
      const [ax, ay, az] = P.subarray(ix[t] * 3), [bx, by, bz] = P.subarray(ix[t + 1] * 3), [cx, cy, cz] = P.subarray(ix[t + 2] * 3);
      const det = (bx - ax) * (cz - az) - (cx - ax) * (bz - az);
      if (!(Math.abs(det) > 1e-12)) continue;
      for (let I = 0; I < nx * rays; I += 1) {
        for (let K = 0; K < nz * rays; K += 1) {
          const u = ((at(I, 0) - ax) * (cz - az) - (cx - ax) * (at(K, 2) - az)) / det, v = ((bx - ax) * (at(K, 2) - az) - (at(I, 0) - ax) * (bz - az)) / det;
          if (u < 0 || v < 0 || u + v > 1) continue;
          const key = I + nx * rays * K;
          if (!hits.has(key)) hits.set(key, []);
          hits.get(key).push([ay + u * (by - ay) + v * (cy - ay), Math.sign(det)]);
        }
      }
    }
    for (const [key, list] of hits) {
      list.sort((p, q) => p[0] - q[0]);
      const one = list.filter(([y, s], q) => !q || !(y - list[q - 1][0] <= 1e-6 && list[q - 1][1] === s));
      const ys = [];
      if (one.reduce((a, [, s]) => a + s, 0) === 0) {
        let run = 0;
        for (const [y, s] of one) {
          if (run === 0 || run + s === 0) ys.push(y);
          run += s;
        }
      } else for (const [y] of list) if (!ys.length || y - ys.at(-1) > 1e-6) ys.push(y);
      const i = Math.floor((key % (nx * rays)) / rays), k = Math.floor(Math.floor(key / (nx * rays)) / rays);
      for (let q = 0; q + 1 < ys.length; q += 2) {
        const y0 = (ys[q] - o[1]) / h, y1 = (ys[q + 1] - o[1]) / h;
        for (let j = Math.max(0, Math.floor(y0)); j <= Math.min(ny - 1, Math.floor(y1)); j += 1) {
          const overlap = Math.min(y1, j + 1) - Math.max(y0, j);
          if (overlap > 0) out[(i + nx * (j + ny * k)) * MATERIALS + material] += overlap * h * (1 / (rays * rays * h));
        }
      }
    }
  }
  for (let c = 0; c < grid.cells; c += 1) {
    const total = [0, 1, 2, 3, 4].reduce((a, m) => a + out[c * MATERIALS + m], 0);
    if (total > 1) for (let m = 0; m < MATERIALS; m += 1) out[c * MATERIALS + m] /= total;
  }
  return out;
}

test("the voxeliser fills the same cells, stacked, overlapping, open and turned solids among them", () => {
  assert.equal(MATERIALS, 5);
  const r = rooms(true);
  const joined = (...m) => ({ positions: Float32Array.from(m.flatMap((b) => [...b.positions])), indices: Uint32Array.from(m.flatMap((b, q) => [...b.indices].map((v) => v + 8 * q))), material: 2 });
  const open = box(1, 0.4, 0.5, 2.3, 1.1, 1.9, 3);
  open.indices = open.indices.slice(0, 30);  // a side and an end short: its signs do not close
  const lid = box(4, 0.8, 0.5, 5.2, 0.9, 1.9, 4);
  lid.indices = lid.indices.filter((_, q) => Math.floor(q / 3) !== 7);  // one of the top's two triangles missing
  const wrong = box(3.4, 0.2, 2.2, 5.6, 0.7, 2.8, 1);
  wrong.indices = wrong.indices.map((_, q, all) => all[q - (q % 3) + ((3 - (q % 3)) % 3)]);  // wound the other way
  const a = 0.4, turned = box(-0.6, 0, -0.1, 0.6, 1.7, 0.1, 1);
  turned.positions = turned.positions.map((_, q, p) => [4.6 + p[q] * Math.cos(a) - p[q + 2] * Math.sin(a), p[q], 1.4 + p[q - 2] * Math.sin(a) + p[q] * Math.cos(a)][q % 3]);
  const meshes = [...r.floors, ...r.roofs, ...r.walls, joined(box(0.4, 0, 0.4, 1.4, 0.5, 1.4), box(0.4, 0.5, 0.4, 1.4, 1.2, 1.4)), joined(box(2, 0, 2, 2.8, 1, 2.8), box(2.2, 0.6, 2.1, 2.7, 1.6, 2.6)), open, lid, wrong, turned];
  for (const [cell, rays] of [[0.31, 2], [0.4, 5]]) {
    const grid = gridFor(meshes, { cell, maxCells: 1e5 });
    const was = plainFractions(grid, meshes, rays), now = volumeFractions(grid, meshes, { rays });
    let differ = 0, held = 0;
    for (let q = 0; q < was.length; q += 1) {
      if (!Object.is(was[q], now[q])) differ += 1;
      if (now[q] > 0) held += 1;
    }
    assert.ok(held > 300);
    assert.equal(differ, 0);
  }
});
