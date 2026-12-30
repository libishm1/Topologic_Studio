/** One floor level where a model gives two: a bare slab under rooms that start at the finished floor (lattice.js carryFinish). */
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { buildLatticeGraph, KIND_FLOOR, KIND_STAIR } from "./lattice.js";

const box = (x0, x1, y0, y1, z0, z1, extra = {}) => ({
  positions: Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1, x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1]),
  indices: Uint32Array.from([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 5, 1, 0, 4, 5, 1, 6, 2, 1, 5, 6, 2, 7, 3, 2, 6, 7, 3, 4, 0, 3, 7, 4]),
  ...extra,
});
const heights = (g, keep = () => true) => {
  const s = new Set();
  for (let v = 0; v < g.points.length / 3; v += 1) if (g.kinds[v] !== KIND_STAIR && keep(g.points[v * 3], g.points[v * 3 + 2])) s.add((g.points[v * 3 + 1] - 0.75).toFixed(2));
  return [...s].sort();
};
/** Two rooms on one slab, a 0.3 m wall with a doorway between them, a balcony past the second. */
const model = ({ slabTop = 0, room = 0.22, second = room, balcony = null } = {}) => ({
  floors: [box(0, 13, slabTop - 0.2, slabTop, 0, 5)],
  walls: [box(4.85, 5.15, slabTop, 3, 0, 2), box(4.85, 5.15, slabTop, 3, 3, 5), box(9.85, 10.15, slabTop, 3, 0, 2), box(9.85, 10.15, slabTop, 3, 3, 5)],
  doors: [box(4.9, 5.1, slabTop + room, slabTop + room + 2.1, 2, 3, { itemId: 1 })],
  spaces: [box(0, 4.85, slabTop + room, 2.8, 0, 5, { itemId: 10 }), box(5.15, 9.85, slabTop + second, 2.8, 0, 5, { itemId: 11 }), ...(balcony === null ? [] : [box(10.15, 12.2, slabTop + balcony, 2.8, 0.4, 4.6, { itemId: 12 })])],
});
const build = (m, opts = {}) => buildLatticeGraph({ ...m, upAxis: "y", spacing: 0.5, agentHeight: 0.75, ...opts });

test("doorways and balcony edges stand at the finished floor of the rooms beside them", () => {
  assert.deepEqual(heights(build(model({ balcony: 0.22 }), { levelFloor: false })), ["0.00", "0.22"], "the fault: two levels");
  const g = build(model({ balcony: 0.22 }));
  assert.deepEqual(heights(g), ["0.22"]);
  assert.ok(g.stats.finishCarried > 0);
});

test("a level the model states is kept: a balcony space at slab level keeps its step", () => {
  const g = build(model({ balcony: 0 }));
  assert.deepEqual(heights(g, (x) => x > 10.3 && x < 12.1), ["0.00"]);
  assert.deepEqual(heights(g, (x) => x < 9.7), ["0.22"]);
});

test("nothing moves on a level model, without rooms, or with the switch off", () => {
  for (const [m, o] of [[model({ room: 0 }), {}], [{ ...model(), spaces: [] }, {}], [model(), { levelFloor: false }]]) {
    const a = build(m, { ...o, levelFloor: false }), b = build(m, o);
    assert.deepEqual([...b.points], [...a.points]);
    assert.deepEqual([...b.edges], [...a.edges]);
  }
});

test("another slab lower down, and a floor past a solid wall, stay where they are", () => {
  const m = model({ room: 0.1 });
  m.floors.push(box(13, 16, -0.35, -0.15, 0, 5));
  assert.deepEqual(heights(build(m), (x) => x > 13.2), ["-0.15"]);
  assert.deepEqual(heights(build(m), (x) => x < 12.8), ["0.10"]);
  const w = model();
  w.walls = [box(9.85, 10.15, 0, 3, -1, 6)];
  w.doors.push(box(12.4, 12.6, 0, 2.1, 2, 3, { itemId: 2 })); // a part with no door is dropped
  assert.deepEqual(heights(build(w), (x) => x > 10.3), ["0.00"]);
});

test("the links across a doorway are level, so the walk is not lengthened", () => {
  const slope = (g) => { let worst = 0; for (let e = 0; e < g.edges.length; e += 2) if (g.kinds[g.edges[e]] !== KIND_STAIR) worst = Math.max(worst, Math.abs(g.points[g.edges[e] * 3 + 1] - g.points[g.edges[e + 1] * 3 + 1])); return worst; };
  assert.ok(slope(build(model(), { levelFloor: false })) > 0.2);
  assert.ok(slope(build(model())) < 0.001);
  assert.ok(build(model()).kinds.some((k) => k === KIND_FLOOR));
});

// ---------------------------------------------------------------- the drawn grid

// ViewerManager.js needs a browser, so the function is taken from its source, as jabi-2026-11-25.test.mjs does.
const source = readFileSync(new URL("../viewer/ViewerManager.js", import.meta.url), "utf8").match(/export function graphDrawHeights\(nodes, kinds\) \{[\s\S]*?\r?\n\}/)[0];
const graphDrawHeights = new Function(`${source.replace(/^export /, "")}\nreturn graphDrawHeights;`)();
/** Drawn heights of [height, how many, kind] groups, to the centimetre. */
const drawn = (...groups) => {
  const nodes = [], kinds = [];
  for (const [h, many, kind = 0] of groups) for (let i = 0; i < many; i += 1) { nodes.push(i, h, 0); kinds.push(kind); }
  return [...new Set([...graphDrawHeights(Float32Array.from(nodes), Uint8Array.from(kinds))].map((y) => y.toFixed(2)))];
};

test("the drawn grid: slabs 1 cm apart are one level, and doors lie in it", () => {
  assert.equal(drawn([0.94, 200], [0.96, 150], [0.95, 1, 2]).length, 1);
  assert.deepEqual(drawn([1.17, 300], [1.17, 1, 2]), ["1.17"]);
  assert.deepEqual(drawn([1.17, 300], [0.95, 1, 2]), ["1.17"]);
});

test("the drawn grid keeps real steps, and stairs at their own height", () => {
  assert.deepEqual(drawn([0.95, 200], [1.17, 300]), ["0.95", "1.17"]);
  assert.deepEqual(drawn([1.17, 300], [1.3, 1, 1]), ["1.17", "1.30"]);
});
