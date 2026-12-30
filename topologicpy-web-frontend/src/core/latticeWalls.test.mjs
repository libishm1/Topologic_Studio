/** Walls the walking grid must respect: door links that ran through the wall behind a small room, and floor lost to an element that is no closed solid. */
import test from "node:test";
import assert from "node:assert/strict";
import { buildLatticeGraph, KIND_DOOR, KIND_FLOOR, SegmentIndex, sectionAt } from "./lattice.js";

const box = (x0, x1, y0, y1, z0, z1, extra = {}) => ({
  positions: Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1, x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1]),
  indices: Uint32Array.from([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 5, 1, 0, 4, 5, 1, 6, 2, 1, 5, 6, 2, 7, 3, 2, 6, 7, 3, 4, 0, 3, 7, 4]),
  ...extra,
});
/** One upright sheet with no thickness, from (x0, z0) to (x1, z1): glass drawn as a surface. */
const sheet = (x0, z0, x1, z1, extra = {}) => ({
  positions: Float32Array.from([x0, 0, z0, x1, 0, z1, x1, 3, z1, x0, 3, z0]),
  indices: Uint32Array.from([0, 1, 2, 0, 2, 3]),
  ...extra,
});
const build = (m, opts = {}) => buildLatticeGraph({ ...m, upAxis: "y", spacing: 0.5, agentHeight: 0.75, ...opts });
const at = (g, v) => [g.points[v * 3], g.points[v * 3 + 2]];
/** Open links from one side of the line x = `x` to the other. */
const across = (g, x, keep = () => true) => {
  let n = 0;
  for (let e = 0; e < g.edges.length; e += 2) {
    const [a, b] = [at(g, g.edges[e]), at(g, g.edges[e + 1])];
    if (!g.blocked[e / 2] && (a[0] - x) * (b[0] - x) < 0 && keep(a, b)) n += 1;
  }
  return n;
};
/** Parts joined by open links, among the nodes `keep` accepts. */
const parts = (g, keep) => {
  const n = g.points.length / 3, root = Int32Array.from({ length: n }, (_, i) => i);
  const find = (v) => { while (root[v] !== v) v = root[v] = root[root[v]]; return v; };
  for (let e = 0; e < g.edges.length; e += 2) if (!g.blocked[e / 2]) root[find(g.edges[e])] = find(g.edges[e + 1]);
  const s = new Set();
  for (let v = 0; v < n; v += 1) if (keep(...at(g, v))) s.add(find(v));
  return s.size;
};

/** A hall (x < 5), a closet `depth` deep behind a door in the wall at x = 5, and a room behind the closet with its own door to the hall's lobby. */
const closet = (depth, { cut = true } = {}) => {
  const back = 5.1 + depth;
  return {
    floors: [box(0, 12, -0.2, 0, 0, 6)],
    walls: [
      ...(cut ? [box(4.9, 5.1, 0, 3, -0.2, 1.5, { itemId: 1 }), box(4.9, 5.1, 0, 3, 2.5, 4, { itemId: 2 })] : [box(4.9, 5.1, 0, 3, -0.2, 4, { itemId: 1 })]),
      box(back, back + 0.1, 0, 3, -0.2, 4, { itemId: 3 }),
      box(4.9, 12.2, 0, 3, 3.9, 4, { itemId: 4 }),
    ],
    doors: [box(4.95, 5.05, 0, 2.1, 1.5, 2.5, { itemId: 10 }), box(back, back + 0.1, 0, 2.1, 5, 6, { itemId: 11 })],
  };
};

test("a door is not joined to the room behind the closet it opens into", () => {
  const g = build(closet(0.7));
  assert.equal(across(g, 5.85, (a, b) => Math.max(a[1], b[1]) < 3.9), 0, "nothing passes the closet's back wall");
  const door = g.doorReport.find((d) => d.itemId === 10);
  assert.ok(door.sides[0] > 0 && door.sides[1] > 0, "the door still joins the hall and the closet");
  assert.equal(parts(g, (x, z) => z < 3.8 && x > 0 && x < 5.7), 1);
});

test("a closet too shallow for a grid point: its door does not lead into the room behind when that is reached another way", () => {
  // The next grid line past the door's (x = 5.5) falls on the closet's back wall.
  const shallow = (opening) => {
    const m = closet(0.3);
    m.walls = m.walls.filter((w) => w.itemId !== 4);
    m.walls.push(...(opening ? [box(4.9, 8, 0, 3, 3.9, 4, { itemId: 4 }), box(9.2, 12.2, 0, 3, 3.9, 4, { itemId: 5 })] : [box(4.9, 12.2, 0, 3, 3.9, 4, { itemId: 4 })]));
    return build(m);
  };
  const joined = (g) => parts(g, (x, z) => z < 3.8 && (x < 4.8 || (x > 5.6 && x < 11.8)));
  const behind = (g) => across(g, 5.45, (a, b) => Math.max(a[1], b[1]) < 3.9);
  const open = shallow(true);
  assert.equal(behind(open), 0);
  assert.equal(joined(open), 1, "the room is reached through its own opening");
  // With no other way in, the link stays: the wall may only be drawn without its opening.
  const shut = shallow(false);
  assert.ok(behind(shut) > 0);
  assert.equal(joined(shut), 1);
});

test("a deep room behind a door keeps its links", () => {
  const g = build(closet(3));
  assert.deepEqual(g.doorReport.find((d) => d.itemId === 10).sides, [3, 3]);
});

test("a door in a wall drawn without an opening still joins its two sides", () => {
  const g = build(closet(3, { cut: false }));
  assert.ok(g.kinds.some((k) => k === KIND_DOOR));
  assert.ok(g.doorReport.find((d) => d.itemId === 10).sides.every((n) => n > 0));
  assert.equal(parts(g, (x, z) => z < 3.8 && x < 7.9), 1);
});

const corridor = (obstacles = []) => ({
  floors: [box(0, 45, -0.2, 0, 0, 1.2)],
  walls: [box(0, 45, 0, 3, -0.2, 0, { itemId: 1 }), box(0, 45, 0, 3, 1.2, 1.4, { itemId: 2 })],
  doors: [box(0, 0.1, 0, 2.1, 0.1, 1.1, { itemId: 10 })],
  obstacles,
});
const floorNodes = (g, keep = () => true) => g.kinds.reduce((n, k, v) => n + (k === KIND_FLOOR && keep(...at(g, v)) ? 1 : 0), 0);

test("a glass sheet drawn as one surface does not empty the corridor west of it", () => {
  const plain = build(corridor()), glazed = build(corridor([sheet(40, 0, 40, 1.2, { itemId: 5 })]));
  const west = (x) => x < 39;
  assert.ok(floorNodes(plain, west) > 100);
  assert.equal(floorNodes(glazed, west), floorNodes(plain, west));
  assert.equal(across(glazed, 40), 0, "the sheet itself still stops people");
});

test("inside: within a closed outline, two that overlap, and beside open ones", () => {
  const index = (...meshes) => { const own = []; return new SegmentIndex(sectionAt(meshes, 1, 1, 0, 2, null, own), 1, Int32Array.from(own)); };
  const a = box(0, 1, 0, 3, 0, 0.4), b = box(0.6, 2, 0, 3, 0, 0.4), slanted = sheet(3, 0, 6, 1);
  assert.equal(index(a).inside(0.5, 0.21), true);
  assert.equal(index(a).inside(1.2, 0.21), false);
  assert.equal(index(a, b).inside(0.8, 0.21), true, "where two walls overlap it is solid");
  assert.equal(index(slanted).inside(3.2, 0.51), false, "beside a slanted sheet it is not");
  assert.equal(index(a, slanted).inside(0.5, 0.21), true);
  assert.equal(index(a, slanted).inside(-0.3, 0.21), false);
});
