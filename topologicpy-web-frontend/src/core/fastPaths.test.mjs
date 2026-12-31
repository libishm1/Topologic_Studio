/**
 * The quick ways give what the plain ways give: the wall index against every
 * segment asked in turn, and the flood against the walk it stands in for.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { SegmentIndex } from "./lattice.js";
import { gridField, gridReach } from "./floorRaster.js";

/** The same numbers every run. */
const dice = (seed) => () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;

const crossing = ([ax, ay], [bx, by], [cx, cy, dx, dy]) => {
  const side = (ox, oy, px, py, qx, qy) => (px - ox) * (qy - oy) - (py - oy) * (qx - ox);
  const a = side(cx, cy, dx, dy, ax, ay), b = side(cx, cy, dx, dy, bx, by), c = side(ax, ay, bx, by, cx, cy), d = side(ax, ay, bx, by, dx, dy);
  return a * b < 0 && c * d < 0;
};
const away = ([x, y], [x0, y0, x1, y1]) => {
  const l = (x1 - x0) ** 2 + (y1 - y0) ** 2;
  const t = l > 0 ? Math.max(0, Math.min(1, ((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / l)) : 0;
  return Math.hypot(x - x0 - t * (x1 - x0), y - y0 - t * (y1 - y0));
};

/** Forty closed boxes and ten open strokes in a 30 x 20 m plan, each an element of its own. */
function plan(seed, more = []) {
  const roll = dice(seed), segs = [], owners = [], outlines = [];
  const add = (ring, closed) => {
    for (let i = 0; i + 1 < ring.length + (closed ? 1 : 0); i += 1) {
      const p = ring[i], q = ring[(i + 1) % ring.length];
      segs.push(...p, ...q);
      owners.push(outlines.length);
    }
    outlines.push({ ring, closed });
  };
  for (let k = 0; k < 40; k += 1) {
    const x = roll() * 30 - 15, y = roll() * 20 - 10, w = 0.1 + roll() * 4, h = 0.1 + roll() * 0.4, turn = roll() * 3;
    const at = (u, v) => [x + u * Math.cos(turn) - v * Math.sin(turn), y + u * Math.sin(turn) + v * Math.cos(turn)];
    add([at(0, 0), at(w, 0), at(w, h), at(0, h)], true);
  }
  for (let k = 0; k < 10; k += 1) add([[roll() * 30 - 15, roll() * 20 - 10], [roll() * 30 - 15, roll() * 20 - 10]], false);
  for (const ring of more) add(ring, true);
  return { index: new SegmentIndex(Float64Array.from(segs), 1.0, Int32Array.from(owners)), segs, owners, outlines, roll };
}
const within = ([x, y], ring) => {
  let odd = false;
  ring.forEach(([x0, y0], i) => {
    const [x1, y1] = ring[(i + 1) % ring.length];
    if (y0 > y !== y1 > y && x0 + ((y - y0) * (x1 - x0)) / (y1 - y0) > x) odd = !odd;
  });
  return odd;
};

function compare({ index, segs, owners, outlines, roll }) {
  const each = Array.from({ length: segs.length / 4 }, (_, s) => segs.slice(s * 4, s * 4 + 4));
  let hits = 0, inside = 0;
  for (let k = 0; k < 3000; k += 1) {
    const a = [roll() * 34 - 17, roll() * 24 - 12], b = [a[0] + roll() * 2 - 1, a[1] + roll() * 2 - 1];
    const crosses = each.some((s) => crossing(a, b, s));
    assert.equal(index.crosses(...a, ...b), crosses);
    assert.equal(index.crosses(...a, ...b, 20), each.some((s, i) => owners[i] < 20 && crossing(a, b, s)));
    const solid = each.some((s) => away(a, s) <= 0.6) && outlines.some((o) => o.closed && within(a, o.ring));
    assert.equal(index.inside(...a), solid);
    const near = new Set();
    index.near(a[0] - 0.5, a[1] - 0.5, a[0] + 0.5, a[1] + 0.5, (s) => {
      assert.ok(!near.has(s), "each segment once");
      near.add(s);
    });
    each.forEach((s, i) => away(a, s) <= 0.5 && assert.ok(near.has(i)));
    hits += crosses;
    inside += solid;
  }
  assert.ok(hits > 100 && inside > 30, `${hits} crossings and ${inside} places inside were met`);
}

test("the wall index answers as asking every wall does", () => {
  for (const seed of [1, 2, 3]) compare(plan(seed));
});

test("a wall left 500 km from the building changes no answer and takes no time", () => {
  const far = [[500000, 3], [500004, 3], [500004, 3.2], [500000, 3.2]];
  const t = performance.now();
  const p = plan(4, [far, far.map(([x, y]) => [x, y + 400000])]);
  assert.ok(p.index.start.length < 2000, "only the filled cells are kept");
  compare(p);
  assert.ok(performance.now() - t < 5000);
  assert.equal(p.index.inside(500002, 3.1), true);
});

test("an index of no walls, or of walls with broken coordinates, answers no", () => {
  for (const segs of [[], [NaN, 0, 1, 1], [Infinity, 0, 1, 1]]) {
    const index = new SegmentIndex(Float64Array.from(segs), 1.0, new Int32Array(segs.length / 4));
    assert.equal(index.crosses(0, 0, 1, 1), false);
    assert.equal(index.inside(0.2, 0.1), false);
    assert.equal(index.firstHit(0, 0, 1, 1), Infinity);
  }
});

test("the flood reaches the cells the walk reaches", () => {
  const roll = dice(9);
  for (let round = 0; round < 12; round += 1) {
    const w = 40 + Math.floor(roll() * 30), h = 30 + Math.floor(roll() * 30), N = w * h;
    const walk = Uint8Array.from({ length: N }, () => (roll() < 0.72 ? 1 : 0));
    const height = Float32Array.from({ length: N }, (_, c) => Math.floor((c % w) / 9) * 0.02 + (roll() < 0.1 ? 0.2 : 0));
    const waive = round % 3 ? null : Uint8Array.from({ length: N }, () => (roll() < 0.3 ? 1 : 0));
    const R = { w, h, cell: 0.1, height, walk };
    const sources = [{ id: 0, cells: [0, 1, 2, w + 3] }, { id: 1, cells: [N - 1, N - 2] }];
    const opts = { passable: walk, levelChange: round % 2 ? 0.013 : 0.35, slope: round % 4 ? 0 : 1 / 12, waive };
    const { dist } = gridField(R, sources, opts), reach = gridReach(R, sources, opts);
    for (let c = 0; c < N; c += 1) assert.equal(reach[c] === 0, Number.isFinite(dist[c]), `round ${round}, cell ${c}`);
  }
});
