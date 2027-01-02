// Run with: node --test src/core/crowdDoorsAndCorridors.test.mjs
// People leaving on the graphs the app builds: what a door and a corridor let through, and a crowd cut short.
import assert from "node:assert/strict";
import { test } from "node:test";
import { passageCapacity, passageSections, simulateCrowd } from "./crowd.js";
import { describeFacts } from "./describeFacts.js";
import { guidedHeadline } from "./guided.js";
import { buildLatticeGraph } from "./lattice.js";
import { doorCapacity } from "./performanceCheck.js";
import { summarizeResults } from "./workflowMode.js";

/** A box mesh, y up; `turn` turns it in plan (radians). */
function box(x0, y0, z0, x1, y1, z1, itemId, turn = 0) {
  const v = [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]];
  const c = Math.cos(turn), s = Math.sin(turn);
  return { itemId, positions: Float32Array.from(v.flatMap(([x, y, z]) => [x * c - z * s, y, x * s + z * c])), indices: Uint32Array.from([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 5, 1, 0, 4, 5, 1, 6, 2, 1, 5, 6, 2, 7, 3, 2, 6, 7, 3, 4, 0, 3, 7, 4]) };
}
const build = (parts) => {
  const g = buildLatticeGraph({ upAxis: "y", spacing: 0.5, agentHeight: 0.75, ...parts });
  return { ...g, nodes: g.points, doors: g.doorReport, upAxis: "y", agentHeight: 0.75 };
};
/** Persons a second past x = `at`, the first and the last 20 left out; and how many crossed it. */
function flowPast(g, r, at, turn = 0) {
  const x = (v) => r.points[v * 3] * Math.cos(turn) + r.points[v * 3 + 2] * Math.sin(turn);
  const T = [];
  for (let i = 0; i < r.people; i += 1) for (let j = 0; j < r.count[i]; j += 1) {
    const p = (r.first[i] + j) * 4;
    if (x(r.segments[p + 2]) < at && x(r.segments[p + 3]) >= at) T.push(r.segments[p]);
  }
  T.sort((a, b) => a - b);
  return (T.length - 41) / (T[T.length - 21] - T[20]);
}
/** `count` people from the floor west of x = `west`, out over the floor between `x0` and `x1`, wide open. */
function walkEast(g, { west, x0, x1, count = 150, widths = [], turn = 0, blocked = g.blocked }) {
  const n = g.nodes.length / 3, hall = [], exits = [], doorWidths = new Float32Array(n);
  for (const [v, w] of widths) doorWidths[v] = w;
  for (let v = 0; v < n; v += 1) {
    const x = g.nodes[v * 3] * Math.cos(turn) + g.nodes[v * 3 + 2] * Math.sin(turn);
    if (x < west && !g.wallFace[v]) hall.push(v);
    if (x > x0 && x < x1) {
      exits.push(v);
      doorWidths[v] = 20;
    }
  }
  return { exits, run: simulateCrowd(g, { exits, doorWidths, blocked, start: [0, 0], groups: [{ nodes: hall, count }], choice: "nearest", passageFlow: true }) };
}

/** Two halls and a wall with a door `W` wide between them, at x = `line`, turned in plan. */
function halls(W, turn = 0, middle = 5, line = 12) {
  const a = middle - W / 2, b = middle + W / 2, put = (...o) => box(...o, turn);
  return build({
    floors: [put(0, -0.2, 0, 24, 0, 10, 1)],
    walls: [put(line - 0.1, 0, 0, line + 0.1, 3, a, 2), put(line - 0.1, 0, b, line + 0.1, 3, 10, 3), put(line - 0.1, 2.1, a, line + 0.1, 3, b, 9), put(-0.2, 0, -0.2, 0, 3, 10.2, 4), put(24, 0, -0.2, 24.2, 3, 10.2, 5), put(0, 0, -0.2, 24, 3, 0, 6), put(0, 0, 10, 24, 3, 10.2, 7)],
    doors: [put(line - 0.05, 0, a, line + 0.05, 2.1, b, 20)],
  });
}

test("an interior door passes no more than its capacity, by whichever grid point people take", () => {
  for (const [W, turn, middle] of [[1.0, 0, 5], [1.2, 0, 5], [1.2, 0.5, 5.13], [2.0, 0, 5]]) {
    const g = halls(W, turn, middle);
    const { run } = walkEast(g, { west: 11.4, x0: 22, x1: 22.6, widths: [[g.doors[0].node, W]], turn });
    assert.equal(run.inside, 0);
    const flow = flowPast(g, run, 12.3, turn);
    assert.ok(flow < 1.05 * doorCapacity(W) + 0.02, `${W} m turned ${turn}: ${flow} persons/s against ${doorCapacity(W)}`);
    assert.ok(flow > 0.85 * doorCapacity(W), `nor much less: ${flow} persons/s against ${doorCapacity(W)}`);
  }
});

test("an exit door with paving beyond it lets each person out once", () => {
  // The exit's node stands just past the door's line: who passes beside it has not left until they step on to it.
  for (const W of [1.0, 3.0]) {
    const g = halls(W, 0, 5, 11.8), door = g.doors[0].node, doorWidths = new Float32Array(g.nodes.length / 3);
    doorWidths[door] = W;
    const hall = Array.from({ length: g.nodes.length / 3 }, (_, v) => v).filter((v) => g.nodes[v * 3] < 11.2 && !g.wallFace[v]);
    assert.ok(g.nodes[door * 3] > 11.9);
    const r = simulateCrowd(g, { exits: [door], doorWidths, blocked: g.blocked, start: [0, 0], groups: [{ nodes: hall, count: 150 }], passageFlow: true });
    assert.equal(r.inside, 0);
    const T = [...r.outAt].sort((a, b) => a - b), flow = 109 / (T[129] - T[20]);
    assert.ok(Math.abs(flow - doorCapacity(W)) < 0.05 * doorCapacity(W), `${W} m: ${flow} persons/s against ${doorCapacity(W)}`);
  }
});

/** Two halls and a corridor `W` wide between them, from x = 11 to 23, its middle at z = `middle`. */
const corridor = (W, middle) =>
  build({
    floors: [box(0, -0.2, 0, 34, 0, 10, 1)],
    walls: [box(11, 0, 0, 23, 3, middle - W / 2, 2), box(11, 0, middle + W / 2, 23, 3, 10, 3), box(-0.2, 0, -0.2, 0, 3, 10.2, 4), box(34, 0, -0.2, 34.2, 3, 10.2, 5), box(0, 0, -0.2, 34, 3, 0, 6), box(0, 0, 10, 34, 3, 10.2, 7)],
  });

test("a corridor is as wide as its walls are apart, wherever the grid falls, and passes the flow for that", () => {
  for (const [W, off] of [[1.2, 0], [1.2, 0.13], [1.5, 0.27], [1.0, 0], [2.0, 0.2]]) {
    const g = corridor(W, 5 + off), { exits, run } = walkEast(g, { west: 10.4, x0: 32, x1: 32.6 });
    const s = passageSections(g, { exits, blocked: g.blocked });
    let read = 0;
    for (let v = 0; v < g.nodes.length / 3; v += 1) {
      if (g.nodes[v * 3] < 12 || g.nodes[v * 3] > 22 || Math.abs(g.nodes[v * 3 + 2] - 5 - off) > W / 2 || g.wallFace[v]) continue;
      assert.ok(s.section[v] >= 0 && Math.abs(s.width[s.section[v]] - W) < 0.02, `${W} m read as ${s.width[s.section[v]]}`);
      read += 1;
    }
    assert.ok(read > 15);
    const flow = flowPast(g, run, 17.2);
    assert.ok(Math.abs(flow - passageCapacity(W)) < 0.05, `${W} m at ${off}: ${flow} persons/s against ${passageCapacity(W)}`);
  }
});

test("a point at a wall is not a corridor of its own, nor is the gap past a wall's end", () => {
  // A hall 10 m wide with a stub of wall standing 0.3 m off the west one.
  const g = build({
    floors: [box(0, -0.2, 0, 12, 0, 10, 1)],
    walls: [box(-0.2, 0, -0.2, 0, 3, 10.2, 4), box(12, 0, -0.2, 12.2, 3, 10.2, 5), box(0, 0, -0.2, 12, 3, 0, 6), box(0, 0, 10, 12, 3, 10.2, 7), box(0.3, 0, 4.2, 4, 3, 4.4, 8)],
  });
  const s = passageSections(g, { exits: [], blocked: g.blocked });
  assert.deepEqual(s.width.filter((w) => w < 1), []);
  const open = Array.from({ length: g.nodes.length / 3 }, (_, v) => v).filter((v) => g.wallFace[v] && g.nodes[v * 3] > 5 && s.section[v] >= 0);
  assert.equal(open.length, 0, "the wall-face points of the open hall carry no capacity");
});

test("a crowd cut short says how many there would be, on the card, in the facts and in the guided run", () => {
  const w = 20, nodes = [], edges = [];
  for (let j = 0; j < w; j += 1) for (let i = 0; i < w; i += 1) {
    nodes.push(i, 0.75, j);
    if (i) edges.push(j * w + i - 1, j * w + i);
    if (j) edges.push((j - 1) * w + i, j * w + i);
  }
  const g = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: new Uint8Array(w * w), upAxis: "y", agentHeight: 0.75, spacing: 1 };
  const all = simulateCrowd(g, { exits: [0], occupantArea: 2 }), some = simulateCrowd(g, { exits: [0], occupantArea: 2, maxPeople: 50 });
  assert.deepEqual([all.people, all.wanted, all.capped], [200, 200, false]);
  assert.deepEqual([some.people, some.wanted, some.capped], [50, 200, true]);
  assert.ok(some.lastOut < all.lastOut);
  // People placed by hand are all there are.
  const placed = simulateCrowd(g, { exits: [0], occupantArea: 2, maxPeople: 5, groups: [{ nodes: [30, 31, 32, 33, 34, 35], count: 6 }] });
  assert.deepEqual([placed.people, placed.wanted, placed.capped], [6, 6, false]);

  const card = (crowdResult) => summarizeResults({ graph: g, crowdResult });
  assert.match(card(some).exitTimeLabel, /^over \d+ s \(crowd, 50 of 200 people\)/);
  assert.match(card(some).peopleCutOffLabel, /^0 of 50 \(0%\), 150 more not simulated$/);
  assert.match(card(all).exitTimeLabel, /^\d+ s \(crowd\)/);
  assert.match(card(all).peopleCutOffLabel, /^0 of 200 \(0%\)$/);
  const facts = (result) => [describeFacts({ graph: g, crowd: { result, occupantArea: 2 } })].flat(9).map((x) => (typeof x === "string" ? x : JSON.stringify(x))).join("\n");
  assert.match(facts(some), /the number of people was capped \(that floor holds 200\), so more would be there and the last would be out later than this/);
  assert.doesNotMatch(facts(all), /capped/);
  const tour = (crowd) => guidedHeadline({ people: true }, { route: { found: true, length: 12 }, crowd });
  assert.match(String(tour(some)), /50 of 200 people were simulated and walk out, the last at \d+ s; everyone would take longer\./);
  assert.match(String(tour(all)), /200 people walk out, the last at \d+ s\./);
});
