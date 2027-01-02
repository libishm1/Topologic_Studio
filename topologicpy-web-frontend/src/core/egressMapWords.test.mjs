// Run with: node --test src/core/egressMapWords.test.mjs
// The egress map: floor in no room, what makes a room a corridor, the common
// path over every pair of exits, and nothing read or drawn through a wall.
import assert from "node:assert/strict";
import { test } from "node:test";
import { commonPaths, contours, deadEnds, egressMap, exitField, isCirculation, prepareEgress } from "./egressMap.js";
import * as words from "./shutDoors.js";
import { runMap } from "./egressRun.js";
import { compareEgressSlime } from "./egressCompare.js";
import { commonPath, openAdjacency } from "./skeleton.js";

/** Lattice floors 0.5 m apart, y up, from `open(i, j)`; `wall(a, b)` blocks a link between two places [i, j]. */
function floor(W, H, open, wall = () => false) {
  const nodes = [], edges = [], blocked = [], id = new Map(), at = [];
  for (let j = 0; j < H; j += 1) for (let i = 0; i < W; i += 1) if (open(i, j)) {
    id.set(`${i},${j}`, at.length);
    at.push([i, j]);
    nodes.push(i * 0.5, 0.75, j * 0.5);
  }
  at.forEach(([i, j], v) => {
    for (const [a, b] of [[1, 0], [0, 1], [1, 1], [1, -1]]) {
      const w = id.get(`${i + a},${j + b}`);
      if (w === undefined) continue;
      edges.push(v, w);
      blocked.push(wall([i, j], [i + a, j + b]) ? 1 : 0);
    }
  });
  const n = at.length;
  return { graph: { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), blocked: Uint8Array.from(blocked), kinds: new Uint8Array(n), upAxis: "y", agentHeight: 0.75, spacing: 0.5, levelShift: 0 }, node: (i, j) => id.get(`${i},${j}`) };
}
/** A room over a rectangle of the plan, metres. */
const room = (name, x0, z0, x1, z1) => ({
  name,
  floor: 0,
  area: (x1 - x0) * (z1 - z0),
  footprint: Float64Array.from([x0, z0, x1, z0, x1, z1, x0, z0, x1, z1, x0, z1]),
  rect: { half: [Math.max(x1 - x0, z1 - z0) / 2, Math.min(x1 - x0, z1 - z0) / 2] },
});
/** A straight corridor 1.5 m wide and `length` m long, exits at the given distances along it. */
const corridor = (length, exits) => {
  const f = floor(length * 2 + 1, 4, () => true);
  return { ...f, exits: exits.map((x) => f.node(Math.round(x * 2), 0)) };
};
const near = (a, b, tol = 0.8) => assert.ok(Math.abs(a - b) <= tol, `${a} against ${b}`);

test("a model with no rooms is not told it has no dead ends, and its longest one-way walk is given", () => {
  const { graph, exits } = corridor(20, [0]), dead = (rooms, o = {}) => egressMap(graph, { exits, levels: [0], rooms, ...o }).deadEnds;
  const none = dead([]), text = words.deadEndText(none);
  assert.equal(none.judged, false);
  assert.match(text, /not judged, the model has no rooms \(IfcSpace\)/);
  assert.doesNotMatch(text, /Dead-end corridors: 0/);
  near(none.bare.length, 20);
  assert.match(text, /longest walk with one way out is 20\.\d m, too long for a corridor \(6\.1 m\), not for a room of up to 30 people \(30\.5 m\)/);
  // Over both limits, and within both.
  const far = corridor(34, [0]);
  assert.match(words.deadEndText(egressMap(far.graph, { exits: far.exits, levels: [0], rooms: [] }).deadEnds), /past the limits for a corridor \(6\.1 m\) and a room \(30\.5 m\)/);
  const short = corridor(5, [0]);
  assert.match(words.deadEndText(egressMap(short.graph, { exits: short.exits, levels: [0], rooms: [] }).deadEnds), /within the limits/);
  // With sprinklers the room limit is the same for any number of people.
  assert.doesNotMatch(words.deadEndText(dead([], { sprinklered: true })), /up to 30 people/);
});

test("with rooms, the dead ends read as before and floor in no room is given apart", () => {
  // The first half is a corridor with a space, the second half has none.
  const { graph, exits } = corridor(20, [0]), rooms = [room("Corridor", -0.1, -0.1, 9.9, 1.6)];
  const dead = egressMap(graph, { exits, levels: [0], rooms }).deadEnds, text = words.deadEndText(dead);
  assert.equal(dead.judged, true);
  near(dead.corridors[0].length, 9.8);
  near(dead.bare.length, 20);
  assert.match(text, /^Dead-end corridors: 1, 1 past 6\.1 m, the longest [\d.]+ m\. Rooms whose common path passes Table 1006\.2\.1: 0\. On floor in no room/);
  const whole = egressMap(graph, { exits, levels: [0], rooms: [room("Corridor", -0.1, -0.1, 20.1, 1.6)] }).deadEnds;
  assert.equal(whole.bare, null);
  assert.doesNotMatch(words.deadEndText(whole), /no room/);
  // Rooms that hold no walkable floor judge nothing, and a patio is neither a corridor nor a room.
  const elsewhere = egressMap(graph, { exits, levels: [0], rooms: [room("Office", 50, 50, 54, 54)] }).deadEnds;
  assert.match(words.deadEndText(elsewhere), /not judged, no walkable floor lies in the model's rooms/);
  // "In no space" alone (exterior) is no sign of outdoors: a hall whose space was never drawn is the same.
  graph.exterior = new Uint8Array(graph.nodes.length / 3).fill(1);
  assert.ok(egressMap(graph, { exits, levels: [0], rooms: [] }).deadEnds.bare);
  graph.openAir = new Uint8Array(graph.nodes.length / 3).fill(1);
  assert.equal(egressMap(graph, { exits, levels: [0], rooms: [] }).deadEnds.bare, null);
  // Nor is a strip with nothing overhead at the end of a covered hall: the hall's own 10 m is what counts.
  graph.exterior = null;
  graph.openAir = graph.openAir.map((_, v) => (graph.nodes[v * 3] > 10 ? 1 : 0));
  near(egressMap(graph, { exits, levels: [0], rooms: [] }).deadEnds.bare.length, 10);
});

test("a room is a corridor by its name in any alphabet, with its codes and in a compound", () => {
  const says = (name, shape = [4, 3], facts = null) => isCirculation(room(name, 0, 0, ...shape), facts);
  const exit = { exit: true };
  for (const name of ["00_Corridor", "01_Flur", "Flur1", "Fluchtflur", "Treppenhausflur", "Laubengang", "KORIDOR", "Corridoio", "MainCorridor", "ممر", "الممر الرئيسي", "ردهة"]) assert.ok(says(name), name);
  // A word in another alphabet says what a room is, as "Office" does: no rule is asked.
  for (const name of ["Büro", "Bu\u0308ro", "مكتب", "Кабинет"]) assert.ok(!says(name, [4, 3], exit), name);
  // Long and narrow, and never a corridor.
  for (const name of ["W. STAFF TOILET", "WC Herren", "Balkon", "Büro 2", "GAS STORAGE", "Schacht Ost", "BAD / WC-3-1"]) assert.ok(!says(name, [12, 2], exit), name);
  // A goods entrance ends in the word for a corridor, and is a room.
  assert.ok(!says("Wareneingang"));
  assert.ok(says("Eingang"));
  // Where the words leave it open, or say nothing that is known, the shape still decides.
  for (const name of ["Office hall", "WC entry", "Unnamed", "Storey 2", "Käytävä", null]) assert.ok(says(name, [12, 2]), String(name));
});

test("two models that differ only in the names of their rooms give the same dead ends", () => {
  // A corridor 12 m long with an exit at one end, and a wide room beside it that opens on its near end.
  const wall = (a, b) => (a[1] <= 3) !== (b[1] <= 3) && !(Math.max(a[0], b[0]) <= 2);
  const { graph, node } = floor(25, 14, () => true, wall);
  const map = (corridorName, officeName) => {
    const rooms = [room(corridorName, -0.1, -0.1, 12.1, 1.7), room(officeName, -0.1, 1.8, 12.1, 6.6)];
    return egressMap(graph, { exits: [node(0, 0)], levels: [0], rooms }).deadEnds;
  };
  const plain = map("Corridor", "Office"), coded = map("00_Corridor", "Büro");
  assert.equal(plain.corridors.length, 1);
  assert.equal(plain.corridors[0].over, true);
  assert.deepEqual(coded.corridors.map((c) => [c.name, c.length, c.over]), [["00_Corridor", plain.corridors[0].length, true]]);
  assert.deepEqual(coded.rooms.map((r) => [r.length, r.limit]), plain.rooms.map((r) => [r.length, r.limit]));
});

test("a corridor with exits at both ends is no dead end when two of them are at one end", () => {
  const { graph, exits, node } = corridor(30, [0, 3, 30]), base = prepareEgress(graph, { exits, levels: [0], rooms: [room("CORRIDOR", -0.1, -0.1, 30.1, 1.6)] });
  const common = commonPaths(base);
  assert.ok(common[node(24, 0)] < 1, `the middle reads ${common[node(24, 0)]} m`);
  assert.equal(deadEnds(base, common).corridors.length, 0);
  // Only past the last exit on one side is there one way.
  const end = corridor(30, [0, 3]), one = prepareEgress(end.graph, { exits: end.exits, levels: [0], rooms: [] });
  near(commonPaths(one)[end.node(60, 0)], 27);
  // The slime mould's own reading, by the same rule.
  const n = graph.nodes.length / 3, adj = openAdjacency(graph);
  const slime = commonPath(adj, exits);
  for (let v = 0; v < n; v += 1) assert.ok(slime[v] < 1.1, `place ${v}: ${slime[v]}`);
  near(commonPath(openAdjacency(end.graph), end.exits)[end.node(60, 0)], 27);
});
test("the common path is the least over every pair of exits, never more than the two nearest gave", () => {
  let seed = 3;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
  for (let c = 0; c < 12; c += 1) {
    const { graph } = floor(16, 12, () => rnd() > 0.25), n = graph.nodes.length / 3;
    const exits = Array.from({ length: 5 }, () => Math.floor(rnd() * n)), base = prepareEgress(graph, { exits, levels: [0], rooms: [] });
    const common = commonPaths(base), live = base.groups.map((_, g) => g);
    const D = live.map((g) => exitField(base, new Set(live.filter((h) => h !== g))).dist);
    const apart = live.map((_, a) => live.map((b) => Math.min(...base.groups[b].nodes.map((u) => D[a][u]))));
    for (let v = 0; v < n; v += 1) {
      const d = D.map((f) => f[v]), order = [...d.keys()].filter((i) => d[i] < Infinity).sort((a, b) => d[a] - d[b]);
      let least = order.length ? d[order[0]] : Infinity;
      for (const a of order) for (const b of order) if (a !== b && apart[a][b] < Infinity) least = Math.min(least, Math.max(0, (d[a] + d[b] - apart[a][b]) / 2));
      assert.ok(least === common[v] || Math.abs(common[v] - least) < 1e-9, `case ${c} place ${v}`);
      if (order.length > 1 && apart[order[0]][order[1]] < Infinity) assert.ok(common[v] <= (d[order[0]] + d[order[1]] - apart[order[0]][order[1]]) / 2 + 1e-9);
    }
  }
});

test("no contour, dead-end line or slime reading goes through a wall, unless walls are off", () => {
  // Two halls side by side, joined at the far end only: across the wall the walk differs by up to 20 m.
  const wall = (a, b) => (a[1] <= 5) !== (b[1] <= 5) && !(Math.min(a[0], b[0]) >= 18);
  const { graph, node } = floor(21, 12, () => true, wall), exits = [node(0, 0)];
  const across = (S) => {
    let k = 0;
    for (let i = 0; i < S.length; i += 6) if ((S[i + 2] + S[i + 5]) / 2 > 2.5 + 1e-6 && (S[i + 2] + S[i + 5]) / 2 < 3 - 1e-6 && (S[i] + S[i + 3]) / 2 < 8.9) k += 1;
    return k;
  };
  const base = prepareEgress(graph, { exits, levels: [0], rooms: [] }), dist = exitField(base).dist;
  assert.ok(contours(base, dist).length > 0);
  assert.equal(across(contours(base, dist)), 0);
  const rooms = [room("Corridor", -0.1, -0.1, 10.1, 5.6)], run = (useWalls) => runMap(graph, { exits, levels: [0], useWalls }, rooms);
  assert.ok(run(true).deadLinks.length > 0);
  assert.equal(across(run(true).deadLinks), 0);
  assert.ok(across(run(false).deadLinks) > 0, "with walls off the floor is one");
  // The slime runs along the wall on the exit's side; the shortest walk of a room on the other side is not beside it.
  const n = graph.nodes.length / 3, weights = new Float32Array(n);
  for (let i = 0; i <= 14; i += 1) weights[node(i, 5)] = 1;
  const route = Array.from({ length: 15 }, (_, i) => node(i, 6));
  const egress = { rooms: [{ route }], exits: [{ label: "A", catchment: { area: 1 } }], field: { exit: new Int32Array(n) } };
  const compare = (o) => compareEgressSlime(graph, egress, { weights, exits: [] }, o);
  assert.equal(compare().onShortest, 0);
  assert.equal(compare().covered, 0);
  assert.equal(compare({ useWalls: false }).onShortest, 1);
});
