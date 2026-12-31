/**
 * Stairs and ramps as ways out: a stair the model shows is one stair, joined
 * where it meets a floor and never through a wall; a stair the app assumed
 * proves nothing; a ramp is a way off its storey; and stairs that share one
 * stair further down are one way out.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { KIND_DOOR, KIND_FLOOR, KIND_STAIR, buildLatticeGraph, floorLevels } from "./lattice.js";
import { CORE_STAIR, coreItems, coreKind } from "./cores.js";
import { codeCheck, judgeStoreyExits } from "./codeCheck.js";
import { describeFacts } from "./describeFacts.js";
import { stairLinks, stairPatches } from "./stairs.js";
import { findRoute } from "./route.js";

let nextId = 1;
/** A box, y up. */
function box(x0, y0, z0, x1, y1, z1, itemId = nextId++) {
  const positions = Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1, x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1]);
  const indices = Uint32Array.from([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 5, 1, 0, 4, 5, 1, 6, 2, 1, 5, 6, 2, 7, 3, 2, 6, 7, 3, 4, 0, 3, 7, 4]);
  return { positions, indices, itemId };
}
/** A plate over a plan ring (either way round), its top at y or, sloping, at y(x, z). */
function plate(ring, y, itemId = nextId++, thick = 0.05) {
  const top = typeof y === "function" ? y : () => y;
  const turn = ring.reduce((s, [x, z], i) => s + x * ring[(i + 1) % ring.length][1] - ring[(i + 1) % ring.length][0] * z, 0) > 0 ? ring.slice().reverse() : ring;
  const n = turn.length, positions = [], indices = [];
  for (const d of [0, thick]) for (const [x, z] of turn) positions.push(x, top(x, z) - d, z);
  for (let i = 1; i + 1 < n; i += 1) indices.push(0, i, i + 1, n, n + i + 1, n + i);
  for (let i = 0; i < n; i += 1) {
    const j = (i + 1) % n;
    indices.push(i, n + i, n + j, i, n + j, j);
  }
  return { positions: Float32Array.from(positions), indices: Uint32Array.from(indices), itemId };
}
const rect = (x0, z0, x1, z1) => [[x0, z0], [x1, z0], [x1, z1], [x0, z1]];
const slab = (x0, z0, x1, z1, y) => box(x0, y - 0.2, z0, x1, y, z1);
/** A floor w x d with one rectangular opening. */
const floorWithHole = (w, d, y, [x0, z0, x1, z1]) => [slab(0, 0, x0, d, y), slab(x1, 0, w, d, y), slab(x0, 0, x1, z0, y), slab(x0, z1, x1, d, y)];
/** Walls 0.2 m thick round w x d, with a gap [from, to] along x in the front. */
function shell(w, d, y, height, gap = null) {
  const wall = (a, b, c, e) => box(a, y, b, c, y + height, e);
  const front = gap ? [wall(0, -0.1, gap[0], 0.1), wall(gap[1], -0.1, w, 0.1)] : [wall(0, -0.1, w, 0.1)];
  return [...front, wall(0, d - 0.1, w, d + 0.1), wall(-0.1, 0, 0.1, d), wall(w - 0.1, 0, w + 0.1, d)];
}
const doorAt = (x, z, y, width = 1) => box(x - width / 2, y, z - 0.05, x + width / 2, y + 2.1, z + 0.05);

function build(parts, { storeys, spacing = 0.5 } = {}) {
  const geo = { floors: [], walls: [], doors: [], stairs: [], spaces: [], roofMeshes: [], cores: [], ...parts };
  const declared = storeys.map((elevation, k) => ({ name: `L${k}`, elevation }));
  const g = buildLatticeGraph({ ...geo, storeys: declared, upAxis: "y", spacing, agentHeight: 0.75 });
  const graph = { ...g, nodes: g.points, agentHeight: 0.75, upAxis: "y" };
  const exits = g.doorReport.filter((d) => d.node >= 0).map((d) => d.node);
  const levels = floorLevels(geo.floors, "y", { stairs: geo.stairs, storeys: declared });
  assert.deepEqual(levels.map((l) => +l.toFixed(2)), storeys);
  return { graph, exits, levels, code: (o = {}) => codeCheck(graph, { exits, levels, exitDoors: [{ widthM: 1 }], ...o }) };
}
const checkOf = (storey, id) => storey.checks.find((c) => c.id === id);
const route = (graph, a, b) => findRoute(graph, [a[0], a[1] + 0.75, a[2]], [b[0], b[1] + 0.75, b[2]]);

/** Three storeys 3 m apart, 14 x 10 m, round the stair's opening, with one street door. */
function tower(stairs, hole, { storeys = 3, cores = coreItems([{ itemId: stairs[0]?.itemId ?? -1, type: "IFCSTAIR", name: "Stair 1" }]), spaces = [], walls = [] } = {}) {
  const parts = { floors: [], walls: [...walls], doors: [doorAt(3, 0, 0)], stairs, spaces, cores, roofMeshes: [slab(0, 0, 14, 10, storeys * 3)] };
  for (let k = 0; k < storeys; k += 1) {
    parts.floors.push(...(k && hole ? floorWithHole(14, 10, 3 * k, hole) : [slab(0, 0, 14, 10, 0)].filter(() => !k)), ...(k && !hole ? [slab(0, 0, 14, 10, 3 * k)] : []));
    parts.walls.push(...shell(14, 10, 3 * k, 2.8, k ? null : [2.5, 3.5]));
  }
  return build(parts, { storeys: Array.from({ length: storeys }, (_, k) => 3 * k) });
}

/** Dog-legs of 2 x 8 treads and a half landing between each two floors, their lanes `well` apart. */
function dogLeg(well, floors = 2) {
  const id = nextId++, out = [], r = 3 / 18, going = 0.28, z0 = 4;
  for (let k = 0; k < floors; k += 1) {
    const y = 3 * k;
    for (let i = 0; i < 8; i += 1) out.push(plate(rect(6 + i * going, z0, 6 + (i + 1) * going, z0 + 1), y + (i + 1) * r, id));
    out.push(plate(rect(6 + 8 * going, z0, 6 + 8 * going + 1, z0 + 2 + well), y + 9 * r, id));
    for (let i = 0; i < 8; i += 1) out.push(plate(rect(6 + (7 - i) * going, z0 + 1 + well, 6 + (8 - i) * going, z0 + 2 + well), y + (10 + i) * r, id));
  }
  return { stairs: out, hole: [6, z0, 6 + 8 * going + 1, z0 + 2 + well] };
}

// ---------------------------------------------------------------- one stair is one stair

for (const well of [0.02, 0.05, 0.12, 0.3]) {
  test(`a dog-leg with a well of ${well * 100} cm joins every floor by its own treads, and is one exit`, () => {
    const { stairs, hole } = dogLeg(well);
    const { graph, code } = tower(stairs, hole);
    assert.equal(graph.stats.coreStairsAssumed, 0);
    assert.equal(graph.stats.stairEndsLinked, graph.stats.stairEnds);
    assert.equal(graph.stats.stairEnds, 8, "two flights a storey, each with a foot and a head");
    const [, middle, top] = code().storeys;
    assert.equal(middle.exits, 1);
    assert.equal(top.exits, 1);
    assert.equal(checkOf(top, "exits").status, "fail", checkOf(top, "exits").text);
  });
}

test("two halves of one wide tread stay together; a step to one side is kept where it is the only one", () => {
  const up = { up: 1, h0: 0, h1: 2 };
  // A flight in two halves, side by side at each height.
  const halves = [];
  for (let i = 0; i < 5; i += 1) for (const z of [0, 1.05]) halves.push(plate(rect(i * 0.28, z, (i + 1) * 0.28, z + 1), 0.17 * (i + 1)));
  const wide = stairLinks(stairPatches(halves, up).patches);
  const { patches } = stairPatches(halves, up);
  assert.ok(wide.links.some(([a, b]) => Math.abs(patches[a].h - patches[b].h) < 0.01), "level halves are linked");
  assert.ok(!wide.links.some(([a, b]) => Math.abs(patches[a].h - patches[b].h) > 0.05 && Math.abs(patches[a].y - patches[b].y) > 0.5), "nobody climbs across from half to half");
  // Alternating half treads, as on a space-saving stair: sideways is the way up.
  const paddle = [];
  for (let i = 0; i < 6; i += 1) paddle.push(plate(rect(i * 0.12, i % 2 ? 0.5 : 0, i * 0.12 + 0.3, i % 2 ? 1 : 0.5), 0.2 * (i + 1)));
  assert.equal(stairLinks(stairPatches(paddle, up).patches).links.length, 5);
});

test("a tread is as high as its finish, so the last step to a landing is one riser", () => {
  // A 3 cm finish on a bare tread: feet stand on the finish.
  const { patches } = stairPatches([box(0, 0.9, 0, 0.3, 1.0, 1), plate(rect(0, 0, 0.3, 1), 1.029, 1, 0.029)], { up: 1, h0: 0, h1: 2 });
  assert.equal(patches.length, 1);
  assert.ok(Math.abs(patches[0].h - 1.029) < 1e-6, String(patches[0].h));
});

/** A spiral of 16 treads a turn about (7, 5), from the ground to the third storey, past the second. */
function spiral() {
  const id = nextId++, out = [], R = 1.1, r0 = 0.12;
  for (let i = 0; i < 31; i += 1) {
    const a = (i * Math.PI) / 8 - Math.PI, b = a + Math.PI / 8;
    out.push(plate([[7 + r0 * Math.cos(a), 5 + r0 * Math.sin(a)], [7 + R * Math.cos(a), 5 + R * Math.sin(a)], [7 + R * Math.cos(b), 5 + R * Math.sin(b)], [7 + r0 * Math.cos(b), 5 + r0 * Math.sin(b)]], ((i + 1) * 3) / 16, id));
  }
  return out;
}

test("a spiral that runs past a floor joins it at the tread level with it, once", () => {
  const { graph, code } = tower(spiral(), [5.9, 3.9, 8.1, 6.1]);
  assert.equal(graph.stats.coreStairsAssumed, 0);
  assert.ok(!graph.assumed.some((a) => a));
  const at3 = [];
  for (let e = 0; e < graph.edges.length; e += 2) {
    const [a, b] = [graph.edges[e], graph.edges[e + 1]];
    const f = graph.kinds[a] === KIND_FLOOR && graph.kinds[b] === KIND_STAIR ? a : graph.kinds[b] === KIND_FLOOR && graph.kinds[a] === KIND_STAIR ? b : -1;
    if (f >= 0 && Math.abs(graph.nodes[f * 3 + 1] - 3.75) < 0.3) at3.push(e);
  }
  assert.equal(at3.length, 1);
  const { storeys } = code();
  assert.deepEqual(storeys.map((s) => s.exits), [1, 1, 1]);
  assert.equal(checkOf(storeys[2], "exits").status, "fail");
});

test("a closed rail round the spiral where it passes a floor keeps the two apart", () => {
  const rail = [];
  for (const [a, b, c, d] of [[5.8, 3.8, 8.2, 3.85], [5.8, 6.15, 8.2, 6.2], [5.8, 3.8, 5.85, 6.2], [8.15, 3.8, 8.2, 6.2]]) rail.push(box(a, 3, b, c, 4, d));
  const { graph, code } = tower(spiral(), [5.9, 3.9, 8.1, 6.1], { walls: rail });
  const middle = code().storeys[1];
  assert.equal(graph.stats.coreStairsAssumed, 0);
  assert.equal(middle.exits, 0);
  assert.equal(checkOf(middle, "exits").status, "fail");
});

test("a straight flight past the edge of a floor does not join it: an assumed stair there is no second exit and no pass", () => {
  // One flight of 35 treads from the ground to 6 m; the floor at 3 m lies open along its side.
  const id = nextId++, stairs = [];
  for (let i = 0; i < 35; i += 1) stairs.push(plate(rect(1.5 + i * 0.28, 7, 1.5 + (i + 1) * 0.28, 8), ((i + 1) * 6) / 36, id));
  const { graph, code } = tower(stairs, [1.5, 7, 11.3, 8]);
  for (let e = 0; e < graph.edges.length; e += 2) {
    const [a, b] = [graph.edges[e], graph.edges[e + 1]];
    const st = graph.kinds[a] === KIND_STAIR ? a : b, fl = st === a ? b : a;
    if (graph.kinds[st] !== KIND_STAIR || graph.kinds[fl] !== KIND_FLOOR || graph.assumed[st]) continue;
    assert.ok(Math.abs(graph.nodes[fl * 3 + 1] - 3.75) > 0.5, "no tread joins the floor beside it");
  }
  assert.ok(graph.stats.coreStairsAssumed > 0, "the app still assumes a line there");
  const [, middle, top] = code().storeys;
  assert.equal(checkOf(middle, "exits").status, "cannot tell");
  assert.match(checkOf(middle, "exits").text, /a stair it needs is drawn, but not with treads that join the floors, so the app assumed one \(Stair 1\)/);
  assert.equal(top.exits, 1, "the treads and the assumed line in the same place are one stair");
  assert.equal(checkOf(top, "exits").status, "fail");
});

// ---------------------------------------------------------------- stairs known only by name

test("rooms beside, under or named like a stair are not stairs; stairwells in every language still are", () => {
  const kind = (name) => coreKind({ type: "IFCSPACE", name });
  for (const name of ["Grease trap", "G02 Grease Trap Room", "Sand trap", "Fat Trap Room", "Steam trap", "P-trap", "Stair Vestibule", "Schleuse Treppenhaus", "WC unter der Treppe", "WC Treppe", "Sala La Scala", "Stairs corridor", "Flur vor Treppe", "Local sous l'escalier", "Sotto la scala", "Onder de trap", "Trappe de visite", "Lift vestibule"]) assert.equal(kind(name), 0, name);
  for (const name of ["Treppenhaus Ost", "Flur Keller Treppe 016", "A105 Stair", "Stair hall", "Centrale trap", "Trap 1.02", "Trappe 2", "Vano scala", "Scala A", "Cage d'escalier", "Kellertreppe", "Treppe zum Dach", "Fire stair"]) assert.equal(kind(name), CORE_STAIR, name);
});

/** Two storeys and no stair; one ground-floor room has this name. */
function named(name) {
  const room = box(8, 0, 4, 12, 2.8, 7);
  return tower([], null, { storeys: 2, spaces: [box(0.1, 0, 0.1, 13.9, 2.8, 3.9), room, box(0.1, 3, 0.1, 13.9, 5.8, 9.9)], cores: coreItems([{ itemId: room.itemId, type: "IFCSPACE", name }]) });
}

test("a storey reached only by a stair the app assumed reads 'cannot tell' and says why", () => {
  const { graph, code } = named("Treppenhaus");
  assert.equal(graph.stats.coreStairsAssumed, 1);
  assert.ok([...graph.assumed].some((a) => a) && graph.assumed.length === graph.kinds.length);
  const [ground, upper] = code().storeys;
  assert.equal(checkOf(ground, "exits").status, "pass");
  for (const id of ["travel", "exits"]) assert.equal(checkOf(upper, id).status, "cannot tell", id);
  assert.match(checkOf(upper, "exits").text, /cannot tell: the model only names a stair here and draws none, so the app assumed one \(Treppenhaus\)$/);
  // Not a stair at all: the storey has no exit, as before a name could help.
  const [, control] = named("Grease trap").code().storeys;
  assert.equal(control.exits, 0);
  assert.equal(checkOf(control, "exits").status, "fail");
  // An assumed stair never softens a failure.
  const three = tower([], null, { cores: coreItems([1, 2].map((k) => ({ itemId: 9000 + k, type: "IFCSPACE", name: "Treppenhaus" }))), spaces: [box(8, 0, 4, 12, 2.8, 7, 9001), box(8, 3, 4, 12, 5.8, 7, 9002), ...[0, 3, 6].map((y) => box(0.1, y, 0.1, 13.9, y + 2.8, 9.9))] });
  assert.equal(three.graph.stats.coreStairsAssumed, 2);
  assert.equal(checkOf(three.code().storeys[2], "exits").status, "fail");
});

test("the graph worker hands the page which stairs were assumed", async () => {
  let sent = null;
  globalThis.self = { postMessage: (m) => { sent = m; } };
  try {
    await import("../workers/sampler.worker.js");
    const room = box(8, 0, 4, 12, 2.8, 7);
    self.onmessage({ data: { id: 1, payload: { floors: [slab(0, 0, 14, 10, 0), slab(0, 0, 14, 10, 3)], walls: [...shell(14, 10, 0, 2.8, [2.5, 3.5]), ...shell(14, 10, 3, 2.8)], doors: [doorAt(3, 0, 0)], spaces: [room], roofMeshes: [slab(0, 0, 14, 10, 6)], cores: coreItems([{ itemId: room.itemId, type: "IFCSPACE", name: "Stair" }]), storeys: [{ name: "a", elevation: 0 }, { name: "b", elevation: 3 }] } } });
  } finally {
    delete globalThis.self;
  }
  assert.equal(sent.ok, true, sent.error);
  assert.ok(sent.result.assumed.some((a) => a));
});

test("the description says an assumed stair stands in for one that does not join the floors", () => {
  const { text } = describeFacts({ graph: { stats: { nodes: 1 }, cores: [{ kind: "stair", linked: 1 }] } });
  assert.match(text, /Stairs with no treads that join the floors: 1, walked along an assumed line/);
});

// ---------------------------------------------------------------- two homes, one party wall

/** Two homes 14 x 5 m either side of a wall on z = 5, a straight stair along each side of it. */
function homes(wallThick, letIn) {
  const parts = { floors: [slab(0, 0, 14, 10, 0)], walls: [], stairs: [], doors: [doorAt(1.5, 0, 0)], roofMeshes: [slab(0, 0, 14, 10, 6)], cores: [] };
  const half = wallThick / 2, near = half - letIn, x0 = 5, going = 0.28;
  for (const y of [0, 3]) {
    parts.walls.push(...shell(14, 10, y, 2.8, y ? null : [1, 2]), box(0, y, 5 - half, 14, y + 2.8, 5 + half));
  }
  for (const side of [-1, 1]) {
    const id = nextId++, [a, b] = side < 0 ? [5 - near - 0.9, 5 - near] : [5 + near, 5 + near + 0.9];
    for (let i = 0; i < 17; i += 1) parts.stairs.push(plate(rect(x0 + i * going, a, x0 + (i + 1) * going, b), ((i + 1) * 3) / 18, id));
  }
  parts.floors.push(...floorWithHole(14, 10, 3, [x0, 5 - near - 0.9, x0 + 17 * going, 5 + near + 0.9]));
  return build(parts, { storeys: [0, 3] }).graph;
}

for (const [thick, letIn] of [[0.1, 0.02], [0.075, 0], [0.2, 0.02]]) {
  test(`two stairs either side of a ${thick * 1000} mm wall stay two stairs`, () => {
    const graph = homes(thick, letIn);
    const at = { a: [1.5, 0, 2], aUp: [1.5, 3, 2], b: [1.5, 0, 8], bUp: [1.5, 3, 8] };
    assert.equal(route(graph, at.a, at.aUp).found, true);
    assert.equal(route(graph, at.b, at.bUp).found, true);
    assert.equal(route(graph, at.a, at.bUp).found, false);
    assert.equal(route(graph, at.b, at.aUp).found, false);
  });
}

test("a wall drawn across or along one stair's own flight does not cut it", () => {
  const { stairs, hole } = dogLeg(0.05);
  // A balustrade drawn as a wall in the well, and a wall up to the underside of the flights.
  const { graph, code } = tower(stairs, hole, { walls: [box(6, 0, 5, 8.2, 6.5, 5.05), box(7, 0, 4, 7.1, 0.5, 6.05)] });
  assert.equal(graph.stats.coreStairsAssumed, 0);
  assert.deepEqual(code().storeys.map((s) => s.exits), [1, 1, 1]);
});

// ---------------------------------------------------------------- ramps

/** A floor at 1.5 m reached from the street floor by a ramp of 1 in `run`, 2 m wide. */
function ramped(run, { asStair = true } = {}) {
  const x1 = 10 + 1.5 * run, id = nextId++;
  const ramp = plate(rect(10, 4, x1, 6), (x) => ((x - 10) / (x1 - 10)) * 1.5, id, 0.2);
  const w = x1 + 10, wall = (a, b, c, d, y, h) => box(a, y, b, c, y + h, d);
  return build({
    floors: [slab(0, 0, 10, 10, 0), slab(x1, 0, w, 10, 1.5), ...(asStair ? [] : [ramp])],
    stairs: asStair ? [ramp] : [],
    walls: [wall(0, -0.1, 2.5, 0.1, 0, 4), wall(3.5, -0.1, w, 0.1, 0, 4), wall(0, 9.9, w, 10.1, 0, 4), wall(-0.1, 0, 0.1, 10, 0, 4), wall(w - 0.1, 0, w + 0.1, 10, 1.5, 2.5)],
    doors: [doorAt(3, 0, 0)],
    roofMeshes: [slab(0, 0, w, 10, 4.5)],
  }, { storeys: [0, 1.5] });
}

for (const asStair of [true, false]) {
  test(`a ramp of 1 in 12 drawn as ${asStair ? "an IfcRamp" : "a sloping slab"} is the way off the storey it serves`, () => {
    const { code } = ramped(12, { asStair });
    const upper = code().storeys[1];
    assert.equal(upper.exits, 1);
    assert.equal(upper.unreached, 0);
    assert.equal(checkOf(upper, "travel").status, "pass");
    assert.equal(checkOf(upper, "exits").status, "pass", checkOf(upper, "exits").text);
    assert.ok(upper.maxTravel < 16, `measured to the head of the ramp, ${upper.maxTravel} m`);
  });
}

test("a ramp steeper than 1 in 12 is not an exit, and the check says so", () => {
  const upper = ramped(8).code().storeys[1];
  assert.equal(upper.exits, 0);
  assert.equal(checkOf(upper, "exits").status, "fail");
  assert.match(checkOf(upper, "exits").text, /a ramp of 1 in 8\.0 leads off this storey, too steep to count as an exit/);
  assert.match(checkOf(upper, "travel").text, /too steep to count/);
});

// ---------------------------------------------------------------- a building by hand, 1 m grid

function building() {
  const nodes = [], kinds = [], edges = [];
  const add = (x, y, z, kind) => {
    nodes.push(x, y + 0.75, z);
    kinds.push(kind);
    return kinds.length - 1;
  };
  const link = (...pairs) => edges.push(...pairs);
  const floor = (w, d, y, x0 = 0) => {
    const base = kinds.length, id = (x, z) => base + z * w + x;
    for (let z = 0; z < d; z += 1) {
      for (let x = 0; x < w; x += 1) {
        add(x0 + x, y, z, KIND_FLOOR);
        if (x) link(id(x - 1, z), id(x, z));
        if (z) link(id(x, z - 1), id(x, z));
      }
    }
    return id;
  };
  const door = (x, y, z, to) => {
    const v = add(x, y, z, KIND_DOOR);
    link(to, v);
    return v;
  };
  const stair = ([x0, z0], [x1, z1], ya, yb, a, b) => {
    let p = a;
    for (let i = 1; i < 8; i += 1) {
      const v = add(x0 + ((x1 - x0) * i) / 8, ya + ((yb - ya) * i) / 8, z0 + ((z1 - z0) * i) / 8, KIND_STAIR);
      link(p, v);
      p = v;
    }
    link(p, b);
  };
  const check = (exits, levels, more = {}, opts = {}) => codeCheck({ ...more, nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), blocked: new Uint8Array(edges.length / 2), spacing: 1, upAxis: "y", agentHeight: 0.75 }, { exits, levels, exitDoors: exits.map(() => ({ widthM: 1, leafM: 1 })), ...opts });
  /** The place nearest to (x, y, z), and how many there are. */
  const at = (x, y, z) => kinds.reduce((best, _, v) => (Math.hypot(nodes[v * 3] - x, nodes[v * 3 + 1] - 0.75 - y, nodes[v * 3 + 2] - z) < 0.01 ? v : best), -1);
  const size = () => kinds.length;
  return { add, link, floor, door, stair, check, at, size };
}

/** Three storeys of w x 10 m; stairs at these x from the third to the second, and from there down. */
function stacked(w, upper, lower) {
  const b = building();
  const [g, m, t] = [0, 3, 6].map((y) => b.floor(w, 10, y));
  for (const x of upper) b.stair([x, 2], [x, 7], 6, 3, t(x, 2), m(x, 7));
  for (const x of lower) b.stair([x, 2], [x, 7], 3, 0, m(x, 2), g(x, 7));
  return b.check([b.door(-1, 0, 5, g(0, 5)), b.door(w, 0, 5, g(w - 1, 5))], [0, 3, 6]);
}

test("two stairs that come down to a storey with one stair on are one way out", () => {
  const top = stacked(24, [2, 21], [11]).storeys[2];
  assert.equal(top.exits, 1);
  assert.equal(checkOf(top, "exits").status, "fail");
  assert.match(checkOf(top, "exits").text, /^1 exit for at least \d+ occupants; 2 needed; 2 ways lead off this storey, but they all share one stair or ramp further on, so they count as 1$/);
});

test("two stairs that go on by two others are two ways out, whichever leads where", () => {
  const top = stacked(24, [2, 21], [8, 14]).storeys[2];
  assert.equal(top.exits, 2);
  assert.equal(checkOf(top, "exits").status, "pass");
  assert.doesNotMatch(checkOf(top, "exits").text, /share/);
});

test("the exits judged for separation are two that can be used at once", () => {
  const part = (over = {}) => ({ name: "all", area: 270, occupants: 30, places: 270, exitIds: new Set(["a", "b", "c"]), points: [[0, 0], [30, 0], [30, 9], [0, 9]], ...over });
  const exits = new Map([["a", [1, 5]], ["b", [29, 5]], ["c", [10, 5]]]);
  // a and b come down to one stair; c has its own.
  const waysOf = (ids) => (ids.includes("a") && ids.includes("b") ? ids.length - 1 : ids.length);
  const free = judgeStoreyExits([part()], { exits, rank: 2 });
  const shared = judgeStoreyExits([part()], { exits, rank: 2, waysOf });
  assert.equal(free.exits, 3);
  assert.equal(shared.exits, 2);
  assert.match(free.separationCheck.text, /^exits 28\.0 m apart/);
  assert.match(shared.separationCheck.text, /^exits 19\.0 m apart/, "c and b, not a and b");
  assert.match(shared.exitsCheck.text, /3 ways lead off this storey, but some share a stair or ramp further on, so they count as 2$/);
});

test("a ramp drawn as a slab does not melt the storeys it joins into one level", () => {
  const ramp = plate(rect(10, 4, 46, 6), (x) => ((x - 10) / 36) * 3, nextId++, 0.2);
  const floors = [slab(0, 0, 10, 10, 0), slab(46, 0, 56, 10, 3), slab(46, 0, 56, 10, 6), ramp];
  assert.deepEqual(floorLevels(floors, "y", { storeys: [0, 3, 6].map((elevation) => ({ elevation })) }).map((l) => +l.toFixed(2)), [0, 3, 6]);
  assert.equal(floorLevels([ramp], "y").length, 1, "alone, it is still a floor");
});

test("a level step between two halves of a storey is not a ramp, and steps inside a storey are not a way out", () => {
  const b = building();
  const g = b.floor(20, 10, 0), u = b.floor(20, 10, 1.2, 20);
  // The upper half is reached by nothing but a link the app makes between level floors.
  b.link(g(19, 5), u(0, 5));
  const upper = b.check([b.door(-1, 0, 5, g(0, 5))], [0, 1.2]).storeys[1];
  assert.equal(upper.exits, 0);
});

// ---------------------------------------------------------------- two buildings in one file

/** A building of storeys at these heights, 12 x 10 m from x0, one stair, a street door on its first. */
function house(b, x0, heights) {
  const floors = heights.map((y) => b.floor(12, 10, y, x0));
  for (let k = 0; k + 1 < floors.length; k += 1) b.stair([x0 + 5, 2 + (k % 2) * 5], [x0 + 5, 7 - (k % 2) * 5], heights[k + 1], heights[k], floors[k + 1](5, 2 + (k % 2) * 5), floors[k](5, 7 - (k % 2) * 5));
  return b.door(x0 - 1, heights[0], 5, floors[0](0, 5));
}
const byName = (r) => Object.fromEntries(r.storeys.map((s) => [s.name, `${s.exits} ${checkOf(s, "exits").status} ${s.unreached}`]));

test("a second building lower on the slope is judged from its own street level", () => {
  const b = building();
  const r = b.check([house(b, 0, [0, 3]), house(b, 30, [-3, 0, 3])], [-3, 0, 3], { lost: [{ height: 6, area: 40, why: "access", x: 33, y: 4 }] });
  assert.deepEqual(byName(r), {
    "Building 1, Storey 1": "1 pass 0",
    "Building 1, Storey 2": "1 pass 0",
    "Building 1, Storey 3": "1 fail 0",
    "Building 2, Storey 1": "1 pass 0",
    "Building 2, Storey 2": "1 pass 0",
  });
  assert.match(checkOf(r.storeys[2], "exits").text, /^1 exit for at least \d+ occupants; 2 needed$/);
  assert.equal(new Set(r.storeys.map((s) => s.index)).size, 5);
  assert.ok([...r.travel].filter(Number.isFinite).length > 500);
  assert.match(r.building.text, /^the model holds 2 separate buildings, with no floor within about 2 m of each other, and each is judged by itself; Building 1: .* 6\.0 m above .*; Building 2: .* 3\.0 m above/);
  assert.equal(r.missing.length, 1, "floor that is not on the graph is said once, for the building it is in");
  assert.match(r.missing[0].text, /^Building 1: 40 m²/);
});

test("two buildings half a storey apart: each second storey is a second storey", () => {
  const b = building();
  const r = b.check([house(b, 0, [0, 3]), house(b, 30, [1.5, 4.5])], [0, 1.5, 3, 4.5]);
  assert.deepEqual(Object.values(byName(r)), ["1 pass 0", "1 pass 0", "1 pass 0", "1 pass 0"]);
});

test("a wing with no way out stays part of its building, and buildings on one street level are judged together as before", () => {
  const wing = building();
  const main = house(wing, 0, [0, 3]);
  wing.floor(12, 10, 3, 13); // a metre away, no door, no stair
  const r = wing.check([main], [0, 3]);
  assert.ok(r.storeys.every((s) => !/Building/.test(s.name)));
  assert.equal(checkOf(r.storeys[1], "exits").status, "fail");
  const b = building();
  const level = b.check([house(b, 0, [0, 3]), house(b, 30, [0, 3])], [0, 3]);
  assert.deepEqual(byName(level), { "Storey 1": "2 pass 0", "Storey 2": "2 pass 0" });
  // A second building with no exit door anywhere is not hidden either.
  const cut = building();
  const door = house(cut, 0, [0, 3]);
  cut.floor(12, 10, 0, 30);
  assert.equal(checkOf(cut.check([door], [0, 3]).storeys[0], "exits").status, "fail");
});

test("in a file of two buildings a door that may be a way out counts in its own building", () => {
  const b = building();
  const low = house(b, 30, [-3, 0]); // first in the graph, so the tall one's places are numbered anew
  const tall = house(b, 0, [0, 3, 6]);
  const top = b.door(12, 6, 0, b.at(11, 6, 0)); // far from the stair
  const doubtfulExits = [{ node: top, itemId: 7, why: "high", door: { widthM: 1, leafM: 1 } }];
  const r = b.check([tall, low], [-3, 0, 3, 6], {}, { doubtfulExits });
  const third = r.storeys.find((s) => s.name === "Building 1, Storey 3");
  assert.equal(checkOf(third, "exits").status, "cannot tell");
  assert.match(checkOf(third, "exits").text, /^1 exit for at least \d+ occupants; 2 needed; cannot tell: 1 door above street level opens onto no floor in the model/);
  assert.equal(checkOf(b.check([tall, low], [-3, 0, 3, 6]).storeys.find((s) => s.name === "Building 1, Storey 3"), "exits").status, "fail");
});

test("sprinklers are judged for each building of a file, and the strictest answer is the one shown", () => {
  const b = building();
  const heights = Array.from({ length: 9 }, (_, k) => 3 * k);
  const r = b.check([house(b, 0, heights), house(b, 30, [-3, 0])], [-3, ...heights]);
  assert.equal(r.building.sprinklers.status, "fail");
  assert.match(r.building.sprinklers.text, /^Building 1: sprinklers are required, and the check runs without them: .*high-rise$/);
});

test("a storey that hangs on an assumed stair says so, and does not blame a door upstairs as well", () => {
  const b = building();
  const [g, m, t] = [0, 3, 6].map((y) => b.floor(14, 10, y));
  const flight = (x, ya, yb, a, c) => {
    const from = b.size();
    b.stair([x, 2], [x, 7], ya, yb, a(x, 2), c(x, 7));
    return [from, b.size()];
  };
  flight(3, 6, 3, t, m);
  flight(3, 3, 0, m, g);
  const guessed = [flight(10, 6, 3, t, m), flight(10, 3, 0, m, g)];
  const street = [b.door(-1, 0, 5, g(0, 5)), b.door(14, 0, 5, g(13, 5))], up = b.door(-1, 6, 5, t(0, 5));
  const assumed = new Uint8Array(b.size());
  for (const [from, to] of guessed) assumed.fill(1, from, to);
  const doubtfulExits = [{ node: up, itemId: 7, why: "high", door: null }];
  const says = (more, opts) => checkOf(b.check(street, [0, 3, 6], more, opts).storeys[2], "exits");
  assert.equal(says({}, {}).status, "pass", "two stairs");
  // Two exits with the assumed stair, one without it: the door upstairs is not what it hangs on.
  const stairOnly = says({ assumed }, { doubtfulExits });
  assert.equal(stairOnly.status, "cannot tell");
  assert.match(stairOnly.text, /so the app assumed one/);
  assert.doesNotMatch(stairOnly.text, /above street level/);
});
