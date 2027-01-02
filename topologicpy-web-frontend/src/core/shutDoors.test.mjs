/**
 * Exits closed in turn and doors no way out can lose, on buildings whose
 * answers are known by hand: a street door everyone upstairs depends on, a
 * closed door onto a yard, an open-plan flat, a hall no room is drawn for.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { criticalDoors, egressMap, exitField, exitSweep, prepareEgress } from "./egressMap.js";
import { rooms as roomsOf } from "./egressRun.js";
import { buildLatticeGraph } from "./lattice.js";
import { buildingParts, closeExits, closingText, criticalText } from "./shutDoors.js";

// ---------------------------------------------------------------- buildings by places, 1 m apart

const FLOOR = 0, STAIR = 1, DOOR = 2;

function building() {
  const nodes = [], kinds = [], edges = [], rooms = [];
  const add = (x, y, z, kind) => {
    nodes.push(x, y + 0.75, z);
    return kinds.push(kind) - 1;
  };
  const link = (...pairs) => edges.push(...pairs);
  /** w x d m of floor at height y, a room of its own where it has a name; returns (x, z) -> place. */
  const floor = (name, w, d, y, x0 = 0, z0 = 0) => {
    const base = kinds.length;
    const id = (x, z) => base + z * w + x;
    for (let z = 0; z < d; z += 1) for (let x = 0; x < w; x += 1) {
      add(x0 + x, y, z0 + z, FLOOR);
      if (x) link(id(x - 1, z), id(x, z));
      if (z) link(id(x, z - 1), id(x, z));
    }
    const [a, b, c, e] = [x0 - 0.4, z0 - 0.4, x0 + w - 0.6, z0 + d - 0.6];
    if (name) rooms.push({ name, floor: y, area: w * d, footprint: Float64Array.from([a, b, c, b, c, e, a, b, c, e, a, e]) });
    return id;
  };
  const door = (x, y, z, ...to) => {
    const v = add(x, y, z, DOOR);
    for (const t of to) link(t, v);
    return v;
  };
  /** A flight from place a at height ya up to place b at height yb, at (x, z). */
  const stair = (x, z, ya, yb, a, b) => {
    let p = a;
    for (let i = 1; i < 8; i += 1) {
      const v = add(x + i / 4, ya + ((yb - ya) * i) / 8, z, STAIR);
      link(p, v);
      p = v;
    }
    link(p, b);
  };
  const base = (exits, levels) =>
    prepareEgress(
      { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), blocked: new Uint8Array(edges.length / 2), spacing: 1, upAxis: "y", agentHeight: 0.75 },
      { exits, levels, rooms },
    );
  return { add, link, floor, door, stair, base };
}
const closing = (base, label) => exitSweep(base).single.find((s) => s.label === label);
const behind = (base) => new Map(criticalDoors(base).doors.map((d) => [d.door, [...d.names].sort()]));

test("the only street door closed: everyone upstairs is cut off too, and it is the only way out of every room", () => {
  const b = building();
  const hall = b.floor("Hall", 6, 5, 0), first = b.floor("First floor", 6, 5, 3), second = b.floor("Second floor", 6, 5, 6);
  const street = b.door(0, 0, -1, hall(0, 0));
  b.stair(3, 6, 0, 3, hall(3, 4), first(3, 4));
  b.stair(12, 6, 3, 6, first(5, 4), second(5, 4)); // another stair, further on: the top storey needs both
  const base = b.base([street], [0, 3, 6]);
  assert.deepEqual(base.groups.map((g) => g.kind).sort(), ["door", "stair", "stair"]);
  assert.equal(closing(base, "Exit 1").unreachedArea, 90, "all three storeys of 30 m², not the ground floor alone");
  // Closing the lower stair leaves the storey above the next one with no way out as well.
  const lower = base.groups.findIndex((g) => g.kind === "stair" && g.storeys.has(1));
  assert.equal(exitSweep(base).single.find((s) => s.exit === lower).unreachedArea, 60);
  assert.deepEqual(behind(base).get(street), ["First floor", "Hall", "Second floor"]);
  assert.equal(exitSweep(base).single.reduce((a, s) => (s.unreachedArea > a.unreachedArea ? s : a)).label, "Exit 1", "the worst exit to lose");
});

test("a stair to a closed street door is no way out, though the floor above still has another stair", () => {
  const b = building();
  const west = b.floor("West lobby", 3, 3, 0), east = b.floor("East lobby", 3, 3, 0, 30), up = b.floor("Upstairs", 33, 3, 3);
  const a = b.door(0, 0, -1, west(0, 0)), z = b.door(32, 0, -1, east(2, 0));
  b.stair(1, 4, 0, 3, west(1, 2), up(1, 2));
  b.stair(31, 4, 0, 3, east(1, 2), up(31, 2));
  const base = b.base([a, z], [0, 3]);
  const s = closing(base, "Exit 1");
  // The west lobby leaves by its stair, over the floor above and down; upstairs everyone walks to the east stair.
  assert.equal(s.unreachedArea, 0);
  assert.ok(s.farthest >= 30, `upstairs the walk is to the far stair: ${s.farthest} m`);
  assert.equal(behind(base).size, 0, "no door is the only way out");
});

test("floor whose stair leads out through a shut flat and up its own stair still has a way out", () => {
  const b = building();
  const cellar = b.floor("Cellar", 4, 4, -3), flat = b.floor("Flat", 8, 4, 0), over = b.floor("Upstairs", 8, 4, 3);
  const front = b.door(0, 0, -1, flat(0, 0)), escape = b.door(0, 3, -1, over(0, 0));
  b.stair(2, 5, -3, 0, cellar(2, 3), flat(2, 3));
  b.stair(12, 5, 0, 3, flat(7, 3), over(7, 3));
  const base = b.base([front, escape], [-3, 0, 3]);
  assert.equal(closing(base, "Exit 1").unreachedArea, 0);
});

test("a storey above one whose stair has no floor drawn at its foot keeps that way out when the other stair closes", () => {
  const b = building();
  const hall = b.floor("Hall", 6, 5, 0), first = b.floor("First floor", 12, 5, 3), second = b.floor("Second floor", 12, 5, 6);
  const street = b.door(0, 0, -1, hall(0, 0));
  b.stair(3, 6, 0, 3, hall(3, 4), first(3, 4));
  // From the first floor down to ground nobody drew: the foot is a place of the stair with nothing under it.
  b.stair(20, 2, 0, 3, b.add(20, 0, 2, STAIR), first(11, 2));
  b.stair(9, -6, 3, 6, first(9, 0), second(9, 0));
  const base = b.base([street], [0, 3, 6]);
  const g = base.groups.findIndex((q) => q.kind === "stair" && base.loosePiece[q.piece] === 0 && q.storeys.has(1));
  assert.ok(base.loosePiece.includes(1), "one stair has no floor at its foot");
  assert.equal(exitSweep(base).single.find((s) => s.exit === g).unreachedArea, 0);
});

test("with nothing closed every place keeps its walk and its exit", () => {
  const b = building();
  const hall = b.floor("Hall", 6, 5, 0), first = b.floor("First floor", 6, 5, 3);
  b.stair(3, 6, 0, 3, hall(3, 4), first(3, 4));
  const base = b.base([b.door(0, 0, -1, hall(0, 0))], [0, 3]);
  const open = exitField(base), same = exitField(closeExits(base, new Set()).view);
  assert.deepEqual(same.dist, open.dist);
  assert.deepEqual(same.exit, open.exit);
});

// ---------------------------------------------------------------- buildings by walls and doors, on the lattice

let nextId = 1;
function box(x0, y0, z0, x1, y1, z1) {
  const positions = Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1, x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1]);
  const indices = Uint32Array.from([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 5, 1, 0, 4, 5, 1, 6, 2, 1, 5, 6, 2, 7, 3, 2, 6, 7, 3, 4, 0, 3, 7, 4]);
  return { positions, indices, itemId: nextId++ };
}
/** Wall runs 0.2 m thick and 2.8 m high along x at z (or along z at x), given as [from, to] pairs. */
const alongX = (z, ...runs) => runs.map(([a, b]) => box(a, 0, z - 0.1, b, 2.8, z + 0.1));
const alongZ = (x, ...runs) => runs.map(([a, b]) => box(x - 0.1, 0, a, x + 0.1, 2.8, b));
/** A door 1.2 m wide in a wall along x (or along z): two or three places of the lattice stand in it. */
const doorX = (x, z) => box(x - 0.6, 0, z - 0.05, x + 0.6, 2.1, z + 0.05);
const doorZ = (x, z) => box(x - 0.05, 0, z - 0.6, x + 0.05, 2.1, z + 0.6);
const space = (names, name, x0, z0, x1, z1) => {
  const s = box(x0 + 0.1, 0, z0 + 0.1, x1 - 0.1, 2.7, z1 - 0.1);
  names.set(s.itemId, name);
  return s;
};

/** What the page makes of it: `outer` are the doors that are exits. */
function modelled({ floors, roofs, walls, doors, outer, spaces, names }) {
  const geo = { floors, walls, doors, spaces, stairs: [], roofMeshes: roofs };
  const g = buildLatticeGraph({ ...geo, storeys: [{ name: "Ground", elevation: 0 }], upAxis: "y", spacing: 0.5, agentHeight: 0.75 });
  const graph = { ...g, nodes: g.points, doors: g.doorReport.map((d, i) => ({ ...d, ux: g.doorPoints[i][3], uy: g.doorPoints[i][4] })), upAxis: "y", agentHeight: 0.75 };
  const node = (d) => graph.doors.find((q) => q.itemId === d.itemId).node;
  const exits = outer.map(node);
  const opts = { exits, levels: [0], rooms: roomsOf(geo, names, "y") };
  return { graph, node, opts, base: prepareEgress(graph, opts) };
}

/** Two classrooms of 8 x 8 m with no door between them, each with one door to the same yard. */
function classrooms() {
  const names = new Map(), one = doorX(4, 8), two = doorX(12, 8);
  return {
    one,
    two,
    ...modelled({
      floors: [box(0, -0.2, 0, 16, 0, 14)],
      roofs: [box(0, 2.8, 0, 16, 3, 8)],
      walls: [...alongX(0, [0, 16]), ...alongZ(0, [0, 8]), ...alongZ(16, [0, 8]), ...alongZ(8, [0, 8]), ...alongX(8, [0, 3.4], [4.6, 11.4], [12.6, 16])],
      doors: [one, two],
      outer: [one, two],
      spaces: [space(names, "Classroom 1", 0, 0, 8, 8), space(names, "Classroom 2", 8, 0, 16, 8)],
      names,
    }),
  };
}

test("a closed exit cannot be walked through to the yard and round to the next one", () => {
  const { base, graph, node, one } = classrooms();
  const s = closing(base, "Exit 1");
  assert.ok(s.unreachedArea > 45 && s.unreachedArea <= 66, `one classroom of about 60 m² is cut off, not the yard: ${s.unreachedArea} m²`);
  assert.ok(s.farthest < 16, `the walk of those who still get out: ${s.farthest} m`);
  // The links that pass beside the door's own place are shut with it.
  const v = node(one);
  const wall = 8, past = [];
  for (let e = 0; e < graph.edges.length / 2; e += 1) {
    const [a, b] = [graph.edges[e * 2], graph.edges[e * 2 + 1]];
    if (a === v || b === v || graph.blocked[e] || Math.abs(graph.nodes[a * 3] - 4) > 1.2) continue;
    if (graph.nodes[a * 3 + 2] - wall > 0 !== graph.nodes[b * 3 + 2] - wall > 0) past.push(e);
  }
  assert.ok(past.length > 0, "the lattice does pass beside the door's place");
  const shut = closeExits(base, new Set([base.groups.findIndex((g) => g.nodes.includes(v))])).view.blocked;
  assert.ok(past.every((e) => shut[e]), "and none of those links is left open");
});

test("an exit closed takes only its own room: the terrace outside is not floor with no way out", () => {
  const names = new Map(), street = doorX(3, 0), garden = doorX(3, 6);
  const { base } = modelled({
    floors: [box(0, -0.2, 0, 8, 0, 6), box(0, -0.2, 6, 8, 0, 12)],
    roofs: [box(0, 2.8, 0, 8, 3, 6)],
    walls: [...alongX(0, [0, 2.4], [3.6, 8]), ...alongZ(0, [0, 6]), ...alongZ(8, [0, 6]), ...alongX(6, [0, 2.4], [3.6, 8])],
    doors: [street, garden],
    outer: [street, garden],
    spaces: [space(names, "Living room", 0, 0, 8, 6)],
    names,
  });
  assert.ok(base.outdoor.some((o) => o), "the terrace is read as outdoors");
  for (const s of exitSweep(base).single) assert.equal(s.unreachedArea, 0, `${s.label}: the living room has the other door, and the terrace is outside already`);
});

test("an open-plan flat with a front and a garden door: only the bedroom door is the only way out", () => {
  const names = new Map(), front = doorX(2, 0), garden = doorX(8, 6), bedroom = doorZ(10, 3);
  const { base, node } = modelled({
    floors: [box(0, -0.2, 0, 14, 0, 6)],
    roofs: [box(0, 2.8, 0, 14, 3, 6)],
    // Hall and living room are joined by an opening 2 m wide with no door in it.
    walls: [...alongX(0, [0, 1.4], [2.6, 14]), ...alongX(6, [0, 7.4], [8.6, 14]), ...alongZ(0, [0, 6]), ...alongZ(14, [0, 6]), ...alongZ(4, [0, 2], [4, 6]), ...alongZ(10, [0, 2.4], [3.6, 6])],
    doors: [front, garden, bedroom],
    outer: [front, garden],
    spaces: [space(names, "Hall", 0, 0, 4, 6), space(names, "Living room", 4, 0, 10, 6), space(names, "Bedroom", 10, 0, 14, 6)],
    names,
  });
  assert.deepEqual([...behind(base)], [[node(bedroom), ["Bedroom"]]]);
});

test("a strip of slab outside a closed door is not floor with no way out, a small room is", () => {
  const make = (name) => {
    const b = building();
    const hall = b.floor("Hall", 6, 5, 0), end = b.floor(name, 1, 1, 0, 0, -2);
    const front = b.door(0, 0, -1, hall(0, 0), end(0, 0)), back = b.door(6, 0, 0, hall(5, 0));
    const base = b.base([front, back], [0]);
    base.graph.spacing = 0.5; // each place 0.25 m²
    return closing(base, "Exit 1").unreachedArea;
  };
  assert.equal(make(null), 0);
  assert.equal(make("Store"), 0.25);
});

/** Two offices off a hall; the hall is in no IfcSpace, or nothing is. */
function offHall({ drawn = true } = {}) {
  const names = new Map(), front = doorX(6, 0), left = doorX(3, 3), right = doorX(9, 3);
  return {
    front,
    left,
    right,
    ...modelled({
      floors: [box(0, -0.2, 0, 12, 0, 8)],
      roofs: [box(0, 2.8, 0, 12, 3, 8)],
      walls: [...alongX(0, [0, 5.4], [6.6, 12]), ...alongX(8, [0, 12]), ...alongZ(0, [0, 8]), ...alongZ(12, [0, 8]), ...alongZ(6, [3, 8]), ...alongX(3, [0, 2.4], [3.6, 8.4], [9.6, 12])],
      doors: [front, left, right],
      outer: [front],
      spaces: drawn ? [space(names, "Office 1", 0, 3, 6, 8), space(names, "Office 2", 6, 3, 12, 8)] : [],
      names,
    }),
  };
}

test("a hall with no IfcSpace still leads to the front door, which both offices depend on", () => {
  const { base, node, front, left, right } = offHall();
  const found = behind(base);
  assert.deepEqual(found.get(node(front)), ["Office 1", "Office 2"]);
  assert.deepEqual(found.get(node(left)), ["Office 1"]);
  assert.deepEqual(found.get(node(right)), ["Office 2"]);
  assert.equal(found.size, 3);
  assert.equal(criticalText(criticalDoors(base)), "3 doors are the only way out of the rooms behind them; 1 of them serves more than one room.");
});

test("with no rooms in the model the map says so, and counts the doors by floor", () => {
  const { base, graph, opts } = offHall({ drawn: false });
  const found = criticalDoors(base);
  assert.equal(found.rooms, 0);
  assert.equal(found.doors.length, 0);
  assert.equal(found.floorOnly.length, 3);
  assert.ok(found.floorOnly[0].area > 70, `the front door has the whole floor behind it: ${found.floorOnly[0].area} m²`);
  assert.match(criticalText(found), /^The model has no rooms \(IfcSpace\), so what a door serves cannot be told by room: 3 doors are the only way out of some floor, up to \d+ m² behind one door\.$/);
  assert.equal(egressMap(graph, opts).critical.floorOnly.length, 3);
  assert.equal(criticalText({ doors: [], suites: [], floorOnly: [], rooms: 4 }), "No door is the only way out of a room.");
});

test("floor below a ramp's gate, on its line but not joined to it, is not in the gate's doorway", () => {
  const b = building();
  const garage = b.floor("Garage", 9, 5, -0.9);
  const gate = b.door(4, 0, 0, b.add(4, 0, -1, FLOOR));
  const way = b.door(9, -0.9, 2, garage(8, 2));
  const base = b.base([gate, way], [0]);
  base.graph.doors = [{ node: gate, x: 4, y: 0, sill: 0, width: 5, ux: 1, uy: 0 }];
  const parts = buildingParts(base);
  assert.notEqual(parts.partOf[garage(4, 0)], parts.partOf[gate]);
  assert.deepEqual(behind(base).get(way), ["Garage"]);
});

test("the words for a closed exit: nobody gets out, or how far the rest walk and which rooms are cut off", () => {
  const b = building();
  const hall = b.floor("Hall", 6, 5, 0), first = b.floor("First floor", 6, 5, 3), second = b.floor("Second floor", 6, 5, 6);
  const street = b.door(0, 0, -1, hall(0, 0));
  b.stair(3, 6, 0, 3, hall(3, 4), first(3, 4));
  b.stair(12, 6, 3, 6, first(5, 4), second(5, 4));
  const sweep = exitSweep(b.base([street], [0, 3, 6]));
  const only = sweep.single.find((s) => s.label === "Exit 1");
  assert.deepEqual([only.nobody, only.roomsCutOff, only.roomsRerouted], [true, 3, 0], "a room with no way out left is not rerouted");
  assert.match(closingText(sweep), /^ Closing one exit at a time, the worst is Exit 1: nobody gets out, 3 rooms cut off, 90 m² left with no way out\./);
  // The upper stair closed: the storeys below still walk out.
  const upper = sweep.single.find((s) => s.unreachedArea === 30);
  assert.deepEqual([upper.nobody, upper.roomsCutOff, upper.roomsRerouted], [false, 1, 0]);
  assert.match(closingText({ single: [upper] }), /: the farthest walk \d+\.\d m, 1 room cut off, 30 m² left with no way out\.$/);
  assert.equal(closingText({ single: [], cascade: [] }), "");
});

test("a long terrace behind the garden door is not a walk people must make to get out", () => {
  const plan = (terrace) => {
    const names = new Map(), street = doorX(3, 0), garden = doorX(3, 6);
    const { graph, opts } = modelled({
      floors: [box(0, -0.2, 0, 8, 0, 6), box(0, -0.2, 6, 8, 0, 6 + terrace)],
      roofs: [box(0, 2.8, 0, 8, 3, 6)],
      walls: [...alongX(0, [0, 2.4], [3.6, 8]), ...alongZ(0, [0, 6]), ...alongZ(8, [0, 6]), ...alongX(6, [0, 2.4], [3.6, 8])],
      doors: [street, garden],
      outer: [street],
      spaces: [space(names, "Living room", 0, 0, 8, 6)],
      names,
    });
    return egressMap(graph, opts);
  };
  const short = plan(3), long = plan(30);
  assert.ok(short.summary.farthest > 4 && short.summary.farthest < 10, `${short.summary.farthest} m in the living room`);
  assert.equal(long.summary.farthest, short.summary.farthest);
  assert.equal(long.summary.unreachedArea, 0);
});

test("a ramp down from an upper storey is one exit, and can be closed", () => {
  const b = building();
  const hall = b.floor("Hall", 4, 5, 0), upper = b.floor("Upper", 6, 5, 2, 30, 0);
  // 1 in 13 over 26 m, as wide as both floors, so its head is more than 2 m across.
  let before = (z) => hall(3, z);
  for (let x = 4; x < 30; x += 1) {
    const row = [0, 1, 2, 3, 4].map((z) => b.add(x, ((x - 3) * 2) / 27, z, FLOOR));
    row.forEach((v, z) => {
      b.link(before(z), v);
      if (z) b.link(row[z - 1], v, before(z - 1), v);
    });
    before = (z) => row[z];
  }
  for (let z = 0; z < 5; z += 1) b.link(before(z), upper(0, z));
  b.stair(36, 7, 0, 2, hall(0, 4), upper(5, 4));
  const street = b.door(-1, 0, 2, hall(0, 2)), base = b.base([street], [0, 2]);
  assert.deepEqual(base.groups.map((g) => g.kind).sort(), ["door", "door", "stair"], "one street door, one ramp, one stair");
  const ramp = base.groups.findIndex((g) => g.kind === "door" && g.storeys.has(1));
  assert.equal(base.groups[ramp].nodes.length, 5, "its whole head");
  const { view } = closeExits(base, new Set([ramp])), field = exitField(view);
  // Upstairs everyone now takes the stair; with the stair closed too, nobody has a way.
  assert.equal(field.exit[upper(5, 0)], base.groups.findIndex((g) => g.kind === "stair"));
  assert.ok(Number.isFinite(field.dist[upper(1, 0)]));
  const both = exitField(closeExits(base, new Set([ramp, base.groups.findIndex((g) => g.kind === "stair")])).view);
  assert.equal(both.dist[upper(5, 0)], Infinity);
  const one = closing(base, base.groups[ramp].label);
  assert.equal(one.roomsCutOff, 0);
  assert.equal(closing(base, base.groups.find((g) => g.storeys.has(0) && g.kind === "door").label).roomsCutOff, 2, "both ways come down to the one street door");
});
