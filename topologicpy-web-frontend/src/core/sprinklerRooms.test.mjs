// Run with: node --test src/core/sprinklerRooms.test.mjs
// What the sprinkler layout reads of a room (its whole floor, the ceiling over
// each head) and where heads stand in a model without rooms.
import assert from "node:assert/strict";
import { test } from "node:test";

import { roomsOfNodes } from "./egressMap.js";
import { footprintIndex, roomsFromSpaces as zoneRooms } from "./rooms.js";
import { floorsFromSpaces } from "./spaceFloors.js";
import { layoutRooms, layoutStoreys, obstructionFromMesh, roomsFromSpaces } from "./sprinklers.js";

/**
 * A closed space from plan rectangles [a0, b0, a1, b1, floor], each with its
 * own floor height (a number, or a function of the place) under one flat top,
 * wound outwards and turned about the up axis.
 */
function space(itemId, parts, top, turn = 0) {
  const c = Math.cos(turn), s = Math.sin(turn);
  const positions = [], indices = [];
  for (const [a0, b0, a1, b1, z] of parts) {
    const at = typeof z === "function" ? z : () => z;
    const k = positions.length / 3;
    const corners = [[a0, b0], [a1, b0], [a1, b1], [a0, b1]];
    for (const [a, b] of corners) positions.push(a * c - b * s, at(a, b), a * s + b * c);
    for (const [a, b] of corners) positions.push(a * c - b * s, top, a * s + b * c);
    indices.push(k, k + 1, k + 2, k, k + 2, k + 3, k + 4, k + 6, k + 5, k + 4, k + 7, k + 6);
  }
  return { itemId, positions: Float32Array.from(positions), indices: Uint32Array.from(indices) };
}
const slab = (a0, b0, a1, b1, under, thick = 0.2) => space("slab", [[a0, b0, a1, b1, under]], under + thick);
const near = (a, b, eps = 1e-4) => Math.abs(a - b) <= eps;
const checkOf = (laid, id, key) => laid.rooms.find((r) => r.id === id).checks.find((c) => c.id === key);
const headsOf = (laid, id) => laid.heads.filter((h) => h.room === id);

test("a floor with a stage, a sunken door niche or a ramp is read whole, not only its lowest centimetres", () => {
  const spaces = [
    space(1, [[0, 0, 10, 8, 0], [10, 0, 16, 8, 0.6]], 6), // a stage
    space(2, [[20, 0, 30, 8, 0], [24, -0.16, 25, 0, -0.15]], 2.75), // a door niche
    space(3, [[40, 0, 45, 5, 0], [45, 0, 60, 5, (a) => (a - 45) * 0.15]], 5), // a ramp
    space(4, [[70, 0, 80, 8, 0]], 3), // a level room
  ];
  const rooms = roomsFromSpaces(spaces);
  assert.deepEqual(rooms.map((r) => Math.round(r.area * 10) / 10), [128, 80.2, 100, 80]);
  for (const r of rooms) assert.ok(near(r.floor, 0), `room ${r.id}: the level most of its floor lies at, not ${r.floor}`);
  assert.ok(!rooms[3].floorHeights, "a level room is read as before");
  const laid = layoutRooms(rooms);
  assert.ok(headsOf(laid, 1).some((h) => h.position[0] > 10), "heads over the stage");
  assert.ok(headsOf(laid, 2).length >= 4, "heads over the room, not over its niche");
  assert.ok(headsOf(laid, 3).some((h) => h.position[0] > 55), "heads over the ramp");
  // The two-zone rooms and the fire grid's floors read the same.
  assert.deepEqual(zoneRooms(spaces).map((r) => Math.round(r.floorArea * 10) / 10), [128, 80.2, 100, 80]);
  assert.deepEqual(floorsFromSpaces(spaces).map((m) => Math.round((Math.max(...m.positions.filter((_, i) => i % 3 === 1)) + 0.3) * 100) / 100), [0.9, 0.3, 2.55, 0.3], "a floor at the stage and up the ramp");
});

test("on a stage or a ramp a person is in the room, and a store under a ramp is not part of the ramp", () => {
  const spaces = [
    space(1, [[0, 0, 4, 5, 0], [4, 0, 20, 5, (a) => (a - 4) * 0.2]], 6), // up 3.2 m
    space(2, [[14, 0.5, 19, 4.5, 0]], 1.95),
  ];
  const rooms = roomsFromSpaces(spaces);
  const graph = { nodes: Float32Array.from([18, 2.8 + 0.75, 2.5, 18, 0.75, 2.5]), upAxis: "y", agentHeight: 0.75 };
  assert.deepEqual([...roomsOfNodes(graph, rooms)], [0, 1], "one on the ramp, one in the store under it");
  const zones = footprintIndex(zoneRooms(spaces));
  assert.deepEqual([zones.roomAt(18, 2.5, 2.8), zones.roomAt(18, 2.5, 0), zones.roomAt(2, 2.5, 0)], [0, 1, 0], "the two-zone model too");
  const laid = layoutRooms(rooms);
  assert.ok(headsOf(laid, 2).length > 0, "the store keeps its heads");
});

test("a space with no bottom is not given its ceiling as its floor", () => {
  const closed = space(1, [[0, 0, 6, 5, 0]], 3);
  const lid = { ...closed, indices: closed.indices.slice(6) };
  // One bottom corner is left in the mesh, so its lowest point is known.
  assert.match(roomsFromSpaces([lid])[0].problem, /no horizontal faces at the bottom/);
});

test("a void over a room opens it only where no slab lies between them", () => {
  const names = new Map([[1, "Bedroom"], [2, "Void"], [3, "Lobby"], [4, "Open to below"], [5, "Store"], [6, "Roof void"]]);
  const spaces = [0, 10, 20].flatMap((a, k) => [space(2 * k + 1, [[a, 0, a + 6, 5, 0]], 2.7), space(2 * k + 2, [[a, 0, a + 6, 5, 2.9]], 5)]);
  const overhead = [slab(-0.2, -0.2, 6.2, 5.2, 2.7), slab(-1, -1, 27, 6, 5)];
  const laid = layoutRooms(roomsFromSpaces(spaces, { names, overhead }));
  assert.ok(headsOf(laid, 1).length > 0, "a slab between: the bedroom keeps its heads");
  assert.equal(headsOf(laid, 3).length, 0, "open to the void: the atrium's heads cover it");
  assert.ok(headsOf(laid, 5).length > 0, "a roof void is part of the construction, its slab drawn or not");
  // "Void over Lobby" is the opening over the lobby; "void over the ceiling" is a cavity.
  const named = (name) => headsOf(layoutRooms(roomsFromSpaces(spaces, { names: new Map(names).set(6, name), overhead })), 5).length;
  assert.equal(named("Void over Lobby"), 0);
  assert.equal(named("Void above kitchen"), 0);
  assert.ok(named("Void over suspended ceiling") > 0);
});

test("under a sloping roof each head hangs under its own place, and the deflector check cannot tell", () => {
  for (const turn of [0, 0.5]) {
    const c = Math.cos(turn), s = Math.sin(turn);
    // From 3 m at a = 0 to 7 m at a = 12.
    const roof = { positions: Float32Array.from([[-1, -1], [13, -1], [13, 9], [-1, 9]].flatMap(([a, b]) => [a * c - b * s, 3 + a / 3, a * s + b * c])), indices: Uint32Array.from([0, 1, 2, 0, 2, 3]) };
    const laid = layoutRooms(roomsFromSpaces([space(5, [[0, 0, 12, 8, 0]], 8, turn)], { overhead: [roof] }));
    assert.equal(laid.heads.length, 6, "as many heads as before");
    for (const h of laid.heads) {
      const a = h.position[0] * c + h.position[2] * s;
      assert.ok(near(h.position[1], 3 + a / 3 - 0.13, 0.01), `the head at ${a.toFixed(1)} m hangs at ${h.position[1].toFixed(2)} m`);
    }
    assert.equal(checkOf(laid, 5, "deflector").status, "cannot tell");
    assert.match(checkOf(laid, 5, "deflector").text, /over 6 of 6 heads the ceiling slopes or steps/);
    assert.equal(laid.rooms[0].placement, "cannot tell");
  }
  // A level slab, with a light's hole of 0.3 m in the ceiling over one head: smooth, and a pass.
  const ceiling = space("ceiling", [[-1, -1, 1.9, 7, 2.7], [2.2, -1, 9, 7, 2.7], [1.9, -1, 2.2, 1.35, 2.7], [1.9, 1.65, 2.2, 7, 2.7]], 2.72);
  const laid = layoutRooms(roomsFromSpaces([space(6, [[0, 0, 8, 6, 0]], 3)], { overhead: [slab(-1, -1, 9, 7, 3.4)], ceilings: [ceiling] }));
  assert.ok(laid.heads.every((h) => near(h.position[1], 2.7 - 0.13)));
  assert.equal(checkOf(laid, 6, "deflector").status, "pass");
});

test("an L-shaped room does not take the ceiling of the room it wraps", () => {
  // The arms 4 m and 2.4 m wide, then both 2 m: none of the five points is in the hall.
  for (const [x, z] of [[2.4, 4], [2, 2]]) {
    const hall = space(1, [[0, 0, 12, z, 0], [0, z, x, 12, 0]], 4);
    const inner = space(2, [[x + 0.2, z + 0.2, 12, 12, 0]], 2.4);
    const rooms = roomsFromSpaces([hall, inner], { overhead: [slab(-1, -1, 13, 13, 4), slab(x + 0.1, z + 0.1, 12.1, 12.1, 2.4)] });
    assert.ok(near(rooms[0].ceiling, 4), `the hall's own ceiling, not ${rooms[0].ceiling}`);
    assert.ok(near(rooms[1].ceiling, 2.4));
  }
});

test("heads moved clear of a beam stay under the ceiling they hang from", () => {
  // A roof rising over the room's length, and a beam under it beside one head.
  const roof = { positions: Float32Array.from([-1, 3, -1, 13, 5.8, -1, 13, 5.8, 9, -1, 3, 9]), indices: Uint32Array.from([0, 1, 2, 0, 2, 3]) };
  const rooms = roomsFromSpaces([space(1, [[0, 0, 12, 8, 0]], 8)], { overhead: [roof] });
  const at = (a) => 3 + (a + 1) / 5;
  const beam = obstructionFromMesh([{ ...space(9, [[5.7, 1.4, 6.3, 1.7, at(6) - 0.5]], at(6) - 0.05), type: "IFCBEAM", itemId: 9 }], { upAxis: "y" });
  const laid = layoutRooms(rooms, { obstructions: [{ ...beam, kind: "beam", structural: true }] });
  for (const h of laid.heads) assert.ok(Math.abs(h.position[1] - (at(h.position[0]) - 0.13)) < 0.06, `${h.position} hangs under the roof at its own place`);
});

test("the storey above's suspended ceiling is not this room's", () => {
  // 3 m high under a slab at 3.4 m, in a model that draws its ceilings; the next storey's is at 6 m.
  const rooms = roomsFromSpaces([space(1, [[0, 0, 8, 6, 0]], 3)], { overhead: [slab(-1, -1, 9, 7, 3.4)], ceilings: [slab(-1, -1, 9, 7, 6, 0.05)] });
  assert.ok(near(rooms[0].ceiling, 3.4), `open to its own slab at 3.4 m, not ${rooms[0].ceiling}`);
  const laid = layoutRooms(rooms);
  assert.ok(laid.heads.length > 0 && laid.heads.every((h) => near(h.position[1], 3.4 - 0.13)));
});

test("a balcony drawn as high as its parapet hangs its heads from the slab over it, or says it cannot tell", () => {
  const balcony = [space(1, [[0, 0, 6, 2, 0]], 1)];
  const under = layoutRooms(roomsFromSpaces(balcony, { overhead: [slab(-1, -1, 7, 3, 2.8)] }));
  assert.ok(under.heads.length > 0 && under.heads.every((h) => near(h.position[1], 2.8 - 0.13)), "never at 0.87 m");
  for (const opts of [{ overhead: [slab(-1, -1, 7, 3, 9)] }, {}]) {
    const far = layoutRooms(roomsFromSpaces(balcony, opts));
    assert.equal(far.heads.length, 0);
    assert.equal(far.rooms[0].status, "cannot tell");
    assert.match(far.rooms[0].checks[0].text, /only 1\.00 m high/);
  }
});

/** A storey's walkable lattice, `keep(x, z)` true where there is floor, with walls [x0, z0, x1, z1] and links across them blocked. */
function storey(nx, nz, walls, keep = () => true, door = () => false) {
  const step = 0.5, id = new Map(), nodes = [], kinds = [], edges = [], blocked = [];
  for (let j = 0; j < nz; j += 1) {
    for (let i = 0; i < nx; i += 1) {
      const x = (i + 0.5) * step, z = (j + 0.5) * step;
      if (!keep(x, z)) continue;
      id.set(`${i},${j}`, nodes.length / 3);
      nodes.push(x, 0.75, z);
      kinds.push(door(x, z) ? 2 : 0);
    }
  }
  const cross = ([a, b, c, d], [e, f, g, h]) => {
    const side = (px, pz, qx, qz, rx, rz) => Math.sign((qx - px) * (rz - pz) - (qz - pz) * (rx - px));
    return side(a, b, c, d, e, f) !== side(a, b, c, d, g, h) && side(e, f, g, h, a, b) !== side(e, f, g, h, c, d);
  };
  for (const [key, a] of id) {
    const [i, j] = key.split(",").map(Number);
    for (const [di, dj] of [[1, 0], [0, 1]]) {
      const b = id.get(`${i + di},${j + dj}`);
      if (b === undefined) continue;
      edges.push(a, b);
      const line = [nodes[a * 3], nodes[a * 3 + 2], nodes[b * 3], nodes[b * 3 + 2]];
      blocked.push(walls.some((w) => cross(w, line)) ? 1 : 0);
    }
  }
  const sections = walls.length ? [{ key: 8, segs: Float64Array.from(walls.flat()), owners: Int32Array.from(walls, (_, i) => i) }] : [];
  return { graph: { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), blocked: Uint8Array.from(blocked), kinds: Uint8Array.from(kinds), upAxis: "y", agentHeight: 0.75, spacing: step, sections }, cross };
}

/** Places with no head within 2.3 m along both axes on their side of the walls. */
function unseen({ graph, cross }, walls, heads) {
  const out = [];
  for (let v = 0; v < graph.kinds.length; v += 1) {
    if (graph.kinds[v]) continue;
    const x = graph.nodes[v * 3], z = graph.nodes[v * 3 + 2];
    if (!heads.some(({ position: [a, , b] }) => Math.max(Math.abs(a - x), Math.abs(b - z)) <= 2.3 && !walls.some((w) => cross(w, [x, z, a, b])))) out.push([x, z]);
  }
  return out;
}

test("with no rooms, every place has a head on its side of the walls, and none stands in a wall or a courtyard", () => {
  // Six rooms of 5 x 4 m beside a corridor 2 m wide, a door in each.
  const walls = [[0, 4, 1.99, 4]], doors = [];
  for (let k = 0; k < 6; k += 1) {
    if (k) walls.push([k * 5, 0, k * 5, 4]);
    doors.push(k * 5 + 2.5);
    walls.push([k * 5 + 3.01, 4, k < 5 ? k * 5 + 6.99 : 30, 4]);
  }
  const rooms = storey(60, 12, walls, () => true, (x, z) => z > 3.5 && z < 4 && doors.some((d) => Math.abs(d - x) < 0.5));
  const laid = layoutStoreys(rooms.graph, [0], "light");
  assert.deepEqual(unseen(rooms, walls, laid.heads), []);
  for (let k = 0; k < 6; k += 1) assert.ok(laid.heads.some((h) => h.position[2] < 4 && Math.floor(h.position[0] / 5) === k), `a head in room ${k + 1}`);
  assert.ok(laid.heads.length <= 2 * 6 + 8, `no more than the rooms and the corridor need (${laid.heads.length})`);
  const status = (l, key) => l.storeys[0].checks.find((c) => c.id === key);
  assert.equal(status(laid, "coverage").status, "pass");
  assert.equal(status(laid, "between").status, "pass");
  // No walls on the graph: a wall between a place and its head cannot be ruled out.
  const blind = layoutStoreys({ ...rooms.graph, sections: [], _straight: undefined }, [0], "light");
  assert.equal(status(blind, "coverage").status, "cannot tell");

  // A corridor 3 m wide round a courtyard.
  const court = [[3, 3, 13, 3], [13, 3, 13, 9], [13, 9, 3, 9], [3, 9, 3, 3]];
  const inside = (x, z) => x > 3 && x < 13 && z > 3 && z < 9;
  const ring = storey(32, 24, court, (x, z) => !inside(x, z));
  const round = layoutStoreys(ring.graph, [0], "light");
  assert.deepEqual(unseen(ring, court, round.heads), []);
  assert.ok(round.heads.every((h) => !inside(h.position[0], h.position[2])), "no head over the courtyard");
  for (const side of [(x, z) => z < 3, (x, z) => z > 9, (x) => x < 3, (x) => x > 13]) assert.ok(round.heads.some((h) => side(h.position[0], h.position[2])), "heads on all four sides");
});
