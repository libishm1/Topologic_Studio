// Run with: node --test src/core/routesPastStairsAndDoors.test.mjs
// Where the walking grid lets people through: under a stair, beside a door, out of a sealed room.
import assert from "node:assert/strict";
import { test } from "node:test";
import { alternativeRoutes } from "./alternatives.js";
import { buildingGraph } from "./buildings.js";
import { codeCheck } from "./codeCheck.js";
import { describeFacts } from "./describeFacts.js";
import { runFire } from "./fire.js";
import { KIND_FLOOR, buildLatticeGraph } from "./lattice.js";
import { gridText } from "./lostFloor.js";
import { performanceCheck } from "./performanceCheck.js";
import { astar, astarToAny, findRoute, snap } from "./route.js";
import { STAIR_HEADROOM } from "./underStairs.js";
import { summarizeResults } from "./workflowMode.js";

/** A box mesh, y up. */
function box(x0, y0, z0, x1, y1, z1, itemId) {
  const v = [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]];
  return { itemId, positions: Float32Array.from(v.flat()), indices: Uint32Array.from([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 5, 1, 0, 4, 5, 1, 6, 2, 1, 5, 6, 2, 7, 3, 2, 6, 7, 3, 4, 0, 3, 7, 4]) };
}
const build = (parts) => {
  const g = buildLatticeGraph({ upAxis: "y", spacing: 0.5, agentHeight: 0.75, ...parts });
  return { ...g, nodes: g.points, doors: g.doorReport, upAxis: "y", agentHeight: 0.75 };
};
const at = (g, v) => [...g.nodes.slice(v * 3, v * 3 + 3)];
/** The floor places inside a rectangle of plan at y = `level`. */
const placesIn = (g, x0, z0, x1, z1, level = 0) =>
  Array.from({ length: g.nodes.length / 3 }, (_, v) => v).filter((v) => g.kinds[v] === KIND_FLOOR && g.nodes[v * 3] > x0 && g.nodes[v * 3] < x1 && g.nodes[v * 3 + 2] > z0 && g.nodes[v * 3 + 2] < z1 && Math.abs(g.nodes[v * 3 + 1] - 0.75 - level) < 0.1);
/** Four walls round a floor from (0, 0) to (w, d), 0.2 m thick, the floor and a roof. */
const shell = (w, d) => ({
  roofMeshes: [box(0, 6, 0, w, 6.2, d, 9)],
  floors: [box(0, -0.2, 0, w, 0, d, 1)],
  walls: [box(-0.2, 0, -0.2, 0, 3, d + 0.2, 2), box(w, 0, -0.2, w + 0.2, 3, d + 0.2, 3), box(0, 0, -0.2, w, 3, 0, 4), box(0, 0, d, w, 3, d + 0.2, 5)],
});

const RISE = 3 / 18, GOING = 0.28;
/** A flight up along x from x0, solid down to the floor or 0.2 m thick. */
const flight = (x0, z0, z1, solid = true) => Array.from({ length: 17 }, (_, i) => box(x0 + i * GOING, solid ? 0 : Math.max(0, (i + 1) * RISE - 0.2), z0, x0 + (i + 1) * GOING, (i + 1) * RISE, z1, 30));

test("a solid stair from wall to wall closes the corridor it stands in", () => {
  for (const [spacing, from] of [[0.5, 14], [1, 14], [2, 14], [2, 14.13], [2, 15.95]]) {
    const world = (stairs) => build({ ...shell(40, 5), stairs, spacing });
    const ask = (g) => findRoute(g, [36, 0.75, 2], [4, 0.75, 2]);
    assert.equal(ask(world([])).found, true);
    const g = world(flight(from, 0, 5));
    assert.equal(ask(g).found, false, `${spacing} m grid, the flight from ${from} m`);
    assert.match(ask(g).note, /separate parts/);
    assert.ok(placesIn(g, 24, 0, 40, 5).length > 5, "the floor behind the stair stays, as floor that reaches no exit");
  }
  // A steep one, whose low treads lie between two rows of a 1.5 m grid.
  const steep = (z, x = 13.4) => Array.from({ length: 14 }, (_, i) => box(x + i * 0.24, 0, 0, x + (i + 1) * 0.24, (i + 1) * 0.18, z, 30));
  assert.equal(findRoute(build({ ...shell(40, 5), stairs: steep(5), spacing: 1.5 }), [36, 0.75, 1.5], [4.5, 0.75, 1.5]).found, false);
  // Where a lane beside it is free, one that no row of the grid lies in, the way past stays.
  for (const [spacing, wide, z, x] of [[1.5, 4.3, 3.1, 13.4], [2, 3.9, 2.4, 12.4]]) assert.equal(findRoute(build({ ...shell(40, wide), stairs: steep(z, x), spacing }), [36, 0.75, spacing], [6, 0.75, spacing]).found, true, `a free lane on a ${spacing} m grid`);
});

test("people walk round a flight and under its high end, not through it", () => {
  const g = build({ ...shell(14, 8), stairs: flight(4, 3, 4.2, false) });
  // From one side of the low treads to the other.
  const r = findRoute(g, [4.9, 0.75, 2.5], [4.9, 0.75, 4.7]);
  assert.equal(r.found, true);
  assert.ok(r.length > 3.5, `round the foot, not 2.2 m through the treads: ${r.length}`);
  for (const v of placesIn(g, 4, 3, 4 + 17 * GOING, 4.2)) {
    const tread = Math.ceil((g.nodes[v * 3] - 4) / GOING - 1e-6) * RISE;
    assert.ok(tread <= 0.25 + 1e-6 || tread >= STAIR_HEADROOM, `a place under a tread ${tread} m up`);
  }
  assert.ok(placesIn(g, 6.5, 3, 8.6, 4.2).length > 0, "the floor under the high end stays");
  const under = findRoute(g, [7.9, 0.75, 2.5], [7.9, 0.75, 4.7]);
  assert.ok(under.length < 2.5, `${under.length} m straight under the high end`);
});

test("the dead space under the high end of a flight is dropped, floor cut off behind one is not", () => {
  // A passage 1.4 m wide that ends under the flight, then one that goes on 2.4 m behind it.
  const under = build({ ...shell(4 + 17 * GOING, 1.4), stairs: flight(4, 0, 1.4, false) });
  assert.equal(placesIn(under, 4.6, 0, 9, 1.4).length, 0, "nobody is counted there, and no storey is asked how they get out");
  assert.ok(placesIn(under, 0, 0, 4, 1.4).length > 10);
  const behind = build({ ...shell(6.4 + 8 * GOING, 1.4), stairs: flight(4, 0, 1.4).slice(0, 8) });
  assert.ok(placesIn(behind, 4 + 8 * GOING, 0, 9, 1.4).length > 8, "someone may stand there: it shows as reaching no exit");
});

test("a room with walls all round and no door stays on the graph when a stair passes over it", () => {
  // 3.4 x 2 m under the high treads and the landing, 2.7 m up: it was cut off before the stair was, so the storey cannot be told.
  const s = shell(14, 8), rise = 2.7 / 18;
  const stairs = [...Array.from({ length: 17 }, (_, i) => box(4 + i * GOING, Math.max(0, (i + 1) * rise - 0.2), 6, 4 + (i + 1) * GOING, (i + 1) * rise, 8, 30)), box(4 + 17 * GOING, 2.5, 6, 11.5, 2.7, 8, 30)];
  const room = [box(7.9, 0, 5.9, 8, 3, 8, 11), box(11.4, 0, 5.9, 11.5, 3, 8, 12), box(7.9, 0, 5.8, 11.5, 3, 5.9, 13)];
  const g = build({ ...s, walls: [...s.walls, ...room], stairs });
  assert.ok(placesIn(g, 8, 6, 11.4, 8).length > 15);
  // The same with the room reaching down to the low treads, some of its own floor left out.
  const low = build({ ...s, walls: [...s.walls, box(5, 0, 5.9, 5.1, 3, 8, 11), ...room.slice(1, 2), box(5, 0, 5.8, 11.5, 3, 5.9, 13)], stairs });
  assert.ok(placesIn(low, 5.1, 6, 11.4, 8).length > 15);
});

test("the door of a low cupboard under a stair does not open to the open air", () => {
  // A cupboard about a metre high under the treads: no one stands in it, but its floor is there.
  const treads = [0.85, 0.95, 1.05, 1.15].map((h, k) => box(4, h - 0.05, k * 0.5, 5.4, h, (k + 1) * 0.5, 30));
  const cupboard = [box(3.9, 0, 0, 4, 1, 2, 11), box(5.4, 0, 0, 5.5, 1, 2, 12), box(3.9, 0, 2, 4.3, 1, 2.1, 13), box(5.1, 0, 2, 5.5, 1, 2.1, 14)];
  const s = shell(10, 8);
  const g = build({ ...s, walls: [...s.walls, ...cupboard], stairs: treads, doors: [box(4.3, 0, 2, 5.1, 0.78, 2.1, 20)] });
  assert.equal(placesIn(g, 4, 0, 5.4, 2).length, 0, "no place in the cupboard");
  assert.ok(g.doors[0].sides.every((k) => k > 0), `floor on both sides: ${g.doors[0].sides}`);
});

test("a wall far from the building, or kilometres long, does not slow the build", () => {
  const house = shell(8, 10), u = Math.SQRT1_2;
  const long = box(0, 0, 0, 1, 3, 1, 6);
  // 3 km of wall on the slant, from 20 m off.
  const plan = [[20, 20], [20 + 3000 * u, 20 + 3000 * u], [20 + 3000 * u - 0.2 * u, 20 + 3000 * u + 0.2 * u], [20 - 0.2 * u, 20 + 0.2 * u]];
  long.positions = Float32Array.from([...plan.map(([x, z]) => [x, 0, z]), ...plan.map(([x, z]) => [x, 3, z])].flat());
  for (const stray of [box(500000, 0, 5, 500004, 3, 5.2, 6), box(5, 0, 500000, 5.2, 3, 500004, 6), long]) {
    const t = performance.now();
    const g = build({ ...house, walls: [...house.walls, stray] });
    assert.ok(performance.now() - t < 2000, `${Math.round(performance.now() - t)} ms`);
    assert.ok(placesIn(g, 0, 0, 8, 10).length > 300);
  }
});

/** Two rooms, z under and over a wall at z = 4.6 to 4.8, and a door in it 0.8 m wide from x = 5.05. */
const DOOR = [box(5.05, 0, 4.6, 5.85, 2.1, 4.8, 20)];
const twoRooms = (extra = []) => {
  const s = shell(10, 10);
  return { floors: s.floors, roofMeshes: s.roofMeshes, doors: DOOR, walls: [...s.walls, box(0, 0, 4.6, 5.05, 3, 4.8, 6), box(5.85, 0, 4.6, 10, 3, 4.8, 7), ...extra] };
};
/** Whether a link crosses the solid of the wall with the door, or `more` boxes [x0, z0, x1, z1], in plan. */
const throughSolid = (g, e, more = [], own = [[0, 4.6, 5.05, 4.8], [5.85, 4.6, 10, 4.8]]) => {
  const [ax, , az] = at(g, g.edges[e * 2]), [bx, , bz] = at(g, g.edges[e * 2 + 1]);
  for (let f = 0.005; f < 1; f += 0.005) {
    const x = ax + (bx - ax) * f, z = az + (bz - az) * f;
    if ([...own, ...more].some(([x0, z0, x1, z1]) => x > x0 + 0.01 && x < x1 - 0.01 && z > z0 + 0.01 && z < z1 - 0.01)) return true;
  }
  return false;
};

test("on a 1 m grid a door is entered through its opening, not beside its jamb", () => {
  const g = build({ ...twoRooms(), spacing: 1 });
  const open = Array.from({ length: g.edges.length / 2 }, (_, e) => e).filter((e) => !g.blocked[e]);
  assert.equal(findRoute(g, [5, 0.75, 1], [5, 0.75, 9]).found, true);
  assert.deepEqual(open.filter((e) => throughSolid(g, e)).map((e) => [at(g, g.edges[e * 2]), at(g, g.edges[e * 2 + 1])]), []);
  assert.equal(g.throughWall, null);
});

test("a link kept through a second wall is marked, and the route and the graph say so", () => {
  // Behind the door a closet 0.5 m deep, which the 1 m grid has no place in, and no other way into the far room.
  const back = [box(0, 0, 3.9, 10, 3, 4.1, 8)], solid = [[0, 3.9, 10, 4.1]];
  const g = build({ ...twoRooms(back), spacing: 1 });
  const crossing = Array.from({ length: g.edges.length / 2 }, (_, e) => e).filter((e) => !g.blocked[e] && throughSolid(g, e, solid));
  assert.ok(crossing.length > 0);
  for (const e of crossing) assert.equal(g.throughWall[e], 1);
  assert.equal(g.stats.doorsThroughWall, 1);
  const r = findRoute(g, [5, 0.75, 1], [5, 0.75, 9]);
  assert.equal(r.found, true);
  assert.match(r.note, /runs through a wall there.*finer spacing/);
  for (const method of ["distinct", "yen"]) assert.match(alternativeRoutes(g, [5, 0.75, 1], [5, 0.75, 9], { method }).routes[0].note, /runs through a wall there/);
  assert.equal(findRoute(g, [5, 0.75, 6], [5, 0.75, 9]).note, null, "not on a route that stays in its room");
  assert.match(gridText({ spacing: 1, doorsThroughWall: 1 }, 1), /^At 1 door the 1.00 m grid has no point in the space behind the door, so routes there run through a wall. Build at 0.5 m or finer\.$/);
  assert.equal(gridText({ spacing: 0.5, doorsThroughWall: 0 }, 0.5), null);
  // Where the grid was made coarser to fit, a finer one cannot be asked for.
  assert.doesNotMatch(gridText({ spacing: 0.8, coarsened: true, doorsThroughWall: 1 }, 0.5), /Build at/);
  // At 0.5 m the closet has its places, and the far room is seen to have no door.
  const fine = build(twoRooms(back));
  assert.equal(fine.throughWall, null);
  assert.equal(findRoute(fine, [5, 0.75, 1], [5, 0.75, 9]).found, false);
});

test("the route during a fire says it runs through a wall too", async () => {
  const g = build({ ...twoRooms([box(0, 0, 3.9, 10, 3, 4.1, 8)]), spacing: 1 }), n = g.nodes.length / 3;
  const during = (useWalls) =>
    new Promise((resolve) => {
      runFire(g, { model: "zone", zoneFrames: [new Float64Array(n).fill(20)].values(), firePoint: at(g, 0), startPoint: [5, 0.75, 1], exitPoint: [5, 0.75, 9], delayMs: 0, reroute: true, interval: 1, useWalls }, { onMessage: (m) => m.type === "path_update" && resolve(m) });
    });
  assert.match((await during(true)).note, /runs through a wall there/);
  assert.equal((await during(false)).note, null);
});

test("the code check cannot tell for floor whose only way out is a link through a wall", () => {
  const back = [box(0, 0, 3.9, 10, 3, 4.1, 8)], street = box(-0.2, 0, 8, 0, 2.1, 9, 21);
  const check = (extra, spacing) => {
    const s = twoRooms(extra), g = build({ ...s, doors: [...s.doors, street], spacing });
    return codeCheck(g, { exits: [g.doors[1].node], levels: [0], useWalls: true });
  };
  const c = check(back, 1), found = c.storeys[0].checks.find((k) => k.id === "coarse");
  assert.equal(found.status, "cannot tell");
  assert.match(found.text, /^\d+ of \d+ places get out only by a door whose link runs through a wall: .*at a finer spacing$/);
  assert.match(summarizeResults({ codeResult: c }).codeSummary, /^Cannot tell: .*grid too coarse at a door/);
  assert.match(JSON.stringify(describeFacts({ egress: c, codeChecked: true })), /code check: walk pass, number of exits pass, a way out through a wall beside a door \(the grid is too coarse there\) cannot tell/);
  for (const [extra, spacing] of [[[], 1], [back, 0.5]]) assert.equal(check(extra, spacing).storeys[0].checks.find((k) => k.id === "coarse"), undefined);
});

test("the code check cannot tell when only a link through a wall joins a room to the other room's exit", () => {
  const back = [box(0, 0, 3.9, 10, 3, 4.1, 8)], near = box(-0.2, 0, 1, 0, 2.1, 2, 21), far = box(-0.2, 0, 8, 0, 2.1, 9, 22);
  const check = (extra, spacing) => {
    const s = twoRooms(extra), g = build({ ...s, doors: [...s.doors, near, far], spacing });
    return codeCheck(g, { exits: [g.doors[1].node, g.doors[2].node], levels: [0], useWalls: true }).storeys[0].checks.find((k) => k.id === "coarse");
  };
  const found = check(back, 1);
  assert.equal(found?.status, "cannot tell");
  assert.match(found.text, /^parts of this storey are joined only by a door whose link runs through a wall, so an exit on one side may not serve the other: .*at a finer spacing$/);
  for (const [extra, spacing] of [[[], 1], [back, 0.5]]) assert.equal(check(extra, spacing), undefined);
});

test("the performance check cannot pass a storey whose people can only walk out through a wall", () => {
  const back = [box(0, 0, 3.9, 10, 3, 4.1, 8)], street = box(-0.2, 0, 8, 0, 2.1, 9, 21);
  const check = (extra, latest, o = {}) => {
    const s = twoRooms(extra), g = build({ ...s, doors: [...s.doors, street], spacing: 1 });
    return performanceCheck(g, new Float64Array(g.nodes.length / 3).fill(latest), { exits: [g.doors[1].node], levels: [0], horizon: 900, step: 1, detection: 30, alarm: 0, pre1: 30, pre99: 120, ...o });
  };
  const c = check(back, 800);
  assert.equal(c.status, "cannot tell");
  assert.match(c.storeys[0].text, /; cannot tell for \d+ places whose walk out takes a door link that runs through a wall: build the graph at a finer spacing$/);
  assert.equal(check([], 800).status, "pass");
  assert.equal(check(back, 800, { useWalls: false }).status, "pass", "walls off: nothing stands in the way");
  assert.equal(check(back, 10).status, "fail", "a fail stays one");
});

test("a link from a door into the room beside the one it opens to is marked too", () => {
  // The wall with the door at z = 5.6 to 5.8, the door's middle at x = 5.05, and a cross wall that starts 5 cm past its jamb.
  const s = shell(10, 10), cross = [4.55, 5.8, 4.6, 10];
  const parts = (to) => ({ floors: s.floors, roofMeshes: s.roofMeshes, doors: [box(4.65, 0, 5.6, 5.45, 2.1, 5.8, 20)], walls: [...s.walls, box(0, 0, 5.6, 4.65, 3, 5.8, 6), box(5.45, 0, 5.6, 10, 3, 5.8, 7), ...(to ? [box(cross[0], 0, cross[1], cross[2], 3, to, 8)] : [])] });
  const over = (g) => Array.from({ length: g.edges.length / 2 }, (_, e) => e).filter((e) => !g.blocked[e] && throughSolid(g, e, [cross], []));
  const g = build({ ...parts(10), spacing: 1.5 });
  assert.ok(over(g).length > 0, "the grid has no place nearer than the next room's");
  for (const e of over(g)) assert.equal(g.throughWall?.[e], 1, `${at(g, g.edges[e * 2])} to ${at(g, g.edges[e * 2 + 1])}`);
  assert.match(findRoute(g, [4.5, 0.75, 1.5], [4.5, 0.75, 9]).note, /runs through a wall there/);
  // Without the cross wall the same place is a step round the jamb.
  assert.equal(build({ ...parts(0), spacing: 1.5 }).throughWall, null);
});

test("a walk short enough only by a link through a wall is not called short enough", () => {
  // Two rows of 50 places 3 m apart, joined at the far end; the exit at the near end of one, and there a link across.
  const two = grid(50, 2), edges = [...two.edges].reduce((list, v, k, all) => (k % 2 || (all[k + 1] - v > 1 && v < 49) ? list : [...list, v, all[k + 1]]), []);
  const g = { ...two, nodes: two.nodes.map((x, k) => (k % 3 === 2 ? 3 * x : x)), edges: Uint32Array.from([...edges, 2, 52]), blocked: new Uint8Array(100) };
  assert.equal(g.edges.length, 200);
  const of = (through) => codeCheck({ ...g, throughWall: through ? Uint8Array.from({ length: 100 }, (_, e) => (e === 99 ? 1 : 0)) : null }, { exits: [0], levels: [0], useWalls: true }).storeys[0].checks;
  const check = (list, id) => list.find((k) => k.id === id);
  assert.equal(check(of(false), "travel").status, "pass");
  assert.equal(check(of(false), "coarse"), undefined);
  assert.equal(check(of(true), "coarse")?.status, "cannot tell");
  assert.match(check(of(true), "coarse").text, /^\d+ of \d+ places get out within the limit only by a door whose link runs through a wall: /);
});

test("each building of a model keeps the marks of its own links through a wall", () => {
  const g = { ...grid(6, 1), exterior: new Uint8Array(6), throughWall: Uint8Array.from([1, 0, 0, 0, 1]) };
  const of = Int32Array.from([0, 0, 0, 0, 1, 1]), one = (graph, k) => buildingGraph(graph, { of, nearest: () => k }, k, { levels: [0], storeyOf: new Int32Array(6) }).graph;
  assert.deepEqual([0, 1].map((k) => [...one(g, k).throughWall]), [[1, 0, 0], [1]]);
  assert.equal(one({ ...g, throughWall: null }, 1).throughWall, null);
});

/** A grid of w x h places `s` m apart on one floor, place j * w + i at (i s, 0.75, j s). */
function grid(w, h, s = 1) {
  const nodes = [], edges = [];
  for (let j = 0; j < h; j += 1) for (let i = 0; i < w; i += 1) nodes.push(i * s, 0.75, j * s);
  for (let j = 0; j < h; j += 1) for (let i = 0; i < w; i += 1) {
    if (i < w - 1) edges.push(j * w + i, j * w + i + 1);
    if (j < h - 1) edges.push(j * w + i, j * w + i + w);
  }
  return { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: new Uint8Array(w * h), blocked: new Uint8Array(edges.length / 2), upAxis: "y", agentHeight: 0.75, spacing: s };
}

test("a start in a small sealed room stays in it, and has no route", () => {
  const s = shell(12, 9);
  // A store of 2.2 x 2.2 m with no door: 9 to 16 places at 0.75 m.
  const g = build({ ...s, walls: [...s.walls, box(9.6, 0, 0, 9.8, 3, 2.4, 6), box(9.6, 0, 2.2, 12, 3, 2.4, 7)], spacing: 0.75 });
  const store = placesIn(g, 9.8, 0, 12, 2.2);
  assert.ok(store.length >= 8 && store.length < 20, `${store.length} places`);
  for (const v of store) {
    assert.equal(snap(g, at(g, v)), v);
    const r = findRoute(g, at(g, v), [1, 0.75, 8]);
    assert.equal(r.found, false);
    assert.match(r.note, /separate parts/);
  }
});

test("a point on a place is that place, however small its part; a point beside a scrap goes to the floor", () => {
  const g = grid(10, 10, 0.5), nodes = [...g.nodes], edges = [...g.edges];
  for (let i = 0; i < 4; i += 1) nodes.push(6 + i * 0.5, 0.75, 0);
  for (let i = 0; i < 3; i += 1) edges.push(100 + i, 101 + i);
  const h = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges) };
  assert.equal(snap(h, [6.5, 0.75, 0]), 101);
  assert.ok(snap(h, [6.2, 0.75, 0.1]) < 100);
  assert.equal(findRoute(h, [6.5, 0.75, 0], [0, 0.75, 0]).found, false);
  // Nine places in a row are a room the builder keeps, so a point beside them goes there.
  for (let i = 0; i < 9; i += 1) nodes.push(6 + i * 0.5, 0.75, 3);
  for (let i = 0; i < 8; i += 1) edges.push(104 + i, 105 + i);
  assert.equal(snap({ nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges) }, [6.2, 0.75, 3.1]), 104);
});

test("with walls off the route during a fire ignores them, as Find path does", async () => {
  // A wall between the fourth and fifth columns, open at the first row.
  const g = grid(9, 3);
  for (let e = 0; e < g.blocked.length; e += 1) if (g.edges[e * 2] % 9 === 4 && g.edges[e * 2 + 1] === g.edges[e * 2] + 1 && g.edges[e * 2] > 9) g.blocked[e] = 1;
  const none = { blocked: null };
  assert.equal(astar(g, 18, 26, none).cost, 8, "null is no walls");
  assert.equal(astar(g, 18, 26).cost, 12, "left out is the graph's walls");
  assert.equal(astar(g, 18, 26, { useWalls: false }).cost, 8);
  assert.equal(astarToAny(g, 18, [26], none).cost, 8);
  assert.equal(astarToAny(g, 18, [26]).cost, 12);
  const during = (useWalls) =>
    new Promise((resolve) => {
      runFire(g, { model: "flamescapes", zoneFrames: [new Float64Array(27).fill(20)].values(), firePoint: at(g, 0), startPoint: at(g, 18), exitPoint: at(g, 26), delayMs: 0, reroute: true, interval: 1, useWalls }, { onMessage: (m) => m.type === "path_update" && resolve(m) });
    });
  for (const useWalls of [true, false]) assert.equal((await during(useWalls)).cost, findRoute(g, at(g, 18), at(g, 26), { useWalls }).cost);
});
