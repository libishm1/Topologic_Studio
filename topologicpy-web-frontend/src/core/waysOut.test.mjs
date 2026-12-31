/**
 * Which doors lead out of the building: doors high on a facade, files that
 * mark every door external, storey heights given above sea level, a roof
 * terrace, and what a rooms plan says of its doors.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { codeCheck } from "./codeCheck.js";
import { exitDoors, ifcSemantics } from "./ifcSemantics.js";
import { KIND_DOOR, KIND_FLOOR, KIND_STAIR, buildLatticeGraph } from "./lattice.js";
import { lod1ToEgressGeometry, parseGeoJSONPlan } from "./lod1.js";
import { classifyWalkableElement } from "./walkableFilter.js";

// ---------------------------------------------------------------- a building on a 1 m grid

const LIFT = 0.75;
/** Floors, doors and stairs, `shift` higher in the graph than in the file. Doors: [{itemId, node, sides, rooms}]. */
function building({ shift = 0 } = {}) {
  const nodes = [], kinds = [], edges = [], sky = [], roomless = [], doors = [], flags = [];
  const add = (x, y, z, kind, { open = false, bare = false } = {}) => {
    nodes.push(x, y + shift + LIFT, z);
    kinds.push(kind);
    sky.push(open ? 1 : 0);
    roomless.push(open || bare ? 1 : 0);
    return kinds.length - 1;
  };
  const floor = (w, d, y, { x0 = 0, z0 = 0, ...kind } = {}) => {
    const base = kinds.length, id = (x, z) => base + z * w + x;
    for (let z = 0; z < d; z += 1) for (let x = 0; x < w; x += 1) {
      add(x0 + x, y, z0 + z, KIND_FLOOR, kind);
      if (x) edges.push(id(x - 1, z), id(x, z));
      if (z) edges.push(id(x, z - 1), id(x, z));
    }
    return id;
  };
  /** A door between floor nodes; `beyond` null for nothing. `flag`: what the file says of it. */
  const door = ([x, y, z], inside, beyond = null, flag = {}) => {
    const v = add(x, y, z, KIND_DOOR), itemId = 100 + doors.length;
    edges.push(inside, v);
    if (beyond !== null) edges.push(v, beyond);
    doors.push({ itemId, node: v, sides: [3, beyond === null ? 0 : 3], ...(flag.rooms ? { rooms: flag.rooms } : {}) });
    flags.push({ id: itemId, exit: flag.fire ? "Pset_DoorCommon.FireExit" : flag.external ? "Pset_DoorCommon.IsExternal" : null, external: Boolean(flag.external) });
    return itemId;
  };
  const stair = ([x0, z0], [x1, z1], ya, yb, a, b) => {
    let p = a;
    for (let i = 1; i < 8; i += 1) {
      const v = add(x0 + ((x1 - x0) * i) / 8, ya + ((yb - ya) * i) / 8, z0 + ((z1 - z0) * i) / 8, KIND_STAIR);
      edges.push(p, v);
      p = v;
    }
    edges.push(p, b);
  };
  const open = ({ storeys = null, spaces = [], refHeights, levelShift = shift } = {}) => {
    const graph = {
      nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), blocked: new Uint8Array(edges.length / 2),
      exterior: Uint8Array.from(roomless), openAir: Uint8Array.from(sky), spacing: 1, upAxis: "y", agentHeight: LIFT, levelShift,
    };
    const heights = [...new Set(nodes.filter((_, k) => k % 3 === 1 && kinds[(k - 1) / 3] === KIND_FLOOR))].map((h) => h - LIFT).sort((a, b) => a - b);
    const named = (storeys || heights.map((h) => h - shift)).map((s, k) => (typeof s === "number" ? { name: `L${k}`, elevation: s, declared: s } : s));
    const exits = exitDoors(doors, { doors: flags, storeys: named, spaces, refHeights }, graph);
    const item = new Map(doors.map((d) => [d.node, d.itemId]));
    const result = codeCheck(graph, { exits: exits.final, levels: heights, streetElevation: exits.streetElevation, doubtfulExits: exits.doubtful, exitDoors: exits.final.map(() => ({ widthM: 1, leafM: 1 })) });
    return {
      graph, exits, result,
      final: exits.final.map((v) => item.get(v)),
      doubtful: (exits.doubtful || []).map((d) => [d.itemId, d.why]),
      check: (storey, id = "exits") => result.storeys.find((s) => s.index === storey)?.checks.find((c) => c.id === id),
      storey: (k) => result.storeys.find((s) => s.index === k),
    };
  };
  return { floor, door, stair, open };
}

/** Three storeys of 30 x 12 m (40 people each) on one stair, two street doors; `upper(b, floors)` adds to it. */
function threeStoreys(upper = () => {}, options = {}) {
  const b = building(options);
  const F = [0, 3, 6].map((y) => b.floor(30, 12, y));
  b.stair([2, 2], [2, 9], 0, 3, F[0](2, 1), F[1](2, 10));
  b.stair([4, 9], [4, 2], 3, 6, F[1](4, 10), F[2](4, 1));
  const flag = options.street || {};
  const street = [b.door([-1, 0, 6], F[0](0, 6), null, flag), b.door([30, 0, 6], F[0](29, 6), null, flag)];
  upper(b, F);
  return { b, F, street };
}
const upperDoors = (flag) => (b, F) => {
  b.door([30, 3, 9], F[1](29, 9), null, flag);
  b.door([30, 6, 9], F[2](29, 9), null, flag);
};

// ---------------------------------------------------------------- doors high on the facade

test("upper doors with nothing beyond them are no way out for routes, and the code check cannot tell", () => {
  const { b, street } = threeStoreys(upperDoors());
  const m = b.open();
  assert.deepEqual(m.final, street);
  assert.deepEqual(m.exits.nodes, m.exits.final, "nor are they in the list the start and exit are picked from");
  assert.deepEqual(m.doubtful, [[102, "high"], [103, "high"]]);
  assert.match(m.exits.source, /less 2 above street level/);
  for (const k of [1, 2]) {
    assert.equal(m.check(k).status, "cannot tell");
    assert.match(m.check(k).text, /^1 exit for at least 40 occupants; 2 needed; cannot tell: 1 door above street level opens onto no floor in the model, so it may or may not be a way out$/);
    assert.ok(m.storey(k).maxTravel > 25, "walked to the stair, not to the door");
  }
  assert.equal(m.check(0).status, "pass");
});

test("without those doors the storeys fail, and with them marked as fire exits they pass", () => {
  const plain = threeStoreys().b.open();
  assert.equal(plain.check(1).status, "fail");
  assert.equal(plain.check(2).status, "fail");
  const marked = threeStoreys(upperDoors({ fire: true, external: true }), { street: { external: true } }).b.open();
  assert.equal(marked.final.length, 4);
  assert.equal(marked.check(1).status, "pass", marked.check(1).text);
});

test("a storey that has its exits without the upper door still passes, and one that lacks them with it still fails", () => {
  const { b, F } = threeStoreys((q, f) => q.door([30, 3, 9], f[1](29, 9)));
  b.stair([27, 2], [27, 9], 0, 3, F[0](27, 1), F[1](27, 10));
  const m = b.open();
  assert.equal(m.check(1).status, "pass", m.check(1).text);
  assert.equal(m.check(2).status, "fail", "the door is a storey lower");
});

test("a narrow upper door that may be an exit leaves the door widths open", () => {
  const { b } = threeStoreys(upperDoors());
  const m = b.open(), wide = [{ widthM: 1, leafM: 1 }, { widthM: 1, leafM: 1 }];
  const widths = (leafM) => codeCheck(m.graph, { exits: m.exits.final, levels: [0, 3, 6], streetElevation: 0, exitDoors: wide, doubtfulExits: m.exits.doubtful.map((d) => ({ ...d, door: { widthM: leafM, leafM } })) }).doors;
  assert.equal(widths(0.9).status, "pass");
  assert.equal(widths(0.7).status, "cannot tell");
  assert.match(widths(0.7).text, /2 doors above street level open onto no floor in the model, so they may or may not be ways out, and some are too narrow$/);
});

test("doors below the street, and the street door of a building up the slope, keep counting", () => {
  const b = building();
  const down = b.floor(20, 10, -3), g = b.floor(20, 10, 0), hill = b.floor(20, 10, 3.6, { x0: 60 });
  b.stair([2, 1], [2, 8], -3, 0, down(2, 0), g(2, 9));
  const doors = [b.door([-1, -3, 5], down(0, 5)), b.door([20, 0, 5], g(19, 5)), b.door([59, 3.6, 5], hill(0, 5))];
  const m = b.open({ storeys: [-3, 0, 3.6] });
  assert.deepEqual(m.final, doors);
  assert.deepEqual(m.doubtful, []);
});

test("an upper storey no stair reaches is not let out through its balcony door", () => {
  const b = building();
  const g = b.floor(14, 10, 0), u = b.floor(14, 10, 3);
  const street = b.door([14, 0, 5], g(13, 5), null, { external: true });
  b.door([14, 3, 5], u(13, 5));
  const m = b.open();
  assert.deepEqual(m.final, [street]);
  assert.deepEqual(m.doubtful, [[101, "high"]]);
  assert.equal(m.check(1).status, "cannot tell");
});

test("a door onto a lift or a shaft drawn as a room is not a way out at all", () => {
  const { b } = threeStoreys((q, F) => q.door([10, 3, 12], F[1](10, 11), null, { rooms: [1, 2] }));
  const m = b.open({ spaces: [{ id: 1, name: "Corridor" }, { id: 2, name: "LIFT" }] });
  assert.equal(m.final.length, 2);
  assert.deepEqual(m.doubtful, []);
  assert.equal(m.check(1).status, "fail");
});

test("the level people leave at comes from the storeys when no door is marked", () => {
  const { b } = threeStoreys(upperDoors(), { shift: -6 });
  const m = b.open();
  assert.equal(m.exits.streetElevation, -6);
  assert.equal(m.storey(0).discharge, true);
  assert.equal(Math.round(m.result.building.height), 6);
});

test("a file that marks only its balcony doors external leaves the street doors as the ways out", () => {
  const { b, street } = threeStoreys(upperDoors({ external: true }));
  const m = b.open();
  assert.deepEqual(m.final, street);
  assert.deepEqual(m.doubtful, [[102, "high"]]);
  assert.equal(m.exits.streetElevation, 0);
  assert.equal(m.check(1).status, "cannot tell");
});

// ---------------------------------------------------------------- marked external, and inside

/** A corridor with six rooms along it, a street door at one end; `flag` on every door. */
function corridor(flag, { paved = false } = {}) {
  const b = building();
  const c = b.floor(45, 2, 0);
  const pave = paved ? b.floor(3, 2, 0, { x0: 47, open: true }) : null;
  const front = b.door([-1, 0, 0], c(0, 0), null, flag);
  const side = paved ? b.door([45, 0, 0], c(44, 0), pave(1, 0), flag) : null;
  for (let i = 0; i < 6; i += 1) {
    const r = b.floor(7, 7, 0, { x0: i * 7.5, z0: 3 });
    b.door([Math.round(i * 7.5) + 3, 0, 2], c(Math.round(i * 7.5) + 3, 1), r(3, 0), flag);
  }
  return { b, front, side };
}

test("a file that marks every door external does not say which lead out", async () => {
  const { b, front } = corridor({ external: true });
  const m = b.open({ storeys: [0, 3] });
  assert.deepEqual(m.final, [front]);
  assert.equal(m.doubtful.length, 6);
  assert.ok(m.doubtful.every(([, why]) => why === "marked"));
  assert.match(m.exits.finalSource, /marks nearly every door external/);
  assert.ok(m.storey(0).maxTravel > 40, `${m.storey(0).maxTravel} m, to the street door`);
  assert.equal(m.check(0).status, "cannot tell");
  assert.match(m.check(0).text, /nearly every door in the file is marked external, and 6 have floor on both sides, so they may or may not be ways out$/);
  const { everyDoorExternal } = await import("./exitEvidence.js");
  const flags = (n, of) => ({ doors: Array.from({ length: of }, (_, k) => ({ id: k, external: k < n })) });
  assert.equal(everyDoorExternal(flags(133, 133)), true);
  assert.equal(everyDoorExternal(flags(16, 17)), false);
  assert.equal(everyDoorExternal(flags(2, 2)), false, "a kiosk may well have only outside doors");
});

test("in such a file a door from under the roof to open ground is still a way out", () => {
  const { b, front, side } = corridor({ external: true }, { paved: true });
  assert.deepEqual(b.open({ storeys: [0, 3] }).final, [front, side]);
});

test("a door marked external between two rooms is not counted, unless the file says fire exit or it is the only one", () => {
  const rooms = [{ id: 1, name: "Corridor" }, { id: 2, name: "Meeting" }, { id: 3, name: "Terrasse" }];
  const build = ({ street = true, flag = {}, room = 2 } = {}) => {
    const b = building();
    const a = b.floor(20, 10, 0), c = b.floor(20, 10, 0, { x0: 21 });
    if (street) b.door([-1, 0, 5], a(0, 5), null, { external: true, rooms: [1, null] });
    b.door([20, 0, 5], a(19, 5), c(0, 5), { external: true, rooms: [1, room], ...flag });
    b.door([5, 0, 10], a(5, 9), a(6, 9), { rooms: [1, 1] });
    return b.open({ storeys: [0, 3], spaces: rooms });
  };
  assert.deepEqual([build().final, build().doubtful], [[100], [[101, "rooms"]]]);
  assert.deepEqual(build({ flag: { fire: true } }).final, [100, 101]);
  assert.deepEqual(build({ room: 3 }).final, [100, 101], "a terrace drawn as a room is outdoors");
  assert.deepEqual([build({ street: false }).final, build({ street: false }).doubtful], [[100], []]);
});

test("the graph says which room lies on each side of a door, and the worker passes it on", async () => {
  let sent = null;
  globalThis.self = { postMessage: (m) => { sent = m; } };
  try {
    await import("../workers/sampler.worker.js");
    self.onmessage({ data: { id: 1, payload: { floors: [slab(0, 0, 12, 10, 0)], walls: [box(0, 0, 4.9, 5.5, 2.8, 5.1), box(6.5, 0, 4.9, 12, 2.8, 5.1)], doors: [doorAt(6, 5, 0)], spaces: [room(1, 0, 0, 12, 4.9), room(2, 0, 5.1, 12, 10)] } } });
  } finally {
    delete globalThis.self;
  }
  assert.equal(sent.ok, true, sent.error);
  assert.deepEqual([...sent.result.doors[0].rooms].sort(), [1, 2]);
});

// ---------------------------------------------------------------- heights above sea level

/** Three storeys, the lowest a basement with a garage door, two street doors over it; 3 m a storey. */
function overBasement() {
  const b = building();
  const F = [-3, 0, 3].map((y) => b.floor(30, 12, y));
  b.stair([2, 2], [2, 9], -3, 0, F[0](2, 1), F[1](2, 10));
  b.stair([4, 9], [4, 2], 0, 3, F[1](4, 10), F[2](4, 1));
  const garage = b.door([-1, -3, 6], F[0](0, 6), null, { external: true });
  const street = [b.door([-1, 0, 6], F[1](0, 6), null, { external: true }), b.door([30, 0, 6], F[1](29, 6), null, { external: true })];
  return { b, garage, street };
}
const at = (name, elevation, declared = elevation) => ({ name, elevation, declared });

test("storey heights above sea level do not turn the basement into the street", () => {
  const { street } = overBasement();
  const names = ["Basement", "Ground", "First"];
  const storeys = (declared, placed = declared) => names.map((n, k) => at(n, placed + 3 * (k - 1), declared + 3 * (k - 1)));
  assert.deepEqual(overBasement().b.open({ storeys: storeys(0) }).final, street);
  // The Elevation alone, with the file drawn from its ground floor or from its basement; and the placements too.
  for (const m of [
    overBasement().b.open({ storeys: storeys(612, 0) }),
    overBasement().b.open({ storeys: storeys(612, 3), levelShift: -3 }),
    overBasement().b.open({ storeys: storeys(612), levelShift: -612 }),
  ]) {
    assert.deepEqual(m.final, street);
    assert.equal(m.storey(1).discharge, true);
    assert.equal(m.check(2).status, "fail", "40 people on one stair");
  }
});

test("a basement goes by many names, and by the height the site gives", () => {
  const { street, garage } = overBasement();
  const open = (lowest, extra = {}) => overBasement().b.open({ levelShift: -612, storeys: [at(lowest, 609), at("A", 612), at("B", 615)], ...extra });
  for (const name of ["BASEMENT LEVEL", "kjeller", "fundamentetasje", "UG1", "Floor -1", "Keller", "B1", "Sous-sol", "BT-A_0990_UG01"]) assert.deepEqual(open(name).final, street, name);
  assert.deepEqual(open("L0", { refHeights: [612.2] }).final, street);
  assert.equal(overBasement().b.open({ levelShift: -612, storeys: [at("Level 0", 609), at("Level 1 -3.30", 612), at("Level 2", 615)] }).doubtful.length, 2, "a height in a name is not a level below ground");
  // Nothing says it: the lowest is kept for routes, and the doors over it leave the check open.
  const m = open("L0");
  assert.deepEqual(m.final, [garage]);
  assert.deepEqual(m.doubtful, street.map((id) => [id, "street"]));
  assert.match(m.check(1).text, /does not say which storey is at the street/);
});

test("the heights of the site and the building above the sea are read, in metres", () => {
  const W = { IFCDOOR: 4, IFCSLAB: 5, IFCUNITASSIGNMENT: 6, IFCBUILDINGSTOREY: 7, IFCBUILDING: 8, IFCSITE: 9 };
  const lines = { 80: { ElevationOfRefHeight: { value: 612000 } }, 90: { RefElevation: null }, 91: { RefElevation: { value: 609500 } }, 60: { Units: [{ value: 61 }] }, 61: { UnitType: { value: "LENGTHUNIT" }, Name: { value: "METRE" }, Prefix: { value: "MILLI" } } };
  const byType = { 6: [60], 8: [80], 9: [90, 91] };
  const api = { GetLineIDsWithType: (_m, t) => ({ size: () => (byType[t] || []).length, get: (i) => byType[t][i] }), GetLine: (_m, id) => lines[id], GetModelSchema: () => "IFC4" };
  assert.deepEqual(ifcSemantics(api, 0, W).refHeights.map((v) => +v.toFixed(3)), [612, 609.5]);
});

// ---------------------------------------------------------------- a roof terrace

let nextId = 1000;
function box(x0, y0, z0, x1, y1, z1, itemId = nextId++) {
  const positions = Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1, x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1]);
  const indices = Uint32Array.from([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 5, 1, 0, 4, 5, 1, 6, 2, 1, 5, 6, 2, 7, 3, 2, 6, 7, 3, 4, 0, 3, 7, 4]);
  return { positions, indices, itemId };
}
const slab = (x0, z0, x1, z1, y) => box(x0, y - 0.2, z0, x1, y, z1);
const doorAt = (x, z, y) => box(x - 0.5, y, z - 0.05, x + 0.5, y + 2.1, z + 0.05);
const room = (id, x0, z0, x1, z1) => box(x0, 0, z0, x1, 2.7, z1, id);

test("the file's own word for a slab goes before its name", () => {
  const bucket = (predefinedType, name) => classifyWalkableElement({ type: "IFCSLAB", predefinedType, name }).bucket;
  for (const type of ["FLOOR", "BASESLAB", "LANDING"]) assert.equal(bucket(type, "Roof terrace"), "floor", type);
  assert.equal(classifyWalkableElement({ type: "IFCSLAB", predefinedType: "LANDING", name: "Roof landing" }).landing, true);
  for (const type of ["", "NOTDEFINED", "USERDEFINED", "ROOF"]) assert.equal(bucket(type, "Roof terrace"), "roof", type);
  assert.equal(bucket("FLOOR", "Level 2"), "floor");
});

test("a door onto a roof terrace typed FLOOR is no way out, and a canopy typed FLOOR stays off the graph", () => {
  const wall = (a, b, c, d, y) => box(a, y, b, c, y + 2.8, d);
  const shell = (z1, y, gaps) => [wall(0, -0.1, gaps[0] - 0.5, 0.1, y), wall(gaps[0] + 0.5, -0.1, 12, 0.1, y), wall(0, z1 - 0.1, gaps[1] - 0.5, z1 + 0.1, y), wall(gaps[1] + 0.5, z1 - 0.1, 12, z1 + 0.1, y), wall(-0.1, 0, 0.1, z1, y), wall(11.9, 0, 12.1, z1, y)];
  const named = (mesh, name) => ({ ...mesh, type: "IFCSLAB", predefinedType: "FLOOR", name });
  const g = buildLatticeGraph({
    floors: [slab(0, 0, 12, 16, 0), slab(0, 0, 12, 8, 3), named(slab(0, 8, 12, 16, 3), "Roof terrace"), named(slab(3, -3, 9, -0.1, 2.6), "Entrance canopy")],
    walls: [...shell(16, 0, [6, -9]).filter((w) => w.positions[0] > -5), wall(0, 15.9, 12, 16.1, 0), ...shell(8, 3, [-9, 6]).filter((w) => w.positions[0] > -5), wall(0, -0.1, 12, 0.1, 3)],
    doors: [doorAt(6, 0, 0), doorAt(6, 8, 3)],
    stairs: [], spaces: [], roofMeshes: [slab(0, 0, 12, 8, 6)], storeys: [{ name: "G", elevation: 0 }, { name: "1", elevation: 3 }], upAxis: "y", spacing: 0.5, agentHeight: LIFT,
  });
  const exits = exitDoors(g.doorReport, { doors: [], storeys: [at("G", 0), at("1", 3)] }, { ...g, nodes: g.points, agentHeight: LIFT, upAxis: "y", levelShift: 0 });
  assert.deepEqual(exits.final, [g.doorReport[0].node]);
  assert.deepEqual(exits.doubtful, []);
  assert.ok(g.doorReport[1].sides.every((n) => n > 0), "floor on both sides of the terrace door");
  const canopy = Array.from({ length: g.points.length / 3 }, (_, v) => v).filter((v) => Math.abs(g.points[v * 3 + 1] - LIFT - 2.6) < 0.1);
  assert.equal(canopy.length, 0);
  assert.ok(!g.lost.some((l) => Math.abs(l.height - 2.6) < 0.1), "nor is it floor the graph lost");
});

// ---------------------------------------------------------------- rooms plans

const poly = (id, x0, y0, x1, y1, level = "0", more = {}) => ({ type: "Feature", properties: { id, name: id, level, ...more }, geometry: { type: "Polygon", coordinates: [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]] } });
const point = (x, y, properties) => ({ type: "Feature", properties: { level: "0", width: 0.9, ...properties }, geometry: { type: "Point", coordinates: [x, y] } });
const line = (a, b, properties) => ({ type: "Feature", properties: { level: "0", ...properties }, geometry: { type: "LineString", coordinates: [a, b] } });
const plan = (features, levels = 1) => parseGeoJSONPlan({ type: "FeatureCollection", properties: { levels: Array.from({ length: levels }, (_, k) => ({ id: String(k), name: `Level ${k}`, ffl: 3 * k, height: 3 })) }, features });
function openPlan(model) {
  const geo = lod1ToEgressGeometry(model);
  const g = buildLatticeGraph({ ...geo, storeys: geo.semantics.storeys, upAxis: "y", spacing: 0.5, agentHeight: LIFT });
  const graph = { ...g, nodes: g.points, agentHeight: LIFT, upAxis: "y", levelShift: 0 };
  const exits = exitDoors(g.doorReport, geo.semantics, graph);
  const name = new Map(geo.semantics.doors.map((d) => [d.id, d.name])), of = new Map(g.doorReport.map((d) => [d.node, name.get(d.itemId)]));
  const result = codeCheck(graph, { exits: exits.final, levels: model.levels.map((l) => l.ffl), streetElevation: exits.streetElevation, doubtfulExits: exits.doubtful });
  return { final: exits.final.map((v) => of.get(v)), doubtful: (exits.doubtful || []).map((d) => of.get(d.node)), status: (k) => result.storeys.find((s) => s.index === k)?.checks.find((c) => c.id === "exits").status };
}
const shown = (model) => model.doors.map((d) => `${d.kind} ${d.rooms.map((r) => r ?? "outside").join("/")} (${d.position.slice(0, 2).join(", ")})`);

/** Three storeys of a 30 x 6 m room beside a stair, a front door at the foot and a balcony door at the top. */
const tower = (front) =>
  plan([
    ...["0", "1", "2"].flatMap((l) => [poly(`A${l}`, 0, 0, 30, 6, l), poly(`S${l}`, 30, 0, 33, 6, l, { class: "Stair" }), point(30, 1, { id: `d${l}`, level: l, kind: "door" })]),
    point(31.5, 3, { id: "stair", kind: "stair", levels: ["0", "1", "2"] }),
    point(33, 3, { id: "front", ...front }),
    point(0, 3, { id: "balcony", level: "2", kind: "door" }),
  ], 3);

test("a plan that marks no exit is left at street level, not through a balcony door, and says so", () => {
  const model = tower({ kind: "door" });
  assert.match(model.meta.warnings.join(" "), /marks no exit/);
  const open = openPlan(model);
  assert.deepEqual([open.final, open.doubtful], [["front"], ["balcony"]]);
  assert.equal(open.status(2), "cannot tell");
  const marked = tower({ kind: "exit" });
  assert.deepEqual(marked.meta.warnings, []);
  assert.deepEqual([openPlan(marked).final, openPlan(marked).status(2)], [["front"], "fail"]);
});

test("a room name the plan does not have is said, and is not read as the outside", () => {
  const rooms = [poly("A", 0, 0, 6, 5), poly("B", 6, 0, 12, 5), point(12, 2, { id: "street", kind: "exit" })];
  const inner = (named, at = [6, 2.5]) => plan([...rooms, point(...at, { id: "d", kind: "door", rooms: named })]);
  const wrong = inner(["A", "Bureau"]);
  assert.deepEqual(shown(wrong), ["exit B/outside (12, 2)", "door A/B (6, 2.5)"]);
  assert.match(wrong.meta.warnings.join(" "), /Feature 3: there is no room "Bureau" in this plan; the door is taken to join A and B/);
  // In the outside wall it stands beside one room only: left out, unless the plan says the other side is outside.
  const wall = inner(["A", "Bureau"], [3, 0]);
  assert.equal(wall.doors.length, 1);
  assert.match(wall.meta.warnings.join(" "), /does not stand between two rooms; left out\. For a door to the outside write null/);
  assert.deepEqual(shown(inner(["Bureau", null], [3, 0]))[1], "door A/outside (3, 0)");
  assert.match(inner(["Bureau", null], [3, 2.5]).meta.warnings.join(" "), /no room is beside the door; left out/);
  assert.deepEqual(shown(plan([...rooms, poly("Street", 0, -4, 12, 0), point(3, 0, { kind: "door", rooms: ["A", "Street"] })]))[1], "door A/Street (3, 0)", "a room of that name is a room");
  for (const outside of [null, "", "outside", "Street"]) {
    const m = inner(["A", outside], [3, 0]);
    assert.deepEqual([shown(m)[1], m.meta.warnings], ["door A/outside (3, 0)", []], String(outside));
  }
});

test("a door names a room drawn in two parts, or gives its name for its id", () => {
  const two = { type: "Feature", properties: { id: "A", name: "Office", level: "0" }, geometry: { type: "MultiPolygon", coordinates: [[[[0, 0], [6, 0], [6, 5], [0, 5], [0, 0]]], [[[12, 0], [18, 0], [18, 5], [12, 5], [12, 0]]]] } };
  const m = plan([two, poly("B", 6, 0, 12, 5, "0", { name: "Hall" }), point(9, 0, { kind: "exit" }), point(6, 2, { kind: "door", rooms: ["A", "B"] }), point(12, 2, { kind: "door", rooms: ["A", "Hall"] })]);
  assert.deepEqual(m.meta.warnings, []);
  assert.deepEqual(shown(m).slice(1), ["door A#1/B (6, 2)", "door A#2/B (12, 2)"]);
});

test("windows and columns of a plan are not doors", () => {
  const base = [poly("Office", 0, 0, 12, 5), poly("Corridor", 0, 5, 12, 7), point(11, 5, { id: "door", kind: "door" }), point(0, 6, { id: "out", kind: "exit" })];
  const m = plan([...base, line([1, 5], [3, 5], { kind: "window" }), line([4, 0], [6, 0], { kind: "Window" }), line([7, 0], [9, 0], { kind: "Window" }), point(5, 5, { kind: "column" })]);
  assert.deepEqual(m.doors.map((d) => d.id), ["door", "out"]);
  assert.deepEqual(m.meta.warnings.map((w) => w.slice(0, 38)), ['1 feature of kind "window" left out: a', '2 features of kind "Window" left out: ', '1 feature of kind "column" left out: a']);
  const kinds = (kind) => plan([...base, point(6, 0, { kind })]).doors[2]?.kind;
  for (const k of [undefined, null, "", "door", "Double door", "sliding_door", "gate", "Entrance"]) assert.equal(kinds(k), "door", String(k));
  for (const k of ["exit", "Final exit", "emergency-exit", "exit door"]) assert.equal(kinds(k), "exit", k);
  for (const k of ["opening", "open"]) assert.equal(kinds(k), "opening", k);
});
