// The wheelchair audit storey by storey, on small buildings made here and put on the graph as the app
// does: lifts as ways in, stairs as refuges, steps inside a storey, and how many ways out are asked for.
import test from "node:test";
import assert from "node:assert/strict";
import { buildLatticeGraph } from "./lattice.js";
import { coreItems } from "./cores.js";
import { codeCheck } from "./codeCheck.js";
import { accessDoorWidthMeta } from "./doorMeta.js";
import { storeyRaster } from "./floorRaster.js";
import { auditStorey } from "./accessAudit.js";
import { rooms, runFine } from "./egressRun.js";

const FACES = [0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 5, 1, 0, 4, 5, 1, 6, 2, 1, 5, 6, 2, 7, 3, 2, 6, 7, 3, 4, 0, 3, 7, 4];
let nextId = 1;
/** A box, y up: plan corners first, then its heights. */
function box(x0, z0, x1, z1, y0, y1, itemId = nextId++) {
  const ring = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]];
  return { itemId, positions: Float32Array.from([y0, y1].flatMap((y) => ring.flatMap(([x, z]) => [x, y, z]))), indices: Uint32Array.from(FACES) };
}
/** A slab with its top at y, and one with an opening in it. */
const slab = (x0, z0, x1, z1, y) => box(x0, z0, x1, z1, y - 0.2, y);
const slabRound = (w, d, y, [x0, z0, x1, z1]) => [slab(0, 0, x0, d, y), slab(x1, 0, w, d, y), slab(x0, 0, x1, z0, y), slab(x0, z1, x1, d, y)];
/** A wall along x at z, with a door gap [from, to]. */
const front = (w, z, y, gap) => (gap ? [box(0, z - 0.1, gap[0], z + 0.1, y, y + 2.8), box(gap[1], z - 0.1, w, z + 0.1, y, y + 2.8)] : [box(0, z - 0.1, w, z + 0.1, y, y + 2.8)]);
const shell = (w, d, y, gap = null) => [...front(w, 0, y, gap), ...front(w, d, y), box(-0.1, 0, 0.1, d, y, y + 2.8), box(w - 0.1, 0, w + 0.1, d, y, y + 2.8)];

/** The audit of a building, with its rooms, doors ([mesh, clear width, whether it leads out]) and lifts, as the app runs it. */
function audit({ floors, walls = [], doors = [], stairs = [], spaces = [], cores = [], coreMeshes = [], ceiling = null, levels, cell = 0.05, occupantArea = 9 }) {
  const names = new Map(spaces.map(([m, name]) => [m.itemId, name]));
  const geo = { floors, walls, stairs, doors: doors.map(([m]) => m), spaces: spaces.map(([m]) => m), coreMeshes, obstacles: [], ceilings: [], roofMeshes: ceiling ? [ceiling] : [], cores: coreItems(cores) };
  const g = buildLatticeGraph({ ...geo, storeys: levels.map((elevation, k) => ({ name: `L${k}`, elevation })), useLifts: true, upAxis: "y", spacing: 0.5, agentHeight: 0.75 });
  const graph = { ...g, nodes: g.points, doors: g.doorReport, agentHeight: 0.75, upAxis: "y" };
  const out = new Set(doors.filter((d) => d[2]).map(([m]) => m.itemId)), exits = g.doorReport.filter((d) => out.has(d.itemId)).map((d) => d.node);
  const semantics = { doors: doors.map(([m, clear]) => ({ id: m.itemId, widthM: clear, overallWidthM: clear + 0.1 })) };
  const opts = { exits, levels, useWalls: true, cell, occupantArea, profile: "icc", ...accessDoorWidthMeta(graph, semantics) };
  return { graph, exits, code: codeCheck(graph, { exits, levels }), storeys: runFine(graph, opts, geo, rooms(geo, names, "y"), names).storeys };
}

/** A lift in a walled shaft at x 20 to 22, z 5 to 7, its door on the z = 7 side of each floor so wide clear (0: none drawn); its shaft has no floor upstairs. */
function lift(levels, wide = levels.map(() => 0.95)) {
  const car = box(20.2, 5.2, 21.8, 6.8, levels[0], levels.at(-1) + 2.2), half = wide.map((w) => (w ? (w + 0.05) / 2 : 0));
  return {
    cores: [{ itemId: car.itemId, type: "IFCTRANSPORTELEMENT", name: "Lift 1", predefined: "ELEVATOR" }],
    coreMeshes: [car],
    walls: levels.flatMap((y, i) => [box(19.9, 4.9, 22.1, 5.1, y, y + 2.8), box(19.9, 5, 20.1, 7, y, y + 2.8), box(21.9, 5, 22.1, 7, y, y + 2.8), box(20, 6.9, 21 - half[i], 7.1, y, y + 2.8), box(21 + half[i], 6.9, 22, 7.1, y, y + 2.8)]),
    doors: levels.flatMap((y, i) => (wide[i] ? [[box(21 - half[i], 6.95, 21 + half[i], 7.05, y, y + 2.1), wide[i]]] : [])),
  };
}
/** Two lanes of 8 treads and a half landing, z 2 on, each lane `lane` wide, from y = 0 to 3; and the opening over it. */
function dogLeg(lane, well = 0.1, going = 0.28) {
  const r = 3 / 18, id = nextId++, out = [], tread = (x0, z0, x1, z1, y) => out.push(box(x0, z0, x1, z1, y - 0.05, y, id));
  for (let i = 0; i < 8; i += 1) tread(6 + i * going, 2, 6 + (i + 1) * going, 2 + lane, (i + 1) * r);
  tread(6 + 8 * going, 2, 7.2 + 8 * going, 2 + 2 * lane + well, 9 * r);
  for (let i = 0; i < 8; i += 1) tread(6 + (7 - i) * going, 2 + lane + well, 6 + (8 - i) * going, 2 + 2 * lane + well, (10 + i) * r);
  return { stairs: out, hole: [6, 2, 7.2 + 8 * going, 2 + 2 * lane + well] };
}
/** Two storeys of 40 x 12 m (over 49 people each) with one street door, a stair and a lift. */
function office({ lane = 1.3, streetDoor = 1, lobby = null, stair = dogLeg(lane), liftDoors, upstairs = null, ...more } = {}) {
  const l = lift([0, 3], liftDoors), gap = [3 - streetDoor / 2, 3 + streetDoor / 2];
  const [x0, z0, x1, z1] = stair.hole, upper = slabRound(20, 12, 3, [x0, z0, x1, z1]);
  return audit({
    floors: [slab(0, 0, 40, 12, 0), ...upper, slab(20, 0, 40, 5, 3), slab(20, 7, 40, 12, 3), slab(22, 5, 40, 7, 3)],
    walls: [...shell(40, 12, 0, gap), ...shell(40, 12, 3), ...l.walls, ...(lobby?.walls || []), ...(upstairs?.walls || [])],
    doors: [[box(gap[0], -0.05, gap[1], 0.05, 0, 2.1), streetDoor, true], ...l.doors, ...(lobby?.doors || []), ...(upstairs?.doors || [])],
    stairs: stair.stairs,
    spaces: [[box(0.1, 0.1, 39.9, 11.9, 0, 2.7), "Foyer"], ...(upstairs?.spaces || [[box(0.1, 0.1, 39.9, 11.9, 3, 5.7), "Office"]])],
    cores: [...l.cores, ...(stair.cores || [])],
    coreMeshes: [...l.coreMeshes, ...(stair.coreMeshes || [])],
    levels: [0, 3],
    ...more,
  });
}

test("a lift is a way in to the floor it stops at, not a way out of the entrance floor, and counts once", () => {
  const { storeys: [ground, upper] } = office();
  assert.equal(ground.audit.rooms.byChair, 1);
  // One door, two needed: the lift does not make up for the other.
  assert.deepEqual(ground.audit.egress.map((e) => [e.required, e.exits, e.lifts, e.status]), [[2, 1, 0, "fail"]]);
  // The wheelchair starts at the lift's landing: its shaft has no floor up here.
  assert.equal(upper.audit.rooms.byChair, 1);
  assert.deepEqual(upper.audit.egress.map((e) => [e.required, e.refuges, e.lifts, e.status]), [[2, 1, 1, "pass"]]);
});

test("a stair is as wide a refuge as its narrowest flight, not as both lanes together", () => {
  const { storeys: [, upper] } = office({ lane: 0.95 });
  assert.ok(upper.stairs.length && upper.stairs.every((s) => Math.abs(s.width - 0.95) < 0.03), JSON.stringify(upper.stairs));
  assert.deepEqual(upper.audit.egress.map((e) => [e.refuges, e.narrowStairs, e.status]), [[0, 1, "fail"]]);
});

test("a tread is as wide as it is drawn, not the 2 cm more that its slant across reads: 1.20 m is no refuge, 1.22 m is", () => {
  const seen = (lane) => {
    const { storeys: [, upper] } = office({ stair: dogLeg(lane, 0.1, 0.3) });
    return [upper.stairs[0].width.toFixed(2), upper.audit.egress[0].refuges];
  };
  assert.deepEqual(seen(1.2), ["1.20", 0]);
  assert.deepEqual(seen(1.22), ["1.22", 1]);
});

test("a stair drawn without treads has no width to judge", () => {
  const room = box(6, 2, 9.5, 4.8, 0, 5.8);
  const { graph, storeys: [, upper] } = office({ stair: { stairs: [], hole: [6, 2, 9.5, 4.8], cores: [{ itemId: room.itemId, type: "IFCSTAIR", name: "Stair 1" }], coreMeshes: [room] } });
  assert.ok(graph.assumed.some((a) => a), "the graph assumed the stair");
  assert.ok(upper.stairs.length && upper.stairs.every((s) => s.width === null));
  assert.deepEqual(upper.audit.egress.map((e) => [e.unmeasuredStairs, e.status]), [[1, "cannot tell"]]);
});

test("a lift no wheelchair gets to on the entrance floor brings none to the floor above", () => {
  // The lift's lobby, x 18 to 24, z 7 to 10, behind a door `wide` clear.
  const lobby = (wide) => {
    const [a, b] = [21 - wide / 2, 21 + wide / 2];
    return { walls: [box(17.9, 6.9, 18.1, 10, 0, 2.8), box(23.9, 6.9, 24.1, 10, 0, 2.8), box(18, 6.9, 20, 7.1, 0, 2.8), box(22, 6.9, 24, 7.1, 0, 2.8), box(17.9, 9.9, a, 10.1, 0, 2.8), box(b, 9.9, 24.1, 10.1, 0, 2.8)], doors: [[box(a, 9.95, b, 10.05, 0, 2.1), wide]] };
  };
  const narrow = office({ lobby: lobby(0.6) }).storeys[1].audit;
  assert.deepEqual([narrow.rooms.byChair, narrow.rooms.cannotTell, narrow.issues[0].kind, narrow.issues[0].measured], [0, 0, "Lift out of reach", "no wheelchair way to the lift from the entrance"]);
  const wide = office({ lobby: lobby(1) }).storeys[1].audit;
  assert.deepEqual([wide.rooms.byChair, wide.issues.filter((i) => i.severity === "high").length], [1, 0]);
});

test("the lift's own door is asked, though its shaft has no floor upstairs and the graph links straight through it", () => {
  const narrow = (liftDoors) => {
    const { rooms: r, issues } = office({ liftDoors }).storeys[1].audit;
    return [r.byChair, r.cannotTell, issues[0]?.kind];
  };
  assert.deepEqual(narrow([0.65, 0.95]), [0, 0, "Lift out of reach"]);
  assert.deepEqual(narrow([0.95, 0.65]), [0, 0, "Door too narrow"]);
});

test("a lift with no door drawn in its shaft may open to any side: nothing is passed or failed on one of them", () => {
  // Upstairs a wall at z = 5 parts the rooms before and behind the lift, with a door too narrow for a wheelchair in its far end.
  const upstairs = {
    walls: [box(10, 4.9, 19.9, 5.1, 3, 5.8), box(22.1, 4.9, 40, 5.1, 3, 5.8), box(9.9, 0, 10.1, 1, 3, 5.8), box(9.9, 1.7, 10.1, 5, 3, 5.8)],
    doors: [[box(9.95, 1, 10.05, 1.7, 3, 5.1), 0.65]],
    spaces: [[box(10.1, 0.1, 39.9, 4.9, 3, 5.7), "Back"], [box(10.1, 7.1, 39.9, 11.9, 3, 5.7), "Front"]],
  };
  const open = office({ upstairs }).storeys[1].audit;
  assert.deepEqual([open.rooms.byChair, open.rooms.cannotTell, open.issues.find((i) => i.name === "Back").kind], [1, 0, "Door too narrow"]);
  const shut = office({ upstairs, liftDoors: [0.95, 0] }).storeys[1].audit;
  assert.deepEqual([shut.rooms.byChair, shut.rooms.cannotTell], [0, 2]);
  assert.ok(shut.issues.every((i) => i.severity !== "high" && i.measured === "no door drawn in the lift's shaft"), JSON.stringify(shut.issues));
});

test("as many accessible ways out are asked for as the code check asks for exits, on any cell size and people setting", () => {
  for (const [cell, occupantArea] of [[0.05, 9], [0.1, 9], [0.1, 60]]) {
    const { code, storeys } = office({ cell, occupantArea });
    assert.deepEqual(storeys.map((s) => s.audit.required), code.storeys.map((s) => s.groups[0].needed), `${cell} m cells, ${occupantArea} m2 a person`);
    assert.deepEqual(storeys.map((s) => s.audit.required), [2, 2]);
  }
});

test("where the code check cannot tell one exit from two, one accessible way out is not called enough", () => {
  // 47 people on the walkable floor, and over 49 with the strips along the walls, which the codes count.
  const w = 29.6, d = 15.4;
  const { code, storeys: [s] } = audit({
    floors: [slab(0, 0, w, d, 0)],
    walls: shell(w, d, 0, [14, 15]),
    doors: [[box(14, -0.05, 15, 0.05, 0, 2.1), 1, true]],
    spaces: [[box(0.1, 0.1, w - 0.1, d - 0.1, 0, 2.7), "Hall"]],
    levels: [0],
  });
  const [group] = code.storeys[0].groups;
  assert.equal(group.needed, 1);
  assert.equal(code.storeys[0].checks.find((c) => c.id === "exits").status, "cannot tell");
  assert.deepEqual(s.audit.egress.map((e) => [e.exits, e.required, e.status, e.reason]), [[1, 2, "cannot tell", "how many ways out it needs is not certain"]]);
});

test("a room up three steps is walked to and counted, and a room with no door is named", () => {
  // The library stands 0.45 m up beyond three steps at x 8 to 8.9; the store has no door.
  const id = nextId++, r = 0.15;
  const { graph, storeys: [s] } = audit({
    floors: [slab(0, 0, 8, 6, 0), slab(8.6, 0, 20, 6, 0.45)],
    walls: [...shell(20, 6, 0, [1, 2]), box(16, 0, 16.2, 6, 0, 2.8), box(7.9, 0, 8.1, 2, 0, 2.8), box(7.9, 4, 8.1, 6, 0, 2.8)],
    stairs: [box(8, 2, 8.3, 4, 0, r, id), box(8.3, 2, 8.6, 4, 0, 2 * r, id)],
    doors: [[box(1, -0.05, 2, 0.05, 0, 2.1), 1, true]],
    spaces: [[box(0.1, 0.1, 7.9, 5.9, 0, 2.7), "Hall"], [box(8.6, 0.1, 15.9, 5.9, 0.45, 2.7), "Library"], [box(16.3, 0.1, 19.9, 5.9, 0.45, 2.7), "Store"]],
    ceiling: slab(0, 0, 20, 6, 3),
    levels: [0.2],
  });
  assert.ok(graph.kinds.some((k) => k === 1), "the steps are on the graph");
  assert.deepEqual([s.audit.rooms.onFoot, s.audit.rooms.byChair], [2, 1]);
  assert.equal(s.audit.issues.find((i) => i.name === "Library").kind, "No step-free way in on this storey");
  assert.ok(s.graphFarthest > 12 && Math.abs(s.farthest - s.graphFarthest) < 1.5, `${s.farthest} m against ${s.graphFarthest} m`);
  assert.deepEqual(s.audit.noWayIn.map((q) => q.name), ["Store"]);
});

test("where the graph's farthest walk starts on floor the grid cannot hold, the grid's is not given as the storey's", () => {
  // A stage 0.6 m up four steps: too high for the grid of the hall below it.
  const id = nextId++, r = 0.15;
  const { storeys: [s] } = audit({
    floors: [slab(0, 0, 12, 6, 0), slab(12.9, 0, 18, 6, 0.6)],
    walls: shell(18, 6, 0, [1, 2]),
    stairs: [1, 2, 3].map((k) => box(11.7 + 0.3 * k, 2, 12 + 0.3 * k, 4, 0, k * r, id)),
    doors: [[box(1, -0.05, 2, 0.05, 0, 2.1), 1, true]],
    spaces: [[box(0.1, 0.1, 11.9, 5.9, 0, 2.7), "Hall"], [box(12.9, 0.1, 17.9, 5.9, 0.6, 2.7), "Stage"]],
    levels: [0],
  });
  assert.ok(s.graphFarthest > 15 && s.farthest < 13, `${s.farthest} m against ${s.graphFarthest} m`);
  assert.ok(s.missed > 20 && s.missed < 32, `${s.missed} m2`);
  assert.deepEqual(s.audit.notMeasured.map((q) => q.name), ["Stage"]);
});

// ---------------------------------------------------------------- doors whose jambs the grid does not find

const room = (name, x0, z0, x1, z1) => ({ name, floor: 0, area: (x1 - x0) * (z1 - z0), footprint: Float64Array.from([x0, z0, x1, z0, x1, z1, x0, z0, x1, z1, x0, z1]) });
const thin = (w, d) => [box(-0.2, -0.2, w + 0.2, 0, 0, 3), box(-0.2, d, w + 0.2, d + 0.2, 0, 3), box(-0.2, 0, 0, d, 0, 3), box(w, 0, w + 0.2, d, 0, 3)];
const chairIn = (list, geo, doors, from) => {
  const deep = list[0].footprint[5];
  const R = storeyRaster({ floors: [slab(-0.2, -0.2, 12.2, 8.2, 0)], ...geo }, { level: 0, seeds: [[1, 1], [11, 1], [1, deep - 1], [11, deep - 1]], rooms: list, cell: 0.05 });
  return auditStorey(R, { rooms: list, doors, entrances: [from], ways: [{ ...from, kind: "exit" }], required: 1 });
};

test("a room raised over a hall with no room drawn on it: a floor finish or a step, and nothing is passed or failed on either", () => {
  const two = (up, hall) => {
    const spaces = [[box(0.1, 6.1, 11.9, 11.9, up, 2.7), "Room"], ...(hall === null ? [] : [[box(0.1, 0.1, 11.9, 5.9, hall, 2.7), "Hall"]])];
    const { rooms: r, issues } = audit({
      floors: [slab(0, 0, 12, 12, 0)],
      walls: [...shell(12, 12, 0, [2, 3]), box(0, 5.9, 5.5, 6.1, 0, 2.8), box(6.5, 5.9, 12, 6.1, 0, 2.8)],
      doors: [[box(2, -0.05, 3, 0.05, 0, 2.1), 1, true], [box(5.5, 5.95, 6.5, 6.05, 0, 2.1), 0.95]],
      spaces,
      levels: [0],
    }).storeys[0].audit;
    return [r.byChair, r.cannotTell, issues.find((i) => i.name === "Room")?.kind];
  };
  assert.deepEqual(two(0.2, null), [0, 1, "Floor finish not drawn (cannot tell)"]);
  // Both rooms state the finish, or it is no more than a lip, or both state a step.
  assert.deepEqual(two(0.2, 0.2), [2, 0, undefined]);
  assert.deepEqual(two(0.01, null), [1, 0, undefined]);
  assert.deepEqual(two(0.2, 0), [1, 0, "Step or stairs only"]);
});

test("a second way out over floor with no room drawn on it is not certain, and the reason is the floor's finish, not a door's width", () => {
  const { rooms: r, egress, issues } = audit({
    floors: [slab(0, 0, 40, 24, 0)],
    walls: [...shell(40, 24, 0, [2, 3]), box(0, 11.9, 20, 12.1, 0, 2.8), box(21, 11.9, 40, 12.1, 0, 2.8)],
    doors: [[box(2, -0.05, 3, 0.05, 0, 2.1), 1, true], [box(39.95, 20, 40.05, 21, 0, 2.1), 1, true], [box(20, 11.95, 21, 12.05, 0, 2.1), 0.95]],
    spaces: [[box(0.1, 0.1, 39.9, 11.9, 0.2, 2.7), "Office"]],
    levels: [0],
  }).storeys[0].audit;
  assert.deepEqual([r.byChair, egress[0].required, egress[0].status, egress[0].reason], [1, 2, "cannot tell", "floor finish not drawn"]);
  assert.match(issues.find((i) => i.room === egress[0].room).kind, /^Accessible way out over a floor finish not drawn/);
});

test("a route through any part of an undecided door's leaf is undecided, wherever its graph node stands", () => {
  // A door across a hall with no wall drawn either side of it: 0.915 m frame, too close to call. Beyond it, two rooms.
  const list = [room("West", 0, 0, 6, 3), room("Lobby", 6, 0, 9, 3), room("Far", 9, 0, 12, 3)];
  const id = nextId++;
  const inParts = [[0.6, 0.66], [0.66, 1.05], [1.05, 1.44], [1.44, 1.5]].map(([z0, z1]) => box(5.95, z0, 6.05, z1, 0, 2.1, id));
  // Drawn as one body, and as most files draw it: two leaves and a frame, each a body of its own.
  for (const doors of [[box(5.95, 0.6, 6.05, 1.5, 0, 2.1)], inParts]) for (const y of [0.7, 1.4]) {
    const out = chairIn(list, { walls: thin(12, 3), doors }, [{ x: 6, y: 1.05, nodeAt: [6, 0.75], width: 0.775, frameWidth: 0.915, widthEstimated: true }], { x: 1, y });
    assert.deepEqual([[...out.reached.chair], [...out.reached.cannotTell]], [[0], [1, 2]]);
  }
});

test("a narrow door the grid cannot shut off does not fail a room with another way in", () => {
  // A partition at x = 6: an opening to the outer wall with a 0.70 m door in it, and a door 1 m wide further on.
  const list = [room("West", 0, 0, 5.9, 8), room("East", 6.1, 0, 12, 8)];
  const part = (wide) => ({ walls: [...thin(12, 8), box(5.9, 2.6, 6.1, 5.5, 0, 3), ...(wide ? [box(5.9, 6.5, 6.1, 8, 0, 3)] : [box(5.9, 5.5, 6.1, 8, 0, 3)])], doors: [box(5.95, 0.6, 6.05, 1.3, 0, 2.1), ...(wide ? [box(5.95, 5.5, 6.05, 6.5, 0, 2.1)] : [])] });
  const narrow = { x: 6, y: 0.95, width: 0.7 };
  const both = chairIn(list, part(true), [narrow, { x: 6, y: 6, width: 0.95 }], { x: 1, y: 1 });
  assert.equal(both.doors[0].throatFound, false);
  assert.deepEqual([[...both.reached.chair], both.issues.filter((i) => i.severity === "high").length], [[0, 1], 0]);
  // The other door too close to call: then the room is, and that door is the reason.
  const maybe = chairIn(list, part(true), [narrow, { x: 6, y: 6, width: 0.76, frameWidth: 0.9, widthEstimated: true }], { x: 1, y: 1 });
  assert.deepEqual([[...maybe.reached.chair], [...maybe.reached.cannotTell], maybe.issues.find((i) => i.name === "East").door], [[0], [1], 1]);
  const one = chairIn(list, part(false), [narrow], { x: 1, y: 1 });
  assert.deepEqual([[...one.reached.chair], one.issues.find((i) => i.name === "East").kind], [[0], "Door too narrow"]);
});

test("a door whose whole frame is too narrow fails though its jambs are not found", () => {
  const list = [room("West", 0, 0, 5.9, 8), room("East", 6.1, 0, 12, 8)];
  const geo = { walls: [...thin(12, 8), box(5.9, 2.6, 6.1, 8, 0, 3)], doors: [box(5.95, 0.6, 6.05, 1.38, 0, 2.1)] };
  const run = (frameWidth) => chairIn(list, geo, [{ x: 6, y: 1, width: frameWidth - 0.14, frameWidth, widthEstimated: true }], { x: 1, y: 1 });
  const narrow = run(0.78);
  assert.deepEqual([narrow.doors[0].throatFound, narrow.rooms.byChair, narrow.rooms.cannotTell], [false, 1, 0]);
  assert.equal(narrow.issues.find((i) => i.name === "East").kind, "Door too narrow");
  const close = run(0.9);
  assert.deepEqual([close.rooms.byChair, close.rooms.cannotTell], [1, 1]);
});
