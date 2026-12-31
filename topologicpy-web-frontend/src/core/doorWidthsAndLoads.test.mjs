/**
 * Passes that rested on a number the model does not give: exit doors that open
 * less than their frame (revolving, a pair of leaves nobody named, a fixed
 * panel, sizes that do not match the drawing), a way in the wheelchair audit
 * never looked at, a tall building without sprinklers, and a head count that
 * leaves the partitions out.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { codeCheck } from "./codeCheck.js";
import { accessDoorWidthMeta } from "./doorMeta.js";
import { doorFlowWidth } from "./doorWidths.js";
import { runFine } from "./egressRun.js";
import { grossFactor } from "./grossFloor.js";
import { clearWidth, ifcSemantics } from "./ifcSemantics.js";
import { KIND_FLOOR, KIND_STAIR, KIND_DOOR, buildLatticeGraph } from "./lattice.js";
import { sprinklerCheck } from "./tallBuilding.js";
import { summarizeResults } from "./workflowMode.js";

const near = (a, b, within = 0.005) => assert.ok(Math.abs(a - b) <= within, `${a} is not ${b}`);

let nextId = 1000;
/** A box, y up. */
function box(x0, y0, z0, x1, y1, z1, itemId = nextId++) {
  const positions = Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1, x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1]);
  const indices = Uint32Array.from([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 5, 1, 0, 4, 5, 1, 6, 2, 1, 5, 6, 2, 7, 3, 2, 6, 7, 3, 4, 0, 3, 7, 4]);
  return { positions, indices, itemId };
}

/**
 * A w x d m hall with exit doors in its z = 0 wall: {x, over (the file's
 * width), drawn (m, else the same), height, operation, parts}. Inner walls at
 * `partitions` (x), each with a 1 m gap.
 */
function hall(doors, { w = 12, d = 8, partitions = [] } = {}) {
  const wall = (a, b, c, e) => box(a, 0, b, c, 3, e);
  const list = doors.map((q, i) => ({ id: i + 1, drawn: q.over, operation: null, height: 2.1, ...q })).sort((a, b) => a.x - b.x);
  const walls = [wall(-0.2, d, w + 0.2, d + 0.2), wall(-0.2, -0.2, 0, d), wall(w, -0.2, w + 0.2, d)];
  let from = -0.2;
  for (const q of list) {
    walls.push(wall(from, -0.2, q.x - q.drawn / 2, 0));
    from = q.x + q.drawn / 2;
  }
  walls.push(wall(from, -0.2, w + 0.2, 0));
  for (const x of partitions) walls.push(wall(x - 0.1, 0, x + 0.1, d / 2 - 0.5), wall(x - 0.1, d / 2 + 0.5, x + 0.1, d));
  const geo = { floors: [box(-0.2, -0.2, -0.2, w + 0.2, 0, d + 0.2)], walls, stairs: [], doors: list.map((q) => box(q.x - q.drawn / 2, 0, -0.15, q.x + q.drawn / 2, 2.1, -0.05, q.id)) };
  const g = buildLatticeGraph({ ...geo, storeys: [{ name: "Ground", elevation: 0 }], spaces: [], roofMeshes: [], upAxis: "y", spacing: 0.5, agentHeight: 0.75 });
  const graph = { ...g, nodes: g.points, doors: g.doorReport, spacing: 0.5, agentHeight: 0.75, upAxis: "y" };
  const semantics = { doors: list.map((q) => ({ id: q.id, operation: q.operation, overallWidthM: q.over, heightM: q.height, ...clearWidth(q.over, q.operation, q.parts) })) };
  const exits = g.doorReport.filter((r) => r.node >= 0).map((r) => r.node);
  assert.equal(exits.length, doors.length, "each door is on the graph");
  const code = (o = {}) => codeCheck(graph, { exits, levels: [0], exitDoors: semantics.doors, ...o });
  const audit = () =>
    runFine(
      graph,
      { exits, levels: [0], cell: 0.1, profile: "icc", ...accessDoorWidthMeta(graph, semantics) },
      geo,
      [{ name: "Hall", floor: 0, area: w * d, footprint: Float64Array.from([0, 0, w, 0, w, d, 0, 0, w, d, 0, d]) }],
      new Map(),
    ).storeys[0].audit;
  return { code, audit, semantics, flow: () => list.map((q) => doorFlowWidth(semantics.doors.find((s) => s.id === q.id), q.drawn)) };
}
const rooms = (a) => [a.rooms.byChair, a.rooms.cannotTell, a.rooms.unreachable];

test("a revolving door is an exit only with a swinging door beside it", () => {
  const alone = hall([{ x: 6, over: 2, operation: "REVOLVING" }]);
  const { doors } = alone.code();
  assert.equal(doors.status, "cannot tell");
  assert.match(doors.text, /1 is a revolving door \(2\.00 m\)/);
  assert.match(doors.text, /swinging exit door beside it/);
  assert.match(doors.clause, /1010\.3\.1/);
  const beside = hall([{ x: 6, over: 2, operation: "REVOLVING" }, { x: 8, over: 1, operation: "SINGLE_SWING_LEFT" }]).code().doors;
  assert.equal(beside.status, "pass", beside.text);
  assert.match(beside.text, /revolving door has a swinging exit door beside it/);
  // Across the hall is not beside it, and a sliding door does not serve.
  assert.equal(hall([{ x: 2, over: 2, operation: "REVOLVING" }, { x: 10, over: 1, operation: "SINGLE_SWING_LEFT" }]).code().doors.status, "cannot tell");
  assert.equal(hall([{ x: 6, over: 2, operation: "REVOLVING" }, { x: 8, over: 1.2, operation: "SLIDING_TO_LEFT" }]).code().doors.status, "cannot tell");
});

test("no wheelchair goes in by a revolving door", () => {
  const alone = hall([{ x: 6, over: 2, operation: "REVOLVING" }]).audit();
  assert.deepEqual(rooms(alone), [0, 0, 1]);
  assert.equal(alone.issues[0].kind, "Revolving door");
  assert.match(alone.issues[0].required, /door beside it/);
  assert.match(alone.act[0].kind, /swinging door beside/);
  const beside = hall([{ x: 6, over: 2, operation: "REVOLVING" }, { x: 8, over: 1, operation: "SINGLE_SWING_LEFT" }]).audit();
  assert.deepEqual(rooms(beside), [1, 0, 0]);
  assert.deepEqual(beside.egress.map((e) => [e.exits, e.status]), [[1, "pass"]], "the revolving door is no accessible way out");
});

test("the wheelchair audit measures the door into the building like any other", () => {
  const by = (over) => hall([{ x: 6, over, operation: "SINGLE_SWING_LEFT" }]).audit();
  assert.deepEqual(rooms(by(1)), [1, 0, 0]);
  assert.deepEqual(rooms(by(0.9)), [0, 1, 0], "0.76 m clear, by an estimate: too close to call");
  const narrow = by(0.7);
  assert.deepEqual(rooms(narrow), [0, 0, 1]);
  assert.equal(narrow.issues[0].kind, "Door too narrow");
  assert.equal(narrow.act[0]?.gain, 1);
});

test("a wide door that does not say how it opens may be a pair of leaves", () => {
  const door = (over, operation = null) => hall([{ x: 6, over, operation }]);
  const unsaid = door(1.44).code().doors;
  assert.equal(unsaid.status, "cannot tell");
  assert.match(unsaid.text, /1 of 1\.44 m does not say how it opens: 0\.63 m clear if it is a pair/);
  assert.equal(door(1.44, "DOUBLE_DOOR_SINGLE_SWING").code().doors.status, "fail");
  assert.equal(door(1.44, "SINGLE_SWING_LEFT").code().doors.status, "pass");
  assert.equal(door(1.2).code().doors.status, "pass", "too narrow for two leaves");
  assert.equal(door(2.06).code().doors.status, "pass", "wide enough as one leaf and as a pair");
  assert.deepEqual(rooms(door(1.44).audit()), [0, 1, 0]);
  assert.deepEqual(rooms(door(2.06).audit()), [1, 0, 0]);
  near(door(1.44).flow()[0], 1.3);
});

test("a frame wider than its leaves can be has a fixed part", () => {
  for (const [over, operation] of [[4.44, "SINGLE_SWING_RIGHT"], [3.63, "DOUBLE_DOOR_SINGLE_SWING"], [3.36, null]]) {
    const { status, text } = hall([{ x: 6, over, operation }]).code().doors;
    assert.equal(status, "cannot tell", operation);
    assert.match(text, new RegExp(`1 of ${over.toFixed(2)} m is too wide for the leaves`));
  }
  assert.equal(hall([{ x: 6, over: 4, operation: "DOUBLE_DOOR_SLIDING" }]).code().doors.status, "pass", "sliding leaves are as wide as they like");
  near(hall([{ x: 6, over: 4.44, operation: "SINGLE_SWING_RIGHT" }]).flow()[0], 1.5);
});

test("beside a fixed panel only the leaf's own share opens", () => {
  // web-ifc's constants, for a file of one door typed with its panels.
  const W = { IFCRELDEFINESBYPROPERTIES: 1, IFCRELDEFINESBYTYPE: 2, IFCRELSPACEBOUNDARY: 3, IFCDOOR: 4, IFCSLAB: 5, IFCSPACE: 6 };
  const ref = (value) => ({ type: 5, value });
  const read = (operation, panels, width = 1.6) => {
    const lines = { 10: { OverallWidth: { value: width } }, 30: { RelatedObjects: [ref(10)], RelatingType: ref(31) }, 31: { OperationType: { type: 3, value: operation }, HasPropertySets: panels.map((_, i) => ref(50 + i)) } };
    panels.forEach(([kind, share], i) => (lines[50 + i] = { PanelOperation: { type: 3, value: kind }, ...(share ? { PanelWidth: { value: share } } : {}) }));
    const byType = { 2: [30], 4: [10] };
    const api = { GetLineIDsWithType: (_m, t) => ({ size: () => (byType[t] || []).length, get: (i) => byType[t][i] }), GetLine: (_m, id) => lines[id], GetModelSchema: () => "IFC4" };
    return ifcSemantics(api, 0, W).doors[0];
  };
  const code = (d) => codeCheck({ nodes: Float32Array.from([0, 0.75, 0, 1, 0.75, 0]), edges: Uint32Array.from([0, 1]), kinds: Uint8Array.from([0, 2]), spacing: 1, agentHeight: 0.75, upAxis: "y" }, { exits: [1], levels: [0], exitDoors: [d] }).doors;
  const narrow = read("SWING_FIXED_LEFT", [["SWINGING", 0.45], ["FIXEDPANEL", 0.55]]);
  near(narrow.widthM, 0.635);
  near(narrow.leafM, 0.635);
  assert.equal(code(narrow).status, "fail");
  assert.equal(code(read("SWING_FIXED_LEFT", [["SWINGING", 0.7], ["FIXEDPANEL", 0.3]])).status, "pass");
  const unsaid = read("SWING_FIXED_RIGHT", []);
  assert.equal(code(unsaid).status, "cannot tell");
  assert.match(code(unsaid).text, /fixed panel beside the leaf, and the file does not say how wide the leaf is/);
  // The panels say it even where the operation does not, and a plain pair still opens its wider leaf.
  near(read("SINGLE_SWING_LEFT", [["SWINGING", 0.45], ["FIXEDPANEL", 0.55]]).leafM, 0.635);
  near(read("DOUBLE_DOOR_SINGLE_SWING", [["SWINGING", 0.6], ["SWINGING", 0.4]]).leafM, 0.86);
});

test("a width the drawn door contradicts proves nothing", () => {
  const door = (over, drawn, more = {}) => hall([{ x: 6, over, drawn, operation: "SINGLE_SWING_LEFT", ...more }]);
  const swapped = door(2.1, 0.75, { height: 0.75 });
  assert.equal(swapped.code().doors.status, "cannot tell");
  assert.match(swapped.code().doors.text, /1 is 2\.10 m wide in the file and 0\.75 m as drawn, so its width and height look swapped/);
  near(swapped.flow()[0], 0.61);
  assert.deepEqual(rooms(swapped.audit()), [0, 1, 0]);
  const millimetres = door(900, 0.75, { height: 2100 }).code().doors;
  assert.equal(millimetres.status, "cannot tell");
  assert.doesNotMatch(millimetres.text, /swapped/);
  assert.equal(door(0.0009, 0.9).code().doors.status, "cannot tell", "a slip the other way is no failure");
  // A casing drawn round the frame, and one left out, are no contradiction.
  assert.equal(door(1, 1.25).code().doors.status, "pass");
  assert.equal(door(1.1, 1).code().doors.status, "pass");
});

test("a roller door as an exit is not settled by its width", () => {
  const { status, text } = hall([{ x: 6, over: 3, operation: "ROLLINGUP" }]).code().doors;
  assert.equal(status, "cannot tell");
  assert.match(text, /rolls up/);
});

test("people pass one side of a revolving door", () => {
  near(hall([{ x: 6, over: 2, operation: "REVOLVING" }]).flow()[0], 0.95);
  assert.equal(doorFlowWidth(null, 0.9), null);
});

/** Storeys of w x d m, 1 m grid, `rise` m apart, joined by two stairs; the last one `top` m wide. */
function tower(storeys, { w = 18, d = 18, rise = 3, top = w } = {}) {
  const nodes = [], kinds = [], edges = [];
  const add = (x, y, z, kind) => kinds.push(kind) && nodes.push(x, y + 0.75, z) && kinds.length - 1;
  const at = [];
  for (let k = 0; k < storeys; k += 1) {
    const wide = k === storeys - 1 ? top : w, base = kinds.length;
    const id = (x, z) => base + z * wide + x;
    for (let z = 0; z < d; z += 1) {
      for (let x = 0; x < wide; x += 1) {
        add(x, k * rise, z, KIND_FLOOR);
        if (x) edges.push(id(x - 1, z), id(x, z));
        if (z) edges.push(id(x, z - 1), id(x, z));
      }
    }
    at.push(id);
    if (!k) continue;
    for (const [z, dz] of [[0, 1], [d - 1, -1]]) {
      let p = at[k - 1](0, z);
      for (let i = 1; i < 8; i += 1) {
        const v = add(-1, (k - 1 + i / 8) * rise, z + (dz * i) / 4, KIND_STAIR);
        edges.push(p, v);
        p = v;
      }
      edges.push(p, id(0, z));
    }
  }
  const exits = [[0, 0], [w - 1, d - 1]].map(([x, z]) => {
    const v = add(x, 0, z + (z ? 1 : -1), KIND_DOOR);
    edges.push(at[0](x, z), v);
    return v;
  });
  const graph = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), spacing: 1, upAxis: "y", agentHeight: 0.75 };
  const levels = Array.from({ length: storeys }, (_, k) => k * rise);
  return (o = {}, change = null) => {
    change?.(graph);
    const code = codeCheck(graph, { exits, levels, exitDoors: exits.map(() => ({ widthM: 1 })), ...o });
    return { code, water: code.building.sprinklers, summary: summarizeResults({ codeResult: code }).codeSummary };
  };
}

test("a high-rise without sprinklers does not pass", () => {
  const nine = tower(9);
  const dry = nine(), wet = nine({ sprinklered: true });
  assert.equal(dry.code.building.highRise, true);
  assert.equal(dry.water.status, "fail");
  assert.match(dry.water.text, /24\.0 m above the level of exit discharge holds at least 36 occupants/);
  assert.match(dry.water.clause, /403\.3/);
  assert.match(dry.summary, /^Fail: .*sprinklers/);
  assert.equal(wet.water.status, "pass");
  assert.doesNotMatch(wet.summary, /sprinklers/);
  // Under the high-rise height, 30 people from 16.8 m up ask for them too.
  assert.equal(tower(7)().water.status, "fail");
  const low = tower(5)();
  assert.equal(low.water.status, "n/a");
  assert.doesNotMatch(low.summary, /sprinklers/);
});

test("a small floor on top does not make a building fail on sprinklers", () => {
  // Fourteen people a storey, and a stair head on the roof at 24 m.
  const head = tower(9, { w: 7, d: 18, top: 2 })();
  assert.equal(head.water.status, "cannot tell");
  assert.match(head.water.text, /24\.0 m up is small \(36 m²\)/);
  assert.equal(tower(9, { w: 7, d: 18 })().water.status, "fail", "a full floor up there is one people use");
  const missing = sprinklerCheck({ storeys: [{ above: 0, area: 300, occupants: 34 }], missing: [{ above: 18 }], limit: 22.86 });
  assert.equal(missing.status, "cannot tell");
  assert.match(missing.text, /18\.0 m up is not on the graph/);
});

test("one exit on a head count just under the limit is not a pass", () => {
  const door = [{ x: 15, over: 1.2, operation: "SINGLE_SWING_LEFT" }];
  const run = (w, doors = door) => {
    const code = hall(doors, { w, d: 14.85, partitions: [w / 3, (2 * w) / 3] }).code();
    return { ...code.storeys[0].checks.find((c) => c.id === "exits"), occupants: code.storeys[0].occupants, summary: summarizeResults({ codeResult: code }).codeSummary };
  };
  const close = run(30);
  assert.ok(close.occupants <= 49, `${close.occupants} on the walkable floor, 445.5 m² inside the walls`);
  assert.equal(close.status, "cannot tell", close.text);
  assert.match(close.text, /about 5\d with the floor under partitions.*above 49, 2 are needed/);
  assert.match(close.summary, /^Cannot tell: exits/);
  assert.equal(run(26).status, "pass", "386 m² inside the walls: 43 people either way");
  assert.equal(run(30, [{ x: 4, over: 1.2, operation: "SINGLE_SWING_LEFT" }, { x: 26, over: 1.2, operation: "SINGLE_SWING_LEFT" }]).status, "pass", "two exits are enough either way");
});

test("the gross floor of an open hall is its walkable floor and a strip along the walls", () => {
  const points = [];
  for (let x = 0; x < 40; x += 1) for (let z = 0; z < 20; z += 1) points.push([x * 0.5, z * 0.5]);
  near(grossFactor(points, [], 0.5), 1.02, 0.02);
  assert.equal(grossFactor([], [], 0.5), 1);
});

test("floor that may be outdoors up there leaves the sprinklers open", () => {
  const { code } = tower(9)({}, (g) => {
    // The top three floors are in no IfcSpace, and nothing settles whether they are roof terraces.
    g.exterior = Uint8Array.from({ length: g.kinds.length }, (_, v) => (g.nodes[v * 3 + 1] > 16 && g.kinds[v] === KIND_FLOOR ? 1 : 0));
  });
  assert.equal(code.building.sprinklers.status, "cannot tell");
  assert.match(code.building.sprinklers.text, /may be outdoors/);
});
