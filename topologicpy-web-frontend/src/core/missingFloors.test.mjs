/**
 * Parts of a building that used to vanish while the rest passed: floor the
 * graph leaves out (lostFloor.js), people nobody counted, places a fire run
 * never covered, and room plans whose storeys fell onto each other.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { buildLatticeGraph, floorLevels } from "./lattice.js";
import { codeCheck, exitEntrances } from "./codeCheck.js";
import { summarizeResults } from "./workflowMode.js";
import { describeFacts } from "./describeFacts.js";
import { simulateCrowd } from "./crowd.js";
import { performanceCheck } from "./performanceCheck.js";
import { caseStatus, planCases, reportHtml, reportStatus } from "./perfReport.js";
import { coverageText, outsideRun } from "./fireCoverage.js";
import { farPaving, gridText, lostFloorText, lostLevels } from "./lostFloor.js";
import { roomlessFloor } from "./roomlessFloor.js";
import { layoutStoreys } from "./sprinklers.js";
import { predefinedByType } from "./ifcSemantics.js";
import { parseGeoJSONPlan, parseTopologicLOD1 } from "./lod1.js";
import { extractMeshes, withPredefinedType } from "../viewer/categories.js";

let nextId = 1;
/** A box, y up. */
function box(x0, y0, z0, x1, y1, z1) {
  const positions = Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1, x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1]);
  const indices = Uint32Array.from([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 5, 1, 0, 4, 5, 1, 6, 2, 1, 5, 6, 2, 7, 3, 2, 6, 7, 3, 4, 0, 3, 7, 4]);
  return { positions, indices, itemId: nextId++ };
}
const slab = (x0, z0, x1, z1, y) => box(x0, y - 0.2, z0, x1, y, z1);
/** Walls 0.2 m thick round a rectangle, with one gap [from, to] along x in the z0 wall. */
function shell(x0, z0, x1, z1, y, height, gap = null) {
  const wall = (a, b, c, d) => box(a, y, b, c, y + height, d);
  const front = gap ? [wall(x0, z0 - 0.1, gap[0], z0 + 0.1), wall(gap[1], z0 - 0.1, x1, z0 + 0.1)] : [wall(x0, z0 - 0.1, x1, z0 + 0.1)];
  return [...front, wall(x0, z1 - 0.1, x1, z1 + 0.1), wall(x0 - 0.1, z0, x0 + 0.1, z1), wall(x1 - 0.1, z0, x1 + 0.1, z1)];
}
const doorAt = (x, z, y, width = 1) => box(x - width / 2, y, z - 0.05, x + width / 2, y + 2.1, z + 0.05);
function build(parts, { storeys = [], spacing = 0.5 } = {}) {
  const geo = { floors: [], walls: [], doors: [], stairs: [], spaces: [], roofMeshes: [], ...parts };
  const g = buildLatticeGraph({ ...geo, storeys: storeys.map((elevation, k) => ({ name: `L${k}`, elevation })), upAxis: "y", spacing, agentHeight: 0.75 });
  const graph = { ...g, nodes: g.points, agentHeight: 0.75, upAxis: "y" };
  const exits = g.doorReport.filter((d) => d.node >= 0).map((d) => d.node);
  const levels = floorLevels(geo.floors, "y", { stairs: geo.stairs, storeys: storeys.map((elevation) => ({ elevation })) });
  return { graph, exits, levels, code: (o = {}) => codeCheck(graph, { exits, levels, exitDoors: [{ widthM: 1 }], ...o }) };
}

/** Floors 3 m apart with walls round each and no stair, a room drawn on the ground floor only. */
function tower(storeys, { roomsOn = [0] } = {}) {
  const parts = { floors: [], walls: [], doors: [doorAt(6, 0, 0)], spaces: [], roofMeshes: [slab(0, 0, 12, 10, storeys * 3)] };
  for (let k = 0; k < storeys; k += 1) {
    parts.floors.push(slab(0, 0, 12, 10, 3 * k));
    parts.walls.push(...shell(0, 0, 12, 10, 3 * k, 2.8, k === 0 ? [5.5, 6.5] : null));
    if (roomsOn.includes(k)) parts.spaces.push(box(0.1, 3 * k, 0.1, 11.9, 3 * k + 2.7, 9.9));
  }
  return build(parts, { storeys: Array.from({ length: storeys }, (_, k) => 3 * k) });
}

test("storeys with no stair and no rooms drawn are named, never passed over", () => {
  const { graph, code } = tower(10);
  assert.deepEqual(lostLevels(graph.lost).map((l) => Math.round(l.height)), [27, 24, 21, 18, 15, 12, 9, 6, 3]);
  const c = code();
  assert.equal(c.storeys.length, 1);
  assert.equal(c.missing.length, 9);
  assert.ok(c.missing.every((m) => m.status === "cannot tell" && m.area > 90));
  assert.equal(c.building.highRise, false);
  assert.equal(c.building.highRiseOpen, true, "a floor at 27 m the graph lacks may make it a high-rise");
  assert.match(c.building.text, /has a floor at 27\.0 m that is not on the graph: it may be a high-rise building/);
  const s = summarizeResults({ graph, codeResult: c });
  assert.match(s.codeSummary, /^Cannot tell: .*storeys not on the graph/);
  assert.equal(s.codePass, false);
  assert.ok(s.notSimulated.some((t) => /m² of floor at 9 levels, among them 27\.0 m/.test(t)), s.notSimulated.join("|"));
  const { text } = describeFacts({ graph: { stats: { nodes: 1 }, lost: graph.lost }, egress: c, codeChecked: true });
  assert.match(text, /is not on the graph: no door or stair leads to it in the model, so nothing below counts or judges it/);
  assert.match(text, /Code check, cannot tell: \d+ m² of floor 27\.0 m above/);
});

test("the graph worker hands the page what the code check reads", async () => {
  let sent = null;
  globalThis.self = { postMessage: (m) => { sent = m; } };
  try {
    await import("../workers/sampler.worker.js");
    const floors = [slab(0, 0, 12, 10, 0), slab(0, 0, 12, 10, 3)];
    self.onmessage({ data: { id: 1, payload: { floors, walls: [...shell(0, 0, 12, 10, 0, 2.8, [5.5, 6.5]), ...shell(0, 0, 12, 10, 3, 2.8)], doors: [doorAt(6, 0, 0)], spaces: [box(0.1, 0, 0.1, 11.9, 2.7, 9.9)], roofMeshes: [slab(0, 0, 12, 10, 6)], storeys: [{ name: "a", elevation: 0 }, { name: "b", elevation: 3 }] } } });
  } finally {
    delete globalThis.self;
  }
  assert.equal(sent.ok, true, sent.error);
  assert.equal(sent.result.lost.length, 1);
  for (const field of ["exterior", "openAir", "landing", "wallFace", "sections", "doors"]) assert.ok(field in sent.result, field);
  assert.ok("pavingLeftOut" in sent.result.stats && "coarsened" in sent.result.stats);
});

test("with rooms on every floor the same tower fails on each, as before", () => {
  const { graph, code } = tower(3, { roomsOn: [0, 1, 2] });
  assert.deepEqual(graph.lost, []);
  assert.deepEqual(code().missing, []);
  assert.equal(code().storeys.length, 3);
});

test("a roof, a canopy and a foundation are not floors left out", () => {
  const { graph } = build({
    floors: [slab(0, 0, 12, 10, 0), slab(-1, -1, 13, 11, -1.4), slab(2, -4, 10, -0.5, 2.6), slab(0, 0, 12, 10, 3.2)],
    walls: [...shell(0, 0, 12, 10, 0, 3, [5.5, 6.5]), ...shell(0, 0, 12, 10, -1.4, 1.2), ...shell(0, 0, 12, 10, 3.2, 1)],
    doors: [doorAt(6, 0, 0)],
    spaces: [box(0.1, 0, 0.1, 11.9, 2.7, 9.9)],
  }, { storeys: [0] });
  assert.deepEqual(graph.lost, []);
});

test("half a storey sunk 0.6 m keeps its floor and the street door in it", () => {
  const half = (withDoor) =>
    build({
      floors: [slab(0, 0, 8, 10, 0), slab(8, 0, 16, 10, -0.6)],
      walls: [...shell(0, 0, 16, 10, -0.6, 3.4, withDoor ? [11.5, 12.5] : null)],
      doors: withDoor ? [doorAt(12, 0, -0.6)] : [doorAt(4, 5, 0)],
    }, { storeys: [0] });
  const { graph, exits } = half(true);
  const sunk = (g) => g.nodes.filter((_, k) => k % 3 === 1 && g.nodes[k] - 0.75 < -0.5).length;
  assert.equal(exits.length, 1);
  assert.ok(sunk(graph) > 200, `${sunk(graph)} places in the sunk half`);
  // Nothing leads to it: it stays out, and is said.
  const cut = half(false).graph;
  assert.equal(sunk(cut), 0);
  assert.equal(lostLevels(cut.lost).length, 1);
  assert.match(lostFloorText(cut.lost), /^\d+ m² of floor at -0\.6 m is not on the graph/);
});

test("a level that is missing still counts in the rank of the storey over it", () => {
  // Three storeys judged; the one in the middle is not on the graph.
  const nodes = [], edges = [], n = 12;
  for (const y of [0, 6]) for (let k = 0; k < n; k += 1) nodes.push(k * 2, y + 0.75, 0);
  for (let s = 0; s < 2; s += 1) for (let k = 0; k + 1 < n; k += 1) edges.push(s * n + k, s * n + k + 1);
  const kinds = new Uint8Array(2 * n + 1);
  kinds[0] = 2;
  nodes.push(-1, 3.75, 0);
  kinds[2 * n] = 1; // one stair joins the two
  edges.push(1, 2 * n, 2 * n, n);
  const graph = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds, spacing: 2, agentHeight: 0.75, upAxis: "y" };
  const top = (lost) => codeCheck({ ...graph, lost }, { exits: [0], levels: [0, 6] }).storeys[1].checks.find((c) => c.id === "exits").status;
  assert.equal(top([]), "pass", "second storey: one stair is enough for these few");
  assert.equal(top([{ height: 3, area: 48, why: "access" }]), "fail", "it is really the third");
});

test("floor lost on a judged storey is said there", () => {
  const c = tower(2, { roomsOn: [0, 1] }).code();
  assert.ok(!c.storeys.some((s) => s.checks.some((k) => k.id === "offgraph")));
  const { graph, exits, levels } = tower(2, { roomsOn: [0, 1] });
  const said = codeCheck({ ...graph, lost: [{ height: 3.1, area: 19, why: "access" }] }, { exits, levels });
  assert.equal(said.missing.length, 0);
  assert.match(said.storeys[1].checks.find((k) => k.id === "offgraph").text, /^19 m² more floor at this level has no door or stair/);
});

test("no storey judged is never a pass", () => {
  const s = summarizeResults({ codeResult: { storeys: [], doors: { status: "pass" }, limit: 60 } });
  assert.equal(s.codeSummary, "Cannot tell: no storey could be judged");
  assert.equal(s.codePass, false);
});

test("a huge site slab does not make the grid coarse, and is said", () => {
  const house = { walls: shell(0, 0, 12, 10, 0, 3, [5.5, 6.5]), doors: [doorAt(6, 0, 0)], roofMeshes: [slab(0, 0, 12, 10, 3.2)] };
  const { graph } = build({ ...house, floors: [slab(0, 0, 12, 10, 0), slab(-150, -150, 150, 150, -0.05)] });
  assert.equal(graph.stats.spacing, 0.5);
  assert.equal(graph.stats.coarsened, false);
  assert.ok(graph.stats.pavingLeftOut > 80000);
  assert.match(gridText(graph.stats, 0.5), /^Paving more than 10 m from the building is not in the grid \(about \d+ m²\)\.$/);
  assert.equal(build({ ...house, floors: [slab(0, 0, 12, 10, 0)] }).graph.stats.pavingLeftOut, 0);
  assert.match(gridText({ spacing: 1.05, coarsened: true, pavingLeftOut: 0 }, 0.5), /^The grid is 1\.05 m, not the 0\.50 m asked for/);
  assert.equal(gridText({ spacing: 0.5, coarsened: false }, 0.5), null);
});

test("a tower's floor plates are never cut to its core", () => {
  const plates = Array.from({ length: 6 }, (_, k) => slab(-60, -60, 60, 60, 3.5 * k));
  const cut = farPaving({ floors: plates, building: shell(-4, -4, 4, 4, 0, 21), covers: [], up: 1, h0: 0, h1: 2, spacing: 0.5, maxPoints: 40000 });
  assert.equal(cut, null);
});

test("people are placed on floor in no room unless it is settled as outdoors", () => {
  const { graph, exits, levels } = tower(1, { roomsOn: [] });
  // A room drawn over a corner only: the rest of the floor is in no room, under the same roof.
  const partly = { ...graph, exterior: Uint8Array.from(graph.kinds, (k, v) => (k === 0 && graph.nodes[v * 3] > 3 ? 1 : 0)), openAir: new Uint8Array(graph.kinds.length) };
  const count = (excludeStart) => simulateCrowd(partly, { exits, occupantArea: 9, start: [0, 0], seed: 1, excludeStart });
  const { outdoor } = exitEntrances(partly, { exits, levels });
  const before = count(null), after = count(outdoor);
  assert.ok(before.people * 2 < after.people, `${before.people} then ${after.people}`);
  assert.equal(after.outdoorArea, 0);
  const patio = count(Uint8Array.from(partly.exterior));
  assert.ok(patio.outdoorArea > 50);
});

test("the facts say who cannot leave and when the crowd was capped", () => {
  const crowd = { people: 5, exits: [{ people: 5 }], lastOut: 27, longestWait: 1, inside: 3, cutOff: 1, trapped: 8, capped: true, choice: "nearest" };
  const { text } = describeFacts({ crowd: { result: crowd, occupantArea: 9 } });
  assert.match(text, /1 cut off by the fire stayed where they were; 2 more still inside when the walk stopped; not among them, about 8 more on places that reach no exit/);
  assert.match(text, /the number of people was capped/);
});

/** Two halls of 25 m² on one storey, a door each, nothing between: places 0 to 24 and 25 to 49. */
function twoHalls() {
  const nodes = [], edges = [];
  for (let h = 0; h < 2; h += 1) for (let i = 0; i < 5; i += 1) for (let j = 0; j < 5; j += 1) {
    nodes.push(h * 20 + i, 0.75, j);
    const v = h * 25 + i * 5 + j;
    if (i < 4) edges.push(v, v + 5);
    if (j < 4) edges.push(v, v + 1);
  }
  const kinds = new Uint8Array(50);
  kinds[0] = kinds[25] = 2;
  return { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds, spacing: 1, agentHeight: 0.75, upAxis: "y" };
}
const PERF = { levels: [0], horizon: 1000, step: 1, speed: 1, pre1: 10, pre99: 30 };

test("people whose only exit is the blocked one fail the case, and are not left out of it", () => {
  const g = twoHalls(), safe = new Float64Array(50).fill(900);
  assert.equal(performanceCheck(g, safe, { ...PERF, exits: [0, 25] }).status, "pass");
  const shut = performanceCheck(g, safe, { ...PERF, exits: [0], exitsBefore: [0, 25] });
  assert.equal(shut.status, "fail");
  assert.equal(shut.storeys[0].shutIn, 24);
  assert.match(shut.storeys[0].text, /^24 places have no other way out once this exit is blocked/);
  // Cut off in the model from the start: a question about the model.
  const loose = performanceCheck(g, safe, { ...PERF, exits: [0] });
  assert.equal(loose.status, "cannot tell");
  assert.match(loose.storeys[0].text, /24 places reach no exit on the graph and are not judged: often a door or a stair the model lacks/);
  // A pocket under 10 m² is mentioned and does not change the verdict.
  assert.equal(performanceCheck({ ...g, spacing: 0.5 }, safe, { ...PERF, exits: [0] }).status, "pass");
});

test("the exit-blocked case with one exit fails, and says nothing of a plan to one picked exit", () => {
  const g = twoHalls(), plan = { deadlines: new Float64Array(50).fill(900) };
  const criterion = { label: "c", factor: 1, margin: 0 };
  const cases = (o) => planCases(performanceCheck, g, plan, { criterion, sensitivity: criterion, ...PERF, exits: [0], ...o });
  assert.equal(cases({}).length, 1);
  const one = cases({ blockedAsked: true })[1];
  assert.equal(caseStatus(one), "fail");
  assert.match(one.note, /has one exit/);
  assert.equal(caseStatus(cases({ blockedAsked: true, pickedOnly: true })[1]), "cannot tell");
  const entry = { label: "Fire", model: "m", detectionFrom: "set", cases: [one], coverage: "The fire run covered 4 %" };
  assert.equal(reportStatus([entry]), "fail");
  const html = reportHtml([entry], { title: "t", model: "m", date: "d", inputs: [], limits: [] });
  assert.match(html, /Fail: the building has one exit/);
  assert.match(html, /The fire run covered 4 %/);
});

test("a place the fire run did not cover never passes", () => {
  const g = twoHalls(), safe = new Float64Array(50).fill(900);
  const outside = outsideRun(g.nodes, { origin: [-1, 0, -1], size: [8, 3, 8], axes: [0, 1, 2] });
  assert.equal(outside.reduce((a, b) => a + b, 0), 25);
  const r = performanceCheck(g, safe, { ...PERF, exits: [0, 25], outside });
  assert.equal(r.status, "cannot tell");
  assert.match(r.storeys[0].text, /24 of 48 places lie outside the area the fire run covered/);
  assert.equal(outsideRun(g.nodes, null), null);
  assert.equal(coverageText({ clipped: false }), null);
  assert.match(coverageText({ clipped: true, inGrid: 0.04 }), /covered 4 % of the graph's places/);
});

test("a storey with no rooms gets heads by the storey rule, and floor in no room is named", () => {
  const nodes = [], n = 400;
  for (const y of [0, 3]) for (let i = 0; i < 20; i += 1) for (let j = 0; j < 20; j += 1) nodes.push(i * 0.5, y + 0.75, j * 0.5);
  const exterior = new Uint8Array(2 * n);
  exterior.fill(1, n); // the upper storey has no room
  exterior.fill(1, 0, 100); // and a quarter of the lower one
  const graph = { nodes: Float32Array.from(nodes), edges: new Uint32Array(0), kinds: new Uint8Array(2 * n), exterior, spacing: 0.5, agentHeight: 0.75, upAxis: "y" };
  assert.deepEqual(roomlessFloor(graph, [0, 3]), { bare: [{ index: 1, area: 100 }], partly: [{ index: 0, area: 25, of: 100 }] });
  const outdoor = new Uint8Array(2 * n).fill(1, 0, 100);
  assert.deepEqual(roomlessFloor(graph, [0, 3], outdoor).partly, []);
  const all = layoutStoreys(graph, [0, 3]), upper = layoutStoreys(graph, [0, 3], null, { only: new Set([1]) });
  assert.equal(upper.heads.length * 2, all.heads.length);
  assert.ok(upper.heads.every((h) => h.position[1] === 3));
});

test("a PredefinedType stated on the type only is the element's", () => {
  const W = { IFCRELDEFINESBYTYPE: 1, IFCSLAB: 2, IFCPLATE: 3, IFCCOVERING: 4, IFCTRANSPORTELEMENT: 5 };
  const v = (value) => ({ value });
  const lines = {
    10: { RelatedObjects: [v(20), v(21), v(22)], RelatingType: v(30) }, 11: { RelatedObjects: [v(23)], RelatingType: v(31) },
    20: { PredefinedType: null }, 21: { PredefinedType: v("NOTDEFINED") }, 22: { PredefinedType: v("FLOOR") }, 23: {},
    30: { PredefinedType: v("ROOF") }, 31: { PredefinedType: v("NOTDEFINED") },
  };
  const byType = { 1: [10, 11], 2: [20, 21, 22], 3: [23], 4: [], 5: [] };
  const api = { GetLineIDsWithType: (_, t) => ({ size: () => byType[t].length, get: (i) => byType[t][i] }), GetLine: (_, id) => lines[id] };
  assert.deepEqual(predefinedByType(api, 0, W), { 20: "ROOF", 21: "ROOF" });
});

test("the page takes the type's value, and each mesh's own id where items have no geometry", async () => {
  const model = {
    getItemsData: async (ids) => ids.map((id) => ({ PredefinedType: { value: id === 1 ? "FLOOR" : id === 2 ? "NOTDEFINED" : undefined } })),
    // Item 1 has no geometry and is left out of the answer.
    getItemsGeometry: async (ids) => ids.filter((id) => id !== 1).map((id) => [{ localId: id, positions: new Float32Array(9), indices: new Uint32Array(3) }]),
  };
  assert.deepEqual(await withPredefinedType(model, [1, 2, 3], "ROOF", { 1: "ROOF", 2: "ROOF", 3: "ROOF" }), [2, 3]);
  assert.deepEqual((await extractMeshes(model, [1, 2, 3])).map((m) => m.itemId), [2, 3]);
});

const square = (x, z, size, level, extra = {}) => ({
  type: "Feature",
  properties: { level, id: `r${level}-${x}`, ...extra },
  geometry: { type: "Polygon", coordinates: [[[x, z], [x + size, z], [x + size, z + size], [x, z + size], [x, z]]] },
});
const plan = (levels, features) => ({ type: "FeatureCollection", properties: { levels }, features });

test("a plan level with no height reaches to the next level, and a room does not stand through the floor over it", () => {
  const rooms = [square(0, 0, 8, 0), square(0, 0, 8, 1)];
  const m = parseGeoJSONPlan(plan([{ id: 0, ffl: 0 }, { id: 1, ffl: 2.8 }], rooms));
  assert.deepEqual(m.levels.map((l) => l.height), [2.8, 3]);
  assert.deepEqual(m.meta.warnings, []);
  const given = parseGeoJSONPlan(plan([{ id: 0, ffl: 0, height: 3.1 }, { id: 1, ffl: 3, height: 3 }], rooms));
  assert.equal(given.rooms[0].height, 3);
  assert.match(given.meta.warnings[0], /^1 room reaches up to 0\.10 m above the floor over it; lowered to it/);
  // A hall with a gallery in it keeps its height, and so does a room with nothing over it.
  const hall = parseGeoJSONPlan(plan([{ id: 0, ffl: 0, height: 6 }, { id: 1, ffl: 3, height: 3 }], [square(0, 0, 8, 0), square(0, 0, 3, 1), square(20, 0, 5, 0)]));
  assert.deepEqual(hall.rooms.map((r) => r.height), [6, 3, 6]);
});

test("a plan whose levels give no floor height is refused, not flattened", () => {
  const rooms = [square(0, 0, 8, 0), square(0, 0, 8, 1)];
  assert.throws(() => parseGeoJSONPlan(plan([{ id: 0, name: "Ground", elevation: 0 }, { id: 1, name: "First", elevation: 3 }], rooms)), /no floor level for levels Ground, First\. Give each level an "ffl"/);
  const text = parseGeoJSONPlan(plan([{ id: 0, ffl: "+0.00 m" }, { id: 1, ffl: "3,50" }], rooms));
  assert.deepEqual(text.levels.map((l) => l.ffl), [0, 3.5]);
  const own = parseGeoJSONPlan(plan([{ id: 0, ffl: 0 }, { id: 1 }], [square(0, 0, 8, 0), square(0, 0, 8, 1, { ffl: 3.2 })]));
  assert.deepEqual(own.levels.map((l) => l.ffl), [0, 3.2]);
  assert.equal(parseGeoJSONPlan(plan([{ id: 0 }], [square(0, 0, 8, 0)])).levels[0].ffl, 0, "one level needs none");
  assert.match(parseGeoJSONPlan(plan([{ id: 0, ffl: 0 }, { id: 1, ffl: 0 }], rooms)).meta.warnings[0], /same floor level/);
});

test("a plan's stair with an empty toLevel goes to the next level, and one that leads nowhere is said", () => {
  const stair = (properties) => ({ type: "Feature", properties: { kind: "stair", level: 0, ...properties }, geometry: { type: "Point", coordinates: [4, 4] } });
  const open = (properties, levels = [{ id: 0, name: "Ground", ffl: 0 }, { id: 1, name: "First", ffl: 3 }]) => parseGeoJSONPlan(plan(levels, [square(0, 0, 8, 0), square(0, 0, 8, 1), stair(properties)]));
  for (const p of [{}, { toLevel: null }, { toLevel: "" }, { toLevel: "First" }, { toLevel: 1 }, { levels: "0,1" }, { levels: ["Ground", "First"] }]) {
    const m = open(p);
    assert.equal(m.links.length, 1, JSON.stringify(p));
    assert.deepEqual(m.meta.warnings, []);
  }
  const lost = open({ toLevel: "Attic" });
  assert.equal(lost.links.length, 0);
  assert.match(lost.meta.warnings[0], /a stair on 0 with no level to go to \(Attic is not a level of the plan\); left out/);
  assert.match(open({ level: 1 }).meta.warnings[0], /with no level to go to; left out/);
});

test("every cell complex of a TopologicPy file is opened, and more than one is said", () => {
  const records = [];
  let k = 0;
  const cube = (x) => {
    const at = (a, b, c) => { const uuid = `v${k++}`; records.push({ type: "Vertex", uuid, coordinates: [x + a, b, c] }); return uuid; };
    const p = [at(0, 0, 0), at(4, 0, 0), at(4, 4, 0), at(0, 4, 0), at(0, 0, 3), at(4, 0, 3), at(4, 4, 3), at(0, 4, 3)];
    const faces = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]].map((f) => {
      const edges = f.map((a, i) => { const uuid = `e${k++}`; records.push({ type: "Edge", uuid, vertices: [p[a], p[f[(i + 1) % 4]]] }); return uuid; });
      const wire = `w${k++}`, face = `f${k++}`;
      records.push({ type: "Wire", uuid: wire, edges }, { type: "Face", uuid: face, wires: [wire] });
      return face;
    });
    const shell_ = `s${k++}`, cell = `c${k++}`;
    records.push({ type: "Shell", uuid: shell_, faces }, { type: "Cell", uuid: cell, shells: [shell_], dictionary: { id: `room ${x}` } });
    return cell;
  };
  const complex = (cells) => records.push({ type: "CellComplex", uuid: `cc${k++}`, cells });
  complex([cube(0), cube(4)]);
  assert.deepEqual(parseTopologicLOD1(records).meta.warnings, []);
  complex([cube(20)]);
  cube(40);
  const m = parseTopologicLOD1(records);
  assert.deepEqual(m.rooms.map((r) => r.id), ["room 0", "room 4", "room 20", "room 40"]);
  assert.match(m.meta.warnings[0], /holds 2 cell complexes/);
  assert.match(m.meta.warnings[1], /1 cell in no cell complex/);
});
