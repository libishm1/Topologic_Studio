// The fine grid and the wheelchair audit on small rooms made here: what counts as floor, how wide a
// passage is however the building is turned, and which ways in and out a wheelchair may use.
import test from "node:test";
import assert from "node:assert/strict";
import { gridField, storeyRaster } from "./floorRaster.js";
import { auditStorey } from "./accessAudit.js";

const FACES = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7];
const T = 0.15;

/** Boxes, plan points and rooms in a plan turned by `deg` about a point off the grid. */
function plan(deg = 0) {
  const a = (deg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
  const at = (x, z) => [x * c - z * s + 3.217, x * s + z * c + 1.733];
  const box = (x0, z0, x1, z1, y0, y1, itemId = 1) => {
    const q = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]].map(([x, z]) => at(x, z));
    return { itemId, positions: Float32Array.from([...q.flatMap(([x, z]) => [x, y0, z]), ...q.flatMap(([x, z]) => [x, y1, z])]), indices: Uint32Array.from(FACES) };
  };
  const room = (name, x0, z0, x1, z1, floor = 0) => ({ name, floor, area: (x1 - x0) * (z1 - z0), footprint: Float64Array.from([[x0, z0], [x1, z0], [x1, z1], [x0, z0], [x1, z1], [x0, z1]].flatMap(([x, z]) => at(x, z))) });
  return { at, box, room };
}
/** The four walls round x0..x1, z0..z1. */
const shell = (box, x0, z0, x1, z1) => [box(x0 - T, z0 - T, x1 + T, z0, 0, 3), box(x0 - T, z1, x1 + T, z1 + T, 0, 3), box(x0 - T, z0, x0, z1, 0, 3), box(x1, z0, x1 + T, z1, 0, 3)];

test("a passage passes at its real width, however the building is turned and whatever the cell", () => {
  const pass = (wide, deg, cell) => {
    const { at, box, room } = plan(deg), z = 2 - wide / 2;
    const walls = [...shell(box, 0, 0, 12, 4), box(4, 0, 8, z, 0, 3), box(4, z + wide, 8, 4, 0, 3)];
    const rooms = [room("West", 0, 0, 4, 4), room("East", 8, 0, 12, 4)];
    const R = storeyRaster({ floors: [box(-T, -T, 12 + T, 4 + T, -0.2, 0)], walls }, { level: 0, seeds: [at(0.5, 0.5), at(11.5, 3.5), at(0.5, 3.5), at(11.5, 0.5)], rooms, cell });
    const [x, y] = at(1, 2);
    const out = auditStorey(R, { rooms, entrances: [{ x, y }], ways: [{ x, y, kind: "exit" }], required: 1 });
    return out.reached.chair.has(1) ? "pass" : Number.parseFloat(out.issues.find((i) => i.name === "East" && i.kind === "Passage too narrow")?.measured);
  };
  for (const cell of [0.05, 0.1]) {
    for (const deg of [0, 20, 33, 45, 71]) {
      assert.equal(pass(0.93, deg, cell), "pass", `0.93 m at ${deg} degrees, ${cell} m cells`);
      const shown = pass(0.88, deg, cell);
      assert.ok(Math.abs(shown - 0.88) < 0.021, `0.88 m at ${deg} degrees, ${cell} m cells: shown ${shown}`);
    }
  }
});

/** The walkable floor (m²) at 3 m of a plan turned by 20 degrees: a slab from x 0 to 5, 4 m deep, and what else is given. */
const { at: at20, box: box20 } = plan(20), slab = box20(0, 0, 5, 4, 2.8, 3);
const area = (geometry) => storeyRaster({ walls: [], floors: [slab], ...geometry }, { level: 3, seeds: [0.5, 4.5, 9.5].flatMap((x) => [at20(x, 0.5), at20(x, 3.5)]), cell: 0.05 }).walkArea;

test("the top of the room below is no floor", () => {
  // The room below runs on to x 10, its top face at this floor's height.
  assert.ok(Math.abs(area({ spaces: [box20(0, 0, 10, 4, 0, 3, 7)] }) - 20) < 0.6);
});

test("floor under low eaves is not walked, and a suspended ceiling is no roof", () => {
  // A roof 1.5 m over half of it: 10 m² left; drawn as a ceiling (trueRoof false) it takes nothing.
  const roof = box20(2.5, -1, 5.5, 5, 4.5, 4.7);
  assert.ok(Math.abs(area({ roofMeshes: [roof] }) - 10) < 0.6);
  assert.ok(Math.abs(area({ roofMeshes: [{ ...roof, trueRoof: false }] }) - 20) < 0.6);
});

test("a stair overhead closes the floor only where it is low", () => {
  const { at, box } = plan();
  const walk = (under) => {
    const R = storeyRaster({ floors: [box(0, 0, 10, 2, -0.2, 0)], walls: [], stairs: [box(4, 0, 6, 2, under, under + 0.2)] }, { level: 0, seeds: [at(1, 1), at(9, 1)], cell: 0.05 });
    return R.walkArea;
  };
  assert.ok(walk(2.3) > 19, "2.3 m: one walks under it");
  assert.ok(walk(1.9) < 16.5, "1.9 m: closed");
});

test("the floor finish carries on through a doorway drawn on the bare slab", () => {
  const { at, box, room } = plan(), rooms = [room("Hall", 0, 0, 5, 4), room("Office", 5.2, 0, 10, 4)];
  const run = (rise) => {
    const walls = [...shell(box, 0, 0, 10, 4), box(5, 0, 5.2, 1.4, 0, 3), box(5, 2.6, 5.2, 4, 0, 3)];
    const spaces = [box(0, 0, 5, 4, 0.03, 2.8, 11), box(5.2, 0, 10, 4, 0.03 + rise, 2.8, 12)];
    const R = storeyRaster({ floors: [box(-T, -T, 10 + T, 4 + T, -0.2, 0)], spaces, walls }, { level: 0, seeds: [at(1, 1), at(9, 1)], rooms, cell: 0.05 });
    const [x, y] = at(1, 2);
    return auditStorey(R, { rooms, entrances: [{ x, y }], ways: [{ x, y, kind: "exit" }], required: 1 }).reached.chair.has(1);
  };
  assert.equal(run(0), true, "30 mm of screed on both sides is no step");
  assert.equal(run(0.05), false, "a real 50 mm step between the rooms stays one");
});

test("a 15 mm step stops a wheelchair on coarse cells too, and a 1 in 13 ramp does not", () => {
  const { at, box, room } = plan(), rooms = [room("Low", 0, 0, 4, 4), room("High", 6, 0, 10, 4)];
  const run = (rise, foot, cell) => {
    const slope = { itemId: 3, positions: Float32Array.from([[foot, 0, 0], [6, rise, 0], [6, rise, 4], [foot, 0, 4]].flatMap(([x, y, z]) => [at(x, z)[0], y, at(x, z)[1]])), indices: Uint32Array.from([0, 2, 1, 0, 3, 2]) };
    const R = storeyRaster({ floors: [box(-T, -T, foot, 4 + T, -0.2, 0), box(6, -T, 10 + T, 4 + T, -0.2, rise), slope], walls: shell(box, 0, 0, 10, 4) }, { level: 0, seeds: [at(1, 1), at(9, 1)], rooms, cell });
    const [x, y] = at(1, 2);
    return auditStorey(R, { rooms, entrances: [{ x, y }], ways: [{ x, y, kind: "exit" }], required: 1 }).reached.chair.has(1);
  };
  for (const cell of [0.05, 0.1]) {
    assert.equal(run(0.015, 5.99, cell), false, `15 mm step, ${cell} m cells`);
    assert.equal(run(0.15, 6 - 0.15 * 13, cell), true, `1 in 13 ramp, ${cell} m cells`);
  }
});

test("an exit door too narrow for a wheelchair is neither a way in nor a way out", () => {
  const { at, box, room } = plan(), rooms = [room("Hall", 0, 0, 6, 4)];
  const run = (doorWidth, more = {}) => {
    const w = doorWidth / 2;
    const walls = [box(-T, -T, 0, 2 - w, 0, 3), box(-T, 2 + w, 0, 4 + T, 0, 3), box(0, -T, 6 + T, 0, 0, 3), box(0, 4, 6 + T, 4 + T, 0, 3), box(6, 0, 6 + T, 4, 0, 3)];
    const R = storeyRaster({ floors: [box(-3, -T, 6 + T, 4 + T, -0.2, 0)], walls }, { level: 0, seeds: [at(1, 1), at(-2, 1)], rooms, cell: 0.05 });
    const [x, y] = at(-T / 2, 2);
    const way = { x, y, kind: "exit", viaDoors: [9] };
    return auditStorey(R, { rooms, doors: [{ x, y, node: 9, width: doorWidth, ...more }], entrances: [way], ways: [way], required: 1 });
  };
  const narrow = run(0.7);
  assert.deepEqual([narrow.rooms.byChair, narrow.issues[0].kind], [0, "Door too narrow"]);
  assert.equal(narrow.act[0]?.kind, "Widen door");
  const wide = run(1);
  assert.deepEqual([wide.rooms.byChair, wide.egress[0].exits, wide.egress[0].status], [1, 1, "pass"]);
  const close = run(0.9, { width: 0.76, frameWidth: 0.9, widthEstimated: true });
  assert.deepEqual([close.rooms.byChair, close.rooms.cannotTell], [0, 1]);
});

test("a store too narrow past its door is not reached, and a shallow cupboard is reached at the door", () => {
  const { at, box, room } = plan();
  const run = (wide, deep) => {
    const rooms = [room("Hall", 0, 0, 6, 4), room("Store", 2, 4.15, 2 + wide, 4.15 + deep)];
    const mid = 2 + wide / 2, w = Math.min(0.43, wide / 2);
    const walls = [box(-T, -T, 6 + T, 0, 0, 3), box(-T, 0, 0, 4, 0, 3), box(6, 0, 6 + T, 4, 0, 3), box(-T, 4, mid - w, 4 + T, 0, 3), box(mid + w, 4, 6 + T, 4 + T, 0, 3),
      box(2 - T, 4.15, 2, 4.3 + deep, 0, 3), box(2 + wide, 4.15, 2 + wide + T, 4.3 + deep, 0, 3), box(2, 4.15 + deep, 2 + wide, 4.3 + deep, 0, 3)];
    const R = storeyRaster({ floors: [box(-T, -T, 6 + T, 12, -0.2, 0)], walls }, { level: 0, seeds: [at(1, 1), at(mid, 4.4)], rooms, cell: 0.05 });
    const [x, y] = at(1, 2), [dx, dy] = at(mid, 4 + T / 2);
    return auditStorey(R, { rooms, doors: [{ x: dx, y: dy, width: 0.86 }], entrances: [{ x, y }], ways: [{ x, y, kind: "exit" }], required: 1 });
  };
  const store = run(0.7, 5);
  assert.equal(store.reached.chair.has(1), false);
  assert.match(store.issues.find((i) => i.name === "Store").measured, /^0\.7\d? m$|^0\.70 m$/);
  assert.equal(run(1.2, 0.5).reached.chair.has(1), true);
});

test("a lift counts once, and only for what a wheelchair can get to it from below", () => {
  const { at, box, room } = plan(), rooms = [room("Office", 0, 0, 8, 6)];
  const R = storeyRaster({ floors: [box(-T, -T, 8 + T, 6 + T, -0.2, 0)], walls: shell(box, 0, 0, 8, 6) }, { level: 0, seeds: [at(1, 1)], rooms, cell: 0.05 });
  const run = (state) => {
    const stops = [at(1, 1), at(1.5, 1.5)].map(([x, y]) => ({ x, y, kind: "lift", shaft: 0, state, why: "why" }));
    return auditStorey(R, { rooms, entrances: stops, ways: stops, required: 2 });
  };
  assert.deepEqual([run("pass").rooms.byChair, run("pass").egress[0].lifts, run("pass").egress[0].status], [1, 1, "fail"]);
  assert.deepEqual([run("cannot tell").rooms.byChair, run("cannot tell").rooms.cannotTell], [0, 1]);
  assert.deepEqual([run("fail").rooms.byChair, run("fail").issues[0].kind], [0, "Lift out of reach"]);
});

test("steps inside a storey link the two floors for a walker", () => {
  const { at, box } = plan();
  const R = storeyRaster({ floors: [box(0, 0, 4, 2, -0.2, 0), box(5, 0, 9, 2, -0.2, 0)], walls: [] }, { level: 0, seeds: [at(1, 1), at(8, 1)], cell: 0.1 });
  const cell = (x, z) => {
    const [a, b] = at(x, z);
    return Math.floor((b - R.b0) / R.cell) * R.w + Math.floor((a - R.a0) / R.cell);
  };
  const from = [{ cells: [cell(0.5, 1)], id: 0 }], links = new Map([[cell(3.5, 1), [[cell(5.5, 1), 2.4]]]]);
  assert.equal(gridField(R, from).dist[cell(8, 1)], Infinity);
  assert.ok(Math.abs(gridField(R, from, { links }).dist[cell(8, 1)] - 7.9) < 0.3);
});
