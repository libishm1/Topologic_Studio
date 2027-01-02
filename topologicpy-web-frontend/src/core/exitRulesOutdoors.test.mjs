/**
 * Exit rules where the model leaves something open: floor in no IfcSpace
 * (a patio, or a corridor whose space was never drawn), stairs with no floor
 * at the foot, no exit doors; and stairs and doors a wheelchair cannot use.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { codeCheck } from "./codeCheck.js";
import { auditStorey } from "./accessAudit.js";
import { runFine } from "./egressRun.js";
import { egressMap } from "./egressMap.js";
import { guidedHeadline, GUIDED_RUNS } from "./guided.js";
import { storeyRaster } from "./floorRaster.js";
import { summarizeResults } from "./workflowMode.js";
import { KIND_DOOR, KIND_FLOOR, KIND_LIFT, KIND_STAIR, buildLatticeGraph } from "./lattice.js";

// ---------------------------------------------------------------- a building, 1 m grid

const SPACED = 0, UNSPACED = 1, OPEN = 2;

function building() {
  const nodes = [], kinds = [], edges = [], floorKind = [], landing = [];
  const add = (x, y, z, kind, floor = SPACED, isLanding = 0) => {
    nodes.push(x, y + 0.75, z);
    kinds.push(kind);
    floorKind.push(floor);
    landing.push(isLanding);
    return kinds.length - 1;
  };
  const link = (...pairs) => edges.push(...pairs);
  /** w x d m of floor; returns (x, z) -> node. */
  const floor = (w, d, y, { x0 = 0, z0 = 0, kind = SPACED } = {}) => {
    const base = kinds.length;
    const id = (x, z) => base + z * w + x;
    for (let z = 0; z < d; z += 1) {
      for (let x = 0; x < w; x += 1) {
        add(x0 + x, y, z0 + z, KIND_FLOOR, kind);
        if (x) link(id(x - 1, z), id(x, z));
        if (z) link(id(x, z - 1), id(x, z));
      }
    }
    return id;
  };
  const door = (x, y, z, ...to) => {
    const v = add(x, y, z, KIND_DOOR);
    for (const t of to) link(t, v);
    return v;
  };
  /** A flight from node a (or -1) at height ya to node b (or -1) at yb. */
  const stair = ([x0, z0], [x1, z1], ya, yb, a, b) => {
    let p = a;
    for (let i = 1; i < 8; i += 1) {
      const v = add(x0 + ((x1 - x0) * i) / 8, ya + ((yb - ya) * i) / 8, z0 + ((z1 - z0) * i) / 8, KIND_STAIR);
      if (p >= 0) link(p, v);
      p = v;
    }
    if (b >= 0) link(p, b);
  };
  const check = (exits, levels, { flags = true, spaces = true } = {}) =>
    codeCheck(
      {
        nodes: Float32Array.from(nodes),
        edges: Uint32Array.from(edges),
        kinds: Uint8Array.from(kinds),
        landing: Uint8Array.from(landing),
        ...(flags ? { exterior: Uint8Array.from(floorKind, (k) => (k && spaces ? 1 : 0)), openAir: Uint8Array.from(floorKind, (k) => (k === OPEN ? 1 : 0)) } : {}),
        blocked: new Uint8Array(edges.length / 2),
        spacing: 1,
        upAxis: "y",
        agentHeight: 0.75,
      },
      { exits, levels, exitDoors: exits.map(() => ({ widthM: 1, leafM: 1 })) },
    );
  return { add, link, floor, door, stair, check };
}
const storey = (r, index) => r.storeys.find((s) => s.index === index);
const statusOf = (s, id) => s.checks.find((c) => c.id === id)?.status;
const textOf = (s, id) => s.checks.find((c) => c.id === id)?.text;

// ---------------------------------------------------------------- floor in no IfcSpace

function unspacedUpperStorey(kind) {
  const b = building();
  const g = b.floor(30, 20, 0);
  const u = b.floor(30, 30, 3.5, { kind });
  b.stair([2, 2], [2, 10], 0, 3.5, g(2, 1), u(2, 11));
  return b.check([b.door(-1, 0, 18, g(0, 18)), b.door(30, 0, 2, g(29, 2))], [0, 3.5]);
}

test("an upper storey with no IfcSpace stays in the check: 100 people on one stair is never a pass", () => {
  const r = unspacedUpperStorey(UNSPACED);
  assert.ok(storey(r, 1), "storey 2 has a row");
  assert.equal(statusOf(storey(r, 1), "exits"), "cannot tell");
  assert.match(textOf(storey(r, 1), "exits"), /900 m² of floor here is in no IfcSpace/);
  assert.equal(summarizeResults({ codeResult: r }).codePass, false);
});

test("an upper storey open to the sky is a terrace, not an indoor floor to judge", () => {
  const r = unspacedUpperStorey(OPEN);
  assert.equal(storey(r, 1), undefined);
  assert.equal(statusOf(storey(r, 0), "exits"), "pass");
});

test("rooms on a corridor with no IfcSpace reach the exits at its ends", () => {
  const b = building();
  const c = b.floor(40, 2, 0, { kind: UNSPACED });
  for (let i = 0; i < 4; i += 1) {
    const o = b.floor(9, 9, 0, { x0: i * 10, z0: 3 });
    b.door(i * 10 + 4, 0, 2, o(4, 0), c(i * 10 + 4, 1));
  }
  const s = storey(b.check([b.door(-1, 0, 0, c(0, 0)), b.door(40, 0, 0, c(39, 0))], [0]), 0);
  assert.equal(s.exits, 2);
  assert.equal(statusOf(s, "exits"), "pass", textOf(s, "exits"));
  assert.ok(s.area >= 400, "the corridor's floor is judged with the rooms'");
});

for (const kind of [UNSPACED, OPEN]) {
  test(`over a ground floor with no IfcSpace (${kind === OPEN ? "open to the sky" : "covered"}), storeys 2 and 3 keep their own single-exit limits`, () => {
    const b = building();
    const g = b.floor(20, 18, 0, { kind });
    const u = b.floor(20, 18, 3.5); // 40 people: over the 29 of storey 2, under the 49 of the ground floor
    const t = b.floor(15, 15, 7); // 25 people on storey 3: no single exit at all
    b.stair([10, 1], [10, 8], 0, 3.5, g(10, 0), u(10, 9));
    b.stair([10, 10], [10, 3], 3.5, 7, u(10, 11), t(10, 2));
    const r = b.check([b.door(-1, 0, 9, g(0, 9))], [0, 3.5, 7]);
    assert.equal(statusOf(storey(r, 1), "exits"), "fail", textOf(storey(r, 1), "exits"));
    assert.equal(statusOf(storey(r, 2), "exits"), "fail", textOf(storey(r, 2), "exits"));
    assert.equal(storey(r, 1).name, "Storey 2", "the ground floor keeps its number");
  });
}

test("two small shops on one paving slab are judged apart when the slab is open to the sky, and cannot tell when nothing says so", () => {
  // 25 people each: one exit is enough for a shop, not for both together.
  const shops = (kind, opts) => {
    const b = building();
    const A = b.floor(15, 15, 0), B = b.floor(15, 15, 0, { x0: 30 });
    const P = b.floor(50, 4, 0, { z0: -5, kind });
    return storey(b.check([b.door(7, 0, -1, A(7, 0), P(7, 3)), b.door(37, 0, -1, B(7, 0), P(37, 3))], [0], opts), 0);
  };
  assert.equal(statusOf(shops(OPEN), "exits"), "pass");
  assert.equal(statusOf(shops(OPEN, { spaces: false }), "exits"), "pass", "also in a model with no IfcSpaces");
  assert.equal(statusOf(shops(SPACED, { flags: false }), "exits"), "cannot tell");
});

// ---------------------------------------------------------------- outside stairs

/** Storey 2 (600 m2, 67 people, two exits needed): one inside stair, one outside down to `foot`. */
function escapeStair(foot) {
  const b = building();
  const g = b.floor(30, 20, 0);
  const u = b.floor(30, 20, 3.5);
  b.stair([2, 2], [2, 10], 0, 3.5, g(2, 1), u(2, 11));
  const top = b.door(30, 3.5, 18, u(29, 18));
  const pad = foot === "none" ? -1 : b.floor(3, 3, 0, { x0: 34, z0: 8, kind: OPEN })(0, 0);
  b.stair([31, 18], [34, 8], 3.5, 0, top, pad);
  return storey(b.check([b.door(-1, 0, 18, g(0, 18)), b.door(30, 0, 2, g(29, 2))], [0, 3.5]), 1);
}

test("an escape stair down to open ground is an exit, joined to an exit door or not", () => {
  const s = escapeStair("pad");
  assert.equal(s.exits, 2);
  assert.equal(statusOf(s, "exits"), "pass", textOf(s, "exits"));
  assert.equal(statusOf(s, "separation"), "pass");
});

test("an escape stair with no floor at its foot gives cannot tell, neither a fail nor a pass", () => {
  const s = escapeStair("none");
  assert.equal(statusOf(s, "exits"), "cannot tell");
  assert.match(textOf(s, "exits"), /no floor at its foot/);
});

test("stairs at the ends of an open gallery are exits for the rooms on it", () => {
  const b = building();
  const g = b.floor(30, 10, 0), u = b.floor(30, 10, 3.5); // 34 people upstairs: two exits needed
  const gallery = b.floor(40, 2, 3.5, { x0: -5, z0: 11, kind: OPEN });
  const yard = b.floor(50, 4, 0, { x0: -10, z0: 11, kind: OPEN });
  for (const x of [3, 15, 27]) b.door(x, 3.5, 10, u(x, 9), gallery(x + 5, 0));
  b.stair([-5, 12], [-9, 12], 3.5, 0, gallery(0, 1), yard(0, 1));
  b.stair([34, 12], [38, 12], 3.5, 0, gallery(39, 1), yard(49, 1));
  const s = storey(b.check([b.door(3, 0, 10, g(3, 9), yard(13, 0)), b.door(27, 0, 10, g(27, 9), yard(37, 0))], [0, 3.5]), 1);
  assert.equal(s.exits, 2);
  assert.equal(statusOf(s, "exits"), "pass", textOf(s, "exits"));
  assert.equal(s.unreached, 0);
});

test("a gallery stair does not hide a storey with one way down", () => {
  const b = building();
  const g = b.floor(30, 10, 0), u = b.floor(30, 10, 3.5);
  const gallery = b.floor(40, 2, 3.5, { x0: -5, z0: 11, kind: OPEN });
  const yard = b.floor(50, 4, 0, { x0: -10, z0: 11, kind: OPEN });
  b.door(3, 3.5, 10, u(3, 9), gallery(8, 0));
  b.stair([-5, 12], [-9, 12], 3.5, 0, gallery(0, 1), yard(0, 1));
  const s = storey(b.check([b.door(3, 0, 10, g(3, 9), yard(13, 0))], [0, 3.5]), 1);
  assert.equal(s.exits, 1);
  assert.equal(statusOf(s, "exits"), "fail");
});

// ---------------------------------------------------------------- no exit doors, and steps

test("a model that shows no exit door gives cannot tell on every storey", () => {
  const b = building();
  const f = [0, 3.5].map((y) => b.floor(20, 20, y));
  b.stair([1, 1], [1, 8], 0, 3.5, f[0](1, 0), f[1](1, 9));
  const r = b.check([], [0, 3.5]);
  for (const s of r.storeys) assert.equal(statusOf(s, "exits"), "cannot tell");
  assert.equal(summarizeResults({ codeResult: r }).codePass, false);
});

test("entry steps beside the main stair do not cut a raised ground floor off from the street", () => {
  const b = building();
  const lobby = b.floor(4, 4, 0), raised = b.floor(12, 12, 1.2, { z0: 5 }), up = b.floor(12, 12, 4.7, { z0: 5 });
  b.stair([1, 3], [1, 5], 0, 1.2, lobby(1, 3), raised(1, 0));
  b.stair([2, 5], [2, 10], 1.2, 4.7, raised(2, 1), up(2, 7));
  const r = b.check([b.door(1, 0, -1, lobby(1, 0))], [1.1, 4.7]);
  assert.equal(storey(r, 1).exits, 1, "the only stair counts for storey 2");
  assert.equal(statusOf(storey(r, 1), "exits"), "pass");
  assert.equal(storey(r, 0).parts.length, 1, "lobby and raised floor are one part");
});

test("exit doors that open onto entrance steps are the hall's exits", () => {
  const b = building();
  const hall = b.floor(30, 20, 0);
  const onSteps = (x, sign, end) => {
    const d = b.door(x, -0.6, 10);
    let p = d;
    for (let i = 1; i <= 3; i += 1) {
      const v = b.add(x + sign * i * 0.3, -0.6 + 0.15 * i, 10, KIND_STAIR);
      b.link(p, v);
      p = v;
    }
    b.link(p, end);
    return d;
  };
  const s = storey(b.check([onSteps(-1.2, 1, hall(0, 10)), onSteps(30.2, -1, hall(29, 10))], [0]), 0);
  assert.equal(s.exits, 2);
  assert.equal(statusOf(s, "exits"), "pass", textOf(s, "exits"));
});

// ---------------------------------------------------------------- the graph's own sign of open air

const slab = (itemId, x0, z0, x1, z1, y0, y1) => ({
  itemId,
  positions: Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1, x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1]),
  indices: Uint32Array.from([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7]),
});

test("the graph marks a patio as open air, not a covered corridor, and claims nothing when the roof is missing", () => {
  // Room 0..6 with a space; corridor 6..9 without; patio 9..13 outside the roof. All on one slab.
  const shell = (roofed) => buildLatticeGraph({
    floors: [slab(1, 0, 0, 13, 6, -0.2, 0)],
    roofs: [],
    roofMeshes: roofed ? [slab(2, 0, 0, 9, 6, 3, 3.2)] : [],
    spaces: [slab(3, 0, 0, 6, 6, 0, 2.9)],
    walls: [],
    doors: [],
    stairs: [],
    upAxis: "y",
    spacing: 0.5,
    agentHeight: 0.75,
  });
  const share = (g, x0, x1, flags) => {
    let all = 0, on = 0;
    for (let v = 0; v < g.kinds.length; v += 1) {
      const x = g.points[v * 3];
      if (x < x0 || x > x1) continue;
      all += 1;
      on += flags[v];
    }
    return on / all;
  };
  const g = shell(true);
  assert.equal(share(g, 6.5, 8.5, g.exterior), 1, "the corridor is in no space");
  assert.equal(share(g, 6.5, 8.5, g.openAir), 0, "but it is covered");
  assert.equal(share(g, 9.5, 12.5, g.openAir), 1, "the patio is open to the sky");
  assert.equal(share(g, 0.5, 5.5, g.openAir), 0);
  const bare = shell(false);
  assert.equal(share(bare, 9.5, 12.5, bare.openAir), 0, "no roof in the model: open sky says nothing");
});

// ---------------------------------------------------------------- wheelchairs

const wall = (x0, z0, x1, z1, y = 0) => slab(null, x0, z0, x1, z1, y, y + 2.8);
const room = (name, x0, z0, x1, z1, floor = 0) => ({
  name,
  floor,
  area: (x1 - x0) * (z1 - z0),
  footprint: Float64Array.from([x0, z0, x1, z0, x1, z1, x0, z0, x1, z1, x0, z1]),
  rect: { centre: [(x0 + x1) / 2, (z0 + z1) / 2], axis: [1, 0], half: [Math.max(x1 - x0, z1 - z0) / 2, Math.min(x1 - x0, z1 - z0) / 2] },
});
/** A wall along x with gaps. */
const wallX = (z0, z1, x0, x1, gaps) => {
  const out = [];
  let a = x0;
  for (const [p, q] of gaps) {
    out.push(wall(a, z0, p, z1));
    a = q;
  }
  return [...out, wall(a, z0, x1, z1)];
};

test("a stair behind a door too narrow for a wheelchair is not its refuge", () => {
  // Storey at 3 m: a 24 x 22 m hall with a lift, and a 1.4 m stair behind a door, its shaft all stair.
  const refuges = (doorWidth) => {
    const nodes = [], kinds = [], edges = [];
    const add = (x, y, z, k) => {
      nodes.push(x, y + 0.75, z);
      kinds.push(k);
      return kinds.length - 1;
    };
    const hall = (y) => {
      const base = kinds.length;
      for (let z = 0; z < 21; z += 1) {
        for (let x = 0; x < 23; x += 1) {
          const v = add(x + 0.7, y, z + 0.5, x === 1 && z === 1 ? KIND_LIFT : KIND_FLOOR);
          if (x) edges.push(v - 1, v);
          if (z) edges.push(v - 23, v);
        }
      }
      return (x, z) => base + z * 23 + x;
    };
    const g0 = hall(0), g1 = hall(3);
    const street = add(-0.1, 0, 10, KIND_DOOR);
    edges.push(street, g0(0, 9));
    const door = add(10.7, 3, 22.1, KIND_DOOR);
    const l1 = add(10.7, 3, 22.7, KIND_FLOOR), l2 = add(10.7, 3, 23.4, KIND_FLOOR);
    edges.push(door, g1(10, 20), door, l1, l1, l2);
    let p = l2;
    for (let i = 1; i < 8; i += 1) {
      const v = add(10.7, 3 - (3 * i) / 8, 23.4 + 0.3 * i, KIND_STAIR);
      edges.push(p, v);
      p = v;
    }
    const foot = add(10.7, 0, 26.2, KIND_FLOOR), out = add(10.7, 0, 27.1, KIND_DOOR);
    edges.push(p, foot, foot, out);
    const n = kinds.length;
    const graph = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: Uint8Array.from(kinds), upAxis: "y", agentHeight: 0.75, spacing: 1 };
    const w = doorWidth / 2;
    const walls = [0, 3].flatMap((y) => [
      wall(-0.2, -0.2, 24.2, 0, y), wall(-0.2, 0, 0, 22, y), wall(24, 0, 24.2, 22, y),
      wall(-0.2, 22, 10.7 - w, 22.2, y), wall(10.7 + w, 22, 24.2, 22.2, y),
      wall(9.8, 22.2, 10, 27.2, y), wall(11.4, 22.2, 11.6, 27.2, y), wall(9.8, 27, 11.6, 27.2, y),
    ]);
    const widths = new Float32Array(n);
    widths[door] = doorWidth;
    widths[street] = widths[out] = 1; // the wheelchair comes in and goes out by these
    const fine = runFine(
      graph,
      { exits: [street, out], levels: [0, 3], cell: 0.1, doorWidth: widths, doorFrameWidth: new Float32Array(n), doorEstimated: new Uint8Array(n), profile: "icc" },
      { floors: [slab(1, -0.2, -0.2, 24.2, 27.2, -0.2, 0), slab(2, -0.2, -0.2, 24.2, 27.2, 2.8, 3)], walls, stairs: [slab(3, 10, 22.2, 11.4, 27, 5.8, 6), slab(4, 10, 23.6, 11.4, 26, 0.1, 2.9)], doors: [] },
      [room("Hall 1", 0, 0, 24, 22, 0), room("Hall 2", 0, 0, 24, 22, 3)],
      new Map(),
    );
    const hall2 = fine.storeys[1].audit.egress.find((e) => e.name === "Hall 2");
    assert.ok(hall2, "a wheelchair reaches the hall by the lift");
    return hall2;
  };
  const narrow = refuges(0.7);
  assert.equal(narrow.refuges, 0, "0.70 m door: no refuge");
  assert.notEqual(narrow.status, "pass");
  assert.equal(refuges(1.0).refuges, 1, "1.00 m door: the same stair is a refuge");
});

test("a narrow side door does not block the corridor it opens off", () => {
  const cx = 6, op = 0.8, sw = 0.15;
  const walls = [
    ...wallX(1.5, 1.6, 0, 12, [[9.5, 10.6]]),
    ...wallX(-0.1, 0, 0, 12, [[1.5, 2.6], [cx - op / 2, cx + op / 2]]),
    wall(-0.3, -6, 0, 6), wall(12, -6, 12.3, 6), wall(-0.3, 5.6, 12.3, 5.9), wall(-0.3, -6.3, 12.3, -6),
    wall(cx - 0.5 - sw, -2, cx - 0.5, 0), wall(cx + 0.5, -2, cx + 0.5 + sw, 0), wall(cx - 0.5 - sw, -2, cx + 0.5 + sw, -1.9),
  ];
  const rooms = [room("West", 0, 0, 5, 1.5), room("East", 7, 0, 12, 1.5), room("Office", 0, 1.6, 12, 5.6), room("WC", cx - 0.5, -1.9, cx + 0.5, -0.1)];
  const R = storeyRaster({ floors: [slab(1, -0.5, -6.5, 12.5, 6.2, -0.2, 0)], walls }, { level: 0, seeds: [[0.5, 0.75], [11.5, 0.75], [3, 5], [3, -5.5], [cx, -1]], rooms, cell: 0.05 });
  const out = auditStorey(R, {
    rooms,
    doors: [{ x: cx, y: -0.05, width: op - 0.14, frameWidth: op, widthEstimated: true }, { x: 2.05, y: -0.05, width: 1 }, { x: 10.05, y: 1.55, width: 1 }],
    entrances: [{ x: 0.4, y: 0.75 }],
    ways: [{ x: 0.4, y: 0.75, kind: "exit", g: 0 }],
    required: 1,
  });
  assert.equal(out.reached.chair.has(1), true, "the corridor past the WC door stays open");
  assert.equal(out.reached.chair.has(2), true, "and so does the office beyond");
  assert.equal(out.reached.chair.has(3), false, "the WC behind the narrow door does not");
});

test("a wide door stays open beside a narrow one in the same opening", () => {
  const walls = [...wallX(2, 2.2, 0, 10, [[3, 5]]), wall(-0.2, -0.2, 10.2, 0), wall(-0.2, 6.2, 10.2, 6.4), wall(-0.2, 0, 0, 6.2), wall(10, 0, 10.2, 6.2)];
  const rooms = [room("Hall", 0, 0, 10, 2), room("Beyond", 0, 2.2, 10, 6.2)];
  const R = storeyRaster({ floors: [slab(1, -0.5, -0.5, 10.5, 6.7, -0.2, 0)], walls }, { level: 0, seeds: [[0.5, 0.5], [9.5, 5.7]], rooms, cell: 0.05 });
  const reaches = (wide) =>
    auditStorey(R, {
      rooms,
      doors: [{ x: 3.6, y: 2.1, width: wide }, { x: 4.6, y: 2.1, width: 0.66, frameWidth: 0.8, widthEstimated: true }],
      entrances: [{ x: 0.5, y: 1 }],
      ways: [{ x: 0.5, y: 1, kind: "exit", g: 0 }],
      required: 1,
    }).reached.chair.has(1);
  assert.equal(reaches(1.2), true);
  assert.equal(reaches(0.7), false, "two narrow doors still block it");
});

test("a room entered by a wide door is reached, whatever cupboard door it holds", () => {
  const dep = 0.5, frame = 0.75, h = 0.45, sw = 0.15, cx = 5.02, zf = 8 - dep - 0.15;
  const walls = [
    ...wallX(2, 2.2, 0, 10, [[1, 2.1]]), wall(-0.2, -0.2, 10.2, 0), wall(-0.2, 8, 10.2, 8.2), wall(-0.2, 0, 0, 8.2), wall(10, 0, 10.2, 8.2),
    ...wallX(zf, zf + 0.15, cx - h - sw, cx + h + sw, [[cx - frame / 2, cx + frame / 2]]), wall(cx - h - sw, zf, cx - h, 8), wall(cx + h, zf, cx + h + sw, 8),
  ];
  const rooms = [room("Corridor", 0, 0, 10, 2), room("Office", 0, 2.2, 10, 8)];
  const R = storeyRaster({ floors: [slab(1, -0.5, -0.5, 10.5, 8.5, -0.2, 0)], walls }, { level: 0, seeds: [[0.5, 0.5], [9.5, 7.5], [cx, 7.7]], rooms, cell: 0.05 });
  const out = auditStorey(R, {
    rooms,
    doors: [{ x: 1.55, y: 2.1, width: 0.87, frameWidth: 1.01, widthEstimated: true }, { x: cx, y: zf + 0.075, width: frame, frameWidth: frame }],
    entrances: [{ x: 0.5, y: 1 }],
    ways: [{ x: 0.5, y: 1, kind: "exit", g: 0 }],
    required: 1,
  });
  assert.equal(out.reached.chair.has(1), true);
});

// ---------------------------------------------------------------- what the app says

test("a room with a corner cut off keeps the exit and length of its longest walk", () => {
  const nodes = [], edges = [];
  for (let x = 0; x < 10; x += 1) {
    nodes.push(x, 0.75, 0);
    if (x) edges.push(x - 1, x);
  }
  nodes.push(12, 0.75, 0); // a place that reaches nothing
  const g = { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: new Uint8Array(11), upAxis: "y", agentHeight: 0.75, spacing: 1 };
  const [r] = egressMap(g, { exits: [0], levels: [0], rooms: [room("Hall", -1, -1, 13, 1)], limit: 60 }).rooms;
  assert.equal(r.unreached, 1);
  assert.equal(r.maxReachedDist, 9);
  assert.equal(r.reachedLabel, "Exit 1");
});

test("the guided run's headline says how many rooms the wheelchair audit cannot decide", () => {
  const run = GUIDED_RUNS.find((r) => r.id === "egress-access");
  assert.match(guidedHeadline(run, { egress: { farthest: 61.24, deadEnds: 3, byChair: 40, onFoot: 52, cannotTell: 5 } }), /40 of 52 rooms \(5 cannot tell\)/);
});
