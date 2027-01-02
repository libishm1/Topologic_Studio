/**
 * Unit tests for egressRun.js (rooms, runMap, runFine, distanceImage, accessImage).
 * Pins current orchestration, viewer link generation, route/node stripping,
 * fast-marching comparison, and storey raster / accessibility audit outputs.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { rooms, runFine, runMap } from "./egressRun.js";

function box(x0, y0, z0, x1, y1, z1, itemId = null) {
  const positions = Float32Array.from([
    x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1,
    x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1,
  ]);
  const indices = Uint32Array.from([
    0, 2, 1, 0, 3, 2,
    4, 5, 6, 4, 6, 7,
    0, 1, 5, 0, 5, 4,
    1, 2, 6, 1, 6, 5,
    2, 3, 7, 2, 7, 6,
    3, 0, 4, 3, 4, 7,
  ]);
  return itemId == null ? { positions, indices } : { itemId, positions, indices };
}

function makeRoom(name, x0, z0, x1, z1, floor = 0) {
  const w = x1 - x0;
  const d = z1 - z0;
  return {
    name,
    floor,
    area: w * d,
    footprint: Float64Array.from([x0, z0, x1, z0, x1, z1, x0, z0, x1, z1, x0, z1]),
    rect: {
      centre: [(x0 + x1) / 2, (z0 + z1) / 2],
      axis: w >= d ? [1, 0] : [0, 1],
      half: [Math.max(w, d) / 2, Math.min(w, d) / 2],
    },
  };
}

function buildPlanGraph({ step = 0.5, floors = [{ y: 0, rects: [[0, 0, 12, 2]] }], doors = [], lifts = [], stairEdges = [] }) {
  const index = new Map();
  const nodes = [];
  const kinds = [];
  const edges = [];
  const doorSet = new Set(doors.map(([s, i, j]) => `${s}:${i},${j}`));
  const liftSet = new Set(lifts.map(([s, i, j]) => `${s}:${i},${j}`));

  floors.forEach(({ y, rects }, s) => {
    const cells = new Set();
    for (const [x0, z0, x1, z1] of rects) {
      for (let i = Math.round(x0 / step); i <= Math.round(x1 / step); i += 1) {
        for (let j = Math.round(z0 / step); j <= Math.round(z1 / step); j += 1) {
          cells.add(`${i},${j}`);
        }
      }
    }
    for (const key of cells) {
      const [i, j] = key.split(",").map(Number);
      const id = `${s}:${i},${j}`;
      index.set(id, nodes.length / 3);
      nodes.push(i * step, y + 0.75, j * step);
      kinds.push(doorSet.has(id) ? 2 : liftSet.has(id) ? 3 : 0);
    }
    for (const key of cells) {
      const [i, j] = key.split(",").map(Number);
      const a = index.get(`${s}:${i},${j}`);
      for (const [di, dj] of [[1, 0], [0, 1], [1, 1], [1, -1]]) {
        const b = index.get(`${s}:${i + di},${j + dj}`);
        if (b === undefined) continue;
        if (di && dj && (!index.has(`${s}:${i + di},${j}`) || !index.has(`${s}:${i},${j + dj}`))) continue;
        edges.push(a, b);
      }
    }
  });

  for (const [aKey, bKey] of stairEdges) {
    const a = index.get(aKey);
    const b = index.get(bKey);
    if (a !== undefined && b !== undefined) edges.push(a, b);
  }

  return {
    nodes: Float32Array.from(nodes),
    edges: Uint32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    upAxis: "y",
    agentHeight: 0.75,
    spacing: step,
    index,
  };
}

test("egressRun.rooms returns empty array without spaces and extracts rooms from space meshes", () => {
  assert.deepEqual(rooms(null, null, "y"), []);
  assert.deepEqual(rooms({}, null, "y"), []);
  assert.deepEqual(rooms({ spaces: [] }, null, "y"), []);

  const geometry = {
    spaces: [
      box(0, 0, 0, 5, 3, 4, 101),
      box(5.2, 0, 0, 10.2, 3, 4, 102),
    ],
    floors: [box(-0.5, -0.2, -0.5, 11, 0, 4.5)],
    roofMeshes: [box(-0.5, 3, -0.5, 11, 3.2, 4.5)],
    walls: [],
    ceilings: [],
  };
  const names = new Map([[101, "Office A"], [102, "Office B"]]);
  const extracted = rooms(geometry, names, "y");
  assert.equal(extracted.length, 2);
  assert.deepEqual(extracted.map((r) => r.name).sort(), ["Office A", "Office B"]);
  for (const r of extracted) {
    assert.ok(Math.abs(r.area - 20) < 0.2, `expected ~20 m^2 room area, got ${r.area}`);
  }
});

test("egressRun.runMap builds routeLinks and deadLinks Float32Arrays and strips route/nodes", () => {
  // Corridor x=0..16, z=0..2 with exit at (0,1), plus a long dead-end spur x=8..24, z=2..4
  // and a room at x=1..4, z=2.5..5.5 connected by a door.
  const graph = buildPlanGraph({
    step: 0.5,
    floors: [{
      y: 0,
      rects: [
        [0, 0, 12, 2],
        [12, 0, 22, 1.5],
        [2, 2, 5, 5],
      ],
    }],
    doors: [[0, 0, 2], [0, 7, 4]],
  });
  const exits = [graph.index.get("0:0,2")];
  const roomList = [
    makeRoom("Corridor", 0, 0, 22, 2),
    makeRoom("Study", 2, 2, 5, 5),
  ];

  const out = runMap(graph, { exits, levels: [0] }, roomList);
  assert.ok(out.routeLinks instanceof Float32Array);
  assert.equal(out.routeLinks.length % 6, 0);
  assert.ok(out.routeLinks.length > 0, "expected route segments for rooms");
  assert.ok(out.deadLinks instanceof Float32Array);
  assert.equal(out.deadLinks.length % 6, 0);
  for (const r of out.rooms) {
    assert.equal(r.route, undefined, "runMap must strip per-room route arrays");
  }
  if (out.deadEnds) {
    for (const c of out.deadEnds.corridors) {
      assert.equal(c.nodes, undefined, "runMap must strip dead-end corridor node arrays");
    }
  }
});

test("egressRun.runFine runs storey raster, distance/access RGBA images, fastMarching check, and map feedback", () => {
  // Two-storey miniature building:
  // Storey 0 (y=0): corridor x=0..10, z=0..2; Room A x=0..4, z=2.2..6 (0.95 m door);
  //   Room B x=4.2..8, z=2.2..6 (0.65 m narrow door); disconnected alcove x=8.2..10, z=2.2..6 (unreachable);
  //   exit at (0.5, 1), stair base at (9.5, 1), lift at (2.0, 1).
  // Storey 1 (y=3): corridor x=0..10, z=0..2 linked by stair at (9.5, 1) and lift at (2.0, 1).
  const graph = buildPlanGraph({
    step: 0.5,
    floors: [
      { y: 0, rects: [[0, 0, 10, 2], [0, 2, 8, 6]] },
      { y: 3, rects: [[0, 0, 10, 2]] },
    ],
    doors: [[0, 0, 2], [0, 4, 4], [0, 12, 4]],
    lifts: [[0, 4, 2], [1, 4, 2]],
    stairEdges: [["0:19,2", "1:19,2"]],
  });
  const exits = [graph.index.get("0:0,2")];
  const n = graph.nodes.length / 3;
  const doorWidth = new Float32Array(n);
  doorWidth[graph.index.get("0:0,2")] = 1.0;
  doorWidth[graph.index.get("0:4,4")] = 0.95;
  doorWidth[graph.index.get("0:12,4")] = 0.65;

  const walls = [
    // Storey 0 perimeter & partition with wide + narrow doorway + closed alcove
    box(-0.2, 0, -0.2, 10.2, 2.8, 0),
    box(-0.2, 0, 6, 10.2, 2.8, 6.2),
    box(-0.2, 0, 0, 0, 2.8, 6),
    box(10, 0, 0, 10.2, 2.8, 6),
    box(0, 0, 2, 1.5, 2.8, 2.2),
    box(2.5, 0, 2, 5.65, 2.8, 2.2),
    box(6.35, 0, 2, 10, 2.8, 2.2),
    box(4, 0, 2.2, 4.2, 2.8, 6),
    box(8, 0, 2.2, 8.2, 2.8, 6),
    // Storey 1 perimeter
    box(-0.2, 3, -0.2, 10.2, 5.8, 0),
    box(-0.2, 3, 2, 10.2, 5.8, 2.2),
    box(-0.2, 3, 0, 0, 5.8, 2),
    box(10, 3, 0, 10.2, 5.8, 2),
  ];
  const floors = [
    box(-0.2, -0.2, -0.2, 10.2, 0, 6.2),
    box(-0.2, 2.8, -0.2, 10.2, 3, 2.2),
  ];
  // Include a thin closed door leaf at the wide doorway to exercise door-leaf opening in floorRaster
  const doorMeshes = [
    box(1.55, 0, 2.08, 2.45, 2.1, 2.12),
  ];
  const stairs = [
    box(8.8, 0, 0.3, 9.8, 3, 1.7),
  ];
  const geometry = { floors, walls, doors: doorMeshes, stairs };
  const roomList = [
    makeRoom("Corridor 0", 0, 0, 10, 2, 0),
    makeRoom("Room A", 0, 2.2, 4, 6, 0),
    makeRoom("Room B", 4.2, 2.2, 8, 6, 0),
    makeRoom("Alcove", 8.2, 2.2, 10, 6, 0),
    makeRoom("Corridor 1", 0, 0, 10, 2, 3),
  ];

  const out = runFine(
    graph,
    { exits, levels: [0, 3], cell: 0.1, limit: 6, fastMarching: true, doorWidth, profile: "icc" },
    geometry,
    roomList,
    new Map(),
  );

  assert.equal(out.storeys.length, 2);
  assert.equal(out.images.length, 2);
  assert.ok(out.ms >= 0);
  assert.ok(out.map && out.map.routeLinks instanceof Float32Array);

  const s0 = out.storeys[0];
  assert.equal(s0.storey, 0);
  assert.ok(s0.walkArea > 40);
  assert.ok(s0.bodyArea > 20);
  assert.ok(s0.farthest > 5);
  assert.equal(s0.farthestAt.length, 3);
  assert.ok(s0.mean > 0);
  assert.ok(s0.fastMarching && Number.isFinite(s0.fastMarching.max));
  assert.ok(s0.audit.rooms.onFoot >= 2);
  assert.ok(s0.audit.rooms.byChair >= 1);

  // As many accessible ways out as the code check asks for exits, whatever this grid's cells or the crowd's
  // area a person: at 9 m² each this storey has fewer than 50 people and one exit is enough; the one above
  // has no exit at all on this graph, so it lacks the two it needs.
  const needed = (cell, occupantArea) => runFine(graph, { exits, levels: [0, 3], cell, limit: 6, doorWidth, profile: "icc", occupantArea }, geometry, roomList, new Map()).storeys.map((s) => s.audit.required);
  assert.deepEqual(needed(0.1, 0.5), [1, 2]);
  assert.deepEqual(needed(0.05, 9), [1, 2]);

  const img0 = out.images[0];
  assert.equal(img0.distance.length, img0.w * img0.h * 4);
  assert.equal(img0.access.length, img0.w * img0.h * 4);
  // Distance image has non-transparent walkable pixels (alpha 210) including >limit red and contour dark pixels.
  let hasAlpha210 = false;
  let hasRedOverLimit = false;
  let hasContour = false;
  for (let k = 0; k < img0.w * img0.h; k += 1) {
    const o = k * 4;
    if (img0.distance[o + 3] === 210) hasAlpha210 = true;
    if (img0.distance[o] === 220 && img0.distance[o + 1] === 38 && img0.distance[o + 2] === 38) hasRedOverLimit = true;
    if (img0.distance[o] === 30 && img0.distance[o + 1] === 41 && img0.distance[o + 2] === 59) hasContour = true;
  }
  assert.ok(hasAlpha210, "expected walkable pixels in distance image");
  assert.ok(hasRedOverLimit, "expected over-limit red pixels for limit=6 m");
  assert.ok(hasContour, "expected 5 m contour pixels");

  // Access image has wheelchair green and foot-only amber pixels.
  let hasGreen = false;
  let hasAmber = false;
  for (let k = 0; k < img0.w * img0.h; k += 1) {
    const o = k * 4;
    if (img0.access[o + 3] !== 200) continue;
    if ((img0.access[o] === 21 && img0.access[o + 1] === 128) || (img0.access[o] === 74 && img0.access[o + 1] === 222)) hasGreen = true;
    if (img0.access[o] === 245 && img0.access[o + 1] === 158) hasAmber = true;
  }
  assert.ok(hasGreen, "expected wheelchair-accessible green pixels in access image");
  assert.ok(hasAmber, "expected foot-only amber pixels behind narrow door");
});
