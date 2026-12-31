// Run with: node --test src/core/doorMeta.test.mjs
// The door widths the wheelchair audit reads, from the IFC's doors to the audit's result.
import { test } from "node:test";
import assert from "node:assert/strict";
import { accessDoorWidthMeta } from "./doorMeta.js";
import { runFine } from "./egressRun.js";
import { clearWidth } from "./ifcSemantics.js";

const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, `${a} is not ${b}`);
const semantics = (overall, operation, parts) => ({ doors: [{ id: 7, overallWidthM: overall, ...clearWidth(overall, operation, parts) }] });

test("one leaf's width, its share of the frame, and both leaves, per door node", () => {
  const graph = { nodes: new Float32Array(9), doors: [{ node: 1, itemId: 7 }, { node: 2, itemId: 8, width: 1.0 }, { node: -1, itemId: 7 }] };
  const m = accessDoorWidthMeta(graph, semantics(1.8, "DOUBLE_DOOR_SINGLE_SWING", { lining: 0.05, leaf: 0.04 }));
  for (const [key, want] of Object.entries({ doorWidth: 0.81, doorFrameWidth: 0.9, doorPairWidth: 1.62, doorPairFrame: 1.8, doorEstimated: 1, doorSizesStated: 1 })) near(m[key][1], want);
  // A door the file gives no width: the measured opening, no pair, nothing stated.
  for (const [key, want] of Object.entries({ doorWidth: 0.86, doorFrameWidth: 1, doorPairWidth: 0, doorEstimated: 1, doorSizesStated: 0 })) near(m[key][2], want);
  const uneven = accessDoorWidthMeta(graph, semantics(1.4, "DOUBLE_DOOR_SINGLE_SWING", { lining: 0.05, leaf: 0.04, share: 0.7 }));
  near(uneven.doorFrameWidth[1], 0.98);
  near(uneven.doorWidth[1], 0.87);
});

test("what both leaves would give reaches the page with the audit", () => {
  const box = (itemId, x0, y0, z0, x1, y1, z1) => ({
    itemId,
    positions: Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1, x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1]),
    indices: Uint32Array.from([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7]),
  });
  const room = (name, x0, z0, x1, z1) => ({ name, floor: 0, area: (x1 - x0) * (z1 - z0), footprint: Float64Array.from([x0, z0, x1, z0, x1, z1, x0, z0, x1, z1, x0, z1]) });
  // A hall (z 0 to 4) with the way in at x 0, and a room behind it through a 1.8 m double door at (4, 4.1).
  // The grid measured is as wide as the graph, so it has nodes near the corners too.
  const at = [[0.1, 2, 2], [0.5, 0.5, 0], [7.5, 0.5, 0], [4, 3.5, 0], [4, 4.1, 2], [4, 5, 0], [0.5, 7.5, 0], [7.5, 7.5, 0]];
  const nodes = Float32Array.from(at.flatMap(([x, z]) => [x, 0.75, z])), n = at.length;
  const graph = { nodes, edges: Uint32Array.from(Array.from({ length: n - 1 }, (_, i) => [i, i + 1]).flat()), kinds: Uint8Array.from(at.map((p) => p[2])), upAxis: "y", agentHeight: 0.75, spacing: 1, doors: [{ node: 4, itemId: 7 }, { node: 0, itemId: 8, width: 1.2 }] };
  const wall = (x0, z0, x1, z1) => box(1, x0, 0, z0, x1, 3, z1);
  const walls = [wall(-0.2, -0.2, 8.2, 0), wall(-0.2, 8, 8.2, 8.2), wall(-0.2, 0, 0, 8), wall(8, 0, 8.2, 8), wall(0, 4, 3.1, 4.2), wall(4.9, 4, 8, 4.2)];
  const audit = (operation, overall = 1.8) =>
    runFine(
      graph,
      { exits: [0], levels: [0], cell: 0.1, profile: "icc", ...accessDoorWidthMeta(graph, semantics(overall, operation)) },
      { floors: [box(2, -0.2, -0.2, -0.2, 8.2, 0, 8.2)], walls, stairs: [], doors: [] },
      [room("Hall", 0, 0, 8, 4), room("Room", 0, 4.2, 8, 8)],
      new Map(),
    ).storeys[0].audit;
  const pair = audit("DOUBLE_DOOR_SINGLE_SWING");
  assert.deepEqual([pair.rooms.byChair, pair.rooms.cannotTell, pair.bothLeaves?.byChair], [1, 1, 2]);
  const single = audit("SINGLE_SWING_LEFT", 1.2);
  assert.deepEqual([single.rooms.byChair, single.bothLeaves], [2, null]);
});
