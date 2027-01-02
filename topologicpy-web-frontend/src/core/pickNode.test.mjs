/** Which graph node a click takes (pickNode.js). */
import test from "node:test";
import assert from "node:assert/strict";
import { pickFloor, pickNode } from "./pickNode.js";

// Seen from straight above: 10 px a metre, higher nodes nearer the camera. A ground floor node and one 3 m over it.
const above = (x, y, z) => [x * 10, z * 10, (10 - y) / 20];
const nodes = Float32Array.from([5, 0.75, 5, 5, 3.75, 5, 8, 0.75, 5]);
const cutAt = (h) => (x, y) => y > h;

test("the nearest node to the camera under the pointer is taken", () => {
  assert.equal(pickNode(nodes, above, 50, 50), 1);
  assert.equal(pickNode(nodes, above, 78, 52), 2);
  assert.equal(pickNode(nodes, above, 65, 80), -1, "none within the tolerance");
});

test("a node hidden by the storey cut is never taken", () => {
  assert.equal(pickNode(nodes, above, 50, 50, { hidden: cutAt(2.2) }), 0);
  assert.equal(pickNode(nodes, above, 50, 50, { hidden: cutAt(5) }), 1, "with the upper storey shown it is");
  assert.equal(pickNode(nodes, above, 50, 50, { hidden: () => true }), -1);
});

test("nodes behind the camera or past the far plane are left out", () => {
  assert.equal(pickNode(nodes, (x, y, z) => [x * 10, z * 10, y > 3 ? 1.2 : 0.5], 50, 50), 0);
});

// Two floors 3 m apart, each a 0.5 m grid of places 0.75 m over it; the camera 8 m off, looking down at 45 degrees.
const grid = (n = 12) => Float32Array.from([0, 3].flatMap((f) => Array.from({ length: n * n }, (_, k) => [(k % n) * 0.5, f + 0.75, Math.floor(k / n) * 0.5]).flat()));
const rayTo = (x, y, z, from = [x, y + 5.7, z + 5.7]) => ({ origin: from, dir: [x - from[0], y - from[1], z - from[2]] });

test("a click between two places takes the floor it lands on, never the one below", () => {
  const nodes = grid();
  const floorOf = (i) => nodes[i * 3 + 1] - 0.75;
  for (const [x, z] of [[2.25, 2.25], [1.1, 3.3], [4.2, 0.6], [3, 3]]) {
    const i = pickFloor(nodes, rayTo(x, 3, z), { step: 0.5, lift: 0.75 });
    assert.equal(floorOf(i), 3);
    assert.ok(Math.abs(nodes[i * 3] - x) <= 0.25 + 1e-6 && Math.abs(nodes[i * 3 + 2] - z) <= 0.25 + 1e-6, "the square clicked");
    // With the grid drawn, the square is the one drawn, at the places' own height.
    const g = pickFloor(nodes, rayTo(x, 3.75, z), { step: 0.5, lift: 0.75, onGrid: true });
    assert.equal(g, i);
  }
});

test("a floor the storey cut hides is not clicked, and a side view meets none", () => {
  const nodes = grid();
  const under = (cut) => ({ step: 0.5, lift: 0.75, hidden: (x, floor) => floor > cut });
  assert.equal(nodes[pickFloor(nodes, rayTo(2.2, 0, 2.2), under(1.2)) * 3 + 1], 0.75);
  assert.equal(pickFloor(nodes, { origin: [3, 1.5, 20], dir: [0, -0.1, -1] }, under(5)), -1, "flatter than 10 degrees");
  assert.equal(pickFloor(nodes, rayTo(40, 0, 40), under(5)), -1, "past the building");
});
