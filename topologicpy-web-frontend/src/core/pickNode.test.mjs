/** Which graph node a click takes (pickNode.js). */
import test from "node:test";
import assert from "node:assert/strict";
import { pickNode } from "./pickNode.js";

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
