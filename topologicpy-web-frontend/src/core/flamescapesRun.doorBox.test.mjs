/**
 * The app's open doors for snapHoles (2026-12-01): a door's meshes are one
 * box, widened through its wall to DOOR_WALL. Run with npm test, or alone:
 * node --test src/core/flamescapesRun.doorBox.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { DOOR_WALL, doorBox, doorGroups } from "./flamescapesRun.js";

const quad = (x0, y0, z0, x1, y1, z1, itemId) => ({ positions: Float32Array.from([x0, y0, z0, x1, y1, z1]), indices: new Uint32Array(0), itemId });

test("a door's leaf and frame are one box; a mesh without an item id is its own", () => {
  const groups = doorGroups([quad(0, 0, 0, 0.9, 2.1, 0.05, 7), quad(-0.05, 0, -0.02, 0.95, 2.15, 0.07, 7), quad(5, 0, 0, 6, 2, 0.04)]);
  assert.deepEqual(groups.map((g) => g.length), [2, 1]);
  const b = doorBox(groups[0], [0, 1, 2]);
  assert.deepEqual(b.slice(0, 4).map((x) => +x.toFixed(3)), [-0.05, 0.95, 0, 2.15]);
  assert.ok(Math.abs(b[5] - b[4] - DOOR_WALL) < 1e-6, "widened through its wall");
  assert.ok(Math.abs((b[4] + b[5]) / 2 - 0.025) < 1e-6, "about the door's own middle");
});

test("a door along the other plan axis is widened on that axis", () => {
  const b = doorBox([quad(3, 0, 1, 3.04, 2.1, 1.9, 1)], [0, 1, 2]);
  assert.ok(Math.abs(b[1] - b[0] - DOOR_WALL) < 1e-6);
  assert.deepEqual([b[4], b[5]].map((x) => +x.toFixed(3)), [1, 1.9]);
});

test("a door already thicker than DOOR_WALL keeps its thickness, and Z-up axes map into local [x, up, z]", () => {
  const thick = doorBox([quad(0, 0, 1, 0.9, 2.1, 1.6, 1)], [0, 1, 2]);
  assert.ok(Math.abs(thick[5] - thick[4] - 0.6) < 1e-6, "does not shrink a 0.6 m door to DOOR_WALL");
  // Z-up: input [x, y, z] = [0..0.9, 1..1.05, 0..2.1], axes [0, 2, 1] maps local up = input z, local z = input y.
  const zUp = doorBox([quad(0, 1, 0, 0.9, 1.05, 2.1, 2)], [0, 2, 1]);
  assert.deepEqual(zUp.slice(0, 4).map((x) => +x.toFixed(3)), [0, 0.9, 0, 2.1]);
  assert.ok(Math.abs(zUp[5] - zUp[4] - DOOR_WALL) < 1e-6);
  assert.ok(Math.abs((zUp[4] + zUp[5]) / 2 - 1.025) < 1e-6);
});
