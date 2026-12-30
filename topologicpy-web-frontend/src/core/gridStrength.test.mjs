import { test } from "node:test";
import assert from "node:assert/strict";
import { gridStrength } from "./gridStrength.js";

test("the grid stays readable beside a route, and stronger than the outlines of a ghosted building", () => {
  const beside = gridStrength({ hasPath: true, ghost: true });
  assert.ok(beside.graph >= 0.5, `grid at ${beside.graph}`);
  assert.ok(beside.graph > 2 * beside.outlines);
  assert.ok(gridStrength({ ghost: true }).graph > beside.graph, "with no route it is stronger still");
});

test("the outlines step back only for a grid that is shown inside a ghosted building", () => {
  assert.equal(gridStrength({ visible: false, ghost: true }).outlines, 0.6);
  assert.equal(gridStrength({ visible: true, ghost: false }).outlines, 0.6);
});

test("a layer colouring the grid keeps its own strength", () => {
  assert.equal(gridStrength({ colouring: { opacity: 0.75 }, hasPath: true }).graph, 0.75);
});
