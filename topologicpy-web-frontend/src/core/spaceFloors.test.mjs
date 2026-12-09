/**
 * Unit tests for spaceFloors.js (VOID_NAME, slabsMissing, floorsFromSpaces).
 * Pins void-name matching, slab-coverage threshold logic, downward vs upward
 * bottom-face selection, arbitrary upAxis handling, and closed slab extrusion.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { VOID_NAME, floorsFromSpaces, slabsMissing } from "./spaceFloors.js";

/** Closed axis-aligned box with outward-facing triangles (Y up). */
function boxY(x0, y0, z0, x1, y1, z1, itemId = 1) {
  const positions = Float32Array.from([
    x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1,
    x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1,
  ]);
  const indices = Uint32Array.from([
    0, 1, 2, 0, 2, 3, // bottom (normal -y)
    4, 6, 5, 4, 7, 6, // top (normal +y)
    0, 5, 1, 0, 4, 5,
    1, 6, 2, 1, 5, 6,
    2, 7, 3, 2, 6, 7,
    3, 4, 0, 3, 7, 4,
  ]);
  return { itemId, positions, indices };
}

/** Single upward-facing horizontal quad at y=y0 (no downward faces). */
function upwardQuadY(x0, z0, x1, z1, y0 = 0, itemId = 2) {
  const positions = Float32Array.from([
    x0, y0, z0,
    x0, y0, z1,
    x1, y0, z1,
    x1, y0, z0,
  ]);
  const indices = Uint32Array.from([0, 1, 2, 0, 2, 3]);
  return { itemId, positions, indices };
}

/** Closed axis-aligned box with Z up. */
function boxZ(x0, y0, z0, x1, y1, z1, itemId = 3) {
  const positions = Float32Array.from([
    x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0,
    x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1,
  ]);
  const indices = Uint32Array.from([
    0, 2, 1, 0, 3, 2, // bottom (normal -z)
    4, 5, 6, 4, 6, 7, // top (normal +z)
    0, 1, 5, 0, 5, 4,
    1, 2, 6, 1, 6, 5,
    2, 3, 7, 2, 7, 6,
    3, 0, 4, 3, 4, 7,
  ]);
  return { itemId, positions, indices };
}

test("VOID_NAME matches atrium and shaft void names and rejects ordinary rooms", () => {
  assert.equal(VOID_NAME.test("Open to Below"), true);
  assert.equal(VOID_NAME.test("Atrium Void 2F"), true);
  assert.equal(VOID_NAME.test("Luftraum Halle"), true);
  assert.equal(VOID_NAME.test("Living Room"), false);
  assert.equal(VOID_NAME.test("Avoidance Office"), false);
});

test("slabsMissing compares slab horizontal plan area against half of space bottom area", () => {
  const space = boxY(0, 0, 0, 10, 3, 10, 10); // 100 m^2 floor
  const fullSlab = boxY(0, -0.2, 0, 10, 0, 10, 20); // 100 m^2 slab
  const halfSlab = boxY(0, -0.2, 0, 10, 0, 5, 21); // 50 m^2 slab (exact 50% boundary -> false)
  const smallSlab = boxY(0, -0.2, 0, 10, 0, 4.9, 22); // 49 m^2 slab (< 50% -> true)

  assert.equal(slabsMissing([], []), false);
  assert.equal(slabsMissing([fullSlab], []), false);
  assert.equal(slabsMissing([], [space]), true);
  assert.equal(slabsMissing([smallSlab], [space]), true);
  assert.equal(slabsMissing([halfSlab], [space]), false);
  assert.equal(slabsMissing([fullSlab], [space]), false);

  // Upward-facing space bottom without downward faces still counts via fallback.
  assert.equal(slabsMissing([], [upwardQuadY(0, 0, 4, 4, 0)]), true);
  assert.equal(slabsMissing([boxY(0, -0.2, 0, 4, 0, 4)], [upwardQuadY(0, 0, 4, 4, 0)]), false);

  // Z-up spaces and slabs work identically.
  const spaceZ = boxZ(0, 0, 0, 6, 5, 3, 30); // 30 m^2
  const smallSlabZ = boxZ(0, 0, -0.2, 3, 4, 0, 31); // 12 m^2 < 15 m^2
  const largeSlabZ = boxZ(0, 0, -0.2, 6, 5, 0, 32); // 30 m^2
  assert.equal(slabsMissing([smallSlabZ], [spaceZ], { upAxis: "z" }), true);
  assert.equal(slabsMissing([largeSlabZ], [spaceZ], { upAxis: "z" }), false);

  // Incomplete / null mesh entries are skipped safely.
  assert.equal(slabsMissing([null, { positions: null }], [null, space]), true);
});

test("floorsFromSpaces extrudes each space bottom downward into a closed mesh prism", () => {
  const space = boxY(1, 0, 2, 5, 3, 6, 42); // 2 bottom triangles
  const verticalOnly = {
    itemId: 99,
    positions: Float32Array.from([0, 0, 0, 1, 0, 0, 1, 3, 0]),
    indices: Uint32Array.from([0, 1, 2]),
  };
  const out = floorsFromSpaces([null, space, verticalOnly], { upAxis: "y", thickness: 0.25 });
  assert.equal(out.length, 1);
  assert.equal(out[0].itemId, 42);
  // 2 bottom triangles -> 2 * 6 = 12 vertices (36 floats), 2 * 8 = 16 triangles (48 indices).
  assert.equal(out[0].positions.length, 36);
  assert.equal(out[0].indices.length, 48);

  let yMin = Infinity;
  let yMax = -Infinity;
  for (let i = 1; i < out[0].positions.length; i += 3) {
    yMin = Math.min(yMin, out[0].positions[i]);
    yMax = Math.max(yMax, out[0].positions[i]);
  }
  assert.ok(Math.abs(yMin - -0.25) < 1e-6);
  assert.ok(Math.abs(yMax - 0) < 1e-6);

  // Z-up extrusion shifts along -z by default thickness 0.3.
  const outZ = floorsFromSpaces([boxZ(0, 0, 1.5, 4, 3, 4.5, 7)], { upAxis: "z" });
  assert.equal(outZ.length, 1);
  assert.equal(outZ[0].itemId, 7);
  let zMin = Infinity;
  let zMax = -Infinity;
  for (let i = 2; i < outZ[0].positions.length; i += 3) {
    zMin = Math.min(zMin, outZ[0].positions[i]);
    zMax = Math.max(zMax, outZ[0].positions[i]);
  }
  assert.ok(Math.abs(zMin - 1.2) < 1e-5);
  assert.ok(Math.abs(zMax - 1.5) < 1e-5);
});
