/** The first item burns on its own side of a wall (flamescapesRun.js itemBurner). */
import test from "node:test";
import assert from "node:assert/strict";
import { itemBurner, runScene } from "./flamescapesRun.js";
import { fuelsFor } from "./fireClasses.js";
import { MATERIAL, gridFor, occupancy, raysFor, volumeFractions } from "./voxelize.js";

const { ignitionFuel, contentsFuel, item } = fuelsFor("A");
const DESIGN = { alpha: 0.0469, growth: "fast", item, fuel: ignitionFuel };
/** A closed box of nx x ny x nz cells with a wall one cell thick at i = wall; `gap(j, k)` opens it. */
const rooms = ({ nx = 15, ny = 8, nz = 9, h = 0.3, wall = 7, gap = () => false } = {}) => {
  const solid = new Uint8Array(nx * ny * nz);
  const at = (i, j, k) => i + nx * (j + ny * k);
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    const edge = i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1;
    if (edge || (i === wall && !gap(j, k))) solid[at(i, j, k)] = 1;
  }
  return { grid: { nx, ny, nz, h, cells: nx * ny * nz, origin: [0, 0, 0] }, solid, at };
};
const column = (grid, c) => c % grid.nx;
const level = (grid, c) => Math.floor(c / grid.nx) % grid.ny;

test("a first item beside a thin wall burns only on its own side of it", () => {
  const { grid, solid, at } = rooms();
  const spec = itemBurner(grid, solid, at(6, 1, 4), DESIGN);
  assert.ok(Math.sqrt(item.area / Math.PI) > 2 * grid.h, "the item reaches past the wall");
  assert.equal(spec.layers.flat().filter((c) => column(grid, c) >= 7).length, 0);
  assert.ok(spec.layers[0].length > 4, "it still burns over its area on this side");
  assert.equal(spec.layers.length, grid.ny - 2, "up to the ceiling");
});

test("the heat it releases is the same, whichever cells it burns in", () => {
  const { grid, solid, at } = rooms();
  const beside = itemBurner(grid, solid, at(6, 1, 4), DESIGN), clear = itemBurner(grid, solid, at(3, 1, 4), DESIGN);
  assert.deepEqual(beside.hrr, clear.hrr);
  assert.deepEqual(beside.design, clear.design);
});

test("away from walls nothing changes: every open cell within its radius", () => {
  const { grid, solid, at } = rooms({ nx: 19, wall: 14 });
  const spec = itemBurner(grid, solid, at(5, 1, 4), DESIGN);
  const radius = Math.sqrt(item.area / Math.PI), want = [];
  for (let k = 0; k < grid.nz; k += 1) for (let i = 0; i < grid.nx; i += 1) if (!solid[at(i, 1, k)] && Math.hypot(i - 5, k - 4) * grid.h <= radius) want.push(at(i, 1, k));
  assert.deepEqual([...spec.layers[0]].sort((a, b) => a - b), want.sort((a, b) => a - b));
});

test("in a doorway it burns on both sides, and only below the lintel", () => {
  const { grid, solid, at } = rooms({ gap: (j, k) => j <= 5 && k >= 3 && k <= 5 });
  const spec = itemBurner(grid, solid, at(6, 1, 4), DESIGN);
  const past = spec.layers.flat().filter((c) => column(grid, c) > 7);
  assert.ok(past.some((c) => level(grid, c) === 1));
  assert.equal(past.filter((c) => level(grid, c) > 5).length, 0);
});

/** A box from corner to corner, as a solid mesh. */
const block = (x0, y0, z0, x1, y1, z1) => ({
  positions: Float32Array.from([x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1]),
  indices: Uint32Array.from([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3]),
  material: MATERIAL.STONE,
});

test("a closed room behind the wall stays cold and clear", () => {
  // Two 1.8 x 1.8 x 2.1 m rooms side by side, every wall and slab one 0.3 m cell thick.
  const h = 0.3, [W, H, D] = [1.8, 2.1, 1.8], far = W + h;
  const meshes = [
    block(-h, -h, -h, far + W + h, 0, D + h), block(-h, H, -h, far + W + h, H + h, D + h),
    block(-h, 0, -h, far + W + h, H, 0), block(-h, 0, D, far + W + h, H, D + h),
    block(-h, 0, 0, 0, H, D), block(W, 0, 0, far, H, D), block(far + W, 0, 0, far + W + h, H, D),
  ];
  const grid = gridFor(meshes, { upAxis: "y", cell: h, margin: 1, headroom: 0, maxCells: 1e5 });
  const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) }), solid = occupancy(grid, fraction);
  const cell = Math.floor((W - h / 2 - grid.origin[0]) / h) + grid.nx * (Math.floor((h / 2 - grid.origin[1]) / h) + grid.ny * Math.floor((D / 2 - grid.origin[2]) / h));
  assert.equal(solid[cell], 0);
  const scene = { grid, fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner: itemBurner(grid, solid, cell, { ...DESIGN, alpha: 0.19 }), fuels: { contentsFuel, ignitionFuel } };
  const r = runScene(scene, { nodes: Float32Array.from([0.6, 0.75, 0.6, far + 0.9, 0.75, 0.9]), horizon: 30, frameSeconds: 30, particles: 0 });
  assert.ok(r.T[0] > 40, `the fire's room is hot: ${r.T[0]} C`);
  assert.ok(r.T[1] < 20.5, `the room behind: ${r.T[1]} C`);
});
