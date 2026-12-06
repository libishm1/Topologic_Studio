/**
 * snapHoles (FDS work list, 2026-12-01): an opening's edges go to the nearest
 * cell plane, as FDS snaps a HOLE, after the seal rule has run. Off (not
 * called), occupancy is as before. Run with npm test, or alone:
 * node --test src/core/voxelize.snapHoles.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { MATERIAL, MATERIALS, gridFor, occupancy, raysFor, snapHoles, volumeFractions } from "./voxelize.js";

function box(x0, y0, z0, x1, y1, z1) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: MATERIAL.STONE };
}

/** A 0.2 m wall along x with a 0.74 m door whose edges fall 0.03 m inside two cells, on 0.2 m cells. */
function wallWithDoor() {
  const h = 0.2;
  const probe = gridFor([box(0, 0, 0, 3, 2, 0.6)], { upAxis: "y", cell: h, margin: 1, headroom: 0, maxCells: 1e6 });
  const [ox, , oz] = probe.origin;
  const x0 = ox + 1.03, x1 = x0 + 0.74, z0 = oz + 2 * h, z1 = z0 + h;  // the wall fills one cell's depth
  const meshes = [box(ox, 0, z0, x0, 2, z1), box(x1, 0, z0, ox + 3, 2, z1), box(x0, 1.6, z0, x1, 2, z1), box(ox, -h, oz, ox + 3, 0, oz + 1)];
  const grid = gridFor(meshes, { upAxis: "y", cell: h, margin: 1, headroom: 0, maxCells: 1e6 });
  const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) });
  const solid = occupancy(grid, fraction);
  const door = [x0, x1, 0, 1.6, z0, z1];  // local axes x, y (up), z
  const row = (s) => {  // open cells near the door at 0.9 m high, in the wall's layer
    const j = Math.floor((0.9 - grid.origin[1]) / h), k = Math.floor((z0 + h / 2 - grid.origin[2]) / h);
    const a = Math.floor((x0 - grid.origin[0]) / h) - 2, b = Math.ceil((x1 - grid.origin[0]) / h) + 2;
    let open = 0;
    for (let i = a; i < b; i += 1) open += !s[i + grid.nx * (j + grid.ny * k)];
    return open;
  };
  return { grid, fraction, solid, door, row, h, x0, x1 };
}

test("the seal rule alone narrows the door; snapped, it is its nearest-plane width", () => {
  const { grid, fraction, solid, door, row, h, x0, x1 } = wallWithDoor();
  const nearest = Math.round((x1 - grid.origin[0]) / h) - Math.round((x0 - grid.origin[0]) / h);
  const before = row(solid);
  assert.ok(before < nearest, `seal: ${before} cells open, nearest plane ${nearest}`);
  const stats = snapHoles(grid, solid, fraction, [door]);
  assert.equal(stats.opened, 1);
  assert.equal(row(solid), nearest);
  assert.equal(nearest * h, 0.8);  // 0.74 m to 0.8 m, as FDS would
});

test("cleared cells lose their fractions; a hole under half a cell across (a vent slot) and a thick box are counted, not opened", () => {
  const { grid, fraction, solid, door } = wallWithDoor();
  const was = solid.slice();
  snapHoles(grid, solid, fraction, [door]);
  for (let c = 0; c < grid.cells; c += 1) {
    if (was[c] && !solid[c]) for (let m = 0; m < MATERIALS; m += 1) assert.equal(fraction[c * MATERIALS + m], 0);
  }
  const [x0, , y0, , z0, z1] = door;
  const cell = grid.origin[0] + (Math.floor((x0 - grid.origin[0]) / grid.h) + 2) * grid.h;  // a cell plane inside the door
  const s2 = solid.slice();
  const stats = snapHoles(grid, s2, fraction, [[cell + 0.11 * grid.h, cell + 0.45 * grid.h, 1.01, 1.08, z0, z1], [x0, x0 + 1, y0, y0 + 1, z0 - 0.5, z1 + 0.5]]);
  assert.deepEqual([stats.narrow, stats.skipped, stats.cleared], [1, 1, 0]);
  assert.deepEqual(s2, solid);
});

test("lower edge past half a cell snaps up to the nearest plane, and a box outside the grid is counted as outside", () => {
  const { grid, fraction, solid, door, row, h } = wallWithDoor();
  const [x0, , y0, y1, z0, z1] = door;
  // Shift the door's lower edge to 0.17 m past a plane (0.85 cells): Math.round goes up, Math.floor would go down.
  const base = grid.origin[0] + Math.floor((x0 - grid.origin[0]) / h) * h;
  const loX = base + 0.17, hiX = loX + 0.74;
  const nearest = Math.round((hiX - grid.origin[0]) / h) - Math.round((loX - grid.origin[0]) / h);
  const s1 = solid.slice(), f1 = fraction.slice();
  const stats = snapHoles(grid, s1, f1, [[loX, hiX, y0, y1, z0, z1], [grid.origin[0] - 2, grid.origin[0] - 1, y0, y1, z0, z1]]);
  assert.equal(stats.outside, 1);
  assert.equal(stats.narrow, 0);
  assert.equal(row(s1), nearest);
});
