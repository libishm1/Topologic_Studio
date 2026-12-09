/**
 * strictSeal (TASK-040): 1-D normal-crest seal rule in occupancy(), off by
 * default. Prevents flat partial-wall skirts next to already-solid walls from
 * sealing via in-plane tangent equality, while keeping thin walls and slabs
 * sealed in one cell per column. Run with npm test, or alone:
 * node --test src/core/voxelize.strictSeal.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { MATERIAL, gridFor, occupancy, raysFor, volumeFractions } from "./voxelize.js";

function box(x0, y0, z0, x1, y1, z1) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: MATERIAL.STONE };
}

test("strictSeal defaults to off and is bit-identical to omitted option", () => {
  const h = 0.34;
  const meshes = [box(0, 0, 0, 3, 2.2, 0.44), box(0, 0, 0, 3, 0.34, 3)];
  const grid = gridFor(meshes, { cell: h, margin: 1, maxCells: 1e6 });
  const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) });
  const def = occupancy(grid, fraction);
  const off = occupancy(grid, fraction, { strictSeal: false });
  assert.deepEqual(Array.from(off), Array.from(def));
});

test("strictSeal stops a thick-wall partial overhang from sealing an adjacent air cell or creating a corner pocket", () => {
  // Thick wall filling k = 0 (z in [0, 0.34]) and protruding 0.10 m into k = 1 (f ~ 0.294),
  // meeting a thick floor (j = 0) and thick side wall (i = 0) to reproduce Steckler/NBS dy = +0.1 m.
  const h = 0.34;
  const grid = { nx: 8, ny: 8, nz: 8, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: 512 };
  const meshes = [
    box(0, 0, 0, 8 * h, h, 8 * h),             // floor j = 0
    box(0, 7 * h, 0, 8 * h, 8 * h, 8 * h),     // ceiling j = 7
    box(0, 0, 0, h, 8 * h, 8 * h),             // back wall i = 0
    box(0, 0, 0, 8 * h, 8 * h, h + 0.10),      // side wall k = 0 plus 0.10 m overhang into k = 1
  ];
  const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) });
  const oldSolid = occupancy(grid, fraction);
  const newSolid = occupancy(grid, fraction, { strictSeal: true });
  const at = (i, j, k) => i + grid.nx * (j + grid.ny * k);

  // Under legacy seal, the 0.10 m overhang seals k = 1 mid-wall (i = 4, j = 3) and traps a corner pocket
  // at (i = 1, k = 1): j = 1 open while j = 2..5 solid.
  assert.equal(oldSolid[at(4, 3, 1)], 1);
  assert.equal(oldSolid[at(1, 1, 1)], 0);
  assert.equal(oldSolid[at(1, 2, 1)], 1);

  // Under strictSeal, k = 0 stays sealed solid and k = 1 (71% air) stays open everywhere including the corner.
  for (let i = 1; i < 7; i += 1) {
    for (let j = 1; j < 7; j += 1) {
      assert.equal(newSolid[at(i, j, 0)], 1, `outer wall (${i},${j},0) must stay solid`);
      assert.equal(newSolid[at(i, j, 1)], 0, `overhang (${i},${j},1) must stay open under strictSeal`);
    }
  }
});

test("strictSeal keeps thin walls, 0.2 m slabs, and 52 mm split ceilings sealed in one cell per column with zero leaks", () => {
  // 52 mm suspended ceiling split across two cells on a 0.4 m grid (five offsets).
  for (const offset of [0, 0.1, 0.174, 0.2, 0.3]) {
    const probe = gridFor([box(0, 0, 0, 3, 3, 3)], { cell: 0.4, margin: 1, maxCells: 1e6 });
    const y0 = probe.origin[1] + 6 * 0.4 - 0.026 + offset;
    const plate = box(0, y0, 0, 3, y0 + 0.052, 3);
    const grid = gridFor([plate, box(0, 0, 0, 3, 0.01, 3)], { cell: 0.4, margin: 1, maxCells: 1e6, bounds: { lo: probe.origin, hi: [probe.origin[0] + 6, probe.origin[1] + 6, probe.origin[2] + 6] } });
    const solid = occupancy(grid, volumeFractions(grid, [plate], { rays: raysFor(grid) }), { strictSeal: true });
    for (let k = 3; k < grid.nz - 3; k += 1) {
      for (let i = 3; i < grid.nx - 3; i += 1) {
        let n = 0;
        for (let j = 0; j < grid.ny; j += 1) n += solid[i + grid.nx * (j + grid.ny * k)];
        assert.equal(n, 1, `offset ${offset}: column ${i},${k} has ${n} solid cells`);
      }
    }
  }

  // Closed 0.10 m thin-wall room on a 0.34 m grid across eight horizontal shifts: zero leaks.
  const thinRoom = [
    box(0, 0, 0, 3, 0.1, 3),
    box(0, 2.2, 0, 3, 2.3, 3),
    box(0, 0, 0, 0.1, 2.3, 3),
    box(2.9, 0, 0, 3, 2.3, 3),
    box(0, 0, 0, 3, 2.3, 0.1),
    box(0, 0, 2.9, 3, 2.3, 3),
  ];
  for (const [dx, dy] of [[0, 0], [0.05, 0.05], [0.1, 0], [0, 0.1], [0.17, 0.17], [0.2, 0.2], [0.27, 0.13], [0.33, 0.01]]) {
    const g0 = gridFor(thinRoom, { cell: 0.34, margin: 2, maxCells: 1e6 });
    const grid = { ...g0, origin: [g0.origin[0] - dx, g0.origin[1], g0.origin[2] - dy], nx: g0.nx + 1, nz: g0.nz + 1, cells: (g0.nx + 1) * g0.ny * (g0.nz + 1) };
    const solid = occupancy(grid, volumeFractions(grid, thinRoom, { rays: raysFor(grid) }), { strictSeal: true });
    const i0 = Math.floor((1.5 - grid.origin[0]) / 0.34);
    const j0 = Math.floor((1.0 - grid.origin[1]) / 0.34);
    const k0 = Math.floor((1.5 - grid.origin[2]) / 0.34);
    const at = (i, j, k) => i + grid.nx * (j + grid.ny * k);
    const seen = new Uint8Array(grid.cells);
    const stack = [at(i0, j0, k0)];
    seen[stack[0]] = 1;
    let leaked = false;
    while (stack.length) {
      const cc = stack.pop();
      const i = cc % grid.nx, j = Math.floor(cc / grid.nx) % grid.ny, k = Math.floor(cc / (grid.nx * grid.ny));
      if (i === 0 || j === 0 || k === 0 || i === grid.nx - 1 || j === grid.ny - 1 || k === grid.nz - 1) {
        leaked = true;
        break;
      }
      for (const [a, b, e] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
        const ii = i + a, jj = j + b, kk = k + e;
        if (ii < 0 || jj < 0 || kk < 0 || ii >= grid.nx || jj >= grid.ny || kk >= grid.nz) continue;
        const n = at(ii, jj, kk);
        if (!seen[n] && !solid[n]) {
          seen[n] = 1;
          stack.push(n);
        }
      }
    }
    assert.equal(leaked, false, `shift (${dx}, ${dy}): closed 0.10 m thin-wall room leaked`);
  }
});
