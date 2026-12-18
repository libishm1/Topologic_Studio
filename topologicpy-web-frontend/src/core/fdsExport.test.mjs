/**
 * FDS work list item 3: fdsExport.js. The merged boxes cover exactly the
 * solid cells, the axes round-trip, the mesh and boxes agree with the grid,
 * and the burner's heat release adds up. Run with npm test, or alone:
 *   node --test src/core/fdsExport.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { boxXB, fdsCell, fdsInput, fromFds, solidBoxes, toFds } from "./fdsExport.js";

const grid = { nx: 7, ny: 5, nz: 6, h: 0.5, origin: [1, -0.5, 2], upAxis: "y" };
const N = grid.nx * grid.ny * grid.nz;
const at = (i, j, k) => i + grid.nx * (j + grid.ny * k);

function randomMask(seed) {
  let s = seed;
  const m = new Uint8Array(N);
  for (let c = 0; c < N; c += 1) {
    s = (s * 1103515245 + 12345) >>> 0;
    m[c] = s % 3 === 0 ? 1 : 0;
  }
  return m;
}

test("merged boxes cover exactly the solid cells, once each", () => {
  for (const seed of [1, 2, 3, 4]) {
    const solid = randomMask(seed);
    const covered = new Uint8Array(N);
    for (const [i0, i1, j0, j1, k0, k1] of solidBoxes(grid, solid)) {
      for (let k = k0; k < k1; k += 1) for (let j = j0; j < j1; j += 1) for (let i = i0; i < i1; i += 1) covered[at(i, j, k)] += 1;
    }
    assert.deepEqual(Array.from(covered), Array.from(solid));
  }
});

test("a full block is one box", () => {
  assert.deepEqual(solidBoxes(grid, new Uint8Array(N).fill(1)), [[0, 7, 0, 5, 0, 6]]);
});

test("the axes are a proper rotation that round-trips", () => {
  const p = [1.5, 2.25, -3];
  assert.deepEqual(fromFds(toFds(p)), p);
  // x cross y = z in both frames: the rotation keeps handedness.
  const [ex, ey, ez] = [toFds([1, 0, 0]), toFds([0, 1, 0]), toFds([0, 0, 1])];
  const cross = [ex[1] * ey[2] - ex[2] * ey[1], ex[2] * ey[0] - ex[0] * ey[2], ex[0] * ey[1] - ex[1] * ey[0]];
  assert.deepEqual(cross.map((v) => v + 0), ez.map((v) => v + 0));
});

test("each cell's FDS box holds the FDS image of its centre, and the cell index matches", () => {
  const { h, origin } = grid;
  const mesh = boxXB(grid, [0, grid.nx, 0, grid.ny, 0, grid.nz]);
  for (const [i, j, k] of [[0, 0, 0], [6, 4, 5], [3, 2, 1]]) {
    const centre = toFds([origin[0] + (i + 0.5) * h, origin[1] + (j + 0.5) * h, origin[2] + (k + 0.5) * h]);
    const b = boxXB(grid, [i, i + 1, j, j + 1, k, k + 1]);
    for (let a = 0; a < 3; a += 1) assert.ok(centre[a] > b[2 * a] && centre[a] < b[2 * a + 1]);
    const [I, J, K] = fdsCell(grid, i, j, k);
    assert.ok(Math.abs(mesh[0] + (I - 0.5) * h - centre[0]) < 1e-9);
    assert.ok(Math.abs(mesh[2] + (J - 0.5) * h - centre[1]) < 1e-9);
    assert.ok(Math.abs(mesh[4] + (K - 0.5) * h - centre[2]) < 1e-9);
  }
});

test("the input: mesh IJK and XB from the grid, open sides, the burner's ramp and area", () => {
  const solid = new Uint8Array(N);
  for (let i = 0; i < grid.nx; i += 1) for (let k = 0; k < grid.nz; k += 1) solid[at(i, 0, k)] = 1;  // a floor slab
  const base = [at(2, 1, 2), at(3, 1, 2), at(2, 1, 3), at(3, 1, 3)];  // 4 cells of 0.25 m2: 1 m2
  const burner = { hrr: [[0, 0], [100, 500000], [200, 500000]], layers: [base], fuel: { heatOfCombustion: 20e6, yields: { soot: 0.02, co: 0.004 } } };
  const text = fdsInput({ grid, solid, burner }, { chid: "t", horizon: 200, devices: [{ id: "T1", xyz: [2, 1, 3] }] });
  assert.match(text, /&MESH IJK=7,6,5, XB=1,4.5,-5,-2,-0.5,2 \//);
  assert.match(text, /HRRPUA=500,/);  // 500 kW over 1 m2
  assert.match(text, /&RAMP ID='fire', T=100, F=1 \//);
  assert.match(text, /HEAT_OF_COMBUSTION=20000, SOOT_YIELD=0.02, CO_YIELD=0.004/);
  assert.equal((text.match(/SURF_ID='OPEN'/g) || []).length, 5);
  assert.match(text, /&OBST XB=1,4.5,-5,-2,-0.5,0, SURF_ID='WALL' \//);  // the slab as one box, with the wall surface
  assert.match(text, /&SURF ID='WALL', MATL_ID='stone'/);
  assert.match(text, /&VENT XB=2,3,-4,-3,0,0, SURF_ID='BURNER' \//);  // the burner: a VENT on the slab's top face
  assert.doesNotMatch(text, /&OBST[^/\n]*SURF_IDS='BURNER'/);
  assert.match(text, /&DEVC ID='T1', XYZ=2,-3,1, QUANTITY='TEMPERATURE' \//);
  assert.ok(text.trim().endsWith("&TAIL /"));
});

test("floor burner exports as VENT with non-zero gas-facing area; floating burner keeps thin OBST", () => {
  const xbArea = (line) => {
    const m = line.match(/XB=([^,\s]+),([^,\s]+),([^,\s]+),([^,\s]+),([^,\s]+),([^,\s]+)/);
    assert.ok(m, `missing XB in ${line}`);
    const [x0, x1, y0, y1, z0, z1] = m.slice(1).map(Number);
    assert.equal(z0, z1, `burner patch must be planar in Z: ${line}`);
    return (x1 - x0) * (y1 - y0);
  };
  const hrr = [[0, 0], [100, 500000]];
  const fuel = { heatOfCombustion: 20e6, yields: { soot: 0.02, co: 0.004 } };

  // 1. Burner sitting on the domain bottom (j = 0, no slab needed) -> VENT on ZMIN.
  const empty = new Uint8Array(N);
  const floorBase = [at(2, 0, 2), at(3, 0, 2)];
  const floorText = fdsInput({ grid, solid: empty, burner: { hrr, layers: [floorBase], fuel } });
  const floorVents = floorText.split("\n").filter((l) => l.includes("&VENT") && l.includes("SURF_ID='BURNER'"));
  const floorObsts = floorText.split("\n").filter((l) => l.includes("&OBST") && l.includes("'BURNER'"));
  assert.equal(floorVents.length, 1);
  assert.equal(floorObsts.length, 0);
  const floorArea = floorVents.reduce((a, l) => a + xbArea(l), 0);
  assert.ok(floorArea > 0 && Math.abs(floorArea - floorBase.length * grid.h * grid.h) < 1e-9);

  // 2. Burner floating over open gas (j = 2, solid only at j = 0) -> thin OBST.
  const withSlab = new Uint8Array(N);
  for (let i = 0; i < grid.nx; i += 1) for (let k = 0; k < grid.nz; k += 1) withSlab[at(i, 0, k)] = 1;
  const floatBase = [at(2, 2, 2), at(3, 2, 2)];
  const floatText = fdsInput({ grid, solid: withSlab, burner: { hrr, layers: [floatBase], fuel } });
  const floatVents = floatText.split("\n").filter((l) => l.includes("&VENT") && l.includes("SURF_ID='BURNER'"));
  const floatObsts = floatText.split("\n").filter((l) => l.includes("&OBST") && l.includes("SURF_IDS='BURNER','INERT','INERT'"));
  assert.equal(floatVents.length, 0);
  assert.equal(floatObsts.length, 1);
  const floatArea = floatObsts.reduce((a, l) => a + xbArea(l), 0);
  assert.ok(Math.abs(floatArea - floatBase.length * grid.h * grid.h) < 1e-9);

  // 3. Mixed base: one cell over a partial slab, one cell over gas -> split into VENT + thin OBST, total area preserved.
  const partial = new Uint8Array(N);
  partial[at(2, 0, 2)] = 1;
  const mixBase = [at(2, 1, 2), at(3, 1, 2)];
  const mixText = fdsInput({ grid, solid: partial, burner: { hrr, layers: [mixBase], fuel } });
  const mixVents = mixText.split("\n").filter((l) => l.includes("&VENT") && l.includes("SURF_ID='BURNER'"));
  const mixObsts = mixText.split("\n").filter((l) => l.includes("&OBST") && l.includes("SURF_IDS='BURNER','INERT','INERT'"));
  assert.equal(mixVents.length, 1);
  assert.equal(mixObsts.length, 1);
  const mixArea = [...mixVents, ...mixObsts].reduce((a, l) => a + xbArea(l), 0);
  assert.ok(Math.abs(mixArea - mixBase.length * grid.h * grid.h) < 1e-9);
});
