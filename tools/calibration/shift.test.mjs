import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { burnerBase, gridFor, solidBoxes, treeCells } from "./lib/fds.mjs";
import { reachesOpenBoundary, representation } from "./lib/represented.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const steckler = JSON.parse(readFileSync(path.join(HERE, "data/steckler.json"), "utf8"));
const nbs = JSON.parse(readFileSync(path.join(HERE, "data/nbs.json"), "utf8"));
const T14 = steckler.tests.find((t) => t.id === "14");
const T100A = nbs.tests.find((t) => t.id === "100A");

test("shift [0, 0] and integer cell shift [h, 0] are bit-identical to unshifted gridFor", () => {
  const h = 0.27;
  const g0 = gridFor({ ...T14.geometry, fire: [] }, h, undefined, { snap: "holes" });
  const gZero = gridFor({ ...T14.geometry, fire: [] }, h, undefined, { snap: "holes", shift: [0, 0] });
  const gPeriod = gridFor({ ...T14.geometry, fire: [] }, h, undefined, { snap: "holes", shift: [h, -2 * h] });
  for (const g of [gZero, gPeriod]) {
    assert.deepEqual(g.grid, g0.grid);
    assert.deepEqual(g.domain, g0.domain);
    assert.deepEqual(Array.from(g.solid), Array.from(g0.solid));
    assert.deepEqual(Array.from(g.fraction), Array.from(g0.fraction));
  }
});

test("shift [dx, dy] translates grid origin by (-dx, -dy) and keeps full outer solid and open margins", () => {
  const h = 0.27;
  const g0 = gridFor({ ...T14.geometry, fire: [] }, h, undefined, { snap: "holes" });
  for (const shift of [[0.1, 0], [0.2, 0], [0, 0.1], [0, 0.2], [0.1, 0.2]]) {
    const g = gridFor({ ...T14.geometry, fire: [] }, h, undefined, { snap: "holes", shift });
    assert.ok(Math.abs(g.grid.origin[0] - (g0.grid.origin[0] - shift[0])) < 1e-12);
    assert.ok(Math.abs(g.grid.origin[2] - (g0.grid.origin[2] - shift[1])) < 1e-12);
    assert.equal(g.grid.origin[1], g0.grid.origin[1]);
    assert.deepEqual(g.bbox, g0.bbox);
    assert.equal(g.holes.skipped, 0);
    // Exterior closed boundary on -x (i = 0) at room mid-height stays solid under shift.
    const jm = g.grid.ny >> 1, km = g.grid.nz >> 1;
    assert.equal(g.solid[g.at(0, jm, km)], 1);
    assert.equal(reachesOpenBoundary(T14, h, "holes", shift), true);
    assert.equal(reachesOpenBoundary(T100A, h, "holes", shift), true);
    const rep = representation([{ id: "steckler/14@0.27", dataset: "steckler", test: "14", cell: h, snap: "holes", shift }], { "steckler/14": T14 });
    assert.equal(rep["steckler/14@0.27"].represented, true);
  }
});

test("solidBoxes pads far domain face to exact cell multiple when shifted", () => {
  const h = 0.27;
  const sb = solidBoxes({ ...T14.geometry, fire: [] }, h, { shift: [0.1, 0.2] });
  const nx = (sb.domain[1] - sb.domain[0]) / h;
  const nz = (sb.domain[3] - sb.domain[2]) / h;
  assert.ok(Math.abs(nx - Math.round(nx)) < 1e-9);
  assert.ok(Math.abs(nz - Math.round(nz)) < 1e-9);
});

test("validation-suite rejects malformed --shift values before running", () => {
  const suite = path.join(HERE, "validation-suite.mjs");
  for (const bad of ["0.1", "0.1,foo", "0.1,0.2,0.3"]) {
    const r = spawnSync(process.execPath, [suite, "--shift", bad], { encoding: "utf8" });
    assert.notEqual(r.status, 0);
    assert.match(r.stderr + r.stdout, /--shift/);
  }
});

test("strictSeal (TASK-040) is off by default and fixes dy=+0.1 m and dy=+0.18 m burner/tree clipping on Steckler and NBS", () => {
  const h = 0.34;
  const T221 = steckler.tests.find((t) => t.id === "221");
  // Off by default: explicit false matches omitted bit-for-bit.
  const gDef = gridFor({ ...T221.geometry, fire: [] }, h, undefined, { snap: "holes", shift: [0, 0.1] });
  const gOff = gridFor({ ...T221.geometry, fire: [] }, h, undefined, { snap: "holes", shift: [0, 0.1], strictSeal: false });
  assert.deepEqual(Array.from(gOff.solid), Array.from(gDef.solid));
  assert.equal(burnerBase(gDef, T221.burner).cells.length, 1);

  // Steckler/221 corner burner at dy=+0.1 m: full 6 open layers restored under strictSeal,
  // and the thin front wall keeps zero corner leaks next to the shifted side wall.
  const gSt = gridFor({ ...T221.geometry, fire: [] }, h, undefined, { snap: "holes", shift: [0, 0.1], strictSeal: true });
  const bSt = burnerBase(gSt, T221.burner, { strictSeal: true });
  assert.equal(bSt.cells.length, 6);
  assert.equal(reachesOpenBoundary(T221, h, "holes", [0, 0.1], true), true);
  const T10 = steckler.tests.find((t) => t.id === "10");
  const g10 = gridFor({ ...T10.geometry, fire: [] }, h, undefined, { snap: "holes", shift: [0, 0.1], strictSeal: true });
  for (let j = 1; j <= 6; j += 1) {
    assert.equal(g10.solid[g10.at(9, j, 1)], 1, `front wall corner (9,${j},1) must seal`);
    assert.equal(g10.solid[g10.at(9, j, g10.grid.nz - 2)], 1, `front wall corner (9,${j},${g10.grid.nz - 2}) must seal`);
  }

  // NBS/100A at dy=+0.1 m (overhang) and dy=+0.18 m (f>=0.5 wall over burner): burner stays inside room ceiling.
  for (const dy of [0.1, 0.18]) {
    const gN = gridFor({ ...T100A.geometry, fire: [] }, h, undefined, { snap: "holes", shift: [0, dy], strictSeal: true });
    const bN = burnerBase(gN, T100A.burner, { strictSeal: true });
    assert.ok(bN.cells.length >= 4, `dy=${dy}: expected >=4 burner layers, got ${bN.cells.length}`);
    assert.ok(bN.cells[0].z < gN.bbox[5], `dy=${dy}: burner cell z=${bN.cells[0].z} climbed above roof ${gN.bbox[5]}`);
    for (const tr of T100A.trees) {
      const tc = treeCells(gN, tr.x, tr.y, (tr.z0 ?? 0) + tr.H, tr.z0 ?? null);
      assert.ok(tc.cells.length >= 6, `dy=${dy} tree ${tr.id}: expected >=6 cells, got ${tc.cells.length}`);
    }
    assert.equal(reachesOpenBoundary(T100A, h, "holes", [0, dy], true), true);
  }
});
