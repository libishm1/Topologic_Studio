import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { gridFor, solidBoxes } from "./lib/fds.mjs";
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
