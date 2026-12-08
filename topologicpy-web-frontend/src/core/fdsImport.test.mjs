/**
 * FDS work list items 4 and 5: fdsImport.js. A PLOT3D file is parsed as FDS
 * writes it, each scene cell reads the FDS cell the exporter made of it, and
 * the frames have runScene's units. Run with npm test, or alone:
 *   node --test src/core/fdsImport.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { boxXB, toFds } from "./fdsExport.js";
import { cellValues, framesFromPlot3d, parsePlot3d } from "./fdsImport.js";
import { AIR_O2_PERCENT, MAX_VISIBILITY, visibility } from "./flamescapesRun.js";

const grid = { nx: 4, ny: 3, nz: 5, h: 0.5, origin: [1, 0, -2], axes: [0, 1, 2], upAxis: "y" };

/** A PLOT3D buffer as FDS writes it (Fortran records, little-endian). */
function plot3dBuffer(dims, valueAt) {
  const [I, J, K] = dims;
  const q = new Float32Array(I * J * K * 5);
  for (let n = 0; n < 5; n += 1) for (let c = 0; c < K; c += 1) for (let b = 0; b < J; b += 1) for (let a = 0; a < I; a += 1) q[a + I * (b + J * c) + n * I * J * K] = valueAt(a, b, c, n);
  const record = (payload) => {
    const out = new Uint8Array(8 + payload.byteLength);
    const view = new DataView(out.buffer);
    view.setInt32(0, payload.byteLength, true);
    out.set(new Uint8Array(payload), 4);
    view.setInt32(4 + payload.byteLength, payload.byteLength, true);
    return out;
  };
  const parts = [record(new Int32Array(dims).buffer), record(new Float32Array(4).buffer), record(q.buffer)];
  const all = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
  let at = 0;
  for (const p of parts) { all.set(p, at); at += p.length; }
  return all.buffer;
}

const dims = [grid.nx + 1, grid.nz + 1, grid.ny + 1];  // FDS nodes: I along X, J along Y = -z, K along Z = y
const mesh = boxXB(grid, [0, grid.nx, 0, grid.ny, 0, grid.nz]);
// Each node's value: its own FDS coordinate (quantities 0, 1, 2 = X, Y, Z).
const coordinates = (a, b, c, n) => [mesh[0] + a * grid.h, mesh[2] + b * grid.h, mesh[4] + c * grid.h, 0, 0][n];

test("a PLOT3D file parses to its node counts and values", () => {
  const { dims: d, q } = parsePlot3d(plot3dBuffer(dims, coordinates));
  assert.deepEqual(d, dims);
  assert.equal(q.length, dims[0] * dims[1] * dims[2] * 5);
});

test("each scene cell reads the FDS cell the exporter made of it (its centre, in FDS axes)", () => {
  const p = parsePlot3d(plot3dBuffer(dims, coordinates));
  for (const [i, j, k] of [[0, 0, 0], [3, 2, 4], [1, 2, 3]]) {
    const centre = toFds([grid.origin[0] + (i + 0.5) * grid.h, grid.origin[1] + (j + 0.5) * grid.h, grid.origin[2] + (k + 0.5) * grid.h]);
    const v = cellValues(p, grid, i, j, k);
    for (let a = 0; a < 3; a += 1) assert.ok(Math.abs(v[a] - centre[a]) < 1e-5, `cell ${[i, j, k]} axis ${a}: ${v[a]} against ${centre[a]}`);
  }
});

test("frames: runScene's units, the nearest file to each frame's end, ambient outside the grid", () => {
  const solid = new Uint8Array(grid.nx * grid.ny * grid.nz);
  const at = (t, T) => ({ t, plot3d: parsePlot3d(plot3dBuffer(dims, (a, b, c, n) => [T, 2e-4, 1e-3, 0.02, 0.18][n])) });
  const files = [at(0, 20), at(4.9, 100), at(10.2, 300)];
  // One node in the grid (its head cell open), one far outside.
  const nodes = new Float32Array([2, 0.3, -1, 100, 0, 100]);
  const r = framesFromPlot3d({ grid, solid }, nodes, files, { horizon: 10, frameSeconds: 5, agentHeight: 0.25, headHeight: 0.75 });
  assert.equal(r.K, 2);
  assert.equal(r.n, 2);
  assert.deepEqual([r.T[0], r.T[2]], [100, 300]);  // frame 1 ends at 5 s (file at 4.9), frame 2 at 10 s (file at 10.2)
  assert.ok(Math.abs(r.soot[0] - 200) < 1e-3);      // 2e-4 kg/m3 = 200 mg/m3
  assert.ok(Math.abs(r.vis[0] - visibility(2e-4)) < 1e-4);
  assert.ok(Math.abs(r.co[0] - 1000) < 1e-2);        // ppm
  assert.ok(Math.abs(r.co2[0] - 2) < 1e-5 && Math.abs(r.o2[0] - 18) < 1e-5);  // %
  assert.deepEqual([r.T[1], r.vis[1], r.o2[1]], [20, MAX_VISIBILITY, Math.fround(AIR_O2_PERCENT)]);
});
