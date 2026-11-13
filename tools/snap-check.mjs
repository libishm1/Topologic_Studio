#!/usr/bin/env node
/**
 * The checks of plan 13.21 (item 9: the voxeliser snaps every face to its
 * nearest cell plane, voxelize.js snapNearest, behind occupancy's
 * `snap: "nearest"`) and 13.22 (a thermocouple tree ends below its first
 * pocket, tools/calibration/lib/fds.mjs treeCells), as fixed in
 * wiki/research/fire-calibration-plan-2026-11-11.md before any run of either.
 * Geometry only: no fire is run. Of the reduced validation data
 * (tools/calibration/data) only each test's geometry and its trees' plan
 * positions and heights are read; no measured value.
 *
 *   a   off is off: with "seal", every mask and fraction byte-equal to the
 *       build before (--before REV; by default the parent of the first commit
 *       that holds snapNearest): the eight series' scenes on 0.20, 0.27 and
 *       0.34 m, the GPU check's room, and Duplex, Office, Clinic and Vienna at
 *       the standard grid and whole on 0.27 m. The unit suite's own scenes are
 *       checked by --unit-hook (below), run by the command the report gives.
 *   b   watertightness, the item on, a 6-connected flood: 1 closed rooms
 *       (thicknesses, turns, tilts, ten translations a case), 2 junctions,
 *       3 gaps, 4 round rooms and a dome, 5 the buildings (whole on the three
 *       cells and at the standard grid, clipped as the app clips them; doors
 *       closed and open). The item off is reported beside.
 *   c   unbiased: faces, oblique faces, openings and thin slabs swept across
 *       a cell.
 *   d   the named geometries: every test of the eight series, true against
 *       modelled ceilings and openings, the item off and on; Steckler's hand
 *       values.
 *   f   mask-build time (volumeFractions and the mask), median of 5, "nearest"
 *       against "seal".
 *   g   FDS's own rule: 2000 random box scenes per cell against an
 *       independent integer reference (NINT, THICKEN, rejection, holes).
 *   h   invariance: mesh order and whole-cell translations.
 *   i   material: every solid cell holds a fraction; thin plates' fractions;
 *       Σ inertC off and on.
 *   pa, pb, pc   13.22's checks (a) to (c).
 *
 *   node tools/snap-check.mjs [--checks a,b,c,d,f,g,h,i,pa,pb,pc] [--cells 0.20,0.27,0.34]
 *        [--jobs 8] [--before REV] [--json out.json]
 *   node tools/snap-check.mjs --list-pockets [--cells ...]   (decision 11: the tests whose trees hold a
 *        pocket under the present rule, per cell, from the masks alone)
 *   node --import ./tools/snap-check.mjs?unit-hook=<log dir>,<old voxelize.js> --test ...   (a)'s unit
 *        scenes: every volumeFractions and occupancy call of the suite run on the old voxeliser too and
 *        compared byte for byte; --unit-report <log dir> sums the logs.
 *   node --import "./tools/snap-check.mjs?unit-nearest=<log dir>" --test ...   beside (e): every occupancy call
 *        of the suite on the item's rule, with the meshes that made its fractions.
 *
 * Every check prints its cases, its figures and PASS or FAIL; the tool exits
 * 1 on any FAIL.
 */
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..");
const CORE = path.join(ROOT, "topologicpy-web-frontend/src/core");
const SERIES = ["steckler", "nbs", "nistnrc", "wtc", "atf", "fsri", "ulnist", "fse"];
const EXAMPLES = { duplex: "duplex-apartment.ifc", office: "nibs-office.ifc", clinic: "nibs-clinic.ifc", vienna: "vienna-escape-route-model.ifc" };

const V = await import(pathToFileURL(path.join(CORE, "voxelize.js")).href);
const L = await import(pathToFileURL(path.join(ROOT, "tools/calibration/lib/fds.mjs")).href);
const ETA = V.SNAP_ETA ?? 1e-3;

// ------------------------------------------------------------------ helpers

const FACES = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
/** An axis-aligned box in the grid's local frame (x, y up, z), its corners mapped by `map`. */
function boxMesh(x0, y0, z0, x1, y1, z1, map = null, material = 0) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  if (map) for (let q = 0; q < p.length; q += 3) [p[q], p[q + 1], p[q + 2]] = map(p[q], p[q + 1], p[q + 2]);
  return { positions: Float32Array.from(p), indices: Uint32Array.from(FACES), material };
}
function meshOf(positions, faces, map = null, material = 0) {
  const p = positions.slice();
  if (map) for (let q = 0; q < p.length; q += 3) [p[q], p[q + 1], p[q + 2]] = map(p[q], p[q + 1], p[q + 2]);
  return { positions: Float32Array.from(p), indices: Uint32Array.from(faces), material };
}
const gridAt = (origin, n, h) => ({ nx: n[0], ny: n[1], nz: n[2], h, origin, axes: [0, 1, 2], upAxis: "y", cells: n[0] * n[1] * n[2] });
/** The grid round meshes' box, `margin` cells of air round it, origin on a multiple of h. */
function gridRound(meshes, h, margin = 2) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const m of meshes) for (let v = 0; v < m.positions.length; v += 3) for (let d = 0; d < 3; d += 1) (lo[d] = Math.min(lo[d], m.positions[v + d])), (hi[d] = Math.max(hi[d], m.positions[v + d]));
  const origin = lo.map((x) => (Math.floor(x / h) - margin) * h);
  return gridAt(origin, [0, 1, 2].map((d) => Math.ceil((hi[d] - origin[d]) / h) + margin), h);
}
/** Volume fractions and the mask under a rule; the item's stats when on. */
function maskOf(grid, meshes, snap) {
  const fraction = V.volumeFractions(grid, meshes, { rays: V.raysFor(grid) });
  if (snap === "nearest") {
    const { solid, stats } = V.snapNearest(grid, meshes, fraction);
    return { fraction, solid, stats };
  }
  return { fraction, solid: V.occupancy(grid, fraction), stats: null };
}
const sampleAt = (grid, c) => {
  const i = c % grid.nx, j = Math.floor(c / grid.nx) % grid.ny, k = Math.floor(c / (grid.nx * grid.ny));
  return [grid.origin[0] + (i + 0.5 - ETA) * grid.h, grid.origin[1] + (j + 0.5 - ETA) * grid.h, grid.origin[2] + (k + 0.5 - ETA) * grid.h];
};
const cellAt = (grid, x, y, z) => {
  const i = Math.floor((x - grid.origin[0]) / grid.h), j = Math.floor((y - grid.origin[1]) / grid.h), k = Math.floor((z - grid.origin[2]) / grid.h);
  return i < 0 || j < 0 || k < 0 || i >= grid.nx || j >= grid.ny || k >= grid.nz ? -1 : i + grid.nx * (j + grid.ny * k);
};
/** 6-connected flood through open cells from `start`. */
function flood(grid, solid, start) {
  const seen = new Uint8Array(grid.cells);
  if (start < 0 || solid[start]) return seen;
  const stack = [start];
  seen[start] = 1;
  const { nx, ny, nz } = grid;
  while (stack.length) {
    const c = stack.pop();
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    if (i > 0 && !seen[c - 1] && !solid[c - 1]) (seen[c - 1] = 1), stack.push(c - 1);
    if (i < nx - 1 && !seen[c + 1] && !solid[c + 1]) (seen[c + 1] = 1), stack.push(c + 1);
    if (j > 0 && !seen[c - nx] && !solid[c - nx]) (seen[c - nx] = 1), stack.push(c - nx);
    if (j < ny - 1 && !seen[c + nx] && !solid[c + nx]) (seen[c + nx] = 1), stack.push(c + nx);
    if (k > 0 && !seen[c - nx * ny] && !solid[c - nx * ny]) (seen[c - nx * ny] = 1), stack.push(c - nx * ny);
    if (k < nz - 1 && !seen[c + nx * ny] && !solid[c + nx * ny]) (seen[c + nx * ny] = 1), stack.push(c + nx * ny);
  }
  return seen;
}
const onBoundary = (grid, c) => {
  const i = c % grid.nx, j = Math.floor(c / grid.nx) % grid.ny, k = Math.floor(c / (grid.nx * grid.ny));
  return i === 0 || j === 0 || k === 0 || i === grid.nx - 1 || j === grid.ny - 1 || k === grid.nz - 1;
};
const bytesEqual = (a, b) => a.length === b.length && Buffer.from(a.buffer, a.byteOffset, a.byteLength).equals(Buffer.from(b.buffer, b.byteOffset, b.byteLength));
const count = (a) => a.reduce((s, x) => s + (x ? 1 : 0), 0);
const zeroSolid = (grid, fraction, solid) => {
  let z = 0;
  for (let c = 0; c < grid.cells; c += 1) if (solid[c] && V.solidFraction(fraction, c) <= 0) z += 1;
  return z;
};
const mean = (a) => a.reduce((s, x) => s + x, 0) / Math.max(1, a.length);
const fmt = (x, d = 4) => (x == null || !Number.isFinite(x) ? String(x) : x.toFixed(d));
const median = (a) => {
  const s = [...a].sort((x, y) => x - y);
  return s.length % 2 ? s[s.length >> 1] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
};

/** The heat capacity the solver gives the inert solid (flamescapes.js createSolver): only solid cells hold it. */
let INERT = null;
async function inertC(grid, fraction, solid) {
  INERT ||= (await import(pathToFileURL(path.join(CORE, "flamescapes.js")).href)).INERT;
  const Vc = grid.h ** 3;
  let C = 0;
  for (let c = 0; c < grid.cells; c += 1) {
    if (!solid[c]) continue;
    for (let m = 0; m < INERT.length; m += 1) C += fraction[c * V.MATERIALS + m] * INERT[m].rho * INERT[m].c * Vc;
  }
  return C;
}

// ------------------------------------------------------------- the series

let seriesCache = null;
/** Each test of the eight series: its geometry and its trees (positions and heights only). */
function seriesTests() {
  if (seriesCache) return seriesCache;
  seriesCache = [];
  for (const d of SERIES) {
    const data = JSON.parse(readFileSync(path.join(ROOT, "tools/calibration/data", `${d}.json`), "utf8"));
    for (const T of data.tests) {
      seriesCache.push({
        dataset: d,
        id: String(T.id),
        geometry: T.geometry,
        trees: (T.trees || []).map((tr) => ({ id: tr.id, x: tr.x, y: tr.y, z0: tr.z0 ?? null, H: tr.H })),
      });
    }
  }
  return seriesCache;
}
/** Tests grouped by identical geometry and trees (a mask depends on nothing else). */
function uniqueScenes() {
  const by = new Map();
  for (const T of seriesTests()) {
    const key = T.dataset + JSON.stringify(T.geometry) + JSON.stringify(T.trees);
    if (!by.has(key)) by.set(key, { ...T, ids: [] });
    by.get(key).ids.push(T.id);
  }
  return [...by.values()];
}

// ------------------------------------------------------------- the buildings

const extracted = new Map();
async function building(name) {
  if (extracted.has(name)) return extracted.get(name);
  const { extract } = await import(pathToFileURL(path.join(ROOT, "tools/ifc-extract.mjs")).href);
  const { buildLatticeGraph } = await import(pathToFileURL(path.join(CORE, "lattice.js")).href);
  const { floorsFromSpaces, slabsMissing } = await import(pathToFileURL(path.join(CORE, "spaceFloors.js")).href);
  const file = path.join(ROOT, "topologicpy-web-frontend/public/examples", EXAMPLES[name]);
  const geo = await extract(file, { withDoorFlags: true });
  // The fire origin as tools/fire-bench.mjs and backend-bench.mjs take it: the lowest floor's node nearest its centre.
  const built = buildLatticeGraph({ ...geo, upAxis: "y", spacing: 0.5, agentHeight: 0.75 });
  const nodes = built.points;
  let lo = Infinity;
  for (let v = 1; v < nodes.length; v += 3) lo = Math.min(lo, nodes[v]);
  let sx = 0, sz = 0, cnt = 0;
  for (let v = 0; v < nodes.length; v += 3) if (nodes[v + 1] < lo + 0.5) (sx += nodes[v]), (sz += nodes[v + 2]), (cnt += 1);
  let best = 0, bd = Infinity;
  for (let v = 0; v < nodes.length; v += 3) {
    const dd = (nodes[v] - sx / cnt) ** 2 + (nodes[v + 2] - sz / cnt) ** 2 + 100 * Math.abs(nodes[v + 1] - lo);
    if (dd < bd) (bd = dd), (best = v);
  }
  const fire = [nodes[best], nodes[best + 1], nodes[best + 2]];
  const floors = slabsMissing(geo.floors, geo.spaces) ? [...geo.floors, ...floorsFromSpaces(geo.spaces)] : geo.floors;
  const strip = (list) => (list || []).map((m) => ({ positions: m.positions, indices: m.indices, itemId: m.itemId, type: m.type }));
  // As the app passes them (App.jsx combustionInputs): windows closed (in the obstacles), doors only when closed.
  const base = { walls: strip(geo.walls), floors: strip(floors), roofs: strip(geo.roofs), ceilings: strip(geo.ceilings), stairs: strip(geo.stairs), obstacles: strip(geo.obstacles) };
  const doors = strip(geo.doors).filter((m) => m.kind !== "opening");
  const out = { name, file, fire, geometry: { closed: { ...base, doors }, open: base }, doors, windows: base.obstacles.filter((m) => /WINDOW/i.test(m.type || "")) };
  extracted.set(name, out);
  return out;
}

/** The opening elements of an IFC (IfcOpeningElement), as boxes in the extract's frame (aligned on its doors or walls). */
async function openingBoxes(B) {
  const require = createRequire(import.meta.url);
  const WebIFC = require(path.join(ROOT, "topologicpy-web-frontend/node_modules/web-ifc/web-ifc-api-node.js"));
  const api = new WebIFC.IfcAPI();
  api.SetWasmPath(path.join(ROOT, "topologicpy-web-frontend/node_modules/web-ifc/"), true);
  await api.Init();
  const model = api.OpenModel(new Uint8Array(readFileSync(B.file)), { COORDINATE_TO_ORIGIN: true });
  const boxesOf = (types) => {
    const out = new Map();
    api.StreamAllMeshesWithTypes(model, types, (mesh) => {
      const placed = mesh.geometries;
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (let g = 0; g < placed.size(); g += 1) {
        const pg = placed.get(g);
        const geom = api.GetGeometry(model, pg.geometryExpressID);
        const verts = api.GetVertexArray(geom.GetVertexData(), geom.GetVertexDataSize());
        const m = pg.flatTransformation;
        for (let v = 0; v < verts.length; v += 6) {
          const x = verts[v], y = verts[v + 1], z = verts[v + 2];
          const p = [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13], m[2] * x + m[6] * y + m[10] * z + m[14]];
          for (let d = 0; d < 3; d += 1) (lo[d] = Math.min(lo[d], p[d])), (hi[d] = Math.max(hi[d], p[d]));
        }
        geom.delete?.();
      }
      if (lo[0] <= hi[0]) out.set(mesh.expressID, { lo, hi });
    });
    return out;
  };
  const opening = boxesOf([WebIFC.IFCOPENINGELEMENT]);
  // web-ifc's COORDINATE_TO_ORIGIN shift may differ between two openings of a model: aligned on the same elements.
  const refs = boxesOf([WebIFC.IFCDOOR, WebIFC.IFCWALL, WebIFC.IFCWALLSTANDARDCASE]);
  const theirs = new Map();
  for (const m of [...B.doors, ...B.geometry.open.walls]) {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let v = 0; v < m.positions.length; v += 3) for (let d = 0; d < 3; d += 1) (lo[d] = Math.min(lo[d], m.positions[v + d])), (hi[d] = Math.max(hi[d], m.positions[v + d]));
    const was = theirs.get(m.itemId);
    theirs.set(m.itemId, was ? { lo: was.lo.map((x, d) => Math.min(x, lo[d])), hi: was.hi.map((x, d) => Math.max(x, hi[d])) } : { lo, hi });
  }
  const shifts = [];
  for (const [id, b] of refs) if (theirs.has(id)) shifts.push(theirs.get(id).lo.map((x, d) => x - b.lo[d]));
  api.CloseModel(model);
  const shift = shifts.length ? [0, 1, 2].map((d) => median(shifts.map((s) => s[d]))) : [0, 0, 0];
  const spread = shifts.length ? Math.max(...shifts.map((s) => Math.hypot(s[0] - shift[0], s[1] - shift[1], s[2] - shift[2]))) : null;
  return { boxes: [...opening.values()].map((b) => ({ lo: b.lo.map((x, d) => x + shift[d]), hi: b.hi.map((x, d) => x + shift[d]) })), shift, spread, matched: shifts.length };
}

// ------------------------------------------------------------- the worker pool

export const TASKS = {};
async function pool(kind, list, jobs) {
  if (jobs <= 1 || list.length < 2) {
    const out = [];
    for (const p of list) out.push(await TASKS[kind](p));
    return out;
  }
  const out = new Array(list.length);
  let next = 0;
  await Promise.all(
    Array.from({ length: Math.min(jobs, list.length) }, async () => {
      while (next < list.length) {
        const q = next;
        next += 1;
        out[q] = await new Promise((resolve, reject) => {
          const w = new Worker(fileURLToPath(import.meta.url), { workerData: { kind, params: list[q] } });
          w.once("message", resolve);
          w.once("error", reject);
        });
      }
    }),
  );
  return out;
}

// ------------------------------------------------------------- (b) watertightness, 1 to 4

const ROOM = { W: 5, D: 4, H: 2.7 };
/** The room frame to the world: turned about the vertical through the room's centre, tilted about x, moved. */
function framer({ turn, tilt, move }) {
  const CX = ROOM.W / 2, CY = ROOM.H / 2, CZ = ROOM.D / 2;
  const a = (turn * Math.PI) / 180, b = (tilt * Math.PI) / 180;
  const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
  const to = (x, y, z) => {
    const x1 = CX + ca * (x - CX) - sa * (z - CZ), z1 = CZ + sa * (x - CX) + ca * (z - CZ);
    const y2 = CY + cb * (y - CY) - sb * (z1 - CZ), z2 = CZ + sb * (y - CY) + cb * (z1 - CZ);
    return [x1 + move[0], y2 + move[1], z2 + move[2]];
  };
  const from = (x, y, z) => {
    x -= move[0];
    y -= move[1];
    z -= move[2];
    const y1 = CY + cb * (y - CY) + sb * (z - CZ), z1 = CZ - sb * (y - CY) + cb * (z - CZ);
    return [CX + ca * (x - CX) + sa * (z1 - CZ), y1, CZ - sa * (x - CX) + ca * (z1 - CZ)];
  };
  return { to, from };
}

/** A family's case: elements (room frame boxes or meshes), flood starts and what counts as a leak. */
function roomCase(p) {
  const { W, D, H } = ROOM;
  const t = p.t;
  const F = framer(p);
  const els = [];
  const box = (...b) => els.push(boxMesh(...b, F.to));
  const outside = (x, y, z) => x < -t || x > W + t || y < -t || y > H + t || z < -t || z > D + t;
  const walls = (skip = null) => {
    box(-t, 0, -t, W + t, H, 0);
    box(-t, 0, D, W + t, H, D + t);
    box(-t, 0, 0, 0, H, D);
    if (skip !== "east") box(W, 0, 0, W + t, H, D);
    box(-t, -t, -t, W + t, 0, D + t);
    box(-t, H, -t, W + t, H + t, D + t);
  };
  let starts = [], leak;
  if (p.family === "room") {
    walls();
    starts = [[ROOM.W / 2, ROOM.H / 2, ROOM.D / 2]];
    leak = () => (x, y, z) => outside(x, y, z);
  } else if (p.family === "junction" || p.family === "partition-gap") {
    walls();
    const alpha = p.family === "junction" ? p.angle : 90;
    let side;
    if (alpha === 90) {
      const end = p.family === "partition-gap" ? D - p.g : D + t / 2;
      box(W / 2 - t / 2, -t / 2, -t / 2, W / 2 + t / 2, H + t / 2, end);
      side = (x) => x - W / 2;
    } else {
      // From the south wall's mid-plane at x0, at alpha to it, to the mid-plane of the wall it meets.
      const x0 = 0.6, a = (alpha * Math.PI) / 180, u = [Math.cos(a), Math.sin(a)];
      const P0 = [x0, -t / 2];
      const toNorth = (D + t) / u[1], toEast = (W + t / 2 - x0) / u[0];
      const len = Math.min(toNorth, toEast);
      const mx = P0[0] + (u[0] * len) / 2, mz = P0[1] + (u[1] * len) / 2;
      // A box along x of the partition's length, turned to the partition's direction about its centre.
      const turnTo = (x, y, z) => [mx + u[0] * (x - mx) - u[1] * (z - mz), y, mz + u[1] * (x - mx) + u[0] * (z - mz)];
      els.push(boxMesh(mx - len / 2, -t / 2, mz - t / 2, mx + len / 2, H + t / 2, mz + t / 2, (x, y, z) => F.to(...turnTo(x, y, z))));
      side = (x, z) => (x - P0[0]) * u[1] - (z - P0[1]) * u[0];
    }
    // Each half's point farthest from the partition, half a metre from the walls.
    let A = null, B = null;
    for (let x = 0.5; x <= W - 0.5 + 1e-9; x += 0.25) {
      for (let z = 0.5; z <= D - 0.5 + 1e-9; z += 0.25) {
        const s = side(x, z);
        if (!A || s < A.s) A = { s, p: [x, H / 2, z] };
        if (!B || s > B.s) B = { s, p: [x, H / 2, z] };
      }
    }
    starts = [A.p, B.p];
    const inside = (x, y, z) => x > 0 && x < W && y > 0 && y < H && z > 0 && z < D;
    leak = (q) => (x, y, z) => outside(x, y, z) || (inside(x, y, z) && (q === 0 ? side(x, z) > t / 2 : side(x, z) < -t / 2));
  } else if (p.family === "wall-gap") {
    walls("east");
    box(W, 0, 0, W + t, H - p.g, D);
    starts = [[ROOM.W / 2, ROOM.H / 2, ROOM.D / 2]];
    leak = () => (x, y, z) => outside(x, y, z);
  } else if (p.family === "door") {
    walls("east");
    const zc = D / 2;
    box(W, 0, 0, W + t, H, zc - 0.45);
    box(W, 0, zc + 0.45, W + t, H, D);
    box(W, 2.0, zc - 0.45, W + t, H, zc + 0.45);
    box(W + t / 2 - 0.02, 0.01, zc - 0.45 + 0.003, W + t / 2 + 0.02, 2.0 - 0.003, zc + 0.45 - 0.003);
    starts = [[ROOM.W / 2, ROOM.H / 2, ROOM.D / 2]];
    leak = () => (x, y, z) => outside(x, y, z);
  } else if (p.family === "round" || p.family === "dome") {
    const R = 2, Ro = R + t, sides = 96, Hc = H;
    const pos = [], faces = [];
    for (let k = 0; k < sides; k += 1) {
      const th = (2 * Math.PI * k) / sides, c = Math.cos(th), s = Math.sin(th);
      pos.push(R * c, 0, R * s, Ro * c, 0, Ro * s, R * c, Hc, R * s, Ro * c, Hc, Ro * s);
    }
    for (let k = 0; k < sides; k += 1) {
      const a = 4 * k, b = 4 * ((k + 1) % sides);
      faces.push(a + 1, b + 1, b + 3, a + 1, b + 3, a + 3); // outer
      faces.push(a, a + 2, b + 2, a, b + 2, b); // inner
      faces.push(a + 2, a + 3, b + 3, a + 2, b + 3, b + 2); // top
      faces.push(a, b, b + 1, a, b + 1, a + 1); // bottom
    }
    // The room frame here: centred on the y axis; moved to the shared turn centre so `framer` applies.
    const shift = (x, y, z) => F.to(x + ROOM.W / 2, y, z + ROOM.D / 2);
    els.push(meshOf(pos, faces, shift));
    els.push(boxMesh(-Ro, -t, -Ro, Ro, 0, Ro, shift));
    if (p.family === "round") els.push(boxMesh(-Ro, Hc, -Ro, Ro, Hc + t, Ro, shift));
    else {
      const lat = 24, dp = [], df = [];
      const ring = (i, r) => {
        const ph = ((Math.PI / 2) * i) / lat;
        for (let k = 0; k < sides; k += 1) {
          const th = (2 * Math.PI * k) / sides;
          dp.push(r * Math.cos(ph) * Math.cos(th), Hc + r * Math.sin(ph), r * Math.cos(ph) * Math.sin(th));
        }
      };
      for (let i = 0; i <= lat; i += 1) ring(i, Ro);
      for (let i = 0; i <= lat; i += 1) ring(i, R);
      const O = (i, k) => i * sides + (k % sides), I = (i, k) => (lat + 1) * sides + i * sides + (k % sides);
      for (let i = 0; i < lat; i += 1) {
        for (let k = 0; k < sides; k += 1) {
          df.push(O(i, k), O(i + 1, k), O(i + 1, k + 1), O(i, k), O(i + 1, k + 1), O(i, k + 1));
          df.push(I(i, k), I(i + 1, k + 1), I(i + 1, k), I(i, k), I(i, k + 1), I(i + 1, k + 1));
        }
      }
      for (let k = 0; k < sides; k += 1) df.push(I(0, k), O(0, k), O(0, k + 1), I(0, k), O(0, k + 1), I(0, k + 1));
      els.push(meshOf(dp, df, shift));
    }
    starts = [[ROOM.W / 2, Hc / 2, ROOM.D / 2]];
    // Outside: beyond the circumscribed outer radius (every vertex lies on it), under the floor, over the roof.
    leak = () => (x, y, z) => {
      const rx = x - ROOM.W / 2, rz = z - ROOM.D / 2;
      if (y < -t) return true;
      if (p.family === "round") return Math.hypot(rx, rz) > Ro + 1e-9 || y > Hc + t;
      return y <= Hc ? Math.hypot(rx, rz) > Ro + 1e-9 : Math.hypot(rx, y - Hc, rz) > Ro + 1e-9;
    };
  } else throw new Error(`family ${p.family}`);
  return { els, starts: starts.map((s) => F.to(...s)), leak, F };
}

TASKS.room = async (p) => {
  const { els, starts, leak, F } = roomCase(p);
  const grid = gridRound(els, p.h, 3);
  const out = { family: p.family, h: p.h, t: p.t, turn: p.turn, tilt: p.tilt, g: p.g ?? null, angle: p.angle ?? null, move: p.move };
  for (const snap of ["seal", "nearest"]) {
    const M = maskOf(grid, els, snap);
    let leaks = 0, startSolid = 0, first = null;
    starts.forEach((s, q) => {
      const c0 = cellAt(grid, ...s);
      if (c0 < 0 || M.solid[c0]) {
        startSolid += 1;
        return;
      }
      const seen = flood(grid, M.solid, c0);
      const bad = leak(q);
      for (let c = 0; c < grid.cells; c += 1) {
        if (!seen[c]) continue;
        const r = F.from(...sampleAt(grid, c));
        if (bad(...r) || onBoundary(grid, c)) {
          leaks += 1;
          if (!first) first = { start: q, cell: c, sampleRoomFrame: r.map((v) => +v.toFixed(3)) };
          break;
        }
      }
    });
    out[snap] = { leaks, startSolid, first, ...(M.stats ? { odd: M.stats.odd, oddThin: M.stats.oddThin, filled: M.stats.filled, zeroSolid: zeroSolid(grid, M.fraction, M.solid) } : {}) };
  }
  // g = 0.51 h: whether a sample lies in the gap (axis-aligned cases only: no turn, no tilt).
  if (p.family === "wall-gap" && p.reportOnly && !p.turn && !p.tilt) {
    const lo = (ROOM.H - p.g + p.move[1] - grid.origin[1]) / p.h, hi = (ROOM.H + p.move[1] - grid.origin[1]) / p.h;
    let samples = 0;
    for (let j = 0; j < grid.ny; j += 1) if (j + 0.5 - ETA > lo && j + 0.5 - ETA <= hi) samples += 1;
    out.sampleInGap = samples > 0;
  }
  return out;
};

const THICK = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3];
const TURNS = [0, 5, 15, 30, 45, 60, 75, 85];
const TILTS = [0, 10, 30, 45];
function thicknesses(h) {
  const t = THICK.filter((x) => x <= h + 1e-9);
  if (!t.some((x) => Math.abs(x - h) < 1e-9)) t.push(h);
  return t;
}
function moves(h, seed = 13021) {
  const r = V.rng(seed + Math.round(h * 1000));
  return Array.from({ length: 10 }, () => [r() * h, r() * h, r() * h]);
}

async function checkB(cells, jobs, out) {
  const cases = [];
  for (const h of cells) {
    const mv = moves(h);
    for (const t of thicknesses(h)) {
      for (const turn of TURNS) {
        for (const tilt of TILTS) {
          for (const move of mv) {
            cases.push({ family: "room", h, t, turn, tilt, move });
            for (const angle of [90, 30, 60]) cases.push({ family: "junction", h, t, turn, tilt, move, angle });
          }
        }
      }
      // Gaps and curved shells: every thickness and translation, the turns and tilts of 1 on the gaps,
      // the tilts on the curved shells (they are round about the vertical).
      for (const move of mv) {
        for (const turn of TURNS) {
          for (const tilt of TILTS) {
            for (const g of [0.005, 0.01, 0.02, 0.05, 0.49 * h]) {
              cases.push({ family: "wall-gap", h, t, turn, tilt, move, g });
              cases.push({ family: "partition-gap", h, t, turn, tilt, move, g });
            }
            cases.push({ family: "wall-gap", h, t, turn, tilt, move, g: 0.51 * h, reportOnly: true });
            cases.push({ family: "door", h, t, turn, tilt, move });
          }
        }
        for (const tilt of TILTS) {
          cases.push({ family: "round", h, t, turn: 0, tilt, move });
          cases.push({ family: "dome", h, t, turn: 0, tilt, move });
        }
      }
    }
  }
  console.log(`\n(b) 1 to 4: ${cases.length} cases on ${jobs} workers`);
  const t0 = performance.now();
  // Batched: a worker takes 40 cases at a time.
  const batches = [];
  for (let q = 0; q < cases.length; q += 40) batches.push(cases.slice(q, q + 40));
  const res = (await pool("rooms", batches, jobs)).flat();
  console.log(`    ${((performance.now() - t0) / 1000).toFixed(0)} s`);
  // Two readings of 2 to 4. As written, only 1 lists turns and tilts: 2 to 4 are judged in the room as it
  // stands (turn 0, tilt 0; 2 has its own 30 and 60 degree partitions). Read as "the room" of 1 with its
  // families, 2 to 4 are also turned and tilted (the stricter reading). Both are judged and printed.
  const literal = (r) => r.family === "room" || (!r.turn && !r.tilt);
  const fam = {};
  const fail = { literal: 0, stricter: 0 };
  const failures = [];
  for (const r of res) {
    const key = `${r.family}${r.angle != null ? ` ${r.angle} deg` : ""}${r.family.includes("gap") ? ` g ${r.g > 0.5 * r.h ? "0.51h" : r.g > 0.4 * r.h ? "0.49h" : `${r.g} m`}` : ""}@${r.h}`;
    const f = (fam[key] ||= { cases: 0, literalCases: 0, leaksOn: 0, leaksOnLiteral: 0, leaksOff: 0, oddOn: 0, startSolid: 0, report: r.g > 0.5 * r.h, sampleInGap: 0, openNoSample: 0, closedWithSample: 0, zeroSolid: 0, leakTurnTilt: {} });
    f.cases += 1;
    const lit = literal(r);
    if (lit) f.literalCases += 1;
    const on = r.nearest, off = r.seal;
    if (on.leaks) {
      f.leaksOn += 1;
      if (lit) f.leaksOnLiteral += 1;
      const tt = `${r.turn}/${r.tilt}`;
      f.leakTurnTilt[tt] = (f.leakTurnTilt[tt] || 0) + 1;
    }
    if (off.leaks) f.leaksOff += 1;
    if (on.startSolid) f.startSolid += 1;
    if (on.zeroSolid) f.zeroSolid += 1;
    const odd = on.odd.reduce((a, b) => a + b, 0) + on.oddThin.reduce((a, b) => a + b, 0);
    if (odd) f.oddOn += 1;
    if (r.sampleInGap != null) {
      if (r.sampleInGap) f.sampleInGap += 1;
      if (on.leaks && !r.sampleInGap) f.openNoSample += 1;
      if (!on.leaks && r.sampleInGap) f.closedWithSample += 1;
    }
    if (!f.report && (on.leaks || odd || on.startSolid)) {
      fail.stricter += 1;
      if (lit) fail.literal += 1;
      if (failures.length < 60) failures.push(r);
    }
  }
  console.log("    family @ cell: cases (as written), leaks with the item on (as written; with turns and tilts), off beside; odd-parity cases on; flood starts in a solid cell");
  for (const [k, f] of Object.entries(fam)) {
    const verdict = f.report ? "reported" : f.oddOn || f.startSolid ? "FAIL" : f.leaksOnLiteral ? "FAIL" : f.leaksOn ? "PASS as written, FAIL turned and tilted" : "PASS";
    console.log(`    ${k.padEnd(30)} ${String(f.cases).padStart(6)} (${f.literalCases})  leaks on ${f.leaksOnLiteral}; ${f.leaksOn} (off ${f.leaksOff}), odd ${f.oddOn}, start solid ${f.startSolid}${f.leaksOn ? `; leaks by turn/tilt ${JSON.stringify(f.leakTurnTilt)}` : ""}${f.report ? `; axis-aligned cases with a sample in the gap ${f.sampleInGap}, open with none ${f.openNoSample}, closed with one ${f.closedWithSample}` : ""}  ${verdict}`);
  }
  for (const r of failures.slice(0, 20)) console.log(`    FAILED CASE ${JSON.stringify(r)}`);
  console.log(`    (b) 1 to 4 as written (2 to 4 not turned or tilted): ${fail.literal ? "FAIL" : "PASS"}; with 1's turns and tilts on 2 to 4 too: ${fail.stricter ? "FAIL" : "PASS"} (${fail.stricter} failing cases)`);
  out.b14 = { cases: res.length, families: fam, failures, verdictAsWritten: fail.literal ? "FAIL" : "PASS", verdictTurnedTilted: fail.stricter ? "FAIL" : "PASS" };
  out.zeroSolid = (out.zeroSolid || 0) + res.reduce((a, r) => a + (r.nearest.zeroSolid || 0), 0);
  return !fail.stricter;
}
TASKS.rooms = async (batch) => {
  const out = [];
  for (const p of batch) out.push(await TASKS.room(p));
  return out;
};

// ------------------------------------------------------------- (b) 5, the buildings

const FC = () => import(pathToFileURL(path.join(CORE, "fireClasses.js")).href);
const RUN = () => import(pathToFileURL(path.join(CORE, "flamescapesRun.js")).href);

/** The scene the app builds (flamescapesRun.js buildScene) on a policy: "standard" (30 000 cells, clipped round the fire) or a whole-model cell. */
async function buildingScene(B, doors, policy, snap, R = null) {
  R ||= await RUN();
  const { contentsFuel, ignitionFuel, item } = (await FC()).fuelsFor("A");
  const opts = policy === "standard" ? { fire: B.fire, maxCells: 30000 } : { fire: null, minCell: policy, maxCell: policy, maxCells: 1e9 };
  return R.buildScene(B.geometry[doors], { upAxis: "y", contentsFuel, ignitionFuel, item, fireLoad: 780e6, ...opts, ...(snap ? { snap } : {}) });
}

async function regions(grid, solid) {
  const F = await import(pathToFileURL(path.join(CORE, "flamescapes.js")).href);
  const kind = new Uint8Array(grid.cells);
  for (let c = 0; c < grid.cells; c += 1) if (solid[c]) kind[c] = F.SOLID;
  return F.topology({ grid, N: grid.cells, kind, kindVersion: 0, topo: null });
}

TASKS.buildingCase = async ({ name, doors, policy }) => {
  const B = await building(name);
  const off = await buildingScene(B, doors, policy, "seal");
  const on = await buildingScene(B, doors, policy, "nearest");
  const g = on.grid;
  const tOff = await regions(g, off.solid), tOn = await regions(g, on.solid);
  const sealedOff = count(tOff.sealed), sealedOn = count(tOn.sealed);
  // Opening boxes, grown by one cell: IfcWindow and IfcOpeningElement always, IfcDoor with the doors open.
  const ob = await openingBoxes(B);
  const boxes = [...ob.boxes];
  const bbOf = (m) => {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let v = 0; v < m.positions.length; v += 3) for (let d = 0; d < 3; d += 1) (lo[d] = Math.min(lo[d], m.positions[v + d])), (hi[d] = Math.max(hi[d], m.positions[v + d]));
    return { lo, hi, itemId: m.itemId, type: m.type };
  };
  for (const m of B.windows) boxes.push(bbOf(m));
  if (doors === "open") for (const m of B.doors) boxes.push(bbOf(m));
  const near = new Uint8Array(g.cells);
  for (const b of boxes) {
    const i0 = Math.max(0, Math.floor((b.lo[0] - g.origin[0]) / g.h) - 1), i1 = Math.min(g.nx - 1, Math.floor((b.hi[0] - g.origin[0]) / g.h) + 1);
    const j0 = Math.max(0, Math.floor((b.lo[1] - g.origin[1]) / g.h) - 1), j1 = Math.min(g.ny - 1, Math.floor((b.hi[1] - g.origin[1]) / g.h) + 1);
    const k0 = Math.max(0, Math.floor((b.lo[2] - g.origin[2]) / g.h) - 1), k1 = Math.min(g.nz - 1, Math.floor((b.hi[2] - g.origin[2]) / g.h) + 1);
    for (let k = k0; k <= k1; k += 1) for (let j = j0; j <= j1; j += 1) for (let i = i0; i <= i1; i += 1) near[i + g.nx * (j + g.ny * k)] = 1;
  }
  // Joins: an on-region holding cells of two or more off-regions. Without the new cells (solid off, open on) that lie
  // within a cell of an opening's box, do those off-regions still meet? Then the join is not through an opening.
  const regOff = tOff.region, regOn = tOn.region;
  const offIn = new Map();
  for (let c = 0; c < g.cells; c += 1) {
    if (regOn[c] < 0 || regOff[c] < 0) continue;
    let s = offIn.get(regOn[c]);
    if (!s) offIn.set(regOn[c], (s = new Set()));
    s.add(regOff[c]);
  }
  const joins = [], bad = [];
  const sizeOff = new Map();
  for (let c = 0; c < g.cells; c += 1) if (regOff[c] >= 0) sizeOff.set(regOff[c], (sizeOff.get(regOff[c]) || 0) + 1);
  const newCell = (c) => off.solid[c] === 1 && !on.solid[c];
  for (const [r, s] of offIn) {
    if (s.size < 2) continue;
    const sealedJoined = [...s].filter((x) => tOff.sealed[x]).length;
    // Components of the on-region without the excused new cells.
    const comp = new Int32Array(g.cells).fill(-1);
    let nc = 0;
    const offOfComp = [];
    for (let c0 = 0; c0 < g.cells; c0 += 1) {
      if (regOn[c0] !== r || comp[c0] >= 0 || (newCell(c0) && near[c0])) continue;
      const stack = [c0];
      comp[c0] = nc;
      const offs = new Set(), bridge = [];
      while (stack.length) {
        const c = stack.pop();
        if (regOff[c] >= 0) offs.add(regOff[c]);
        if (newCell(c)) bridge.push(c);
        const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
        for (const [a, b, e] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
          const ii = i + a, jj = j + b, kk = k + e;
          if (ii < 0 || jj < 0 || kk < 0 || ii >= g.nx || jj >= g.ny || kk >= g.nz) continue;
          const n = ii + g.nx * (jj + g.ny * kk);
          if (regOn[n] !== r || comp[n] >= 0 || (newCell(n) && near[n])) continue;
          comp[n] = nc;
          stack.push(n);
        }
      }
      offOfComp.push({ offs, bridge });
      nc += 1;
    }
    const through = offOfComp.filter((x) => x.offs.size >= 2);
    // The joined off-regions' sizes (cells), largest first, sealed ones marked.
    const sizes = [...s].map((x) => [sizeOff.get(x) || 0, !!tOff.sealed[x]]).sort((a, b) => b[0] - a[0]);
    const join = { onRegion: r, offRegions: s.size, sealedOffRegions: sealedJoined, onSealed: !!tOn.sealed[r], throughOpeningsOnly: !through.length, sealedSizes: sizes.filter(([, q]) => q).map(([n]) => n).slice(0, 12), openSizes: sizes.filter(([, q]) => !q).map(([n]) => n).slice(0, 6) };
    joins.push(join);
    if (through.length) {
      for (const x of through) {
        const cells = x.bridge.slice(0, 12).map((c) => {
          const p = sampleAt(g, c);
          const beside = [];
          for (const grp of ["walls", "floors", "roofs", "ceilings", "stairs", "obstacles", ...(doors === "closed" ? ["doors"] : [])]) {
            for (const m of B.geometry[doors][grp] || []) {
              const b = bbOf(m);
              if (p.every((v, d) => v >= b.lo[d] - g.h && v <= b.hi[d] + g.h)) beside.push(`${m.type || grp}#${m.itemId}`);
            }
          }
          return { cell: c, at: p.map((v) => +v.toFixed(2)), beside: [...new Set(beside)].slice(0, 6) };
        });
        bad.push({ ...join, bridgeCells: x.bridge.length, cells });
      }
    }
  }
  // Regions the item adds: on-regions holding no cell of an off-region.
  const added = [];
  for (let r = 0; r < tOn.sealed.length; r += 1) if (!offIn.has(r)) added.push(r);
  const addedSizes = new Map();
  for (let c = 0; c < g.cells; c += 1) if (regOn[c] >= 0 && !offIn.has(regOn[c])) addedSizes.set(regOn[c], (addedSizes.get(regOn[c]) || 0) + 1);
  const pass = sealedOn >= sealedOff || bad.length === 0;
  return {
    name, doors, policy, grid: [g.nx, g.ny, g.nz], cell: +g.h.toFixed(4), clipped: on.clipped,
    sealedOff, sealedOn, regionsOff: tOff.sealed.length, regionsOn: tOn.sealed.length, joins: joins.length, joinsNotThroughOpenings: bad.length,
    bad: bad.slice(0, 10), added: added.length, addedSealed: added.filter((r) => tOn.sealed[r]).length, addedCells: [...addedSizes.values()].reduce((a, b) => a + b, 0),
    openings: { opening: ob.boxes.length, windows: B.windows.length, doors: doors === "open" ? B.doors.length : 0, alignShift: ob.shift.map((x) => +x.toFixed(4)), alignSpread: ob.spread, alignMatched: ob.matched },
    openOff: g.cells - count(off.solid), openOn: g.cells - count(on.solid), zeroSolid: zeroSolid(g, on.fraction, on.solid),
    pass,
  };
};

TASKS.buildingCases = async ({ name, policies }) => {
  const out = [];
  for (const doors of ["closed", "open"]) for (const policy of policies) out.push(await TASKS.buildingCase({ name, doors, policy }));
  return out;
};
async function checkB5(cells, jobs, out) {
  const list = ["duplex", "office", "clinic"].map((name) => ({ name, policies: [...cells, "standard"] }));
  console.log(`\n(b) 5: the buildings, ${list.length * 2 * (cells.length + 1)} cases`);
  const res = (await pool("buildingCases", list, Math.min(jobs, 3))).flat();
  let ok = true;
  for (const r of res) {
    ok &&= r.pass;
    console.log(`    ${r.name.padEnd(7)} doors ${r.doors.padEnd(6)} ${String(r.policy).padEnd(8)} grid ${r.grid.join("x")} (${r.cell} m${r.clipped ? ", clipped" : ""}): sealed regions off ${r.sealedOff}, on ${r.sealedOn}; joins ${r.joins}, not through an opening ${r.joinsNotThroughOpenings}; added ${r.added} (${r.addedSealed} sealed, ${r.addedCells} cells); open cells off ${r.openOff}, on ${r.openOn}  ${r.pass ? "PASS" : "FAIL"}`);
    for (const b of r.bad) console.log(`        join not through an opening: ${JSON.stringify(b)}`);
    console.log(`        openings: ${r.openings.opening} IfcOpeningElement (aligned on ${r.openings.alignMatched} elements, spread ${fmt(r.openings.alignSpread, 4)} m), ${r.openings.windows} windows, ${r.openings.doors} doors`);
  }
  out.b5 = { cases: res, verdict: ok ? "PASS" : "FAIL" };
  out.zeroSolid = (out.zeroSolid || 0) + res.reduce((a, r) => a + r.zeroSolid, 0);
  return ok;
}

// ------------------------------------------------------------- (c) unbiased

/** The solid run along a line (axis d through cell indices `at`) that overlaps [a, b] (cells): its planes. */
function runAround(grid, solid, d, at, a, b) {
  const n = [grid.nx, grid.ny, grid.nz][d];
  const idx = (p) => {
    const q = at.slice();
    q[d] = p;
    return q[0] + grid.nx * (q[1] + grid.ny * q[2]);
  };
  let p = Math.max(0, Math.min(n - 1, Math.floor((a + b) / 2)));
  if (!solid[idx(p)]) {
    let found = -1;
    for (let s = Math.max(0, Math.floor(a) - 1); s <= Math.min(n - 1, Math.floor(b) + 1); s += 1) if (solid[idx(s)]) found = found < 0 || Math.abs(s - (a + b) / 2) < Math.abs(found - (a + b) / 2) ? s : found;
    if (found < 0) return null;
    p = found;
  }
  let lo = p, hi = p;
  while (lo > 0 && solid[idx(lo - 1)]) lo -= 1;
  while (hi < n - 1 && solid[idx(hi + 1)]) hi += 1;
  return [lo, hi + 1];
}

TASKS.faces = async ({ h, kind, k0, k1 }) => {
  // A slab (up) or a wall (x or z) 3 cells thick, across the whole grid, offset by k/1000 cell.
  const n = 12, errs = [];
  for (let k = k0; k < k1; k += 1) {
    const off = k / 1000;
    const grid = gridAt([0, 0, 0], [n, n, n], h);
    const a = (4 + off) * h, b = (7 + off) * h, big = [-h, (n + 1) * h];
    const d = kind === "slab" ? 1 : kind === "wall-x" ? 0 : 2;
    const lo = [big[0], big[0], big[0]], hi = [big[1], big[1], big[1]];
    lo[d] = a;
    hi[d] = b;
    const { solid } = maskOf(grid, [boxMesh(lo[0], lo[1], lo[2], hi[0], hi[1], hi[2])], "nearest");
    const at = [6, 6, 6];
    const run = runAround(grid, solid, d, at, 4 + off, 7 + off);
    errs.push(run ? [run[0] - (4 + off), run[1] - (7 + off)] : [NaN, NaN]);
  }
  return errs;
};

TASKS.oblique = async ({ h, kind, angle, positions }) => {
  // The slab tilted about x, or the wall turned about the vertical, 3 cells thick, larger than the grid.
  const n = 14, c = (n * h) / 2, errs = [];
  for (let s = 0; s < positions; s += 1) {
    const off = s / positions;
    const grid = gridAt([0, 0, 0], [n, n, n], h);
    const a = (angle * Math.PI) / 180, ca = Math.cos(a), sa = Math.sin(a);
    // In its own frame the element spans u in [u0, u0 + 3h] along its normal; the normal (0,1,0) tilted, or (1,0,0) turned.
    const u0 = c - 1.5 * h + off * h;
    const map = kind === "slab" ? (x, y, z) => [x, c + ca * (y - c) - sa * (z - c), c + sa * (y - c) + ca * (z - c)] : (x, y, z) => [c + ca * (x - c) - sa * (z - c), y, c + sa * (x - c) + ca * (z - c)];
    const big = [-2 * n * h, 3 * n * h];
    const mesh = kind === "slab" ? boxMesh(big[0], u0, big[0], big[1], u0 + 3 * h, big[1], map) : boxMesh(u0, big[0], big[0], u0 + 3 * h, big[1], big[1], map);
    const { solid } = maskOf(grid, [mesh], "nearest");
    const normal = kind === "slab" ? [0, ca, sa] : [ca, 0, sa];
    const point = kind === "slab" ? [c, u0, c] : [u0, c, c];
    const pt = map(...point);
    // The element's planes along each line: n . (x - pt) in [0, 3h].
    for (let d = 0; d < 3; d += 1) {
      if (Math.abs(normal[d]) < 1e-9) continue;
      const others = [0, 1, 2].filter((e) => e !== d);
      for (let q = 0; q < n; q += 1) {
        for (let r = 0; r < n; r += 1) {
          const at = [0, 0, 0];
          at[others[0]] = q;
          at[others[1]] = r;
          const P = [0, 0, 0];
          P[others[0]] = (q + 0.5 - ETA) * h;
          P[others[1]] = (r + 0.5 - ETA) * h;
          // Solve n . (P + s e_d - pt) = 0 and = 3h for s.
          let base = 0;
          for (const e of others) base += normal[e] * (P[e] - pt[e]);
          const s1 = (pt[d] - base / normal[d]) / h, s2 = (pt[d] + (3 * h - base) / normal[d]) / h;
          const A = Math.min(s1, s2), B = Math.max(s1, s2);
          const run = runAround(grid, solid, d, at, A, B);
          if (!run) continue;
          if (A > 0 && A < n) errs.push(run[0] - A);
          if (B > 0 && B < n) errs.push(run[1] - B);
        }
      }
    }
  }
  return errs;
};

TASKS.openings = async ({ h, wall, w, k0, k1, snap }) => {
  // A wall along z (normal x), full height, with a slot w cells wide; W the open cells across it at mid-height.
  const n = 14, out = [];
  for (let k = k0; k < k1; k += 1) {
    const off = k / 1000;
    const grid = gridAt([0, 0, 0], [n, n, n], h);
    const t = wall === "1.5 cells" ? 1.5 * h : wall === "0.10 m" ? 0.1 : 0.02;
    const x0 = 6.37 * h - t / 2, x1 = x0 + t;
    const z0 = (5 + off) * h, z1 = z0 + w * h, big = [-h, (n + 1) * h];
    const meshes = [boxMesh(x0, big[0], big[0], x1, big[1], z0), boxMesh(x0, big[0], z1, x1, big[1], big[1])];
    const { solid } = maskOf(grid, meshes, snap);
    const layer = Math.floor(((x0 + x1) / 2) / h), j = 7;
    let W = 0;
    for (let kk = 0; kk < n; kk += 1) if (!solid[layer + n * (j + n * kk)]) W += 1;
    out.push(W);
  }
  return out;
};

TASKS.thinSlabs = async ({ h, t, k0, k1 }) => {
  const n = 10, out = [];
  for (let k = k0; k < k1; k += 1) {
    const off = k / 1000;
    const grid = gridAt([0, 0, 0], [n, n, n], h);
    const a = (4 + off) * h, b = a + t * h, big = [-h, (n + 1) * h];
    const { solid } = maskOf(grid, [boxMesh(big[0], a, big[0], big[1], b, big[1])], "nearest");
    const mid = 4 + off + t / 2;
    let ok = 0, lines = 0, solidCells = 0;
    for (let kk = 0; kk < n; kk += 1) {
      for (let i = 0; i < n; i += 1) {
        let cnt = 0, at = -1;
        for (let j = 0; j < n; j += 1) if (solid[i + n * (j + n * kk)]) (cnt += 1), (at = j);
        lines += 1;
        solidCells += cnt;
        if (cnt === 1 && at === Math.floor(mid + ETA)) ok += 1;
      }
    }
    out.push({ lines, ok, mean: solidCells / lines });
  }
  return out;
};

async function checkC(cells, jobs, out) {
  let ok = true;
  const res = { faces: [], oblique: [], openings: [], thin: [] };
  console.log("\n(c) unbiased (1000 positions across a cell in steps of 0.001 cell unless stated)");
  // 1. Faces.
  const lo = -0.5 + ETA - 1e-6, hi = 0.5 + ETA + 1e-6;
  for (const h of cells) {
    for (const kind of ["slab", "wall-x", "wall-z"]) {
      const parts = [];
      for (let k = 0; k < 1000; k += 125) parts.push({ h, kind, k0: k, k1: k + 125 });
      const errs = (await pool("faces", parts, jobs)).flat();
      for (const [face, q] of [["lower", 0], ["upper", 1]]) {
        const e = errs.map((x) => x[q]);
        const inBounds = e.every((x) => x > lo && x <= hi);
        const m = mean(e);
        const pass = inBounds && Math.abs(m) <= 0.005;
        ok &&= pass;
        res.faces.push({ h, kind, face, mean: m, min: Math.min(...e), max: Math.max(...e), inBounds, pass });
        console.log(`    1 faces  ${String(h).padEnd(5)} ${kind.padEnd(7)} ${face.padEnd(6)} e in [${fmt(Math.min(...e))}, ${fmt(Math.max(...e))}], mean ${fmt(m, 5)} (rule's own 0.0015)  ${pass ? "PASS" : "FAIL"}`);
      }
    }
  }
  // 2. Oblique faces, 50 positions each.
  for (const h of cells) {
    for (const kind of ["slab", "wall"]) {
      for (const angle of [10, 30, 45]) {
        const e = (await pool("oblique", [{ h, kind, angle, positions: 50 }], 1)).flat();
        const inBounds = e.every((x) => x > lo && x <= hi);
        const m = mean(e);
        const pass = inBounds && Math.abs(m) <= 0.01;
        ok &&= pass;
        res.oblique.push({ h, kind, angle, lines: e.length, mean: m, min: Math.min(...e), max: Math.max(...e), pass });
        console.log(`    2 oblique ${String(h).padEnd(5)} ${kind.padEnd(5)} ${String(angle).padStart(2)} deg: ${e.length} line crossings, e in [${fmt(Math.min(...e))}, ${fmt(Math.max(...e))}], mean ${fmt(m, 5)}  ${pass ? "PASS" : "FAIL"}`);
      }
    }
  }
  // 3. Openings.
  for (const h of cells) {
    for (const wall of ["1.5 cells", "0.10 m", "0.02 m"]) {
      for (const w of [0.3, 0.49, 0.5, 0.6, 0.75, 0.9, 1.0, 1.5, 2.0, 2.74]) {
        const parts = [];
        for (let k = 0; k < 1000; k += 250) parts.push({ h, wall, w, k0: k, k1: k + 250, snap: "nearest" });
        const W = (await pool("openings", parts, jobs)).flat();
        const before = (await pool("openings", [{ h, wall, w, k0: 0, k1: 1000, snap: "seal" }], 1)).flat();
        const m = mean(W);
        let pass = W.every((x) => Math.abs(x - w) < 1);
        if (w >= 0.5) pass &&= Math.abs(m - w) <= 0.005;
        else pass &&= W.every((x) => x === 0);
        if (w >= 1) pass &&= W.every((x) => x >= 1);
        ok &&= pass;
        res.openings.push({ h, wall, w, mean: m, min: Math.min(...W), max: Math.max(...W), presentMean: mean(before), pass });
        console.log(`    3 opening ${String(h).padEnd(5)} wall ${wall.padEnd(9)} w ${String(w).padEnd(4)}: mean W ${fmt(m, 4)} (${Math.min(...W)} to ${Math.max(...W)}); present rule ${fmt(mean(before), 4)}  ${pass ? "PASS" : "FAIL"}`);
      }
    }
  }
  // 4. Thin slabs.
  for (const h of cells) {
    for (const [label, t] of [["0.01 m", 0.01 / h], ["0.05 m", 0.05 / h], ["0.2", 0.2], ["0.5", 0.5], ["0.8", 0.8], ["0.99", 0.99], ["1.0", 1.0], ["1.4", 1.4], ["2.6", 2.6]]) {
      const parts = [];
      for (let k = 0; k < 1000; k += 250) parts.push({ h, t, k0: k, k1: k + 250 });
      const r = (await pool("thinSlabs", parts, jobs)).flat();
      let pass;
      if (t < 1) pass = r.every((x) => x.ok === x.lines);
      else pass = Math.abs(mean(r.map((x) => x.mean)) - t) <= 0.005;
      ok &&= pass;
      res.thin.push({ h, t: label, cells: t, exact: r.filter((x) => x.ok === x.lines).length, mean: mean(r.map((x) => x.mean)), pass });
      console.log(`    4 thin   ${String(h).padEnd(5)} t ${label.padEnd(6)} (${fmt(t, 3)} cell): positions with exactly the cell floor(m + eta) on every line ${r.filter((x) => x.ok === x.lines).length}/1000, mean solid cells a line ${fmt(mean(r.map((x) => x.mean)), 4)}  ${pass ? "PASS" : "FAIL"}`);
    }
  }
  out.c = { ...res, verdict: ok ? "PASS" : "FAIL" };
  return ok;
}

// ------------------------------------------------------------- (d) the named geometries

/** Along `axis` (0 x, 1 y, 2 z in FDS), the true solid intervals at an FDS point's line, from the solid boxes. */
function trueIntervals(boxes, axis, p) {
  const iv = [];
  for (const b of boxes) {
    let inside = true;
    for (let e = 0; e < 3; e += 1) if (e !== axis && !(p[e] > b[2 * e] && p[e] < b[2 * e + 1])) inside = false;
    if (inside) iv.push([b[2 * axis], b[2 * axis + 1]]);
  }
  iv.sort((a, b) => a[0] - b[0]);
  const out = [];
  for (const [a, b] of iv) {
    if (out.length && a <= out[out.length - 1][1] + 1e-9) out[out.length - 1][1] = Math.max(out[out.length - 1][1], b);
    else out.push([a, b]);
  }
  return out;
}

/**
 * The openings of a geometry: every HOLE through an obstruction it cuts (the hole spans the obstruction along
 * one axis, its "through" axis, and leaves some of it on a side across), and every OPEN vent on a mesh side
 * (lib/fds.mjs solidBoxes' cut, from the vent's plane out to the domain's edge). Each with the coordinate of
 * its wall's layer along the through axis: the obstruction's mid-plane in the hole, or half a cell outside
 * the vent's plane, in the cut.
 */
function openingsOf(geo, h) {
  const out = [];
  const S = L.solidBoxes(geo, h);
  for (const hole of geo.holes) {
    for (const o of geo.obsts) {
      const b = o.xb;
      if (!(b[1] > b[0] && b[3] > b[2] && b[5] > b[4])) continue;
      const cut = [0, 1, 2].map((e) => [Math.max(hole[2 * e], b[2 * e]), Math.min(hole[2 * e + 1], b[2 * e + 1])]);
      if (cut.some(([a, c]) => !(c > a))) continue;
      const spans = [0, 1, 2].filter((e) => hole[2 * e] <= b[2 * e] + 1e-9 && hole[2 * e + 1] >= b[2 * e + 1] - 1e-9);
      const through = spans.sort((p, q) => cut[p][1] - cut[p][0] - (cut[q][1] - cut[q][0]))[0];
      // An opening leaves the obstruction on both sides along some axis across (a door, a window); a hole that
      // only trims an obstruction's end is not one.
      if (through == null || ![0, 1, 2].some((e) => e !== through && hole[2 * e] > b[2 * e] + 1e-9 && hole[2 * e + 1] < b[2 * e + 1] - 1e-9)) continue;
      out.push({ kind: "HOLE", xb: hole, through, cut, layerAt: (cut[through][0] + cut[through][1]) / 2 });
    }
  }
  for (const [q, o] of S.openings.entries()) {
    const through = [0, 1, 2].find((e) => Math.abs(o[2 * e] - S.domain[2 * e]) < 1e-9 || Math.abs(o[2 * e + 1] - S.domain[2 * e + 1]) < 1e-9);
    const cut = [0, 1, 2].map((e) => [o[2 * e], o[2 * e + 1]]);
    // The vent's plane is the cut's face away from the domain's edge.
    const low = Math.abs(o[2 * through] - S.domain[2 * through]) < 1e-9;
    const plane = low ? o[2 * through + 1] : o[2 * through];
    out.push({ kind: "OPEN", xb: o, through, cut, layerAt: plane + (low ? -h / 2 : h / 2), index: q });
  }
  return { list: out, boxes: S.boxes };
}

/** The open interval of the true geometry containing coordinate `c` along FDS axis e on the line through point p; and the solid lengths beyond each end. */
function trueOpen(boxes, e, p, c) {
  const iv = trueIntervals(boxes, e, p);
  let lo = -Infinity, hi = Infinity, loThick = null, hiThick = null;
  for (const [a, b] of iv) {
    if (a < c && b > c) return null; // c is in solid
    if (b <= c && b > lo) (lo = b), (loThick = b - a);
    if (a >= c && a < hi) (hi = a), (hiThick = b - a);
  }
  return { lo, hi, loThick, hiThick };
}

/**
 * The modelled opening in its wall's cell layer, along the lines through its centre: along each axis across, on
 * the line through the cell that holds the centre's coordinate on the other axis, the open run through the open
 * cell nearest the centre within the true opening. Open when both lines find one.
 */
function modelledOpening(G, op, pc, trueSides) {
  const { grid, solid } = G;
  const h = grid.h;
  // FDS axis e -> grid axis: x -> 0, y -> 2, z -> 1.
  const gAxis = [0, 2, 1];
  const n = [grid.nx, grid.ny, grid.nz];
  const o = [grid.origin[0], grid.origin[2], grid.origin[1]]; // FDS x, y, z origins
  const across = [0, 1, 2].filter((e) => e !== op.through);
  const layer = Math.floor((op.layerAt - o[op.through]) / h);
  const lim = (e) => n[gAxis[e]];
  const idx = (f) => {
    const g = [0, 0, 0];
    for (let e = 0; e < 3; e += 1) g[gAxis[e]] = f[e];
    return g[0] + grid.nx * (g[1] + grid.ny * g[2]);
  };
  const sides = [];
  for (let q = 0; q < 2; q += 1) {
    const e = across[q], e2 = across[1 - q];
    const f = [0, 0, 0];
    f[op.through] = layer;
    f[e2] = Math.min(lim(e2) - 1, Math.max(0, Math.floor((pc[e2] - o[e2]) / h)));
    const at = (p) => {
      f[e] = p;
      return solid[idx(f)];
    };
    const lo0 = Number.isFinite(trueSides[q][0]) ? Math.max(0, Math.floor((trueSides[q][0] - o[e]) / h)) : 0;
    const hi0 = Number.isFinite(trueSides[q][1]) ? Math.min(lim(e) - 1, Math.floor((trueSides[q][1] - o[e]) / h)) : lim(e) - 1;
    let best = -1, bd = Infinity;
    for (let p = lo0; p <= hi0; p += 1) {
      if (at(p)) continue;
      const dd = Math.abs(o[e] + (p + 0.5) * h - pc[e]);
      if (dd < bd) (bd = dd), (best = p);
    }
    if (best < 0) return { open: false, layer };
    let lo = best, hi = best;
    while (lo > 0 && !at(lo - 1)) lo -= 1;
    while (hi < lim(e) - 1 && !at(hi + 1)) hi += 1;
    sides.push([o[e] + lo * h, o[e] + (hi + 1) * h]);
  }
  return { open: true, layer, sides };
}

/** A sample coordinate (FDS, along axis e) inside (a, b]? */
function samplesIn(G, e, a, b) {
  const { grid } = G;
  const o = [grid.origin[0], grid.origin[2], grid.origin[1]][e];
  const out = [];
  for (let p = Math.floor((a - o) / grid.h) - 1; p <= Math.floor((b - o) / grid.h) + 1; p += 1) {
    const s = o + (p + 0.5 - ETA) * grid.h;
    if (s > a && s <= b) out.push(+s.toFixed(4));
  }
  return out;
}

TASKS.named = async ({ scene, h }) => {
  const rows = [];
  let pass = true;
  const fails = [];
  const geo = { ...scene.geometry, fire: [] };
  const ops = openingsOf(geo, h);
  for (const snap of ["seal", "nearest"]) {
    const G = L.gridFor(geo, h, V, { snap });
    // Ceilings: at each tree's column and each mesh's centre.
    const cols = [...scene.trees.map((t) => ({ where: `tree ${t.id}`, x: t.x, y: t.y, z0: t.z0 })), ...geo.meshes.map((m, q) => ({ where: `mesh ${q} centre`, x: (m[0] + m[1]) / 2, y: (m[2] + m[3]) / 2, z0: m[4] }))];
    for (const c of cols) {
      const col = L.column(G, c.x, c.y, c.z0);
      // The truth along the column's own line: through its cells' sample point (the item's line).
      const xs = G.grid.origin[0] + (col.i + 0.5 - ETA) * h, ys = G.grid.origin[2] + (col.k + 0.5 - ETA) * h;
      const iv = trueIntervals(ops.boxes, 2, [xs, ys, 0]);
      const start = (c.z0 ?? G.bbox[4]) + 1e-6;
      // The true floor: the solid holding the start, or the last one under it; the ceiling: the next solid above.
      const floorIv = iv.find(([a, b]) => a <= start && b >= start) ?? iv.filter(([, b]) => b < start).pop() ?? null;
      const floor = floorIv ? floorIv[1] : null;
      const ceilIv = iv.find(([a]) => a > (floor ?? start) + 1e-9) ?? null;
      const ceiling = ceilIv ? ceilIv[0] : null;
      const floorThick = floorIv ? floorIv[1] - floorIv[0] : null;
      const ceilThick = ceilIv ? ceilIv[1] - ceilIv[0] : null;
      // The modelled faces in the column: planes where solid gives way to open going up (a floor's top) and open to
      // solid (a ceiling's underside); each true face is matched with the nearest of its kind, so that an element
      // thinner than a cell that the item puts in this column (on a line other than this one) does not stand in
      // for the face measured. The column's open run (lib/fds.mjs column, as 12.4 records) is reported beside.
      const tops = [], bottoms = [];
      for (let j = 1; j < G.grid.ny; j += 1) {
        const below = G.solid[G.at(col.i, j - 1, col.k)], above = G.solid[G.at(col.i, j, col.k)];
        if (below && !above) tops.push(G.grid.origin[1] + j * h);
        if (!below && above) bottoms.push(G.grid.origin[1] + j * h);
      }
      const nearestOf = (list, z) => list.reduce((b, x) => (b == null || Math.abs(x - z) < Math.abs(b - z) ? x : b), null);
      const mFloor = floor != null ? nearestOf(tops, floor) : null, mCeil = ceiling != null ? nearestOf(bottoms, ceiling) : null;
      const row = { snap, kind: "ceiling", where: c.where, column: [col.i, col.k], line: [+xs.toFixed(4), +ys.toFixed(4)], trueFloor: floor, trueCeiling: ceiling, modelFloor: col.floor, modelCeiling: col.top, trueHeight: floor != null && ceiling != null ? ceiling - floor : null, modelHeight: col.top != null ? col.top - col.floor : null, floorFace: mFloor, ceilingFace: mCeil };
      if (snap === "nearest") {
        const lim = (0.5 + ETA) * h + 1e-9;
        if (floorThick >= h - 1e-9 && (mFloor == null || Math.abs(mFloor - floor) > lim)) (pass = false), fails.push({ ...row, why: `floor face ${fmt(mFloor, 3)} against ${fmt(floor, 3)}, beyond (1/2 + eta) h` });
        if (ceilThick >= h - 1e-9 && (mCeil == null || Math.abs(mCeil - ceiling) > lim)) (pass = false), fails.push({ ...row, why: `ceiling face ${fmt(mCeil, 3)} against ${fmt(ceiling, 3)}, beyond (1/2 + eta) h` });
        row.thick = [floorThick, ceilThick].map((x) => (x == null ? null : +x.toFixed(3)));
      }
      rows.push(row);
    }
    // Openings.
    for (const op of ops.list) {
      const across = [0, 1, 2].filter((e) => e !== op.through);
      // The true opening: along each axis across, the open interval of the true geometry through the opening's
      // centre, on the line at its wall's layer coordinate (wider than the cut where the geometry bounds it no further).
      const pc = [0, 1, 2].map((e) => (e === op.through ? op.layerAt : (op.cut[e][0] + op.cut[e][1]) / 2));
      const tl = across.map((e) => trueOpen(ops.boxes, e, pc, pc[e]));
      if (tl.some((x) => !x)) {
        rows.push({ snap, kind: op.kind, xb: op.xb, note: "the opening's centre lies in solid on its wall's line" });
        continue;
      }
      const trueSides = tl.map((x) => [x.lo, x.hi]);
      const dims = trueSides.map(([a, b]) => b - a);
      const m = modelledOpening(G, op, pc, trueSides);
      const row = { snap, kind: op.kind, xb: op.xb, through: "xyz"[op.through], layer: m.layer, across: across.map((e) => "xyz"[e]), true: trueSides.map(([a, b], q) => [+a.toFixed(4), +b.toFixed(4), +dims[q].toFixed(4)]), bounding: tl.map((x) => [x.loThick, x.hiThick].map((t) => (t == null ? null : +t.toFixed(3)))), model: m.open ? m.sides.map(([a, b]) => [+a.toFixed(4), +b.toFixed(4), +(b - a).toFixed(4)]) : null };
      if (snap === "nearest") {
        const samples = across.map((e, q) => samplesIn(G, e, trueSides[q][0], trueSides[q][1]));
        row.samples = samples.map((x) => (x.length > 12 ? `${x.length} samples` : x));
        const expectOpen = dims.every((w, q) => w >= h - 1e-9 || (w >= h / 2 && samples[q].length > 0)) && !dims.some((w) => w < h / 2 - 1e-9);
        row.expectOpen = expectOpen;
        const why = [];
        if (m.open !== expectOpen) why.push(`open ${m.open}, the rule says ${expectOpen}`);
        if (m.open) {
          across.forEach((e, q) => {
            const [a, b] = m.sides[q];
            for (const [side, model, t] of [["low", a, tl[q].loThick], ["high", b, tl[q].hiThick]]) {
              const truth = side === "low" ? trueSides[q][0] : trueSides[q][1];
              if (Number.isFinite(truth) && Math.abs(model - truth) > (0.5 + ETA) * h + 1e-9) why.push(`${side} side along ${"xyz"[e]} ${fmt(model, 3)} against ${fmt(truth, 3)}, beyond (1/2 + eta) h${t != null && t < h - 1e-9 ? ` (bounded there by an element ${fmt(t, 3)} m thick, under a cell)` : ""}`);
            }
            if (Number.isFinite(dims[q]) && Math.abs(b - a - dims[q]) > h + 1e-9) why.push(`size along ${"xyz"[e]} ${fmt(b - a, 3)} against ${fmt(dims[q], 3)}, beyond h`);
          });
        }
        if (why.length) (pass = false), fails.push({ ...row, why: why.join("; ") });
      }
      rows.push(row);
    }
  }
  return { dataset: scene.dataset, ids: scene.ids, h, rows, pass, fails };
};

/** Steckler's values: the plan's tables, by hand (13.21) and for the present rule (12.4, the first table). */
const STECKLER = {
  nearest: { room: [2.2, 2.16, 2.04], "0.74": { width: [0.8, 0.81, 0.68], top: [1.8, 1.89, 1.7] }, "0.25": { width: [0.2, 0.27, 0.34] }, "1.00": { width: [1.0, 1.08, 1.02] } },
  seal: { room: [2.0, 1.89, 2.04], "0.74": { width: [0.4, 0.54, 0.68], top: [1.8, 1.89, 1.7] }, "0.25": { width: [0, 0, 0] }, "1.00": { width: [0.8, 0.81, 0.68] } },
};

async function checkD(cells, jobs, out) {
  console.log("\n(d) the named geometries");
  const scenes = uniqueScenes();
  const list = [];
  for (const s of scenes) for (const h of cells) list.push({ scene: s, h });
  const res = await pool("named", list, jobs);
  let ok = true;
  for (const r of res) {
    ok &&= r.pass;
    if (!r.pass) for (const f of r.fails.slice(0, 6)) console.log(`    FAIL ${r.dataset} ${r.ids.join(",")} @${r.h}: ${f.why} ${JSON.stringify({ ...f, why: undefined })}`);
  }
  // The tables (counts) and Steckler's values.
  const tally = {};
  for (const r of res) {
    for (const row of r.rows) {
      if (row.kind === "ceiling") continue;
      const k = `${row.snap}@${r.h}`;
      const t = (tally[k] ||= { open: 0, oneCell: 0, closed: 0 });
      const tests = r.ids.length;
      if (!row.model) t.closed += tests;
      else if (row.model.some(([, , w]) => Math.abs(w - r.h) < 1e-6)) t.oneCell += tests;
      else t.open += tests;
    }
  }
  console.log("    openings in the eight series (every test counted; open = at least two cells both ways; one cell = one cell in a direction):");
  for (const [k, t] of Object.entries(tally)) console.log(`      ${k.padEnd(13)} open ${t.open}, one cell ${t.oneCell}, closed ${t.closed}`);
  // Steckler.
  const st = [];
  for (const r of res.filter((x) => x.dataset === "steckler")) {
    for (const snap of ["seal", "nearest"]) {
      const room = r.rows.find((x) => x.snap === snap && x.kind === "ceiling" && x.where === "mesh 0 centre");
      const hole = r.rows.find((x) => x.snap === snap && x.kind === "HOLE");
      if (!hole) continue;
      const w = hole.true[hole.across.indexOf("y")][2];
      const key = Math.abs(w - 0.74) < 0.01 ? "0.74" : Math.abs(w - 0.25) < 0.01 ? "0.25" : Math.abs(w - 1.0) < 0.01 ? "1.00" : null;
      if (!key || [0.2, 0.27, 0.34].indexOf(r.h) < 0) continue;
      const ci = [0.2, 0.27, 0.34].indexOf(r.h);
      const model = hole.model;
      const mw = model ? model[hole.across.indexOf("y")][2] : 0;
      const mtop = model ? model[hole.across.indexOf("z")][1] : null;
      const want = STECKLER[snap];
      const okRoom = Math.abs(room.modelHeight - want.room[ci]) < 1e-6;
      const okW = Math.abs(mw - want[key].width[ci]) < 1e-6;
      const okTop = want[key].top ? mtop != null && Math.abs(mtop - want[key].top[ci]) < 1e-6 : true;
      const pass = okRoom && okW && okTop;
      st.push({ snap, h: r.h, door: key, hole: hole.xb, tests: r.ids, room: +room.modelHeight.toFixed(4), width: +mw.toFixed(4), top: mtop != null ? +mtop.toFixed(4) : null, want: { room: want.room[ci], width: want[key].width[ci], top: want[key].top?.[ci] ?? null }, pass });
    }
  }
  const seen = new Set();
  let stOk = true;
  for (const s of st) {
    const k = `${s.snap} ${s.door} ${s.h} ${JSON.stringify(s.hole)}`;
    if (seen.has(k)) continue;
    seen.add(k);
    stOk &&= s.pass;
    console.log(`    Steckler ${s.snap.padEnd(7)} door ${s.door} m (${s.hole.join(",")}) @${s.h}: room ${s.room} (want ${s.want.room}), width ${s.width} (want ${s.want.width})${s.want.top != null ? `, top ${s.top} (want ${s.want.top})` : ""}  ${s.pass ? "PASS" : "FAIL"}  [tests ${s.tests.join(",")}]`);
  }
  for (const want of ["0.74", "0.25", "1.00"]) for (const snap of ["seal", "nearest"]) for (const h of cells) if (!st.some((s) => s.door === want && s.snap === snap && s.h === h)) (stOk = false), console.log(`    Steckler ${snap} door ${want} @${h}: no test with this door found  FAIL`);
  ok &&= stOk;
  console.log(`    (d) ${ok ? "PASS" : "FAIL"}`);
  out.d = { scenes: res.map((r) => ({ dataset: r.dataset, ids: r.ids, h: r.h, pass: r.pass, rows: r.rows, fails: r.fails })), openings: tally, steckler: st, verdict: ok ? "PASS" : "FAIL" };
  return ok;
}

// ------------------------------------------------------------- (g) FDS's own rule, (h) invariance

const nint = (x) => (x >= 0 ? Math.floor(x + 0.5) : -Math.floor(-x + 0.5)); // Fortran NINT: half away from zero
/** One random scene: boxes and holes in cells, rounded to float32 metres. */
function randomScene(rand, h, n) {
  const f32 = (x) => Math.fround(x * h) / h;
  const boxes = [], holes = [];
  const nb = 1 + Math.floor(rand() * 6);
  for (let q = 0; q < nb; q += 1) {
    const b = [];
    for (let e = 0; e < 3; e += 1) {
      const s = 0.05 + rand() * 2.95, a = 2 + rand() * (n - 7);
      b.push(f32(a), f32(a + s));
    }
    boxes.push(b);
  }
  const nh = Math.floor(rand() * 4);
  for (let q = 0; q < nh; q += 1) {
    const b = boxes[Math.floor(rand() * boxes.length)];
    const through = Math.floor(rand() * 3);
    const hb = [];
    for (let e = 0; e < 3; e += 1) {
      if (e === through) hb.push(f32(b[2 * e] - 0.5), f32(b[2 * e + 1] + 0.5));
      else {
        const s = 0.05 + rand() * 2.95, a = b[2 * e] - 0.5 + rand() * (b[2 * e + 1] - b[2 * e] + 0.5);
        hb.push(f32(a), f32(a + s));
      }
    }
    holes.push(hb);
  }
  return { boxes, holes };
}
/** FDS 6.11.1's rule in integer arithmetic on the boxes (cells): NINT faces, THICKEN's midpoint cell, rejection, holes by NINT ranges. */
function fdsReference(scene, n) {
  const mask = new Uint8Array(n * n * n);
  const holeCells = [];
  for (const hb of scene.holes) {
    const r = [0, 1, 2].map((e) => [nint(hb[2 * e]), nint(hb[2 * e + 1])]);
    if (r.some(([a, b]) => a === b)) continue; // a hole that rounds to no cell cuts nothing
    holeCells.push(r);
  }
  for (const b of scene.boxes) {
    const r = [0, 1, 2].map((e) => [nint(b[2 * e]), nint(b[2 * e + 1])]);
    const thin = [0, 1, 2].filter((e) => r[e][0] === r[e][1]);
    if (thin.length >= 2) continue; // rejected
    for (const e of thin) {
      const i1 = Math.floor((b[2 * e] + b[2 * e + 1]) / 2); // INT of the midpoint
      r[e] = [i1, Math.min(i1 + 1, n)];
    }
    for (let k = r[2][0]; k < r[2][1]; k += 1) {
      for (let j = r[1][0]; j < r[1][1]; j += 1) {
        for (let i = r[0][0]; i < r[0][1]; i += 1) {
          if (holeCells.some((hr) => i >= hr[0][0] && i < hr[0][1] && j >= hr[1][0] && j < hr[1][1] && k >= hr[2][0] && k < hr[2][1])) continue;
          mask[i + n * (j + n * k)] = 1;
        }
      }
    }
  }
  return mask;
}
/** The pieces the item is given: each box less every hole (lib/fds.mjs subtract, as the harness cuts holes). */
const piecesOf = (scene) => scene.boxes.flatMap((b) => scene.holes.reduce((pieces, hb) => pieces.flatMap((p) => L.subtract(p, hb)), [b]));
/** The gaps step 4 closes, from the true pieces: on each line through sample points, cells whose sample lies in a gap under half a cell. */
function gapCells(pieces, n) {
  const mask = new Uint8Array(n * n * n);
  for (let d = 0; d < 3; d += 1) {
    const [e1, e2] = [0, 1, 2].filter((e) => e !== d);
    for (let q = 0; q < n; q += 1) {
      for (let r = 0; r < n; r += 1) {
        const s1 = q + 0.5 - ETA, s2 = r + 0.5 - ETA;
        const iv = pieces.filter((p) => p[2 * e1] < s1 && s1 < p[2 * e1 + 1] && p[2 * e2] < s2 && s2 < p[2 * e2 + 1]).map((p) => [p[2 * d], p[2 * d + 1]]).sort((a, b) => a[0] - b[0]);
        const u = [];
        for (const [a, b] of iv) {
          if (u.length && a <= u[u.length - 1][1]) u[u.length - 1][1] = Math.max(u[u.length - 1][1], b);
          else u.push([a, b]);
        }
        for (let s = 1; s < u.length; s += 1) {
          const b1 = u[s - 1][1], a2 = u[s][0];
          if (!(a2 - b1 < 0.5)) continue;
          for (let p = 0; p < n; p += 1) {
            const sp = p + 0.5 - ETA;
            if (sp > b1 && sp <= a2) {
              const at = [0, 0, 0];
              at[d] = p;
              at[e1] = q;
              at[e2] = r;
              mask[at[0] + n * (at[1] + n * at[2])] = 1;
            }
          }
        }
      }
    }
  }
  return mask;
}
const sceneMeshes = (pieces, h, move = [0, 0, 0]) => pieces.map((p) => boxMesh(p[0] * h + move[0], p[2] * h + move[1], p[4] * h + move[2], p[1] * h + move[0], p[3] * h + move[1], p[5] * h + move[2]));

TASKS.fds = async ({ h, s0, s1, n }) => {
  const out = [];
  for (let s = s0; s < s1; s += 1) {
    const rand = V.rng(990001 + s * 7919 + Math.round(h * 1000));
    const scene = randomScene(rand, h, n);
    const pieces = piecesOf(scene);
    const grid = gridAt([0, 0, 0], [n, n, n], h);
    const M = maskOf(grid, sceneMeshes(pieces, h), "nearest");
    const ref = fdsReference(scene, n);
    // The scene's class: two boxes less than half a cell apart along an axis (overlapping or touching
    // included), or a face within 2 eta of a sample point.
    let close = false;
    const B = scene.boxes;
    for (let a = 0; a < B.length && !close; a += 1) {
      for (let b = a + 1; b < B.length && !close; b += 1) {
        const gap = [0, 1, 2].map((e) => Math.max(B[a][2 * e], B[b][2 * e]) - Math.min(B[a][2 * e + 1], B[b][2 * e + 1]));
        // Apart along e: overlapping in the other two, a gap along e under half a cell.
        for (let e = 0; e < 3; e += 1) if (gap[e] < 0.5 && [0, 1, 2].filter((x) => x !== e).every((x) => gap[x] < 0)) close = true;
        if (gap.every((x) => x <= 0)) close = true;
      }
    }
    const faces = [...scene.boxes, ...scene.holes].flat();
    const nearSample = faces.some((x) => Math.abs(x - (Math.round(x - 0.5 + ETA) + 0.5 - ETA)) < 2 * ETA);
    const exact = !close && !nearSample;
    const want = exact ? ref : ref.map((v, c) => v | 0);
    if (!exact) {
      const gc = gapCells(pieces, n);
      for (let c = 0; c < want.length; c += 1) if (gc[c]) want[c] = 1;
    }
    let extra = 0, missing = 0;
    const cells = [];
    for (let c = 0; c < want.length; c += 1) {
      if (M.solid[c] === want[c]) continue;
      if (M.solid[c]) extra += 1;
      else missing += 1;
      if (cells.length < 6) cells.push({ c, i: c % n, j: Math.floor(c / n) % n, k: Math.floor(c / (n * n)), item: M.solid[c], reference: want[c] });
    }
    // For a scene that differs, what it holds (a description, not a verdict): a piece a hole leaves thinner than
    // its faces' rounding (the reference cuts holes after snapping, the item snaps the pieces); boxes that overlap
    // or touch with one of them thin; a thin box's midpoint within eta under a plane (INT against floor(m + eta)).
    let causes = null;
    if (extra || missing) {
      causes = [];
      const thinDims = (b) => [0, 1, 2].filter((e) => nint(b[2 * e]) === nint(b[2 * e + 1]));
      for (const b of scene.boxes) {
        const pieces = scene.holes.reduce((ps, hb) => ps.flatMap((p) => L.subtract(p, hb)), [b]);
        if (pieces.some((p) => thinDims(p).some((e) => !thinDims(b).includes(e)))) causes.push("hole leaves a thin piece");
        const t = thinDims(b);
        if (t.length === 1) {
          const m = (b[2 * t[0]] + b[2 * t[0] + 1]) / 2;
          if (m - Math.floor(m) >= 1 - ETA) causes.push("thin box's midpoint within eta under a plane");
        }
      }
      for (let a = 0; a < B.length; a += 1) {
        for (let b = a + 1; b < B.length; b += 1) {
          const gap = [0, 1, 2].map((e) => Math.max(B[a][2 * e], B[b][2 * e]) - Math.min(B[a][2 * e + 1], B[b][2 * e + 1]));
          if (gap.every((x) => x <= 0) && (thinDims(B[a]).length || thinDims(B[b]).length)) causes.push("boxes overlap or touch, one thin");
          for (let e = 0; e < 3; e += 1) if (gap[e] > 0 && gap[e] < 0.5 && [0, 1, 2].filter((x) => x !== e).every((x) => gap[x] < 0)) causes.push("boxes under half a cell apart");
        }
      }
      causes = [...new Set(causes)];
    }
    out.push({ s, h, exact, nearSample, close, boxes: scene.boxes.length, holes: scene.holes.length, extra, missing, pass: !extra && !missing, cells, ...(extra || missing ? { scene, causes } : {}) });
  }
  return out;
};

async function checkG(cells, jobs, out) {
  console.log("\n(g) FDS's own rule: 2000 random scenes a cell (1 to 6 boxes of sides 0.05 to 3 cells; 0 to 3 holes through them)");
  let ok = true;
  const res = {};
  for (const h of cells) {
    const parts = [];
    for (let s = 0; s < 2000; s += 100) parts.push({ h, s0: s, s1: s + 100, n: 16 });
    const r = (await pool("fds", parts, jobs)).flat();
    const exact = r.filter((x) => x.exact), other = r.filter((x) => !x.exact);
    const fails = r.filter((x) => !x.pass);
    ok &&= !fails.length;
    const causes = {};
    for (const f of fails) for (const c of f.causes.length ? f.causes : ["none of these"]) causes[c] = (causes[c] || 0) + 1;
    res[h] = { scenes: r.length, exact: exact.length, exactFail: exact.filter((x) => !x.pass).length, other: other.length, otherFail: other.filter((x) => !x.pass).length, causes, fails: fails.slice(0, 30) };
    console.log(`    ${h} m: ${exact.length} scenes of the exact class, ${res[h].exactFail} differ; ${other.length} with boxes under half a cell apart or a face within 2 eta of a sample, ${res[h].otherFail} differ  ${fails.length ? "FAIL" : "PASS"}`);
    if (fails.length) console.log(`      what the differing scenes hold (a scene may hold several): ${JSON.stringify(causes)}`);
    for (const f of fails.slice(0, 8)) console.log(`      scene ${f.s}: ${f.exact ? "exact" : "other"} class, item has ${f.extra} cells more and ${f.missing} fewer; ${JSON.stringify(f.cells.slice(0, 3))} boxes ${JSON.stringify(f.scene.boxes.map((b) => b.map((x) => +x.toFixed(4))))} holes ${JSON.stringify(f.scene.holes.map((b) => b.map((x) => +x.toFixed(4))))}`);
  }
  out.g = { ...res, verdict: ok ? "PASS" : "FAIL" };
  return ok;
}

TASKS.invariance = async ({ h, s0, s1, n }) => {
  const out = [];
  const shiftMask = (mask, grid, d, k) => {
    const t = new Uint8Array(mask.length);
    for (let c = 0; c < mask.length; c += 1) {
      if (!mask[c]) continue;
      const at = [c % grid.nx, Math.floor(c / grid.nx) % grid.ny, Math.floor(c / (grid.nx * grid.ny))];
      at[d] += k;
      if (at[d] < [grid.nx, grid.ny, grid.nz][d]) t[at[0] + grid.nx * (at[1] + grid.ny * at[2])] = 1;
    }
    return t;
  };
  for (let s = s0; s < s1; s += 1) {
    const rand = V.rng(55001 + s * 104729 + Math.round(h * 1000));
    let meshes, label;
    if (s % 4 === 3) {
      // An oblique scene: two of (b)'s rooms' boxes and a slab, turned and tilted.
      // Three boxes 2 to 4 cells across, turned and tilted about the grid's cell 8, inside cells 3 to 13.
      const a = rand() * Math.PI, b = rand() * 0.8, c = 8 * h, ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
      const map = (x, y, z) => {
        const x1 = c + ca * (x - c) - sa * (z - c), z1 = c + sa * (x - c) + ca * (z - c);
        return [x1, c + cb * (y - c) - sb * (z1 - c), c + sb * (y - c) + cb * (z1 - c)];
      };
      const u = (lo, hi) => (lo + rand() * (hi - lo)) * h;
      meshes = [boxMesh(u(6, 7), u(6, 7), u(6, 7), u(9, 10), u(9, 10), u(7.1, 7.9), map), boxMesh(u(6, 7), u(6, 7), u(8, 9), u(7.1, 7.6), u(9, 10), u(9, 10), map), boxMesh(u(6, 7), u(9.5, 10), u(6, 7), u(9, 10), u(10.1, 10.6), u(9, 10), map)];
      label = "oblique";
    } else {
      const scene = randomScene(rand, h, n - 3);
      meshes = sceneMeshes(piecesOf(scene), h);
      const faces = [...scene.boxes, ...scene.holes].flat();
      if (faces.some((x) => Math.abs(x - (Math.round(x - 0.5 + ETA) + 0.5 - ETA)) < 1e-4)) {
        out.push({ s, skipped: true });
        continue;
      }
      label = "boxes";
    }
    const grid = gridAt([0, 0, 0], [n, n, n], h);
    const base = maskOf(grid, meshes, "nearest").solid;
    let orderFail = 0, moveFail = 0;
    for (let o = 0; o < 5; o += 1) {
      const perm = meshes.map((m, q) => [rand(), q]).sort((a, b) => a[0] - b[0]).map(([, q]) => meshes[q]);
      if (!bytesEqual(maskOf(grid, perm, "nearest").solid, base)) orderFail += 1;
    }
    for (let d = 0; d < 3; d += 1) {
      for (const k of [1, 2, 3]) {
        const move = [0, 0, 0];
        move[d] = k * h;
        const moved = meshes.map((m) => ({ ...m, positions: Float32Array.from(m.positions, (v, q) => v + move[q % 3]) }));
        if (!bytesEqual(maskOf(grid, moved, "nearest").solid, shiftMask(base, grid, d, k))) moveFail += 1;
      }
    }
    out.push({ s, label, orderFail, moveFail });
  }
  return out;
};

async function checkH(cells, jobs, out) {
  console.log("\n(h) invariance: 400 scenes a cell (300 of (g)'s kind, 100 oblique), 5 mesh orders, translations of 1 to 3 cells along each axis");
  let ok = true;
  const res = {};
  for (const h of cells) {
    const parts = [];
    for (let s = 0; s < 400; s += 50) parts.push({ h, s0: s, s1: s + 50, n: 19 });
    const r = (await pool("invariance", parts, jobs)).flat();
    const run = r.filter((x) => !x.skipped);
    const fails = run.filter((x) => x.orderFail || x.moveFail);
    ok &&= !fails.length;
    res[h] = { scenes: run.length, skipped: r.length - run.length, orderFails: run.filter((x) => x.orderFail).length, moveFails: run.filter((x) => x.moveFail).length, fails: fails.slice(0, 20) };
    console.log(`    ${h} m: ${run.length} scenes (${r.length - run.length} left out: a face within 1e-4 cell of a sample), order differs in ${res[h].orderFails}, translation in ${res[h].moveFails}  ${fails.length ? "FAIL" : "PASS"}`);
    for (const f of fails.slice(0, 5)) console.log(`      ${JSON.stringify(f)}`);
  }
  out.h = { ...res, verdict: ok ? "PASS" : "FAIL" };
  return ok;
}

// ------------------------------------------------------------- (a) off is off

/** The build before: its core and lib/fds.mjs from git at `rev`, in a temporary folder with the repository's layout. */
function buildBefore(rev) {
  const dir = mkdtempSync(path.join(os.tmpdir(), "snap-before-"));
  const core = path.join(dir, "topologicpy-web-frontend", "src", "core");
  mkdirSync(core, { recursive: true });
  const files = execFileSync("git", ["ls-tree", "--name-only", rev, "topologicpy-web-frontend/src/core/"], { cwd: ROOT, encoding: "utf8" }).split("\n").map((p) => p.split("/").pop()).filter((f) => f.endsWith(".js"));
  for (const f of files) writeFileSync(path.join(core, f), execFileSync("git", ["show", `${rev}:topologicpy-web-frontend/src/core/${f}`], { cwd: ROOT, maxBuffer: 1 << 28 }));
  const lib = path.join(dir, "tools", "calibration", "lib");
  mkdirSync(lib, { recursive: true });
  writeFileSync(path.join(lib, "fds.mjs"), execFileSync("git", ["show", `${rev}:tools/calibration/lib/fds.mjs`], { cwd: ROOT, maxBuffer: 1 << 28 }));
  writeFileSync(path.join(dir, "package.json"), JSON.stringify({ type: "module" }));
  return { dir, core, fds: path.join(lib, "fds.mjs") };
}
function beforeRev(flag) {
  if (flag) return flag;
  const first = execFileSync("git", ["log", "--reverse", "--format=%H", "-S", "snapNearest", "--", "topologicpy-web-frontend/src/core/voxelize.js"], { cwd: ROOT, encoding: "utf8" }).split("\n").filter(Boolean)[0];
  return first ? `${first}^` : "HEAD";
}

TASKS.seriesOff = async ({ scene, h, beforeDir }) => {
  const OLD = await import(pathToFileURL(path.join(beforeDir, "tools/calibration/lib/fds.mjs")).href);
  const OV = await import(pathToFileURL(path.join(beforeDir, "topologicpy-web-frontend/src/core/voxelize.js")).href);
  const geo = { ...scene.geometry, fire: [] };
  const a = OLD.gridFor(geo, h, OV), b = L.gridFor(geo, h, V, { snap: "seal" }), c = L.gridFor(geo, h);
  return { dataset: scene.dataset, ids: scene.ids, h, equal: bytesEqual(a.solid, b.solid) && bytesEqual(a.fraction, b.fraction) && bytesEqual(a.solid, c.solid) && bytesEqual(a.fraction, c.fraction), cells: a.grid.cells };
};

TASKS.buildingOff = async ({ name, beforeDir }) => {
  const B = await building(name);
  const ROLD = await import(pathToFileURL(path.join(beforeDir, "topologicpy-web-frontend/src/core/flamescapesRun.js")).href);
  const res = [];
  for (const policy of ["standard", 0.27]) for (const doors of ["closed", "open"]) {
    const a = await buildingScene(B, doors, policy, null, ROLD);
    const b = await buildingScene(B, doors, policy, "seal");
    const c = await buildingScene(B, doors, policy, null);
    res.push({ name, policy, doors, grid: [a.grid.nx, a.grid.ny, a.grid.nz], clipped: a.clipped, equal: bytesEqual(a.solid, b.solid) && bytesEqual(a.fraction, b.fraction) && bytesEqual(a.solid, c.solid) && bytesEqual(a.fraction, c.fraction) });
  }
  return res;
};

async function checkA(cells, jobs, out, rev) {
  console.log(`\n(a) off is off: "seal" against the build before (${rev})`);
  const before = buildBefore(rev);
  let ok = true;
  try {
    const list = [];
    for (const s of uniqueScenes()) for (const h of cells) list.push({ scene: s, h, beforeDir: before.dir });
    const r = await pool("seriesOff", list, jobs);
    const bad = r.filter((x) => !x.equal);
    ok &&= !bad.length;
    const tests = r.reduce((a, x) => a + x.ids.length, 0);
    console.log(`    the eight series: ${r.length} scenes (${tests} test-cell pairs, identical geometries built once), masks and fractions byte-equal in ${r.length - bad.length}  ${bad.length ? "FAIL" : "PASS"}`);
    for (const b of bad) console.log(`      differs: ${b.dataset} ${b.ids.join(",")} @${b.h}`);
    // The GPU parity check's scenes (tools/flamescapes-gpu-check.mjs 132 to 175 and 406): its room, door open and
    // shut, through gridFor, volumeFractions and occupancy as it builds them, and through buildScene. The GPU takes
    // the CPU's mask and fractions, so equal scenes give the GPU phases the same input.
    const ROLD = await import(pathToFileURL(path.join(before.core, "flamescapesRun.js")).href);
    const VOLD = await import(pathToFileURL(path.join(before.core, "voxelize.js")).href);
    const R = await RUN();
    const { contentsFuel, ignitionFuel, item } = (await FC()).fuelsFor("A");
    const { W, D, H } = ROOM, t = 0.2, S = V.MATERIAL.STONE;
    const gm = [boxMesh(-t, -t, -t, W + t, 0, D + t, null, S), boxMesh(-t, H, -t, W + t, H + t, D + t, null, S), boxMesh(-t, 0, -t, W + t, H, 0, null, S), boxMesh(-t, 0, D, W + t, H, D + t, null, S), boxMesh(-t, 0, 0, 0, H, D, null, S), boxMesh(W, 0, 0, W + t, H, 1.5, null, S), boxMesh(W, 0, 2.4, W + t, H, D, null, S), boxMesh(W, 2.0, 1.5, W + t, H, 2.4, null, S)];
    let roomOk = true, roomScenes = 0;
    for (const ms of [gm, [...gm, boxMesh(W, 0, 1.5, W + 0.2, 2.0, 2.4, null, S)]]) {
      for (const [cell, maxCells] of [[0.1, 1e7], [0.2, 1e6], [0.25, 1e6], [0.3, 30000], [0.4, 1e6]]) {
        const grid = V.gridFor(ms, { upAxis: "y", cell, margin: 3, headroom: 3, maxCells });
        const fa = VOLD.volumeFractions(grid, ms, { rays: VOLD.raysFor(grid) }), fb = V.volumeFractions(grid, ms, { rays: V.raysFor(grid) });
        roomOk &&= bytesEqual(fa, fb) && bytesEqual(VOLD.occupancy(grid, fa), V.occupancy(grid, fb)) && bytesEqual(Int32Array.from(VOLD.interiorCells(grid, fa, { ceiling: 5, layers: 2 })), Int32Array.from(V.interiorCells(grid, fb, { ceiling: 5, layers: 2 })));
        roomScenes += 1;
      }
    }
    const geoApp = { floors: [gm[0]], roofs: [gm[1]], walls: gm.slice(2) };
    for (const maxCells of [30000, 400000]) {
      const a = ROLD.buildScene(geoApp, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells, contentsFuel, ignitionFuel });
      const b = R.buildScene(geoApp, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells, contentsFuel, ignitionFuel, snap: "seal" });
      roomOk &&= bytesEqual(a.solid, b.solid) && bytesEqual(a.fraction, b.fraction);
      roomScenes += 1;
    }
    ok &&= roomOk;
    console.log(`    the GPU parity check's room: ${roomScenes} scenes (door open and shut, five cells, and buildScene at 30 000 and 400 000 cells): ${roomOk ? "byte-equal  PASS" : "differs  FAIL"}`);
    const bl = ["duplex", "office", "clinic", "vienna"].map((name) => ({ name, beforeDir: before.dir }));
    const rb = (await pool("buildingOff", bl, Math.min(jobs, 4))).flat();
    for (const x of rb) {
      ok &&= x.equal;
      console.log(`    ${x.name.padEnd(7)} ${String(x.policy).padEnd(8)} doors ${x.doors.padEnd(6)} grid ${x.grid.join("x")}${x.clipped ? " (clipped)" : ""}: ${x.equal ? "byte-equal  PASS" : "differs  FAIL"}`);
    }
    out.a = { series: r.map((x) => ({ dataset: x.dataset, ids: x.ids, h: x.h, equal: x.equal })), room: roomOk, buildings: rb, verdict: ok ? "PASS" : "FAIL" };
  } finally {
    rmSync(before.dir, { recursive: true, force: true });
  }
  return ok;
}

// ------------------------------------------------------------- (f) speed

TASKS.timing = async ({ label, name, policy, scene, h }) => {
  // The meshes and grid exactly as the scene builds them, then volumeFractions and the mask timed.
  let grid, meshes;
  if (name) {
    const B = await building(name);
    ({ grid, meshes } = await appMeshes(B, policy));
  } else {
    const geo = { ...scene.geometry, fire: [] };
    const G = L.gridFor(geo, h);
    grid = G.grid;
    meshes = L.solidBoxes(geo, h).boxes.map((b) => boxMesh(b[0], b[4], b[2], b[1], b[5], b[3], null, V.MATERIAL.STONE));
    // lib/fds.mjs meshOf winds its faces otherwise; the mask does not depend on winding (checked below).
    const f = V.volumeFractions(grid, meshes, { rays: V.raysFor(grid) });
    if (!bytesEqual(V.occupancy(grid, f), G.solid)) throw new Error(`${label}: the timed meshes differ from gridFor's`);
  }
  const T = { seal: [], nearest: [] };
  const open = {};
  for (let r = 0; r < 5; r += 1) {
    for (const snap of r % 2 ? ["nearest", "seal"] : ["seal", "nearest"]) {
      const t0 = performance.now();
      const fraction = V.volumeFractions(grid, meshes, { rays: V.raysFor(grid) });
      const solid = V.occupancy(grid, fraction, { snap, meshes });
      T[snap].push(performance.now() - t0);
      open[snap] = grid.cells - count(solid);
    }
  }
  return { label, cells: grid.cells, seal: T.seal, nearest: T.nearest, ratio: median(T.nearest) / median(T.seal), openOff: open.seal, openOn: open.nearest };
};

/** buildScene's meshes and grid (flamescapesRun.js 125 to 157), for timing the mask alone; checked against buildScene's own mask. */
async function appMeshes(B, policy) {
  const R = await RUN();
  const geometry = B.geometry.closed;
  const tag = (list) => (list || []).map((m) => ({ positions: m.positions, indices: m.indices, material: V.MATERIAL.STONE }));
  let meshes = [...tag(geometry.walls), ...tag(geometry.floors), ...tag(geometry.roofs), ...tag(geometry.ceilings), ...tag(geometry.stairs), ...tag(geometry.obstacles), ...tag(geometry.doors)];
  const maxCells = policy === "standard" ? 30000 : 1e9, minCell = policy === "standard" ? 0.2 : policy, maxCell = policy === "standard" ? 0.35 : policy;
  let grid = V.gridFor(meshes, { upAxis: "y", cell: minCell, margin: 2, headroom: 2, maxCells });
  if (grid.h > maxCell && B.fire && policy === "standard") {
    const storeyHeight = 3, height = storeyHeight * 2.5;
    const side = Math.max(8, Math.sqrt((maxCells * maxCell ** 3) / height) - 4 * maxCell);
    const f = V.toLocal({ axes: grid.axes }, ...B.fire);
    const box = { lo: [f[0] - side / 2, f[1] - storeyHeight * 0.5, f[2] - side / 2], hi: [f[0] + side / 2, f[1] + storeyHeight * 2, f[2] + side / 2] };
    meshes = meshes.map((m) => {
      const P = m.positions, ix = m.indices, kept = [];
      for (let t = 0; t < ix.length; t += 3) {
        let over = true;
        for (let d = 0; d < 3 && over; d += 1) {
          const a = P[ix[t] * 3 + grid.axes[d]], b = P[ix[t + 1] * 3 + grid.axes[d]], c = P[ix[t + 2] * 3 + grid.axes[d]];
          if (Math.max(a, b, c) < box.lo[d] || Math.min(a, b, c) > box.hi[d]) over = false;
        }
        if (over) kept.push(ix[t], ix[t + 1], ix[t + 2]);
      }
      return { ...m, indices: Uint32Array.from(kept) };
    }).filter((m) => m.indices.length);
    grid = V.gridFor(meshes, { upAxis: "y", cell: minCell, margin: 2, headroom: 2, maxCells, bounds: box });
  }
  // The same grid and mask as the app's scene, or the timing would not be the app's.
  const scene = await buildingScene(B, "closed", policy, "seal", R);
  const f = V.volumeFractions(grid, meshes, { rays: V.raysFor(grid) });
  if (grid.cells !== scene.grid.cells || !bytesEqual(V.occupancy(grid, f), scene.solid)) throw new Error(`${B.name} ${policy}: the timed meshes differ from buildScene's`);
  return { grid, meshes };
}

async function checkF(jobs, out) {
  console.log("\n(f) mask-build time (volumeFractions and the mask), median of 5 builds each, alternating, one process at a time");
  const list = [];
  for (const name of ["duplex", "office", "clinic", "vienna"]) for (const policy of ["standard", 0.27]) list.push({ label: `${name} ${policy}`, name, policy });
  const seen = new Set();
  for (const s of uniqueScenes()) {
    if (seen.has(s.dataset)) continue;
    seen.add(s.dataset);
    list.push({ label: `${s.dataset} ${s.ids[0]} @0.2`, scene: s, h: 0.2 });
  }
  const load = os.loadavg();
  const res = await pool("timing", list, 1);
  let ok = true;
  for (const r of res) {
    const pass = r.ratio <= 1.25;
    ok &&= pass;
    console.log(`    ${r.label.padEnd(22)} ${String(r.cells).padStart(8)} cells: seal ${fmt(median(r.seal), 0)} ms (${r.seal.map((x) => x.toFixed(0)).join(",")}), nearest ${fmt(median(r.nearest), 0)} ms (${r.nearest.map((x) => x.toFixed(0)).join(",")}), ratio ${fmt(r.ratio, 3)}; open cells off ${r.openOff}, on ${r.openOn}  ${pass ? "PASS" : "FAIL"}${r.ratio > 1.15 && r.ratio <= 1.25 ? " (marginal)" : ""}`);
  }
  out.f = { runs: res, load, verdict: ok ? "PASS" : "FAIL" };
  return ok;
}

// ------------------------------------------------------------- (i) material

async function checkI(cells, jobs, out) {
  console.log("\n(i) material");
  let ok = true;
  // Plates 0.01, 0.02 and 0.04 m thick, axis-aligned, inside one cell along their normal and, upright, between the
  // sub-rays (where step 8 fills them); every solid cell they make within 2 % of t / h.
  const rows = [];
  for (const h of cells) {
    const n = 10, grid = gridAt([0, 0, 0], [n, n, n], h);
    const S = V.raysFor(grid);
    for (const t of [0.01, 0.02, 0.04]) {
      for (const normal of [0, 1, 2]) {
        for (const at of [0.17, 0.43, 0.71]) {
          // Inside cell 4 along the normal; an upright plate between two sub-ray columns (they lie at (s + 0.5137)/S).
          let lo = (4 + at) * h - t / 2;
          if (normal !== 1) {
            const s = Math.floor(at * S - 0.5137);
            const gapLo = (4 + (s + 0.5137) / S) * h, gapHi = (4 + (s + 1.5137) / S) * h;
            if (gapHi - gapLo <= t) continue;
            lo = (gapLo + gapHi) / 2 - t / 2;
          }
          const b = [-h, -h, -h, (n + 1) * h, (n + 1) * h, (n + 1) * h];
          b[normal] = lo;
          b[normal + 3] = lo + t;
          const M = maskOf(grid, [boxMesh(b[0], b[1], b[2], b[3], b[4], b[5])], "nearest");
          let worst = 0, cellsN = 0;
          for (let c = 0; c < grid.cells; c += 1) {
            if (!M.solid[c]) continue;
            cellsN += 1;
            worst = Math.max(worst, Math.abs(V.solidFraction(M.fraction, c) - t / h) / (t / h));
          }
          const pass = worst <= 0.02;
          ok &&= pass;
          rows.push({ h, t, normal: "xyz"[normal], at, cells: cellsN, filled: M.stats.filled, worst, pass });
        }
      }
    }
  }
  for (const r of rows) console.log(`    plate ${r.t} m normal ${r.normal} at ${r.at} of cell 4 @${r.h}: ${r.cells} solid cells, ${r.filled} filled by step 8, worst |f - t/h| / (t/h) ${fmt(r.worst, 4)}  ${r.pass ? "PASS" : "FAIL"}`);
  // Reported, not judged: every 0.02 cell across a cell, the fraction of the plate's solid cells.
  const sweep = [];
  for (const h of cells) {
    const n = 10, grid = gridAt([0, 0, 0], [n, n, n], h);
    for (const t of [0.01, 0.02, 0.04]) {
      for (const normal of [0, 1]) {
        const f = [];
        for (let k = 0; k < 50; k += 1) {
          const lo = (4 + k / 50) * h;
          const b = [-h, -h, -h, (n + 1) * h, (n + 1) * h, (n + 1) * h];
          b[normal] = lo;
          b[normal + 3] = lo + t;
          const M = maskOf(grid, [boxMesh(b[0], b[1], b[2], b[3], b[4], b[5])], "nearest");
          const c = M.solid.findIndex((x) => x);
          f.push(V.solidFraction(M.fraction, c) / (t / h));
        }
        sweep.push({ h, t, normal: "xyz"[normal], min: Math.min(...f), max: Math.max(...f), mean: mean(f) });
      }
    }
  }
  for (const s of sweep) console.log(`    reported: plate ${s.t} m normal ${s.normal} @${s.h}, 50 positions across a cell: fraction / (t/h) from ${fmt(s.min, 3)} to ${fmt(s.max, 3)}, mean ${fmt(s.mean, 3)}`);
  // Every solid cell holds a fraction, in every scene of (a) to (d) built with the item on.
  const zero = out.zeroSolid ?? null;
  console.log(`    solid cells with no fraction in the item's scenes of (b): ${zero ?? "(b) not run"}`);
  if (zero) ok = false;
  // Per scene (reported): the series on the three cells and the buildings, filled cells, sum of inertC off and on, odd lines.
  const per = [];
  for (const s of uniqueScenes()) {
    for (const h of cells) {
      const geo = { ...s.geometry, fire: [] };
      const off = L.gridFor(geo, h), on = L.gridFor(geo, h, V, { snap: "nearest" });
      const meshes = L.solidBoxes(geo, h).boxes.map((b) => boxMesh(b[0], b[4], b[2], b[1], b[5], b[3]));
      const stats = V.snapNearest(on.grid, meshes, V.volumeFractions(on.grid, meshes, { rays: V.raysFor(on.grid) })).stats;
      const z = zeroSolid(on.grid, on.fraction, on.solid);
      if (z) ok = false;
      per.push({ scene: `${s.dataset} ${s.ids[0]}${s.ids.length > 1 ? ` (+${s.ids.length - 1})` : ""}`, h, filled: stats.filled, zeroSolid: z, inertOff: await inertC(off.grid, off.fraction, off.solid), inertOn: await inertC(on.grid, on.fraction, on.solid), odd: stats.odd });
    }
  }
  for (const p of per) console.log(`    ${p.scene.padEnd(22)} @${p.h}: filled ${p.filled}, solid cells with no fraction ${p.zeroSolid}, sum inertC off ${(p.inertOff / 1e6).toFixed(3)} MJ/K, on ${(p.inertOn / 1e6).toFixed(3)} MJ/K (${fmt((100 * (p.inertOn - p.inertOff)) / p.inertOff, 2)} %), odd lines ${p.odd.join("/")}`);
  console.log(`    (i) ${ok ? "PASS" : "FAIL"}`);
  out.i = { plates: rows, sweep, series: per, zeroSolidB: zero, verdict: ok ? "PASS" : "FAIL" };
  return ok;
}

// ------------------------------------------------------------- 13.22

/** The first pocket of a list of tree cells, found here: a cell with no open horizontal neighbour (off the grid is not open). */
function firstPocket(G, i, k, list) {
  const { grid, solid, at } = G;
  const open = (ii, j, kk) => ii >= 0 && kk >= 0 && ii < grid.nx && kk < grid.nz && !solid[at(ii, j, kk)];
  for (let q = 0; q < list.length; q += 1) {
    const j = list[q].j;
    let nOpen = 0;
    for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) if (open(i + a, j, k + b)) nOpen += 1;
    if (!nOpen) return q;
  }
  return -1;
}

TASKS.pocketsA = async ({ scene, h, beforeDir }) => {
  const OLD = await import(pathToFileURL(path.join(beforeDir, "tools/calibration/lib/fds.mjs")).href);
  const out = [];
  for (const snap of ["seal", "nearest"]) {
    const G = L.gridFor({ ...scene.geometry, fire: [] }, h, V, { snap });
    for (const tr of scene.trees) {
      const zTop = (tr.z0 ?? 0) + tr.H;
      const old = OLD.treeCells(G, tr.x, tr.y, zTop, tr.z0);
      const now = L.treeCells(G, tr.x, tr.y, zTop, tr.z0);
      const q = firstPocket(G, old.i, old.k, old.cells);
      const want = q < 0 ? old.cells : old.cells.slice(0, q);
      const same = now.cells.length === want.length && now.cells.every((c, n) => c.c === want[n].c && c.j === want[n].j && c.z === want[n].z) && now.dropped.length === old.cells.length - want.length;
      out.push({ dataset: scene.dataset, ids: scene.ids, h, snap, tree: tr.id, cells: old.cells.length, pocketAt: q, dropped: now.dropped.map((d) => ({ z: +d.z.toFixed(3), j: d.j, pocket: d.pocket })), midTree: now.midTree, same, ceiling: L.column(G, tr.x, tr.y, tr.z0).top });
    }
  }
  return out;
};

async function checkPA(cells, jobs, out, rev, list = false) {
  const before = buildBefore(rev);
  try {
    const tasks = [];
    for (const s of uniqueScenes()) if (s.trees.length) for (const h of cells) tasks.push({ scene: s, h, beforeDir: before.dir });
    const r = (await pool("pocketsA", tasks, jobs)).flat();
    if (list) {
      console.log("\nTests whose trees hold a pocket under the present rule (\"seal\"), per cell (decision 11), from the masks alone:");
      for (const h of cells) {
        const hit = r.filter((x) => x.snap === "seal" && x.h === h && x.pocketAt >= 0);
        const tests = [...new Set(hit.flatMap((x) => x.ids.map((id) => `${x.dataset}/${id}`)))].sort();
        console.log(`  ${h} m: ${tests.length} tests: ${tests.join(", ") || "none"}`);
        for (const x of hit) console.log(`      ${x.dataset} ${x.ids.join(",")} tree ${x.tree}: pocket at z ${x.dropped.find((d) => d.pocket)?.z} m (j ${x.dropped.find((d) => d.pocket)?.j}), ${x.dropped.length} cells dropped${x.midTree ? ", mid-tree" : ""}; the column's snapped ceiling ${fmt(x.ceiling, 3)} m`);
      }
      out.list = Object.fromEntries(cells.map((h) => [h, [...new Set(r.filter((x) => x.snap === "seal" && x.h === h && x.pocketAt >= 0).flatMap((x) => x.ids.map((id) => `${x.dataset}/${id}`)))].sort()]));
      return true;
    }
    console.log("\n13.22 (a) no pocket, no change: every tree of the eight series, the three cells, 13.21 off and on");
    const bad = r.filter((x) => !x.same);
    const withPocket = r.filter((x) => x.pocketAt >= 0);
    console.log(`    ${r.length} tree lists (${r.reduce((a, x) => a + x.ids.length, 0)} with identical scenes counted per test), ${withPocket.length} hold a pocket; the new list equals the old one up to its first pocket in ${r.length - bad.length}  ${bad.length ? "FAIL" : "PASS"}`);
    for (const b of bad.slice(0, 10)) console.log(`      differs: ${JSON.stringify(b)}`);
    out.pa = { trees: r.length, withPocket: withPocket.length, differ: bad, verdict: bad.length ? "FAIL" : "PASS" };
    // (c) reported: every pocket on every tree, off and on.
    console.log("\n13.22 (c) every pocket on every tree, 13.21 off and on (reported, not judged)");
    for (const snap of ["seal", "nearest"]) {
      for (const h of cells) {
        const hit = withPocket.filter((x) => x.snap === snap && x.h === h);
        console.log(`    ${snap.padEnd(7)} @${h}: ${hit.length} trees in ${new Set(hit.map((x) => x.dataset + x.ids.join())).size} scenes (${hit.reduce((a, x) => a + x.ids.length, 0)} test trees)${hit.length ? ": " + hit.map((x) => `${x.dataset} ${x.ids.length > 3 ? `${x.ids.slice(0, 3).join(",")}...(${x.ids.length})` : x.ids.join(",")} ${x.tree} z ${x.dropped.find((d) => d.pocket)?.z}${x.midTree ? " mid" : ""}`).join("; ") : ""}`);
      }
    }
    out.pc = { pockets: withPocket.map((x) => ({ dataset: x.dataset, ids: x.ids, h: x.h, snap: x.snap, tree: x.tree, dropped: x.dropped, midTree: x.midTree })) };
    return !bad.length;
  } finally {
    rmSync(before.dir, { recursive: true, force: true });
  }
}

/** 13.22 (b): the constructed cases on the three cells, 13.21 off; and (c)'s room with it on. */
function checkPB(cells, out) {
  console.log("\n13.22 (b) constructed cases (13.21 off), and (c)'s room with 13.21 on");
  let ok = true;
  const rows = [];
  const say = (name, h, pass, detail) => {
    ok &&= pass;
    rows.push({ name, h, pass, detail });
    console.log(`    ${name.padEnd(46)} @${h}: ${detail}  ${pass ? "PASS" : "FAIL"}`);
  };
  for (const h of cells) {
    const N = Math.round(3 / h), P = Math.round(2.4 / h);
    // A box room, walls on cell planes, the ceiling entering its top row by 0.3 of a cell.
    const roomGeo = { meshes: [[0, N * h, 0, N * h, 0, (P - 0.3) * h]], obsts: [], holes: [], open: [] };
    const zTop = P * h + 1e-6;
    for (const snap of ["seal", "nearest"]) {
      const G = L.gridFor(roomGeo, h, V, { snap });
      const corner = L.treeCells(G, h / 2, h / 2, zTop), centre = L.treeCells(G, (N * h) / 2 + 1e-3, (N * h) / 2 + 1e-3, zTop);
      const top = Math.floor(((P - 0.3) * h - G.grid.origin[1]) / h);
      if (snap === "seal") {
        say("room: tree in a corner column", h, corner.dropped.length === 1 && corner.dropped[0].pocket && corner.dropped[0].j === top && corner.cells.length === top - 1 && !corner.midTree, `kept ${corner.cells.length}, dropped ${JSON.stringify(corner.dropped.map((d) => [d.j, d.pocket]))} (the corner cell is row ${top})`);
        say("room: tree at the centre", h, centre.dropped.length === 0, `kept ${centre.cells.length}, dropped ${centre.dropped.length}`);
      } else {
        say("(c) room, 13.21 on: corner tree", h, corner.dropped.length === 0, `kept ${corner.cells.length}, dropped ${corner.dropped.length}; the top row open to the corners`);
      }
    }
    // A flat ceiling (on a cell plane) with a recess one cell square and deep; and one two cells by one.
    const ic = Math.floor(N / 2);
    for (const [label, wide] of [["recess one cell square", 1], ["recess two cells by one", 2]]) {
      const geo = { meshes: [[0, N * h, 0, N * h, 0, P * h], [ic * h, (ic + wide) * h, ic * h, (ic + 1) * h, P * h, (P + 1) * h]], obsts: [], holes: [], open: [] };
      const G = L.gridFor(geo, h);
      const t = L.treeCells(G, (ic + 0.5) * h, (ic + 0.5) * h, (P + 1) * h + 1e-6);
      const recessJ = Math.floor((P * h + h / 2 - G.grid.origin[1]) / h);
      if (wide === 1) say(`ceiling ${label}: tree under it`, h, t.dropped.length === 1 && t.dropped[0].j === recessJ && t.dropped[0].pocket, `dropped ${JSON.stringify(t.dropped.map((d) => [d.j, d.pocket]))} (the recess is row ${recessJ})`);
      else say(`ceiling ${label}: tree under it`, h, t.dropped.length === 0, `dropped ${t.dropped.length}`);
    }
    // A doorway one cell wide in a wall one cell thick across the room.
    {
      const geo = { meshes: [[0, N * h, 0, N * h, 0, P * h]], obsts: [{ xb: [ic * h, (ic + 1) * h, 0, N * h, 0, P * h] }], holes: [[ic * h - 0.01, (ic + 1) * h + 0.01, ic * h, (ic + 1) * h, 0, Math.round(2 / h) * h]], open: [] };
      const G = L.gridFor(geo, h);
      const t = L.treeCells(G, (ic + 0.5) * h, (ic + 0.5) * h, P * h);
      say("doorway one cell wide: tree in it", h, t.dropped.length === 0 && t.cells.length === Math.round(2 / h), `kept ${t.cells.length}, dropped ${t.dropped.length}`);
    }
    // A bracket two cells tall in the room.
    {
      const jb = 4;
      const geo = { meshes: [[0, N * h, 0, N * h, 0, P * h]], obsts: [{ xb: [ic * h, (ic + 1) * h, ic * h, (ic + 1) * h, jb * h, (jb + 2) * h] }], holes: [], open: [] };
      const G = L.gridFor(geo, h);
      const t = L.treeCells(G, (ic + 0.5) * h, (ic + 0.5) * h, P * h);
      say("bracket two cells tall: tree through it", h, t.dropped.length === 0 && t.cells.length === P - 2, `kept ${t.cells.length} of ${P} (two skipped), dropped ${t.dropped.length}`);
    }
  }
  out.pb = { rows, verdict: ok ? "PASS" : "FAIL" };
  return ok;
}

// ------------------------------------------------------------- the unit suite's scenes (a)

/**
 * As an --import hook (node --import "<this file>?unit-hook=<log dir>,<old voxelize.js>" --test ...):
 * voxelize.js is replaced, for every module that imports it, by a wrapper whose volumeFractions and
 * occupancy (with the default rule) also run the old voxeliser's on the same inputs and log whether the
 * bytes agree. One log file a process.
 */
async function unitHook(spec) {
  const [logDir, oldFile] = spec.split(",");
  const { register } = await import("node:module");
  const target = pathToFileURL(path.join(CORE, "voxelize.js")).href;
  const wrapper = path.join(logDir, "voxelize-wrapper.mjs");
  mkdirSync(logDir, { recursive: true });
  writeFileSync(wrapper, `import * as NEW from ${JSON.stringify(target + "?real")};
import * as OLD from ${JSON.stringify(pathToFileURL(oldFile).href)};
import { writeFileSync } from "node:fs";
export * from ${JSON.stringify(target + "?real")};
const log = { file: process.argv[1] || "", fractions: 0, fractionsDiffer: 0, masks: 0, masksDiffer: 0, fractionTouched: 0 };
const eq = (a, b) => a.length === b.length && Buffer.from(a.buffer, a.byteOffset, a.byteLength).equals(Buffer.from(b.buffer, b.byteOffset, b.byteLength));
process.on("exit", () => writeFileSync(${JSON.stringify(logDir)} + "/" + process.pid + ".json", JSON.stringify(log)));
export function volumeFractions(grid, meshes, opts) {
  const a = NEW.volumeFractions(grid, meshes, opts);
  log.fractions += 1;
  if (!eq(a, OLD.volumeFractions(grid, meshes, opts))) log.fractionsDiffer += 1;
  return a;
}
export function occupancy(grid, fraction, opts) {
  const before = fraction.slice();
  const a = NEW.occupancy(grid, fraction, opts);
  if (opts && opts.snap === "nearest") return a;
  log.masks += 1;
  if (!eq(a, OLD.occupancy(grid, before))) log.masksDiffer += 1;
  if (!eq(fraction, before)) log.fractionTouched += 1;
  return a;
}
`);
  register(
    "data:text/javascript," +
      encodeURIComponent(`const T = ${JSON.stringify(target)}, W = ${JSON.stringify(pathToFileURL(wrapper).href)};
export async function resolve(spec, ctx, next) {
  const r = await next(spec, ctx);
  if (r.url === T && !(ctx.parentURL || "").startsWith(W)) return { ...r, url: W };
  return r;
}`),
  );
}
/**
 * As an --import hook (node --import "<this file>?unit-nearest=<log dir>" --test ...), reported beside (e): every
 * occupancy call of the suite takes the item's rule, with the meshes of the volumeFractions call that made its
 * fractions (the default flipped everywhere a mask is built, not only in buildScene). Not a check of the plan.
 */
async function unitNearest(logDir) {
  const { register } = await import("node:module");
  const target = pathToFileURL(path.join(CORE, "voxelize.js")).href;
  const wrapper = path.join(logDir, "voxelize-nearest.mjs");
  mkdirSync(logDir, { recursive: true });
  writeFileSync(wrapper, `import * as NEW from ${JSON.stringify(target + "?real")};
import { writeFileSync } from "node:fs";
export * from ${JSON.stringify(target + "?real")};
const made = new WeakMap();
const log = { file: process.argv[1] || "", nearest: 0, withoutMeshes: 0 };
process.on("exit", () => writeFileSync(${JSON.stringify(logDir)} + "/n" + process.pid + ".json", JSON.stringify(log)));
export function volumeFractions(grid, meshes, opts) {
  const f = NEW.volumeFractions(grid, meshes, opts);
  made.set(f, meshes);
  return f;
}
export function occupancy(grid, fraction, opts = {}) {
  const meshes = opts.meshes || made.get(fraction);
  if (meshes) log.nearest += 1;
  else log.withoutMeshes += 1;
  return NEW.occupancy(grid, fraction, { ...opts, snap: "nearest", meshes });
}
export function interiorCells(grid, fraction, opts = {}) {
  return NEW.interiorCells(grid, fraction, { ...opts, solidMask: opts.solidMask ?? occupancy(grid, fraction) });
}
`);
  register(
    "data:text/javascript," +
      encodeURIComponent(`const T = ${JSON.stringify(target)}, W = ${JSON.stringify(pathToFileURL(wrapper).href)};
export async function resolve(spec, ctx, next) {
  const r = await next(spec, ctx);
  if (r.url === T && !(ctx.parentURL || "").startsWith(W)) return { ...r, url: W };
  return r;
}`),
  );
}

function unitReport(logDir) {
  const logs = readdirSync(logDir).filter((f) => /^\d+\.json$/.test(f)).map((f) => JSON.parse(readFileSync(path.join(logDir, f), "utf8")));
  const sum = (k) => logs.reduce((a, l) => a + l[k], 0);
  const ok = !sum("fractionsDiffer") && !sum("masksDiffer") && !sum("fractionTouched");
  console.log(`(a) the unit suite's scenes: ${logs.length} processes; volumeFractions calls ${sum("fractions")} (${sum("fractionsDiffer")} differ from the build before), occupancy calls with the default rule ${sum("masks")} (${sum("masksDiffer")} differ; fractions touched ${sum("fractionTouched")})  ${ok ? "PASS" : "FAIL"}`);
  return ok;
}

// ------------------------------------------------------------- main

async function main() {
  const args = process.argv.slice(2);
  const flag = (name, fallback) => {
    const i = args.indexOf(name);
    return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
  };
  if (args.includes("--unit-report")) process.exit(unitReport(flag("--unit-report")) ? 0 : 1);
  const cells = flag("--cells", "0.20,0.27,0.34").split(",").map(Number);
  const jobs = Math.max(1, Number(flag("--jobs", Math.min(8, os.availableParallelism?.() ?? 4))));
  const rev = beforeRev(flag("--before", null));
  const out = { generated: new Date().toISOString(), tool: "tools/snap-check.mjs", cells, jobs, before: rev, node: process.version, cpu: os.cpus()[0]?.model?.trim(), loadavg: os.loadavg() };
  const t0 = performance.now();
  if (args.includes("--list-pockets")) {
    await checkPA(cells, jobs, out, rev, true);
  } else {
    const checks = flag("--checks", "a,b,c,d,f,g,h,i,pa,pb,pc").split(",");
    const verdicts = {};
    if (checks.includes("a")) verdicts.a = await checkA(cells, jobs, out, rev);
    if (checks.includes("b")) verdicts.b = (await checkB(cells, jobs, out)) & (await checkB5(cells, jobs, out));
    if (checks.includes("c")) verdicts.c = await checkC(cells, jobs, out);
    if (checks.includes("d")) verdicts.d = await checkD(cells, jobs, out);
    if (checks.includes("f")) verdicts.f = await checkF(jobs, out);
    if (checks.includes("g")) verdicts.g = await checkG(cells, jobs, out);
    if (checks.includes("h")) verdicts.h = await checkH(cells, jobs, out);
    if (checks.includes("i")) verdicts.i = await checkI(cells, jobs, out);
    if (checks.includes("pa") || checks.includes("pc")) verdicts.pa = await checkPA(cells, jobs, out, rev);
    if (checks.includes("pb")) verdicts.pb = checkPB(cells, out);
    out.verdicts = Object.fromEntries(Object.entries(verdicts).map(([k, v]) => [k, v ? "PASS" : "FAIL"]));
    console.log(`\nverdicts: ${Object.entries(out.verdicts).map(([k, v]) => `${k} ${v}`).join(", ")}`);
  }
  out.seconds = (performance.now() - t0) / 1000;
  const json = flag("--json", null);
  if (json) {
    mkdirSync(path.dirname(path.resolve(json)), { recursive: true });
    writeFileSync(path.resolve(json), JSON.stringify(out, null, 1) + "\n");
    console.log(`wrote ${json}`);
  }
  process.exit(out.verdicts && Object.values(out.verdicts).some((v) => v === "FAIL") ? 1 : 0);
}

const hookSpec = new URL(import.meta.url).searchParams.get("unit-hook");
const nearestSpec = new URL(import.meta.url).searchParams.get("unit-nearest");
if (hookSpec) await unitHook(hookSpec);
else if (nearestSpec) await unitNearest(nearestSpec);
else if (!isMainThread) parentPort.postMessage(await TASKS[workerData.kind](workerData.params));
else if (process.argv[1] && path.resolve(process.argv[1]).toLowerCase() === fileURLToPath(import.meta.url).toLowerCase()) await main();
export { roomCase as roomCaseForDebug, gridRound as gridRoundForDebug, building as buildingForDebug, buildingScene as buildingSceneForDebug, regions as regionsForDebug, openingBoxes as openingBoxesForDebug };
