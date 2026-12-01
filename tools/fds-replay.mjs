/**
 * A finished FDS run of an example as a replay for the website (FDS work list
 * items 4 and 5, 2026-12-01): the example's scene and walking graph rebuilt as
 * tools/fds-export-example.mjs built them, FDS's PLOT3D files read onto the
 * graph's head cells (src/core/fdsImport.js), the heat release per frame from
 * <chid>_hrr.csv, written as one JSON file: the run's numbers and, for each
 * reading (T, vis, co, soot, co2, o2), a base64 Float32Array of K x n values.
 *
 *   node tools/fds-replay.mjs <file.ifc> <FDS run dir> <out.json>
 */
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { extract } from "./ifc-extract.mjs";
import { buildLatticeGraph } from "../topologicpy-web-frontend/src/core/lattice.js";
import { buildScene } from "../topologicpy-web-frontend/src/core/flamescapesRun.js";
import { designFireFor, fuelsFor } from "../topologicpy-web-frontend/src/core/fireClasses.js";
import { floorsFromSpaces, slabsMissing } from "../topologicpy-web-frontend/src/core/spaceFloors.js";
import { framesFromPlot3d, parsePlot3d } from "../topologicpy-web-frontend/src/core/fdsImport.js";

const [file, runDir, outFile] = process.argv.slice(2);
if (!outFile) throw new Error("usage: node tools/fds-replay.mjs <file.ifc> <FDS run dir> <out.json>");
const name = path.basename(file, ".ifc").replace(/[^A-Za-z0-9_-]/g, "_");
const meta = JSON.parse(await readFile(path.join(runDir, `${name}.grid.json`), "utf8"));

// The scene and graph as the exporter built them (same inputs, same code).
const geo = await extract(file, { withDoorFlags: true });
const built = buildLatticeGraph({ ...geo, upAxis: "y", spacing: 0.5, agentHeight: 0.75 });
const { contentsFuel, ignitionFuel, item } = fuelsFor("A");
const floors = slabsMissing(geo.floors, geo.spaces) ? { ...geo, floors: [...geo.floors, ...floorsFromSpaces(geo.spaces)] } : geo;
const scene = buildScene(floors, { upAxis: "y", fire: meta.fire, maxCells: meta.maxCells ?? 30000, contentsFuel, ignitionFuel, item, designFire: designFireFor("A", "class") });
for (const k of ["nx", "ny", "nz"]) if (scene.grid[k] !== meta.grid[k]) throw new Error(`the rebuilt grid's ${k} ${scene.grid[k]} is not the exported ${meta.grid[k]}`);

// PLOT3D files and their times from the .smv; the heat release from the HRR file.
const smv = (await readFile(path.join(runDir, `${name}.smv`), "utf8")).split(/\r?\n/);
const files = [];
for (let i = 0; i < smv.length; i += 1) {
  const m = smv[i].match(/^PL3D\s+([\d.Ee+-]+)/);
  if (m) files.push({ t: Number(m[1]), plot3d: parsePlot3d(await readFile(path.join(runDir, smv[i + 1].trim()))) });
}
if (!files.length) throw new Error(`no PL3D entries in ${name}.smv`);
const rows = (await readFile(path.join(runDir, `${name}_hrr.csv`), "utf8")).trim().split(/\r?\n/).slice(2).map((l) => l.split(",").map(Number));
const K = Math.round(meta.horizon / meta.frameSeconds);
const hrr = Array.from({ length: K }, (_, k) => {  // the mean over each frame, kW
  const a = k * meta.frameSeconds, b = a + meta.frameSeconds;
  const inFrame = rows.filter((r) => r[0] > a && r[0] <= b);
  return inFrame.length ? inFrame.reduce((s, r) => s + r[1], 0) / inFrame.length : 0;
});

const run = framesFromPlot3d(scene, built.points, files, { horizon: meta.horizon, frameSeconds: meta.frameSeconds, hrr, smoke: true });
const b64 = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString("base64");
const out = {
  source: "FDS 6.11.2 (imported)", example: meta.source, fire: meta.fire, n: run.n, K: run.K, frameSeconds: run.frameSeconds, horizon: run.horizon,
  graph: { spacing: 0.5, agentHeight: 0.75, nodes: run.n }, grid: meta.grid, files: files.length,
  nodes: b64(Float32Array.from(built.points)),  // each node's (x, y, z): the app matches its own nodes to these by position
  hrr: Array.from(run.hrr, (x) => +x.toFixed(2)),
  fields: Object.fromEntries(["T", "vis", "co", "soot", "co2", "o2"].map((f) => [f, b64(run[f])])),
  smoke: run.smoke.map((c) => ({ positions: b64(c.positions), opacity: b64(c.opacity), size: c.size })),
};
await writeFile(outFile, JSON.stringify(out));
const peak = (f) => run[f].reduce((m, x) => Math.max(m, x), -Infinity);
console.log(`${name}: ${run.n} nodes x ${run.K} frames from ${files.length} PLOT3D files; peak T ${peak("T").toFixed(0)} C, peak HRR ${Math.max(...run.hrr).toFixed(0)} kW, least visibility ${run.vis.reduce((m, x) => Math.min(m, x), Infinity).toFixed(1)} m; ${(JSON.stringify(out).length / 2 ** 20).toFixed(1)} MB`);
