/**
 * A finished FDS run of an example as a replay for the website (FDS work list
 * items 4 and 5, 2026-12-01; TASK-036 Decision 2026-12-09 14:13 Option A):
 * the example's scene and walking graph rebuilt as tools/fds-export-example.mjs
 * built them, FDS's PLOT3D files read onto the graph's head cells
 * (src/core/fdsImport.js), the heat release per frame from <chid>_hrr.csv,
 * written as one JSON file (or gzipped .json.gz when outFile ends with .gz or
 * --gzip is passed): the run's numbers, its domain box coverage (`box`), and,
 * for each reading (T, vis, co, soot, co2, o2), a base64 Float32Array of K x n
 * values.
 *
 *   node tools/fds-replay.mjs <file.ifc> <FDS run dir> <out.json[.gz]> [--chid NAME] [--gzip]
 */
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { gzipSync } from "node:zlib";
import { exampleScene } from "./lib/example-scene.mjs";
import { framesFromPlot3d, parsePlot3d } from "../topologicpy-web-frontend/src/core/fdsImport.js";
import { toLocal } from "../topologicpy-web-frontend/src/core/voxelize.js";

const argv = process.argv.slice(2);
const flag = (name, fallback = null) => {
  const i = argv.indexOf(name);
  return i >= 0 && argv[i + 1] ? argv[i + 1] : fallback;
};
const positional = [];
for (let i = 0; i < argv.length; i += 1) {
  if (argv[i] === "--chid") { i += 1; continue; }
  if (argv[i] === "--gzip") continue;
  positional.push(argv[i]);
}
const [file, runDir, outFile] = positional;
if (!outFile) throw new Error("usage: node tools/fds-replay.mjs <file.ifc> <FDS run dir> <out.json[.gz]> [--chid NAME] [--gzip]");
const chid = flag("--chid", path.basename(file, ".ifc").replace(/[^A-Za-z0-9_-]/g, "_"));
const useGzip = argv.includes("--gzip") || outFile.endsWith(".gz");
const meta = JSON.parse(await readFile(path.join(runDir, `${chid}.grid.json`), "utf8"));

// The scene and graph as the exporter built them (same inputs, same code).
const { nodes, scene } = await exampleScene(file, { fire: meta.fire, doors: meta.doors ?? "closed", maxCells: meta.maxCells ?? 30000, snapDoors: !!meta.snapDoors });
for (const k of ["nx", "ny", "nz"]) if (scene.grid[k] !== meta.grid[k]) throw new Error(`the rebuilt grid's ${k} ${scene.grid[k]} is not the exported ${meta.grid[k]}`);

// Box coverage: origin, size (m), clipped flag, and share of walkable graph nodes inside.
const g = meta.grid;
const [ox, oy, oz] = g.origin;
const sx = g.nx * g.h, sy = g.ny * g.h, sz = g.nz * g.h;
const nNodes = nodes.length / 3;
let nodesInside = 0;
for (let v = 0; v < nNodes; v += 1) {
  const q = toLocal({ axes: g.axes || [0, 1, 2] }, nodes[v * 3], nodes[v * 3 + 1], nodes[v * 3 + 2]);
  if (q[0] >= ox && q[0] <= ox + sx && q[1] >= oy && q[1] <= oy + sy && q[2] >= oz && q[2] <= oz + sz) nodesInside += 1;
}
const r3 = (x) => +x.toFixed(3);
const box = {
  origin: [r3(ox), r3(oy), r3(oz)],
  size: [r3(sx), r3(sy), r3(sz)],
  clipped: Boolean(scene.clipped || nodesInside < nNodes),
  nodesInside,
  nodesTotal: nNodes,
  nodeShare: +(nodesInside / Math.max(1, nNodes)).toFixed(4),
  ...(meta.boxRole ? { role: meta.boxRole } : {}),
};

// PLOT3D files and their times from the .smv; the heat release from the HRR file.
const smv = (await readFile(path.join(runDir, `${chid}.smv`), "utf8")).split(/\r?\n/);
const files = [];
for (let i = 0; i < smv.length; i += 1) {
  const m = smv[i].match(/^PL3D\s+([\d.Ee+-]+)/);
  if (m) files.push({ t: Number(m[1]), plot3d: parsePlot3d(await readFile(path.join(runDir, smv[i + 1].trim()))) });
}
if (!files.length) throw new Error(`no PL3D entries in ${chid}.smv`);
const rows = (await readFile(path.join(runDir, `${chid}_hrr.csv`), "utf8")).trim().split(/\r?\n/).slice(2).map((l) => l.split(",").map(Number));
const K = Math.round(meta.horizon / meta.frameSeconds);
const hrr = Array.from({ length: K }, (_, k) => {  // the mean over each frame, kW
  const a = k * meta.frameSeconds, b = a + meta.frameSeconds;
  const inFrame = rows.filter((r) => r[0] > a && r[0] <= b);
  return inFrame.length ? inFrame.reduce((s, r) => s + r[1], 0) / inFrame.length : 0;
});

const run = framesFromPlot3d(scene, nodes, files, { horizon: meta.horizon, frameSeconds: meta.frameSeconds, hrr, smoke: true });
const b64 = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString("base64");
const out = {
  source: "FDS 6.11.2 (imported)", example: meta.source, fire: meta.fire, n: run.n, K: run.K, frameSeconds: run.frameSeconds, horizon: run.horizon,
  graph: { spacing: 0.5, agentHeight: 0.75, nodes: run.n }, grid: meta.grid, box, files: files.length,
  nodes: b64(Float32Array.from(nodes)),  // each node's (x, y, z): the app matches its own nodes to these by position
  hrr: Array.from(run.hrr, (x) => +x.toFixed(2)),
  fields: Object.fromEntries(["T", "vis", "co", "soot", "co2", "o2"].map((f) => [f, b64(run[f])])),
  smoke: run.smoke.map((c) => ({ positions: b64(c.positions), opacity: b64(c.opacity), size: c.size })),
};
const jsonText = JSON.stringify(out);
const payload = useGzip ? gzipSync(Buffer.from(jsonText, "utf8"), { level: 9 }) : jsonText;
await writeFile(outFile, payload);
const peak = (f) => run[f].reduce((m, x) => Math.max(m, x), -Infinity);
const rawMb = (Buffer.byteLength(jsonText, "utf8") / 2 ** 20).toFixed(2);
const outMb = ((useGzip ? payload.length : Buffer.byteLength(jsonText, "utf8")) / 2 ** 20).toFixed(2);
console.log(`${chid}: ${run.n} nodes x ${run.K} frames from ${files.length} PLOT3D; box ${box.nodesInside}/${box.nodesTotal} (${(box.nodeShare * 100).toFixed(1)}%, clipped=${box.clipped}); peak T ${peak("T").toFixed(1)} C, peak HRR ${Math.max(...run.hrr).toFixed(1)} kW, min vis ${run.vis.reduce((m, x) => Math.min(m, x), Infinity).toFixed(2)} m; raw ${rawMb} MB -> ${useGzip ? `${outMb} MB (.gz)` : `${outMb} MB`}`);
