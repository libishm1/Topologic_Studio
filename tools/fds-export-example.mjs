/**
 * An example IFC as an FDS input (FDS work list items 3 and 7, 2026-12-01):
 * the scene the app's Simulate step builds (as tools/fire-bench.mjs: the
 * lattice graph, the ground-floor node nearest the middle as fire origin, a
 * class A item), written by src/core/fdsExport.js, with the grid saved beside
 * it so that FDS's results can be read back onto the same cells.
 *
 *   node tools/fds-export-example.mjs <file.ifc> <out dir> [--cells 30000] [--horizon 300] [--frame 5] [--doors open|closed] [--snap-doors]
 *
 * Writes <out dir>/<name>.fds and <out dir>/<name>.grid.json.
 */
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { exampleScene } from "./lib/example-scene.mjs";
import { fdsInput } from "../topologicpy-web-frontend/src/core/fdsExport.js";

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
};
const [file, outDir] = args;
if (!file || !outDir) throw new Error("usage: node tools/fds-export-example.mjs <file.ifc> <out dir> [--cells N] [--horizon s] [--frame s]");
const maxCells = Number(flag("--cells", 30000));
const horizon = Number(flag("--horizon", 300));
const frameSeconds = Number(flag("--frame", 5));
const doors = flag("--doors", "open");  // as the app's Doors setting: open (its default) or closed
const name = path.basename(file, ".ifc").replace(/[^A-Za-z0-9_-]/g, "_");


const snapDoors = args.includes("--snap-doors");  // as the app's "Door widths as FDS" (voxelize.js snapHoles)
const { fire, scene } = await exampleScene(file, { doors, maxCells, snapDoors });
if (!scene.burner) throw new Error(`${name}: no burner at the fire origin (${fire.map((v) => v.toFixed(2)).join(", ")})`);

const text = fdsInput(scene, { chid: name, title: `${name} (Topologic Studio scene)`, horizon, frameSeconds });
await mkdir(outDir, { recursive: true });
await writeFile(path.join(outDir, `${name}.fds`), text);
const { nx, ny, nz, h, origin, axes, upAxis } = scene.grid;
let solids = 0;
for (const s of scene.solid) solids += s;
await writeFile(path.join(outDir, `${name}.grid.json`), JSON.stringify({ name, source: path.basename(file), grid: { nx, ny, nz, h, origin, axes, upAxis }, maxCells, doors, ...(snapDoors ? { snapDoors } : {}), fire, horizon, frameSeconds, solidCells: solids, peakW: Math.max(...scene.burner.hrr.map((r) => r[1])) }, null, 1));
console.log(`${name}: grid ${nx} x ${ny} x ${nz} at ${h} m (${nx * ny * nz} cells, ${solids} solid), ${(text.match(/&OBST/g) || []).length} OBST, burner peak ${(Math.max(...scene.burner.hrr.map((r) => r[1])) / 1000).toFixed(0)} kW, doors ${doors}${snapDoors ? " (snapped)" : ""}, horizon ${horizon} s`);
