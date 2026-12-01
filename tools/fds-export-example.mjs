/**
 * An example IFC as an FDS input (FDS work list items 3 and 7, 2026-12-01):
 * the scene the app's Simulate step builds (as tools/fire-bench.mjs: the
 * lattice graph, the ground-floor node nearest the middle as fire origin, a
 * class A item), written by src/core/fdsExport.js, with the grid saved beside
 * it so that FDS's results can be read back onto the same cells.
 *
 *   node tools/fds-export-example.mjs <file.ifc> <out dir> [--cells 30000] [--horizon 300] [--frame 5]
 *
 * Writes <out dir>/<name>.fds and <out dir>/<name>.grid.json.
 */
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { extract } from "./ifc-extract.mjs";
import { buildLatticeGraph } from "../topologicpy-web-frontend/src/core/lattice.js";
import { buildScene } from "../topologicpy-web-frontend/src/core/flamescapesRun.js";
import { designFireFor, fuelsFor } from "../topologicpy-web-frontend/src/core/fireClasses.js";
import { floorsFromSpaces, slabsMissing } from "../topologicpy-web-frontend/src/core/spaceFloors.js";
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
const name = path.basename(file, ".ifc").replace(/[^A-Za-z0-9_-]/g, "_");

function seedNode(nodes) {  // the ground-floor node nearest the middle (tools/fire-bench.mjs)
  const n = nodes.length / 3;
  let lo = Infinity;
  for (let v = 0; v < n; v += 1) lo = Math.min(lo, nodes[v * 3 + 1]);
  let sx = 0, sz = 0, c = 0;
  for (let v = 0; v < n; v += 1) if (nodes[v * 3 + 1] < lo + 0.5) { sx += nodes[v * 3]; sz += nodes[v * 3 + 2]; c += 1; }
  let best = 0, bd = Infinity;
  for (let v = 0; v < n; v += 1) {
    const d = (nodes[v * 3] - sx / c) ** 2 + (nodes[v * 3 + 2] - sz / c) ** 2 + 100 * Math.abs(nodes[v * 3 + 1] - lo);
    if (d < bd) [bd, best] = [d, v];
  }
  return best;
}

const geo = await extract(file, { withDoorFlags: true });
const built = buildLatticeGraph({ ...geo, upAxis: "y", spacing: 0.5, agentHeight: 0.75 });
const graph = { nodes: built.points };
const seed = seedNode(graph.nodes);
const fire = [graph.nodes[seed * 3], graph.nodes[seed * 3 + 1], graph.nodes[seed * 3 + 2]];
const { contentsFuel, ignitionFuel, item } = fuelsFor("A");
const floors = slabsMissing(geo.floors, geo.spaces) ? { ...geo, floors: [...geo.floors, ...floorsFromSpaces(geo.spaces)] } : geo;
const scene = buildScene(floors, { upAxis: "y", fire, maxCells, contentsFuel, ignitionFuel, item, designFire: designFireFor("A", "class") });  // as App.jsx
if (!scene.burner) throw new Error(`${name}: no burner at the fire origin (${fire.map((v) => v.toFixed(2)).join(", ")})`);

const text = fdsInput(scene, { chid: name, title: `${name} (Topologic Studio scene)`, horizon, frameSeconds });
await mkdir(outDir, { recursive: true });
await writeFile(path.join(outDir, `${name}.fds`), text);
const { nx, ny, nz, h, origin, axes, upAxis } = scene.grid;
let solids = 0;
for (const s of scene.solid) solids += s;
await writeFile(path.join(outDir, `${name}.grid.json`), JSON.stringify({ name, source: path.basename(file), grid: { nx, ny, nz, h, origin, axes, upAxis }, maxCells, fire, horizon, frameSeconds, solidCells: solids, peakW: Math.max(...scene.burner.hrr.map((r) => r[1])) }, null, 1));
console.log(`${name}: grid ${nx} x ${ny} x ${nz} at ${h} m (${nx * ny * nz} cells, ${solids} solid), ${(text.match(/&OBST/g) || []).length} OBST, burner peak ${(Math.max(...scene.burner.hrr.map((r) => r[1])) / 1000).toFixed(0)} kW, horizon ${horizon} s`);
