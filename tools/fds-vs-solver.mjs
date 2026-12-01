/**
 * Our solver against FDS on an example (2026-12-01): the scene of
 * tools/fds-export-example.mjs run by Flamescapes (runScene, the CPU) and read
 * at the same graph nodes and frames as the FDS replay (tools/fds-replay.mjs).
 * Reports, frame by frame and overall, head-height temperature and
 * visibility, and when each node becomes untenable (60 C, or visibility under
 * 10 m) in each, as a JSON file beside the replay.
 *
 *   node tools/fds-vs-solver.mjs <file.ifc> <FDS run dir> <replay.json> <out.json> [--contents none|statistical]
 *
 * The FDS input holds the burner alone, so by default our run has no contents
 * either (like for like); --contents statistical keeps the app's fire load.
 */
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { exampleScene } from "./lib/example-scene.mjs";
import { runScene } from "../topologicpy-web-frontend/src/core/flamescapesRun.js";
import { storedRunFromReplay } from "../topologicpy-web-frontend/src/core/fdsReplay.js";

const [file, runDir, replayFile, outFile] = process.argv.slice(2);
const withContents = process.argv.includes("--contents") && process.argv[process.argv.indexOf("--contents") + 1] === "statistical";
if (!outFile) throw new Error("usage: node tools/fds-vs-solver.mjs <file.ifc> <FDS run dir> <replay.json> <out.json>");
const name = path.basename(file, ".ifc").replace(/[^A-Za-z0-9_-]/g, "_");
const meta = JSON.parse(await readFile(path.join(runDir, `${name}.grid.json`), "utf8"));

const { nodes, scene } = await exampleScene(file, { fire: meta.fire, doors: meta.doors ?? "closed", maxCells: meta.maxCells ?? 30000, contents: withContents ? null : { mode: "none" }, snapDoors: !!meta.snapDoors });

const t0 = performance.now();
const ours = runScene(scene, { nodes: nodes, upAxis: "y", horizon: meta.horizon, frameSeconds: meta.frameSeconds });
const seconds = (performance.now() - t0) / 1000;
const fds = storedRunFromReplay(JSON.parse(await readFile(replayFile, "utf8")));
const n = ours.n, K = Math.min(ours.K, fds.frames.length);
if (fds.result.n !== n) throw new Error(`the replay has ${fds.result.n} nodes, our run ${n}`);

const untenableAt = (T, vis) => {  // the first frame end at which each node passes 60 C or falls under 10 m
  const out = new Float32Array(n).fill(Infinity);
  for (let k = 0; k < K; k += 1) for (let v = 0; v < n; v += 1) if (out[v] === Infinity && (T(k, v) >= 60 || vis(k, v) < 10)) out[v] = (k + 1) * meta.frameSeconds;
  return out;
};
const oursT = (k, v) => ours.T[k * n + v], oursVis = (k, v) => ours.vis[k * n + v];
const fdsT = (k, v) => fds.frames[k].T[v], fdsVis = (k, v) => fds.frames[k].vis[v];
const frames = [];
for (let k = 0; k < K; k += 1) {
  let dT = 0, maxO = -Infinity, maxF = -Infinity, hotO = 0, hotF = 0, fogO = 0, fogF = 0;
  for (let v = 0; v < n; v += 1) {
    const [a, b] = [oursT(k, v), fdsT(k, v)];
    dT += Math.abs(a - b);
    maxO = Math.max(maxO, a);
    maxF = Math.max(maxF, b);
    hotO += a >= 60; hotF += b >= 60;
    fogO += oursVis(k, v) < 10; fogF += fdsVis(k, v) < 10;
  }
  frames.push({ t: (k + 1) * meta.frameSeconds, hrrOurs: +ours.hrr[k].toFixed(1), hrrFds: fds.frames[k].hrr, meanAbsDT: +(dT / n).toFixed(2), maxTOurs: +maxO.toFixed(1), maxTFds: +maxF.toFixed(1), over60Ours: hotO, over60Fds: hotF, visUnder10Ours: fogO, visUnder10Fds: fogF });
}
const [uO, uF] = [untenableAt(oursT, oursVis), untenableAt(fdsT, fdsVis)];
let both = 0, onlyO = 0, onlyF = 0, earlier = 0, gap = 0;
for (let v = 0; v < n; v += 1) {
  const [a, b] = [uO[v] < Infinity, uF[v] < Infinity];
  if (a && b) { both += 1; gap += uO[v] - uF[v]; earlier += uO[v] < uF[v]; }
  else if (a) onlyO += 1;
  else if (b) onlyF += 1;
}
const summary = { example: meta.source, doors: meta.doors ?? "closed", ...(meta.snapDoors ? { snapDoors: true } : {}), contents: withContents ? "statistical" : "none", nodes: n, frames: K, solverSeconds: +seconds.toFixed(1), untenable: { both, oursOnly: onlyO, fdsOnly: onlyF, oursEarlierOfBoth: earlier, meanLeadOfOursS: both ? +(-gap / both).toFixed(1) : null } };
await writeFile(outFile, JSON.stringify({ ...summary, frames }, null, 1));
console.log(JSON.stringify(summary));
for (const f of frames.filter((_, k) => (k + 1) % 6 === 0)) console.log(`${String(f.t).padStart(4)} s  HRR ours ${String(f.hrrOurs).padStart(7)} FDS ${String(f.hrrFds.toFixed(1)).padStart(7)} kW | max T ours ${f.maxTOurs} FDS ${f.maxTFds} | mean |dT| ${f.meanAbsDT} | over 60 C ours ${f.over60Ours} FDS ${f.over60Fds} | vis<10 m ours ${f.visUnder10Ours} FDS ${f.visUnder10Fds}`);
