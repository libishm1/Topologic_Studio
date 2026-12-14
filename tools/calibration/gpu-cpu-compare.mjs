/**
 * Compare a WebGPU suite report with a CPU suite report run on the same cases.
 * A code check for CI: every run healthy, and in each run the median GPU/CPU
 * ratio of the matched model values (same quantity, device and measured value)
 * lies within the tolerance. Not a calibration result.
 *
 *   node tools/calibration/gpu-cpu-compare.mjs gpu.json cpu.json [--tol 0.03]
 */
import { readFileSync } from "node:fs";

const [gpuPath, cpuPath] = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const ti = process.argv.indexOf("--tol");
const tol = ti > 0 ? Number(process.argv[ti + 1]) : 0.03;
if (!gpuPath || !cpuPath) {
  console.error("usage: node tools/calibration/gpu-cpu-compare.mjs gpu.json cpu.json [--tol 0.03]");
  process.exit(2);
}

const runs = (p) => new Map(JSON.parse(readFileSync(p, "utf8")).runs.map((r) => [r.id, r]));
const gpu = runs(gpuPath);
const cpu = runs(cpuPath);
const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

let failed = 0;
if (gpu.size === 0) {
  console.error("FAIL: the GPU report has no runs");
  failed++;
}
for (const [id, g] of gpu) {
  const c = cpu.get(id);
  if (!c) { console.error(`FAIL ${id}: no CPU run`); failed++; continue; }
  if (!g.health?.ok || !c.health?.ok) { console.error(`FAIL ${id}: unhealthy run (gpu ${g.health?.ok}, cpu ${c.health?.ok})`); failed++; continue; }
  const key = (p) => `${p.quantity}|${p.device}|${p.measured}`;
  const cm = new Map(c.pairs.map((p) => [key(p), p.model]));
  const ratios = g.pairs
    .filter((p) => cm.has(key(p)) && Number.isFinite(p.model) && Number.isFinite(cm.get(key(p))) && Math.abs(cm.get(key(p))) > 1e-9)
    .map((p) => p.model / cm.get(key(p)));
  if (ratios.length === 0) { console.error(`FAIL ${id}: no matched pairs`); failed++; continue; }
  const r = median(ratios);
  const ok = Math.abs(r - 1) <= tol;
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${id}: median GPU/CPU ${r.toFixed(4)} over ${ratios.length} pairs (tolerance ${tol})`);
}
if (failed) {
  console.error(`${failed} failing run(s)`);
  process.exit(1);
}
console.log("GPU and CPU agree within tolerance (code check only, not calibration)");
