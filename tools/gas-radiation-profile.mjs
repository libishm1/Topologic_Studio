#!/usr/bin/env node
/**
 * Where the radiation stage's time goes with gasRadiation on (calibration
 * plan 16.61, item 6: the first profile). It reads V8 CPU profiles and
 * prints, for the solver's step, each stage's share, and inside the
 * radiation stage (radiationBands, with the burner's burnerBands beside it)
 * the split by what the time is spent on. No solver code is changed to
 * measure it: the profile is the sampler's.
 *
 *   node --cpu-prof --cpu-prof-dir DIR tools/calibration/validation-suite.mjs
 *        --datasets wtc --cells 0.34 --tests "wtc/1$" --jobs 1 --wall-layers
 *        --leakage --surface-ray-start --surface-emit-floor
 *        --flame-radiant-once --gas-radiation
 *   node tools/gas-radiation-profile.mjs DIR [--json out.json] [--top 25]
 *
 * (The suite runs each test in a worker; node writes one profile a thread,
 * and this tool takes every *.cpuprofile in DIR that holds the solver's
 * step.) A sample belongs to the innermost of these that is on its stack:
 *   - bandCell: a cell's gray gases, the sixteen inversions by bisection
 *     (gasCellBands, invertRows, rowsAt, rowAt, fillRows) and the mole
 *     fractions; with gasRadiationGray, the table's lookup;
 *   - bandSource: a gas cell's nine sources, two sets of weights from the
 *     tables (gasWeights, albdf);
 *   - the split of a black ray among the bands (gasWeights under
 *     marchBands);
 *   - marchBands itself: the walk from cell to cell with each crossing's
 *     exponentials (V8 gives Math.exp no frame of its own; --exp-ns N, the
 *     cost of one exponential in ns, with the crossings the suite's ledger
 *     counts, estimates their part);
 *   - radiationBands itself: the surfaces' and the gas cells' rays drawn,
 *     each ray's own-cell absorption, the cap;
 *   - bandApply and bandDeposits: the deposits written and the work arrays
 *     cleared; radiationHeld: a held step (gasRadiationEvery).
 */
import { readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
};
const target = args[0];
if (!target || target.startsWith("--")) {
  console.error("usage: node tools/gas-radiation-profile.mjs DIR-or-FILE [--json out.json] [--top 25]");
  process.exit(2);
}
const files = statSync(target).isDirectory() ? readdirSync(target).filter((f) => f.endsWith(".cpuprofile")).map((f) => path.join(target, f)) : [target];
const TOP = Number(flag("--top", 25));

/** The innermost of these on a sample's stack names its part of the radiation stage. */
const PARTS = ["bandCell", "bandSource", "bandApply", "bandDeposits", "radiationHeld", "marchBands", "radiationBands", "burnerBands"];
const STAGE_ROOTS = new Set(["radiationBands", "burnerBands"]);

const self = new Map(), stages = new Map(), parts = new Map();
const add = (m, k, v) => m.set(k, (m.get(k) || 0) + v);
let total = 0, inStep = 0, used = 0;

for (const file of files) {
  const prof = JSON.parse(readFileSync(file, "utf8"));
  const byId = new Map(prof.nodes.map((n) => [n.id, n]));
  const parent = new Map();
  for (const n of prof.nodes) for (const c of n.children || []) parent.set(c, n.id);
  // Each node's stack of function names, outermost first, worked once.
  const info = new Map();
  const infoOf = (id) => {
    let v = info.get(id);
    if (v) return v;
    const n = byId.get(id);
    const name = n.callFrame.functionName || "(anonymous)";
    const up = parent.has(id) ? infoOf(parent.get(id)) : { step: false, stage: null, radiation: false, part: null, split: false };
    v = { ...up };
    if (name === "step" && /flamescapes\.js$/.test(n.callFrame.url)) v.step = true;
    // A stage is the function step calls: the first frame under it.
    if (up.step && up.stage === null) v.stage = name;
    if (STAGE_ROOTS.has(name)) v.radiation = true;
    if (PARTS.includes(name)) v.part = name;
    // The weights worked under marchBands (not under bandCell) are the split of a black ray.
    if ((name === "gasWeights" || name === "albdf") && up.part === "marchBands") v.part = "split of a black ray (gasWeights under marchBands)";
    v.name = name;
    info.set(id, v);
    return v;
  };
  let here = 0, stepHere = 0;
  const deltas = prof.timeDeltas, samples = prof.samples;
  for (let q = 0; q < samples.length; q += 1) {
    const dt = deltas[q] / 1000;
    const v = infoOf(samples[q]);
    here += dt;
    if (!v.step) continue;
    stepHere += dt;
    add(stages, v.stage ?? "(step itself)", dt);
    if (v.radiation || v.part === "radiationHeld") {
      add(parts, v.part, dt);
      add(self, v.name, dt);
    }
  }
  if (!(stepHere > 0)) continue;
  used += 1;
  total += here;
  inStep += stepHere;
}

if (!used) {
  console.error(`no profile in ${target} holds the solver's step`);
  process.exit(1);
}
const pct = (x, of) => `${((100 * x) / of).toFixed(1).padStart(5)} %`;
const s = (ms) => `${(ms / 1000).toFixed(1).padStart(8)} s`;
const sorted = (m) => [...m.entries()].sort((a, b) => b[1] - a[1]);
const radiation = [...parts.values()].reduce((a, b) => a + b, 0);
console.log(`${used} profile${used === 1 ? "" : "s"}; sampled ${s(total)}, in the solver's step ${s(inStep)}`);
console.log("\nthe step, by stage (the burner's rays are cast inside its own stage):");
for (const [k, v] of sorted(stages).slice(0, 12)) console.log(`  ${k.padEnd(28)} ${s(v)} ${pct(v, inStep)}`);
console.log(`\nthe gas radiation (radiationBands and burnerBands), ${s(radiation)}, ${pct(radiation, inStep).trim()} of the step, by part:`);
for (const [k, v] of sorted(parts)) console.log(`  ${k.padEnd(52)} ${s(v)} ${pct(v, radiation)}`);
console.log(`\nby function, self time (the top ${TOP}):`);
for (const [k, v] of sorted(self).slice(0, TOP)) console.log(`  ${k.padEnd(28)} ${s(v)} ${pct(v, radiation)}`);
const expNs = Number(flag("--exp-ns", NaN)), crossings = Number(flag("--crossings", NaN));
if (Number.isFinite(expNs) && Number.isFinite(crossings)) {
  // At most nine exponentials a crossing in the band model (one a band that still carries energy).
  const most = (9 * crossings * expNs) / 1e6;
  console.log(`\nthe exponentials: ${crossings} crossings x 9 bands x ${expNs} ns = at most ${s(most).trim()}, ${pct(most, radiation).trim()} of the gas radiation (inside marchBands' own time)`);
}
const out = flag("--json", null);
if (out) {
  writeFileSync(out, JSON.stringify({ tool: "tools/gas-radiation-profile.mjs", profiles: used, sampledMs: total, stepMs: inStep, radiationMs: radiation, stages: Object.fromEntries(sorted(stages)), parts: Object.fromEntries(sorted(parts)), self: Object.fromEntries(sorted(self)) }, null, 1) + "\n");
  console.log(`\nwrote ${out}`);
}
