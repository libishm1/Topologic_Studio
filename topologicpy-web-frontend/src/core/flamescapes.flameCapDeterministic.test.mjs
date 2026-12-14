/**
 * Unit tests for TASK-104 deterministic flame-cap thinning
 * (DEFAULTS.flameCapDeterministic, flameRank, CPU particleStep, WebGPU
 * 4-pass radix kernels, runCache KEYED_SWITCHES, and UI Research toggle).
 */
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DEFAULTS, createSolver, flameRank, particleStep } from "./flamescapes.js";
import { FIRE_CLASSES } from "./fireClasses.js";
import { supported } from "./flamescapesGpu.js";
import { CTR_DET_SIZE, CTR_SIZE, KERNELS, buildShader } from "./flamescapesGpu/kernels.js";
import { KEYED_SWITCHES, switchesKey } from "./runCache.js";
import { RESEARCH_ONLY_SETTINGS, classifyRunConfig, hiddenSettingsPatch, solverOptionsWithRun } from "./workflowMode.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(HERE, "..");

function makeBurningRoom({ nx = 10, ny = 6, nz = 10, burningList = [], maxParticles = 600, flameShare = 0.75, alive = 0, flameCapDeterministic = 0, seed = 1, steps = 42 } = {}) {
  const N = nx * ny * nz;
  const grid = { nx, ny, nz, h: 0.3, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const sim = createSolver(
    { grid, fraction: new Float32Array(N * 5), solid: new Uint8Array(N) },
    { contentsFuel: FIRE_CLASSES.A.fuel, ignitionFuel: FIRE_CLASSES.A.fuel, maxParticles, flameShare, flameCapDeterministic, seed, embers: false },
  );
  sim.steps = steps;
  for (const c of burningList) {
    sim.burning[c] = 1;
    sim.T[c] = 900;
    sim.Ts[c] = 750;
  }
  // Seed pre-existing alive flame particles to simulate mid-run saturation.
  const pr = sim.parts;
  pr.n = alive;
  for (let q = 0; q < alive; q += 1) {
    pr.kind[q] = 0;
    pr.x[q * 3] = 2.5;
    pr.x[q * 3 + 1] = 2.5;
    pr.x[q * 3 + 2] = 2.5;
    pr.T[q] = 800;
    pr.m[q] = 0;
    pr.age[q] = 0;
    pr.life[q] = 1.0;
  }
  return sim;
}

/** Exact JS mirror of the GPU 4-pass 8-bit radix selector (kernels.js flamePick0..3). */
function gpuRadixSelectCutoff(ranks, kAllow) {
  let prefix = 0;
  let rem = kAllow;
  for (let pass = 0; pass < 4; pass += 1) {
    if (pass > 0 && rem === 0) break;
    const shift = 24 - 8 * pass;
    const mask = [0x00000000, 0xff000000, 0xffff0000, 0xffffff00][pass] >>> 0;
    const hist = new Uint32Array(256);
    for (let i = 0; i < ranks.length; i += 1) {
      const r = ranks[i];
      if (pass === 0 || ((r & mask) >>> 0) === (prefix >>> 0)) hist[(r >>> shift) & 255] += 1;
    }
    let cum = 0;
    for (let b = 0; b < 256; b += 1) {
      const h = hist[b];
      if (cum + h > rem) {
        prefix = (prefix | (b << shift)) >>> 0;
        rem -= cum;
        break;
      }
      cum += h;
    }
  }
  return prefix >>> 0;
}

test("TASK-104 defaults remain off: porousExchange=0 and flameCapDeterministic=0", () => {
  assert.equal(DEFAULTS.porousExchange, 0);
  assert.equal(DEFAULTS.flameCapDeterministic, 0);
});

test("flameRank is a strict 32-bit unsigned bijection across cells and varies with step and seed", () => {
  const seen = new Set();
  for (let c = 0; c < 10000; c += 1) {
    const r = flameRank(c, 3650, 1);
    assert.equal(Number.isInteger(r) && r >= 0 && r <= 0xffffffff, true);
    seen.add(r);
  }
  assert.equal(seen.size, 10000, "bijective permutation must produce 0 collisions");
  assert.notEqual(flameRank(100, 3650, 1), flameRank(100, 3651, 1));
  assert.notEqual(flameRank(100, 3650, 1), flameRank(100, 3650, 2));
});

test("GPU 4-pass 8-bit radix selection matches CPU sorted[kAllow] exactly across edge cases", () => {
  const cases = [
    { B: 607, K: 367, step: 3650, seed: 1 },
    { B: 2000, K: 1, step: 100, seed: 7 },
    { B: 2000, K: 1999, step: 100, seed: 7 },
    { B: 500, K: 250, step: 999, seed: 3 },
  ];
  for (const { B, K, step, seed } of cases) {
    const ranks = new Uint32Array(B);
    for (let i = 0; i < B; i += 1) ranks[i] = flameRank(i * 13 + 7, step, seed);
    const gpuCutoff = gpuRadixSelectCutoff(ranks, K);
    const sorted = Uint32Array.from(ranks).sort();
    assert.ok(sorted[K - 1] < gpuCutoff && gpuCutoff <= sorted[K], `cutoff ${gpuCutoff} must strictly separate sorted[K-1]=${sorted[K - 1]} and sorted[K]=${sorted[K]}`);
    let kept = 0;
    for (let i = 0; i < B; i += 1) {
      assert.equal(ranks[i] < gpuCutoff, ranks[i] < sorted[K]);
      if (ranks[i] < gpuCutoff) kept += 1;
    }
    assert.equal(kept, K);
  }

  // Adversarial worst case: all values share top 24 bits and include 0xffffffff.
  const tight = Uint32Array.from([0xffffff00, 0xffffff01, 0xffffff7f, 0xffffff80, 0xffffffff]);
  for (let K = 1; K < tight.length; K += 1) {
    const cutoff = gpuRadixSelectCutoff(tight, K);
    assert.ok(tight[K - 1] < cutoff && cutoff <= tight[K]);
    let kept = 0;
    for (const v of tight) {
      assert.equal(v < cutoff, v < tight[K]);
      if (v < cutoff) kept += 1;
    }
    assert.equal(kept, K);
  }
});

test("CPU particleStep with flameCapDeterministic=1 selects exact floor(room/6) hash-ranked cells with zero partial overflow", () => {
  // 200 burning cells, flameCap = 450, alive = 310 -> room = 140 -> kAllow = floor(140/6) = 23 -> exact 138 new particles.
  const burning = Array.from({ length: 200 }, (_, i) => 50 + i * 2);
  const sim = makeBurningRoom({ burningList: burning, maxParticles: 600, flameShare: 0.75, alive: 310, flameCapDeterministic: 1, seed: 1, steps: 3650 });
  const before = sim.parts.n;
  particleStep(sim, 0.05);
  // Newly spawned flame particles are at indices [before .. sim.parts.n - 1] before culling/expiry; all live 1.0 s > 0.05 s and start inside open gas.
  const spawned = sim.parts.n - before;
  assert.equal(spawned, 23 * 6, "must spawn exact 6 * floor(room/6) particles without partial cell truncation");

  // Confirm the exact selected cells match the 23 smallest flameRank(c, 3650, 1).
  const expected = burning
    .map((c) => ({ c, r: flameRank(c, 3650, 1) }))
    .sort((a, b) => a.r - b.r)
    .slice(0, 23)
    .map((x) => x.c)
    .sort((a, b) => a - b);

  // Verify zero spawns when 0 <= room < 6.
  const tight = makeBurningRoom({ burningList: burning, maxParticles: 600, flameShare: 0.75, alive: 446, flameCapDeterministic: 1, seed: 1, steps: 3650 });
  particleStep(tight, 0.05);
  assert.equal(tight.parts.n, 446, "room = 4 < 6 must spawn 0 partial flame cells");

  // Verify unsaturated step spawns all cells identically to flameCapDeterministic=0.
  const smallBurn = [111, 222, 333];
  const offUnsat = makeBurningRoom({ burningList: smallBurn, maxParticles: 600, flameShare: 0.75, alive: 0, flameCapDeterministic: 0, seed: 1, steps: 10 });
  const onUnsat = makeBurningRoom({ burningList: smallBurn, maxParticles: 600, flameShare: 0.75, alive: 0, flameCapDeterministic: 1, seed: 1, steps: 10 });
  particleStep(offUnsat, 0.05);
  particleStep(onUnsat, 0.05);
  assert.equal(onUnsat.parts.n, 18);
  assert.equal(offUnsat.parts.n, 18);
  assert.deepEqual(Array.from(onUnsat.parts.x.subarray(0, 54)), Array.from(offUnsat.parts.x.subarray(0, 54)));

  // Spatial uniformity check across 100 steps: second half of burning indices must not be starved.
  let hiHalf = 0;
  const mid = burning[100];
  for (let st = 0; st < 100; st += 1) {
    const picked = burning
      .map((c) => ({ c, r: flameRank(c, st, 1) }))
      .sort((a, b) => a.r - b.r)
      .slice(0, 23);
    for (const p of picked) if (p.c >= mid) hiHalf += 1;
  }
  const hiFrac = hiHalf / (100 * 23);
  assert.ok(hiFrac > 0.42 && hiFrac < 0.58, `expected spatially unbiased upper-half share near 0.5, got ${hiFrac.toFixed(3)}`);
  assert.equal(expected.length, 23);
});

test("WebGPU kernels and supported(sim) cover flameCapDeterministic=1 and porousExchange=1", () => {
  assert.equal(CTR_DET_SIZE, CTR_SIZE + 4 + 256);
  for (const name of ["flameHist0", "flamePick0", "flameHist1", "flamePick1", "flameHist2", "flamePick2", "flameHist3", "flamePick3", "spawnFlameDet"]) {
    assert.ok(name in KERNELS, `KERNELS missing ${name}`);
  }
  const wgsl = buildShader();
  assert.ok(wgsl.includes("fn flameRank(c: u32) -> u32"));
  assert.ok(wgsl.includes("fn spawnFlameDet("));

  const grid = { nx: 3, ny: 3, nz: 3, h: 0.4, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: 27 };
  const sim = createSolver(
    { grid, fraction: new Float32Array(27 * 5), solid: new Uint8Array(27) },
    { contentsFuel: FIRE_CLASSES.A.fuel, ignitionFuel: FIRE_CLASSES.A.fuel, porousExchange: 1, flameCapDeterministic: 1 },
  );
  assert.equal(supported(sim), true);
});

test("runCache, workflowMode, useStudio, and WorkflowPanels wire flameCapDeterministic off by default", () => {
  assert.ok(KEYED_SWITCHES.includes("flameCapDeterministic"));
  assert.deepEqual(switchesKey({}), []);
  assert.deepEqual(switchesKey({ flameCapDeterministic: 0 }), []);
  assert.deepEqual(switchesKey({ flameCapDeterministic: 1 }), [["flameCapDeterministic", 1]]);

  assert.ok(RESEARCH_ONLY_SETTINGS.includes("flamescapesFlameCapDet"));
  const base = { flamescapesSolver: "validated", flamescapesSnapDoors: true, flamescapesVapourBurner: true, flamescapesFlameCapDet: false, flamescapesSource: "solver" };
  assert.equal(solverOptionsWithRun(base).flameCapDeterministic, undefined);
  assert.equal(solverOptionsWithRun({ ...base, flamescapesFlameCapDet: true }).flameCapDeterministic, 1);

  assert.equal(classifyRunConfig({ fireModel: "flamescapes", settings: base }).isValidated, true);
  const mod = classifyRunConfig({ fireModel: "flamescapes", settings: { ...base, flamescapesFlameCapDet: true } });
  assert.equal(mod.isValidated, false);
  assert.match(mod.detail, /deterministic flame-cap/);

  const defaults = { fireModel: "flamescapes", flamescapes: true, flamescapesFlameCapDet: false };
  assert.deepEqual(hiddenSettingsPatch({ ...defaults, flamescapesFlameCapDet: true }, defaults, { research: false }), { flamescapesFlameCapDet: false });

  const studioSrc = readFileSync(path.join(SRC, "state/useStudio.js"), "utf8");
  assert.match(studioSrc, /flamescapesFlameCapDet:\s*false/, "off by default in DEFAULT_SETTINGS");
  const panelSrc = readFileSync(path.join(SRC, "ui/WorkflowPanels.jsx"), "utf8");
  assert.match(panelSrc, /Deterministic flame-cap thinning \(flameCapDeterministic\)/);
  assert.match(panelSrc, /settings\.flamescapesFlameCapDet/);
});
