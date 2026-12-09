import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";

import {
  SPECIES,
  createSolver,
  healthReadings,
  healthVerdict,
  maxFanSpeed,
  step,
} from "./flamescapes.js";
import { supported } from "./flamescapesGpu.js";
import { fansFor, runScene } from "./flamescapesRun.js";
import {
  collectSmokeExhaustDevices,
  resolveSmokeExhaustPlan,
  smokeControlLine,
  smokeExhaustCardLine,
} from "./smokeControl.js";
import { MATERIALS } from "./voxelize.js";
import { fuelsFor } from "./fireClasses.js";
import { RESEARCH_ONLY_SETTINGS, classifyRunConfig } from "./workflowMode.js";

/**
 * Build a small box grid with 1-cell solid walls/ceiling/floor and optional
 * open vent on the -x wall (i = 0, j = 1..2, k = 2..nz-3).
 */
function makeBoxScene({ nx = 8, ny = 8, nz = 8, h = 0.5, openVent = true, burnerKw = 0, fans = null } = {}) {
  const N = nx * ny * nz;
  const solid = new Uint8Array(N);
  const fraction = new Float32Array(N * MATERIALS);
  const at = (i, j, k) => i + nx * (j + ny * k);
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        const wall = i === 0 || i === nx - 1 || j === 0 || j === ny - 1 || k === 0 || k === nz - 1;
        if (!wall) continue;
        // Leave an opening through the -x wall near the floor for make-up air.
        if (openVent && i === 0 && j >= 1 && j <= 2 && k >= 2 && k <= nz - 3) continue;
        const c = at(i, j, k);
        solid[c] = 1;
        fraction[c * MATERIALS] = 1;
      }
    }
  }
  const grid = { nx, ny, nz, h, cells: N, origin: [0, 0, 0], axes: [0, 1, 2] };
  const burnerCell = at(Math.floor(nx / 2), 1, Math.floor(nz / 2));
  const { contentsFuel, ignitionFuel } = fuelsFor("A");
  const scene = {
    grid,
    fraction,
    solid,
    contents: { cells: [], masses: new Float32Array(0) },
    ignition: null,
    pilot: null,
    fuels: { contentsFuel, ignitionFuel },
    ...(burnerKw > 0
      ? {
          burner: {
            cells: [burnerCell],
            hrr: [
              [0, burnerKw * 1000],
              [60, burnerKw * 1000],
            ],
            radiantFraction: 0.2,
            rays: 0,
            fuel: contentsFuel,
          },
        }
      : {}),
    ...(fans ? { fans } : {}),
  };
  return { scene, at };
}

function ceilingPatchFaces(nx, ny, nz, at) {
  const ci = Math.floor(nx / 2);
  const ck = Math.floor(nz / 2);
  const j = ny - 2; // top open gas row under solid ceiling at j = ny - 1
  return [
    { cell: at(ci - 1, j, ck - 1), axis: 1, sign: 1 },
    { cell: at(ci, j, ck - 1), axis: 1, sign: 1 },
    { cell: at(ci - 1, j, ck), axis: 1, sign: 1 },
    { cell: at(ci, j, ck), axis: 1, sign: 1 },
  ];
}

function sameFloat32Bits(a, b) {
  assert.equal(a.length, b.length);
  const ua = new Uint32Array(a.buffer, a.byteOffset, a.length);
  const ub = new Uint32Array(b.buffer, b.byteOffset, b.length);
  for (let i = 0; i < ua.length; i += 1) {
    if (ua[i] !== ub[i]) return false;
  }
  return true;
}

function solverOpts(scene, extra = {}) {
  return {
    contentsFuel: scene.fuels.contentsFuel,
    ignitionFuel: scene.fuels.ignitionFuel,
    ...extra,
  };
}

test("fans off (omitted or empty) is bit-identical to baseline and keeps GPU support", () => {
  const { scene: base } = makeBoxScene({ burnerKw: 150 });
  const { scene: empty } = makeBoxScene({ burnerKw: 150, fans: [] });
  const simA = createSolver(base, solverOpts(base, { dt: 0.1, seed: 1, flameRadiantOnce: 1 }));
  const simB = createSolver(empty, solverOpts(empty, { dt: 0.1, seed: 1, flameRadiantOnce: 1 }));

  assert.equal(simA.fans, null);
  assert.equal(simB.fans, null);
  assert.deepEqual(Object.keys(simA.stats), Object.keys(simB.stats));

  for (let s = 0; s < 20; s += 1) {
    step(simA, 0.1);
    step(simB, 0.1);
  }
  assert.ok(sameFloat32Bits(simA.T, simB.T), "T must be bit-identical");
  assert.ok(sameFloat32Bits(simA.rho, simB.rho), "rho must be bit-identical");
  assert.ok(sameFloat32Bits(simA.Y, simB.Y), "Y must be bit-identical");
  assert.ok(sameFloat32Bits(simA.u, simB.u), "u must be bit-identical");
  assert.ok(sameFloat32Bits(simA.v, simB.v), "v must be bit-identical");
  assert.ok(sameFloat32Bits(simA.w, simB.w), "w must be bit-identical");
  assert.ok(sameFloat32Bits(simA.p, simB.p), "p must be bit-identical");

  // GPU supported() guard: allowed when fans off, disabled when fans present.
  const { scene: plainNoBurner } = makeBoxScene({ burnerKw: 0 });
  const { scene: withFan, at } = makeBoxScene({
    burnerKw: 0,
    fans: [{ faces: ceilingPatchFaces(8, 8, 8, (i, j, k) => i + 8 * (j + 8 * k)), flow: 1.0, start: 0 }],
  });
  assert.ok(at(0, 0, 0) === 0);
  const gpuOff = createSolver(plainNoBurner, solverOpts(plainNoBurner, { dt: 0.1 }));
  const gpuOn = createSolver(withFan, solverOpts(withFan, { dt: 0.1 }));
  assert.equal(supported(gpuOff), true);
  assert.equal(supported(gpuOn), false);
});

test("extract fan removes smoke/heat, draws make-up air only through open vent, and passes health guard", () => {
  for (const conserveMass of [0, 1]) {
    const { scene, at } = makeBoxScene({ nx: 8, ny: 8, nz: 8, h: 0.5, openVent: true, burnerKw: 120 });
    const faces = ceilingPatchFaces(8, 8, 8, at);
    scene.fans = [{ id: "EF-1", name: "Exhaust Fan 1", faces, flow: 1.5, start: 0 }];
    const sim = createSolver(scene, solverOpts(scene, { dt: 0.05, seed: 1, flameRadiantOnce: 1, conserveMass }));

    assert.ok(sim.fans);
    assert.equal(sim.fans.list.length, 1);
    assert.equal(sim.fans.list[0].area, 1.0); // 4 faces * 0.5^2

    for (let s = 0; s < 60; s += 1) step(sim, 0.05);

    // Every fan face holds exact prescribed upward velocity 1.5 / 1.0 = 1.5 m/s.
    for (let q = 0; q < sim.fans.list[0].faceIdx.length; q += 1) {
      const vf = sim.v[sim.fans.list[0].faceIdx[q]];
      assert.ok(Math.abs(vf - 1.5) < 1e-5, `expected fan face velocity 1.5, got ${vf}`);
    }

    // Volume extracted matches flow * elapsed active transport time (59 steps * 0.05 s = 2.95 s -> 4.425 m3).
    assert.ok(
      Math.abs(sim.stats.fanVolumeOut - 1.5 * 59 * 0.05) < 0.05,
      `fanVolumeOut=${sim.stats.fanVolumeOut} should match 4.425 m3 (conserveMass=${conserveMass})`,
    );
    assert.ok(sim.stats.fanMassOut > 4.0, "must extract positive gas mass");
    assert.ok(sim.stats.fanHeatOut > 0, "must extract positive sensible heat above ambient");
    assert.ok(sim.stats.fanSootOut > 0, "must extract positive soot mass");
    assert.ok(Math.abs(sim.stats.fanSpeciesOut[SPECIES.SOOT] - sim.stats.fanSootOut) < 1e-12);
    assert.equal(sim.stats.fanBlocked, 0);

    // Verify replacement air enters through the -x open vent (u > 0 into the box) while solid +x wall stays zero.
    const { nx, ny, nz } = sim.grid;
    let ventInflow = 0;
    for (let k = 2; k <= nz - 3; k += 1) {
      for (let j = 1; j <= 2; j += 1) {
        ventInflow += sim.u[0 + (nx + 1) * (j + ny * k)] * 0.5 * 0.5;
      }
    }
    assert.ok(ventInflow > 0.8, `expected positive make-up inflow through open vent, got ${ventInflow}`);
    // Solid +x wall faces must remain strictly zero.
    for (let k = 1; k < nz - 1; k += 1) {
      for (let j = 1; j < ny - 1; j += 1) {
        assert.equal(sim.u[nx - 1 + (nx + 1) * (j + ny * k)], 0);
      }
    }

    // Health verdict succeeds with fan heat accounting and catches synthetic phantom energy.
    const reading = healthReadings(sim, sim.grid, sim.P, sim.V);
    assert.equal(healthVerdict(reading, sim.stats.released + sim.stats.pilotHeat, sim.stats.fanHeatOut).ok, true);
    const bad = healthVerdict(reading, sim.stats.released + sim.stats.pilotHeat, 1e12);
    assert.equal(bad.ok, false);
    assert.equal(bad.reason, "energy");
  }
});

test("supply fan injects fresh ambient air and records signed negative fanMassOut", () => {
  const { scene, at } = makeBoxScene({ nx: 8, ny: 8, nz: 8, h: 0.5, openVent: true, burnerKw: 0 });
  const faces = ceilingPatchFaces(8, 8, 8, at);
  scene.fans = [{ id: "SF-1", faces, flow: -1.0, start: 0 }];
  const sim = createSolver(scene, solverOpts(scene, { dt: 0.05, seed: 1, conserveMass: 1 }));
  // Seed room with warm smoky gas before starting supply fan.
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === 2) continue;
    sim.T[c] = 350;
    sim.Y[c * 6 + SPECIES.SOOT] = 0.002;
  }
  const sootBefore = sim.Y[faces[0].cell * 6 + SPECIES.SOOT];
  for (let s = 0; s < 25; s += 1) step(sim, 0.05);

  assert.ok(sim.stats.fanVolumeOut < -1.0, "supply flow should record negative outward volume");
  assert.ok(sim.stats.fanMassOut < -1.0, "supply flow should record negative outward mass");
  assert.ok(sim.Y[faces[0].cell * 6 + SPECIES.SOOT] < sootBefore * 0.5, "supply air must dilute soot below fan");
  assert.ok(sim.T[faces[0].cell] < 320, "supply ambient air must cool cell below fan");
});

test("sealed enclosure clamps unbalanced extract fan to zero and allows balanced extract+supply", () => {
  const { scene: sealedExt, at } = makeBoxScene({ nx: 7, ny: 7, nz: 7, h: 0.5, openVent: false, burnerKw: 0 });
  sealedExt.fans = [{ faces: [{ cell: at(3, 5, 3), axis: 1, sign: 1 }], flow: 0.5, start: 0 }];
  const simUnbal = createSolver(sealedExt, solverOpts(sealedExt, { dt: 0.05 }));
  for (let s = 0; s < 10; s += 1) step(simUnbal, 0.05);
  assert.ok(simUnbal.stats.fanBlocked > 0, "unbalanced fan in sealed room must be blocked");
  assert.equal(simUnbal.stats.fanVolumeOut, 0, "no volume may be extracted from a sealed room without make-up");

  const { scene: sealedBal, at: at2 } = makeBoxScene({ nx: 7, ny: 7, nz: 7, h: 0.5, openVent: false, burnerKw: 0 });
  sealedBal.fans = [
    { faces: [{ cell: at2(2, 5, 3), axis: 1, sign: 1 }], flow: 0.5, start: 0 },
    { faces: [{ cell: at2(4, 5, 3), axis: 1, sign: 1 }], flow: -0.5, start: 0 },
  ];
  const simBal = createSolver(sealedBal, solverOpts(sealedBal, { dt: 0.05 }));
  for (let s = 0; s < 10; s += 1) step(simBal, 0.05);
  assert.equal(simBal.stats.fanBlocked, 0, "balanced supply+extract in sealed room should run unblocked");
  assert.ok(Math.abs(simBal.stats.fanVolumeOut) < 1e-6, "net volume change should be zero for balanced pair");
});

test("start delay (seconds) and first-smoke-detection trigger control fan activation", () => {
  // 1. Fixed time start delay = 1.0 s
  const { scene, at } = makeBoxScene({ nx: 7, ny: 7, nz: 7, h: 0.5, openVent: true, burnerKw: 0 });
  scene.fans = [{ faces: [{ cell: at(3, 5, 3), axis: 1, sign: 1 }], flow: 0.4, start: 1.0 }];
  const sim = createSolver(scene, solverOpts(scene, { dt: 0.1 }));
  for (let s = 0; s < 10; s += 1) step(sim, 0.1); // t goes 0.0 -> 1.0 (before activation at project of t=0.9)
  assert.equal(sim.stats.fanVolumeOut, 0);
  for (let s = 0; s < 10; s += 1) step(sim, 0.1);
  assert.ok(sim.stats.fanVolumeOut > 0.3, `expected activation after 1.0 s, got fanVolumeOut=${sim.stats.fanVolumeOut}`);

  // 2. Smoke detection trigger via runScene
  const { scene: detScene, at: atD } = makeBoxScene({ nx: 8, ny: 8, nz: 8, h: 0.5, openVent: true, burnerKw: 200 });
  detScene.ignition = { cell: atD(4, 1, 4), mass: 10, area: 1 };
  detScene.fans = [{ id: "EF-det", faces: ceilingPatchFaces(8, 8, 8, atD), flow: 1.0, start: "detection" }];
  const nodes = new Float32Array([2.0, 1.5, 2.0]);
  const res = runScene(detScene, {
    nodes,
    horizon: 15,
    frameSeconds: 3,
    dt: 0.05,
    particles: 0,
    smoke: false,
    solverOptions: { flameRadiantOnce: 1 },
  });
  assert.equal(res.health.ok, true);
  assert.ok(res.fans, "runScene should return fans summary when fans are configured");
  assert.ok(Number.isFinite(res.fans.detectedAt) && res.fans.detectedAt > 0, `expected finite detection time, got ${res.fans.detectedAt}`);
  assert.ok(res.fans.volumeOut > 0, "detection-triggered fan should extract after smoke detection");
  const plain = makeBoxScene().scene;
  assert.equal(maxFanSpeed(createSolver(plain, solverOpts(plain))), 0);
});

test("fansFor places world-space IFC fans on nearest ceiling solid face patch", () => {
  const { scene } = makeBoxScene({ nx: 8, ny: 8, nz: 8, h: 0.5, openVent: true });
  const built = fansFor(scene.grid, scene.solid, [
    { id: "F1", name: "Ceiling Fan", position: [2.0, 3.6, 2.0], flow: 2.5, start: "detection", area: 1.0 },
    { id: "F2", name: "Out of grid", position: [50, 50, 50], flow: 1.0, start: 0 },
  ]);
  assert.equal(built.placed, 1);
  assert.equal(built.outside, 1);
  assert.equal(built.list[0].faces.length, 4);
  for (const f of built.list[0].faces) {
    assert.equal(f.axis, 1);
    assert.equal(f.sign, 1);
  }
});

test("Step 2 UI settings, RUN_SETTINGS, assumption guard, and classifyRunConfig obey TASK-037 rules", () => {
  // Off by default, no silent default flow rate; wired into RUN_SETTINGS and PLAN_SETTINGS (not Research-only).
  const studioSrc = fs.readFileSync(new URL("../state/useStudio.js", import.meta.url), "utf8");
  assert.match(studioSrc, /flamescapesSmokeExhaust:\s*false,/);
  assert.match(studioSrc, /flamescapesSmokeExhaustFlow:\s*null,/);
  assert.match(studioSrc, /flamescapesSmokeExhaustStart:\s*"detection",/);
  const runBlock = studioSrc.match(/export const RUN_SETTINGS = \[([\s\S]*?)\];/)?.[1] || "";
  const planBlock = studioSrc.match(/export const PLAN_SETTINGS = \[([\s\S]*?)\];/)?.[1] || "";
  for (const key of ["flamescapesSmokeExhaust", "flamescapesSmokeExhaustFlow", "flamescapesSmokeExhaustStart", "flamescapesSmokeExhaustDelay"]) {
    assert.ok(runBlock.includes(`"${key}"`), `${key} must be in RUN_SETTINGS`);
    assert.ok(planBlock.includes(`"${key}"`), `${key} must be in PLAN_SETTINGS`);
    assert.ok(!RESEARCH_ONLY_SETTINGS.includes(key), `${key} must be in Advanced, not Research-only`);
  }
  const appSrc = fs.readFileSync(new URL("../App.jsx", import.meta.url), "utf8");
  assert.match(appSrc, /"smokeExhaust",\s*smokeExhaustPlan\.summary\.startMode/);

  // Device collection and assumption guard (never invents flow)
  const semantics = {
    smokeControl: {
      fans: [
        { id: 101, name: "SEF-1", smokeExtract: true, nominalAirFlowM3s: 12.5 },
        { id: 102, name: "SEF-2", smokeExtract: true, nominalAirFlowM3s: null },
      ],
      smokeDampers: [{ id: 201, name: "SD-1" }],
      smokeTerminals: [],
    },
  };
  const devices = collectSmokeExhaustDevices(semantics, []);
  assert.equal(devices.length, 2);
  const posMap = new Map([
    ["main:101", [2, 3.5, 2]],
    ["main:102", [4, 3.5, 2]],
  ]);

  // Missing assumed flow blocks execution
  const blocked = resolveSmokeExhaustPlan(devices, posMap, { enabled: true, assumedFlowM3s: null });
  assert.equal(blocked.ready, false);
  assert.equal(blocked.needsAssumedFlow, true);
  assert.equal(blocked.missingFlowCount, 1);

  // Explicit user assumption unblocks and appears on card wording
  const ready = resolveSmokeExhaustPlan(devices, posMap, { enabled: true, assumedFlowM3s: 8.0, startMode: "time", startDelayS: 15 });
  assert.equal(ready.ready, true);
  assert.equal(ready.needsAssumedFlow, false);
  assert.equal(ready.totalFlowM3s, 20.5);
  const cardLine = smokeExhaustCardLine(ready.summary);
  assert.match(cardLine, /2 fans, 20\.5 m3\/s total/);
  assert.match(cardLine, /1 from IFC; 1 assumed at 8 m3\/s each, not in IFC/);
  assert.match(cardLine, /starts at 15 s; runs on CPU/);

  // Active smoke exhaust changes damper-only note while keeping Step 1 note unchanged when off
  const scSummary = { fans: 2, smokeExtractFans: 2, fansWithFlow: 1, smokeDampers: 1, smokeTerminals: 0 };
  assert.match(smokeControlLine(scSummary, null), /smoke control is not simulated/);
  assert.equal(smokeControlLine(scSummary, ready.summary), "This model also has 1 smoke damper; smoke dampers are not simulated.");

  // classifyRunConfig keeps validated badge off and flags smoke exhaust on CPU when on
  const offCfg = classifyRunConfig({
    fireModel: "flamescapes",
    settings: { flamescapesSnapDoors: true, flamescapesVapourBurner: true, flamescapesSmokeExhaust: false },
  });
  assert.equal(offCfg.isValidated, true);
  const onCfg = classifyRunConfig({
    fireModel: "flamescapes",
    settings: { flamescapesSnapDoors: true, flamescapesVapourBurner: true, flamescapesSmokeExhaust: true },
  });
  assert.equal(onCfg.isValidated, false);
  assert.match(onCfg.detail, /smoke exhaust on CPU/i);
});
