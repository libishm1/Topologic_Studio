/**
 * Unit tests for flamescapesGpu/kernels.js (WGSL shader builder, buffer layouts,
 * kernel dispatch descriptors, fixed-point constants) and pure supported(sim)
 * gating in flamescapesGpu.js.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { WALL_NODES_MAX, createSolver } from "./flamescapes.js";
import { FIRE_CLASSES } from "./fireClasses.js";
import { supported } from "./flamescapesGpu.js";
import {
  AT,
  AT_FIELDS,
  B,
  CF,
  CF_FIELDS,
  CI,
  CI_FIELDS,
  CLAMP_SCALE,
  CTR,
  CTR_SIZE,
  DEP_CLAMP,
  DEP_JOULE,
  DEP_SCALE,
  EMBER_SCALE,
  FUEL_VEC4,
  HEAT_UNIT,
  KERNELS,
  MAX_FUELS,
  PARAMS,
  PARAM_BYTES,
  PARAM_SCALARS,
  PARTICLE_FLOATS,
  SUP,
  SWEEP_BYTES,
  SYS,
  WALL,
  WG,
  ZONE_BLOCKS,
  buildShader,
} from "./flamescapesGpu/kernels.js";

test("GPU uniform, field, counter, and fixed-point layout constants are self-consistent", () => {
  assert.equal(WG, 64);
  assert.equal(ZONE_BLOCKS, 32);
  assert.equal(FUEL_VEC4, 4);
  assert.equal(MAX_FUELS, 3);
  assert.equal(PARAM_SCALARS % 4, 0, "PARAMS scalars must pad to a 16-byte boundary");
  assert.ok(PARAM_SCALARS >= PARAMS.length);
  assert.equal(PARAM_BYTES, PARAM_SCALARS * 4 + MAX_FUELS * FUEL_VEC4 * 16);
  assert.equal(PARAM_BYTES % 16, 0);

  // Unique parameter names and valid WGSL scalar types.
  const paramNames = new Set();
  for (const [name, type] of PARAMS) {
    assert.ok(type === "u32" || type === "f32", `unexpected param type ${type} for ${name}`);
    assert.ok(!paramNames.has(name), `duplicate param ${name}`);
    paramNames.add(name);
  }

  assert.equal(Object.keys(CF).length, CF_FIELDS);
  assert.equal(Object.keys(CI).length, CI_FIELDS);
  assert.equal(Object.keys(AT).length, AT_FIELDS);
  assert.ok(Object.keys(CTR).length <= CTR_SIZE);
  assert.equal(HEAT_UNIT, 4);
  assert.equal(PARTICLE_FLOATS, 12);
  assert.equal(SWEEP_BYTES, 16);
  assert.deepEqual(WALL, { faces: 6, fixed: 9 });
  assert.deepEqual(SYS, { stride: 8, wet: 4 });
  assert.deepEqual(SUP, { tau: 0, tAct: 1, rate: 2, fields: 3, column: 4 });
  assert.equal(DEP_SCALE, 16384);
  assert.equal(EMBER_SCALE, 16);
  assert.equal(DEP_JOULE, 256);
  assert.equal(DEP_CLAMP, 16384);
  assert.equal(CLAMP_SCALE, 16);
});

test("KERNELS dispatch descriptors reference valid bindings and compute exact thread counts", () => {
  const validBindings = new Set(Object.values(B));
  const fullDims = {
    nx: 5, ny: 4, nz: 3, N: 60,
    nu: 72, nv: 75, nw: 80,
    cap: 1024, nNodes: 15, snapMax: 200,
    conservative: 0, sealedN: 2, zonesOn: 1,
    wallN: 12, sprayCols: 9, sysWet: 6, leakVentN: 3,
  };
  const offDims = {
    ...fullDims,
    conservative: 1, sealedN: 0, zonesOn: 0,
    wallN: 0, sprayCols: 0, sysWet: 0, leakVentN: 0,
  };

  const names = Object.keys(KERNELS);
  assert.ok(names.length >= 50, `expected >= 50 GPU kernels, got ${names.length}`);

  for (const name of names) {
    const spec = KERNELS[name];
    assert.ok(Array.isArray(spec.uses) && spec.uses.length > 0, `${name} must declare bindings`);
    assert.equal(spec.uses[0], B.U, `${name} must bind uniform U at slot 0`);
    for (const slot of spec.uses) {
      assert.ok(validBindings.has(slot), `${name} references unknown binding ${slot}`);
    }
    const tFull = spec.threads(fullDims);
    const tOff = spec.threads(offDims);
    assert.ok(Number.isInteger(tFull) && tFull >= 0, `${name} full threads invalid: ${tFull}`);
    assert.ok(Number.isInteger(tOff) && tOff >= 0, `${name} off threads invalid: ${tOff}`);
  }

  // Spot-check key thread formulas across feature toggles.
  assert.equal(KERNELS.advect.threads(fullDims), fullDims.nu + fullDims.nv + fullDims.nw + fullDims.N);
  assert.equal(KERNELS.advect.threads(offDims), offDims.nu + offDims.nv + offDims.nw);
  assert.equal(KERNELS.gsRed.threads(fullDims), Math.floor((fullDims.nx + 1) / 2) * fullDims.ny * fullDims.nz);
  assert.equal(KERNELS.buoyancy.threads(fullDims), fullDims.nv);
  assert.equal(KERNELS.sealedMean.threads(fullDims), 2 * WG);
  assert.equal(KERNELS.sealedMean.threads(offDims), 0);
  assert.equal(KERNELS.zonePartial.threads(fullDims), 2 * ZONE_BLOCKS * WG);
  assert.equal(KERNELS.zonePartial.threads(offDims), 0);
  assert.equal(KERNELS.zoneCommit.threads(fullDims), 2);
  assert.equal(KERNELS.zoneCommit.threads(offDims), 0);
  assert.equal(KERNELS.zoneCommitLeak.threads(fullDims), 2);
  assert.equal(KERNELS.zoneCommitLeak.threads(offDims), 0);
  assert.equal(KERNELS.zoneMassPartial.threads(fullDims), 2 * ZONE_BLOCKS * WG);
  assert.equal(KERNELS.zoneMassPartial.threads(offDims), 0);
  assert.equal(KERNELS.zoneMassCommit.threads(fullDims), 2);
  assert.equal(KERNELS.zoneMassCommit.threads(offDims), 0);
  assert.equal(KERNELS.walls.threads(fullDims), 12);
  assert.equal(KERNELS.walls.threads(offDims), 0);
  assert.equal(KERNELS.spray.threads(fullDims), 9);
  assert.equal(KERNELS.spray.threads(offDims), 0);
  assert.equal(KERNELS.systemsWet.threads(fullDims), 6);
  assert.equal(KERNELS.systemsWet.threads(offDims), 0);
  assert.equal(KERNELS.leakVent.threads(fullDims), 1);
  assert.equal(KERNELS.leakVent.threads(offDims), 0);
  assert.equal(KERNELS.leakVentDiv.threads(fullDims), 1);
  assert.equal(KERNELS.leakVentDiv.threads(offDims), 0);
  assert.equal(KERNELS.reduceFinish.threads(fullDims), WG);
  assert.equal(KERNELS.gather.threads(fullDims), fullDims.nNodes);
  assert.equal(KERNELS.snapshot.threads(fullDims), fullDims.snapMax);
  assert.equal(KERNELS.pilot.threads(fullDims), 1);
});

test("buildShader() emits well-formed WGSL containing every Param and every KERNELS entry point", () => {
  const wgsl = buildShader();
  assert.equal(typeof wgsl, "string");
  assert.ok(wgsl.length > 50000);
  assert.ok(wgsl.includes("struct Params {"));
  assert.ok(wgsl.includes(`const WALL_MAX: u32 = ${WALL_NODES_MAX}u;`));
  assert.ok(wgsl.includes(`const DEP_SCALE: f32 = ${DEP_SCALE}.0;`));
  assert.ok(wgsl.includes(`const DEP_JOULE: f32 = ${DEP_JOULE}.0;`));
  assert.ok(wgsl.includes(`const DEP_CLAMP: f32 = ${DEP_CLAMP}.0;`));
  assert.ok(wgsl.includes(`const EMBER_SCALE: f32 = ${EMBER_SCALE}.0;`));
  assert.ok(wgsl.includes(`${HEAT_UNIT}.0`));

  for (const [name, type] of PARAMS) {
    assert.ok(wgsl.includes(`${name}: ${type}`), `WGSL Params missing ${name}: ${type}`);
  }
  for (const name of Object.keys(KERNELS)) {
    const rx = new RegExp(`@compute\\s+@workgroup_size\\([^)]+\\)\\s+fn\\s+${name}\\(`);
    assert.ok(rx.test(wgsl), `WGSL missing @compute entry point fn ${name}`);
  }

  // Verify balanced braces and parentheses across the generated shader.
  let braces = 0;
  let parens = 0;
  for (let i = 0; i < wgsl.length; i += 1) {
    const ch = wgsl[i];
    if (ch === "{") braces += 1;
    else if (ch === "}") braces -= 1;
    else if (ch === "(") parens += 1;
    else if (ch === ")") parens -= 1;
    assert.ok(braces >= 0, `negative brace depth at char ${i}`);
    assert.ok(parens >= 0, `negative paren depth at char ${i}`);
  }
  assert.equal(braces, 0, "unbalanced braces in WGSL");
  assert.equal(parens, 0, "unbalanced parentheses in WGSL");
});

test("flamescapesGpu.supported(sim) accepts baseline solver and rejects unsupported GPU flags", () => {
  const grid = { nx: 3, ny: 3, nz: 3, h: 0.4, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: 27 };
  const makeSim = (opts = {}, sceneExtra = {}) => createSolver(
    { grid, fraction: new Float32Array(27 * 5), solid: new Uint8Array(27), ...sceneExtra },
    { contentsFuel: FIRE_CLASSES.A.fuel, ignitionFuel: FIRE_CLASSES.A.fuel, ...opts },
  );

  const baseSim = makeSim();
  assert.equal(supported(baseSim), true);
  baseSim.P.gasRadiation = 1;
  assert.equal(supported(baseSim), false);
  assert.equal(supported(makeSim({ oxygenLimit: 1 })), false);
  assert.equal(supported(makeSim({ twoStepCO: 1 })), false);
  assert.equal(supported(makeSim({ conserveMass: 1 })), false);
  assert.equal(supported(makeSim({ thickWalls: 1 })), false);
  assert.equal(supported(makeSim({ vapourRadiant: 1 })), false);
  assert.equal(supported(makeSim({ gasBurningFloor: 1 })), false);
  const withFans = makeSim();
  withFans.fans = { list: [{ faces: [{ cell: 13, axis: 1, sign: 1 }], flow: 0.5, start: 0 }] };
  assert.equal(supported(withFans), false);
  // Prescribed validation burner with golden-angle rays is supported when burnerFlameRays=0 and flameRadiantOnce=0 (TASK-103).
  assert.equal(supported(makeSim({}, { burner: { cells: [13], hrr: [[0, 10000]], radiantFraction: 0.3, rays: 8, diameter: 0.4 } })), true);
  // Prescribed burner with burnerFlameRays > 0 is rejected.
  assert.equal(supported(makeSim({ burnerFlameRays: 1 }, { burner: { cells: [13], hrr: [[0, 10000]], radiantFraction: 0.3, rays: 8, diameter: 0.4 } })), false);
  // Design burner with flameRadiantOnce > 0 and radiantFraction > 0 is rejected.
  const radDesign = makeSim({ flameRadiantOnce: 1 });
  radDesign.burner = { design: { alpha: 0.01 }, radiantFraction: 0.3 };
  assert.equal(supported(radDesign), false);
  // Timber wall lining and fuel inside a SOLID cell are rejected.
  const withTimber = makeSim();
  withTimber.wall = { timber: true };
  assert.equal(supported(withTimber), false);
  const solidFuel = makeSim();
  solidFuel.kind[0] = 2;
  solidFuel.fuelMass[0] = 0.5;
  assert.equal(supported(solidFuel), false);
});
