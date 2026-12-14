/**
 * WebGPU burnerVapour and vapourMixing port checks (TASK-054, REPORT-044 F-01):
 * verifies that the GPU solver supports design-fire burnerVapour=1 with a 3rd
 * fuel table entry, exposes the burnerVapour/burnerVapourKind/vapourMixing
 * uniforms, handles vapour release inside fn burner() and FDS mixing inside
 * fn chemCell(), and rejects scenes exceeding MAX_FUELS.
 *
 * Run alone: node --test src/core/flamescapesGpu.burnerVapour.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { METHANE, createSolver } from "./flamescapes.js";
import { supported } from "./flamescapesGpu.js";
import { FUEL_VEC4, MAX_FUELS, PARAMS, PARAM_BYTES, PARAM_SCALARS, buildShader } from "./flamescapesGpu/kernels.js";
import { MATERIALS } from "./voxelize.js";

const WOOD = {
  heatOfCombustion: 17.5e6,
  yields: { co2: 1.27, co: 0.004, soot: 0.015 },
  embers: false,
  ignitionTemperature: 300,
};

const HEPTANE = {
  heatOfCombustion: 44.6e6,
  yields: { co2: 2.9, co: 0.008, soot: 0.0149 },
  embers: false,
  ignitionTemperature: 300,
};

function makeDesignBurnerScene({ fuel = WOOD } = {}) {
  const nx = 3, ny = 3, nz = 3, h = 0.4, N = nx * ny * nz;
  const grid = { nx, ny, nz, h, origin: [0, 0, 0], axes: [0, 1, 2], upAxis: "y", cells: N };
  const fraction = new Float32Array(N * MATERIALS);
  const solid = new Uint8Array(N);
  const c = 1 + nx * (0 + ny * 1);
  return {
    grid,
    fraction,
    solid,
    contents: { cells: [], masses: [] },
    ignition: null,
    pilot: null,
    burner: {
      cells: [c],
      hrr: [[0, 1e5], [60, 1e5]],
      radiantFraction: 0,
      design: true,
      fuel,
    },
  };
}

test("F-01: WebGPU supports burnerVapour=1 with 3rd fuel row and vapour burner shader", () => {
  const scene = makeDesignBurnerScene({ fuel: WOOD });
  const sim = createSolver(scene, {
    contentsFuel: WOOD,
    ignitionFuel: WOOD,
    burnerVapour: 1,
    leakage: [],
  });
  assert.equal(sim.fuels.length, 3, "burnerVapour=1 appends burner fuel at index 2");
  assert.equal(sim.burner.vapourKind, 2, "burner vapour uses fuel index 2");
  assert.equal(supported(sim), true, "design-fire burnerVapour=1 is supported on WebGPU");

  const gpuFuelRows = (PARAM_BYTES - PARAM_SCALARS * 4) / (FUEL_VEC4 * 16);
  const hasVapourParam = PARAMS.some(([name]) => /vapour|vapor/i.test(name));
  const wgsl = buildShader();
  const burnerMatch = wgsl.match(/fn\s+burner\s*\(\)\s*\{[\s\S]*?\n\}/);
  const kernelHandlesVapour = Boolean(burnerMatch && /vapour|vapor|SPECIES_FUEL|fuelVapour/i.test(burnerMatch[0]));

  assert.ok(
    gpuFuelRows >= sim.fuels.length && hasVapourParam && kernelHandlesVapour,
    `expected WebGPU fuel rows >= ${sim.fuels.length} (got ${gpuFuelRows}), hasVapourParam=${hasVapourParam}, kernelHandlesVapour=${kernelHandlesVapour}`,
  );
});

test("TASK-054: WebGPU fuel table, burner, and chemCell cover distinct burner fuels, vapourMixing, and MAX_FUELS guard", () => {
  assert.equal(MAX_FUELS, 3);
  const paramNames = new Set(PARAMS.map(([name]) => name));
  assert.ok(paramNames.has("burnerVapour"));
  assert.ok(paramNames.has("burnerVapourKind"));
  assert.ok(paramNames.has("vapourMixing"));

  // Distinct burner fuels (heptane and methane without ignitionTemperature) are supported
  for (const fuel of [HEPTANE, METHANE]) {
    const sim = createSolver(makeDesignBurnerScene({ fuel }), {
      contentsFuel: WOOD,
      ignitionFuel: WOOD,
      burnerVapour: 1,
      vapourMixing: 1,
      leakage: [],
    });
    assert.equal(sim.fuels.length, 3);
    assert.equal(supported(sim), true);
  }

  // Scenes exceeding MAX_FUELS are rejected defensively
  const over = createSolver(makeDesignBurnerScene({ fuel: WOOD }), {
    contentsFuel: WOOD,
    ignitionFuel: WOOD,
    burnerVapour: 1,
    leakage: [],
  });
  over.fuels.push(HEPTANE);
  assert.equal(supported(over), false);

  // WGSL shader contains burner vapour release, iVapour stamp, and vapourMixing rate
  const wgsl = buildShader();
  const burnerMatch = wgsl.match(/fn\s+burner\s*\(\)\s*\{[\s\S]*?\n\}/);
  assert.ok(burnerMatch, "fn burner() present in WGSL");
  assert.ok(/U\.burnerVapour/.test(burnerMatch[0]));
  assert.ok(/U\.burnerVapourKind/.test(burnerMatch[0]));
  assert.ok(/addGas\(c,\s*0u,\s*share\)/.test(burnerMatch[0]));
  assert.ok(/ci\[ix\(iVapour,\s*c\)\]\s*=\s*U\.burnerVapourKind/.test(burnerMatch[0]));

  const chemMatch = wgsl.match(/fn\s+chemCell\(c:\s*u32\)\s*->\s*vec2<f32>\s*\{[\s\S]*?\n\}/);
  assert.ok(chemMatch, "fn chemCell() present in WGSL");
  assert.ok(/U\.vapourMixing/.test(chemMatch[0]));
  assert.ok(/U\.burnerVapourKind/.test(chemMatch[0]));
});

test("TASK-103: WebGPU supports prescribed validation burner with golden-angle rays (with or without burnerVapour)", () => {
  const paramNames = new Set(PARAMS.map(([name]) => name));
  for (const p of ["burnerFuelKind", "burnerRays", "burnerDirsAt", "burnerAxis"]) {
    assert.ok(paramNames.has(p), `PARAMS missing ${p}`);
  }
  const makeValBurnerScene = (fuel, radiantFraction) => {
    const sc = makeDesignBurnerScene({ fuel });
    sc.burner.design = null;
    sc.burner.radiantFraction = radiantFraction;
    sc.burner.rays = 16;
    return sc;
  };
  for (const burnerVapour of [0, 1]) {
    for (const [fuel, rf] of [[METHANE, 0.2], [HEPTANE, 0.44]]) {
      const sim = createSolver(makeValBurnerScene(fuel, rf), {
        contentsFuel: WOOD,
        ignitionFuel: WOOD,
        burnerVapour,
        leakage: [],
      });
      assert.equal(supported(sim), true, `expected supported=true for burnerVapour=${burnerVapour} rf=${rf}`);
    }
  }
  const wgsl = buildShader();
  const burnerMatch = wgsl.match(/fn\s+burner\s*\(\)\s*\{[\s\S]*?\n\}/);
  assert.ok(burnerMatch, "fn burner() present in WGSL");
  assert.ok(/U\.burnerRays/.test(burnerMatch[0]));
  assert.ok(/march\(U\.burnerAxis/.test(burnerMatch[0]));
});
