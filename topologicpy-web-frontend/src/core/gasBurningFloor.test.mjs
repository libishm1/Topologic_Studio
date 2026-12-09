import assert from "node:assert/strict";
import test from "node:test";

import * as FC from "./fireClasses.js";
import * as F from "./flamescapes.js";
import * as FG from "./flamescapesGpu.js";

function tinyRoomScene() {
  const nx = 6, ny = 6, nz = 6, h = 0.34;
  const N = nx * ny * nz;
  const grid = { nx, ny, nz, h, cells: N, origin: [0, 0, 0] };
  const solid = new Uint8Array(N);
  const at = (i, j, k) => i + nx * (j + ny * k);
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        if (i === 0 || i === nx - 1 || j === 0 || j === ny - 1 || k === 0 || k === nz - 1) {
          solid[at(i, j, k)] = 1;
        }
      }
    }
  }
  // Open doorway cell so pressure stays vented
  solid[at(nx - 1, 1, 2)] = 0;
  solid[at(nx - 1, 2, 2)] = 0;

  const fraction = new Float32Array(N * 5);
  for (let c = 0; c < N; c += 1) if (solid[c]) fraction[c * 5] = 1;

  const ignCell = at(1, 1, 2);
  const farCell = at(3, 1, 2);
  const fuels = FC.fuelsFor("A");
  return {
    ignCell,
    farCell,
    fuels,
    scene: {
      grid,
      fraction,
      solid,
      contents: { cells: [farCell], masses: Float32Array.from([5.0]) },
      ignition: { cell: ignCell, mass: 1.0, area: h * h },
      pilot: { cells: [ignCell], temperature: 900, duration: 30 },
      burner: null,
      fuels,
    },
  };
}

test("gasBurningFloor defaults to 0, preserves default output bit-for-bit, and guards WebGPU", () => {
  assert.equal(F.DEFAULTS.gasBurningFloor, 0);
  const { fuels, scene } = tinyRoomScene();
  const baseOpts = { contentsFuel: fuels.contentsFuel, ignitionFuel: fuels.ignitionFuel, seed: 1 };
  const a = F.createSolver(scene, baseOpts);
  const b = F.createSolver(scene, { ...baseOpts, gasBurningFloor: 0 });
  const c = F.createSolver(scene, { ...baseOpts, gasBurningFloor: 1 });
  assert.equal(FG.supported(c), false);

  for (let k = 0; k < 20; k += 1) {
    F.step(a, 0.1);
    F.step(b, 0.1);
  }
  assert.equal(a.stats.released, b.stats.released);
  assert.deepEqual(Array.from(a.ignitedAt), Array.from(b.ignitedAt));
  assert.deepEqual(Array.from(a.T), Array.from(b.T));
});

test("gasBurningFloor=1 suppresses trace sub-threshold gas puffs while allowing strong gas flames", () => {
  const { farCell, fuels, scene } = tinyRoomScene();
  const baseOpts = { contentsFuel: fuels.contentsFuel, ignitionFuel: fuels.ignitionFuel, seed: 1, burningFlux: 1000 };
  const off = F.createSolver(scene, { ...baseOpts, gasBurningFloor: 0 });
  const on = F.createSolver(scene, { ...baseOpts, gasBurningFloor: 1 });

  // Sub-threshold trace vapour puff (Y_FUEL = 1e-6, T = 950 K): dF > 1e-12 kg, heat (~0.3 J) << burningFlux*area*dt (~23 J).
  for (const sim of [off, on]) {
    sim.Y[farCell * F.NS + F.SPECIES.FUEL] = 1e-6;
    sim.T[farCell] = 950;
  }
  F.step(off, 0.1);
  F.step(on, 0.1);

  assert.ok(Number.isFinite(off.ignitedAt[farCell]), "default (gasBurningFloor=0) triggers ignitedAt on trace gas puff");
  assert.equal(on.ignitedAt[farCell], Infinity, "gasBurningFloor=1 must not trigger ignitedAt below burningFlux");
  assert.equal(on.burning[farCell], 0, "gasBurningFloor=1 must not set burning[c]=1 below burningFlux");

  // Above-threshold gas flame (Y_FUEL = 0.01, T = 950 K): heat (~3,000 J) >> burningFlux*area*dt (~23 J).
  const strong = F.createSolver(scene, { ...baseOpts, gasBurningFloor: 1 });
  strong.Y[farCell * F.NS + F.SPECIES.FUEL] = 0.01;
  strong.T[farCell] = 950;
  F.step(strong, 0.1);
  assert.ok(Number.isFinite(strong.ignitedAt[farCell]), "gasBurningFloor=1 must allow ignitedAt above burningFlux");
  assert.equal(strong.burning[farCell], 1, "gasBurningFloor=1 must set burning[c]=1 above burningFlux");
});
