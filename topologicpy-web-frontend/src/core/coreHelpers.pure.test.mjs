/**
 * Pure-function unit tests for small and thinly tested core helper modules:
 * measures.js, runTable.js, calibrationStatus.js, rsetPresets.js,
 * solverVersions.js, centroid.js, settingsMigration.js, fireClasses.js,
 * and runCache.js.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { gunzipSync } from "node:zlib";

import { GAS_MEASURES, SHOW_GROUPS, SMOKE_MEASURES, fittedHeatPeak, measureView } from "./measures.js";
import { runTableBlob, runTableChunks } from "./runTable.js";
import { TESTED_CELLS, VALIDATION, validationBefore, validationSummary } from "./calibrationStatus.js";
import { MEASURED_PRE, NO_RESPONSE_SOURCE, RSET_CRITERIA, RSET_PRESETS, criterionOf, measuredOf, presetOf } from "./rsetPresets.js";
import { SOLVERS, solverOptionsFor } from "./solverVersions.js";
import { centroidOf } from "./centroid.js";
import { GRID_POLICIES, HEAT_SCALES, SESSION_ONLY, SOLVER_NAMES, migrateSettings, withoutSessionOnly } from "./settingsMigration.js";
import { FIRE_CLASSES, FIRE_CLASS_KEYS, GROWTH_CLASSES, co2FromCarbon, designFireFor, fuelsFor, waterResponse } from "./fireClasses.js";
import { BUDGET, KEYED_SWITCHES, MAX_RUN, RUN_CACHE_VERSION, clearRuns, evictionPlan, fingerprint, readRun, runBytes, storedRuns, switchesKey, writeRun } from "./runCache.js";

test("measures.js covers heat, smoke, gas (with/without extras), tenability views and fittedHeatPeak", () => {
  assert.equal(SHOW_GROUPS.length, 4);
  assert.equal(Object.keys(SMOKE_MEASURES).length, 5);
  assert.equal(Object.keys(GAS_MEASURES).length, 3);

  // Heat fixed vs run-fitted
  const heatFixed = measureView({ flamescapesShow: "heat", flamescapesHeatScale: "fixed" }, false);
  assert.equal(heatFixed.kind, "heat");
  assert.equal(heatFixed.key, "heat");
  assert.equal(heatFixed.fit, false);
  const heatFit = measureView({ flamescapesShow: "heat", flamescapesHeatScale: "run" }, true);
  assert.equal(heatFit.key, "heat:fit");
  assert.equal(heatFit.fit, true);

  // Smoke measure and unknown fallback
  for (const key of Object.keys(SMOKE_MEASURES)) {
    const v = measureView({ flamescapesShow: "smoke", flamescapesSmokeMeasure: key }, false);
    assert.equal(v.kind, "smoke");
    assert.equal(v.key, `smoke:${key}`);
    assert.equal(v.legend.scale.length, 3);
  }
  const smokeFallback = measureView({ flamescapesShow: "smoke", flamescapesSmokeMeasure: "nonexistent" }, false);
  assert.equal(smokeFallback.legend.title, SMOKE_MEASURES.visibility.title);

  // Gases: CO, CO2 (falls back to CO without extras), O2 (with/without extras)
  const frame = {
    T: Float32Array.from([20, 80]),
    co: Float32Array.from([0, 1750]),
    co2: Float32Array.from([0, 2.5]),
    o2: Float32Array.from([20.9, 13.0]),
  };
  const coView = measureView({ flamescapesShow: "gases", flamescapesGasMeasure: "co" }, false);
  assert.equal(coView.kind, "levels");
  assert.equal(coView.key, "gases:co");
  assert.deepEqual([...coView.levels(frame)], [0, 0.5]);

  const co2Fallback = measureView({ flamescapesShow: "gases", flamescapesGasMeasure: "co2" }, false);
  assert.equal(co2Fallback.key, "gases:co");

  const co2View = measureView({ flamescapesShow: "gases", flamescapesGasMeasure: "co2" }, true);
  assert.equal(co2View.key, "gases:co2");
  assert.deepEqual([...co2View.levels(frame)], [0, 0.5]);

  const o2View = measureView({ flamescapesShow: "gases", flamescapesGasMeasure: "o2" }, true);
  assert.equal(o2View.key, "gases:o2");
  const o2Levels = o2View.levels(frame);
  assert.ok(Math.abs(o2Levels[0]) < 1e-6);
  assert.ok(Math.abs(o2Levels[1] - 1) < 1e-6);

  // Tenability view returns passed tenability index array unchanged
  const ten = measureView({ flamescapesShow: "tenability" }, true);
  assert.equal(ten.kind, "levels");
  assert.equal(ten.key, "tenability");
  const ti = Float32Array.from([0.1, 0.95]);
  assert.equal(ten.levels(frame, ti), ti);

  // fittedHeatPeak rounding & floor
  assert.equal(fittedHeatPeak(20), 30);
  assert.equal(fittedHeatPeak(25), 30);
  assert.equal(fittedHeatPeak(30.1), 40);
  assert.equal(fittedHeatPeak(NaN, 22), 32);
  assert.equal(fittedHeatPeak(Infinity, 20), 30);
});

test("runTable.js runTableBlob produces gzipped CSV matching runTableChunks", async () => {
  const run = {
    n: 2,
    frameSeconds: 5,
    points: Float32Array.from([0, 0, 0, 2, 0, 0]),
    kinds: Uint8Array.from([0, 2]),
    frames: [
      {
        time: 5,
        T: Float32Array.from([20, 22]),
        vis: Float32Array.from([100, 100]),
        co: Float32Array.from([0, 0]),
        soot: Float32Array.from([0, 0]),
        co2: Float32Array.from([0.04, 0.04]),
        o2: Float32Array.from([20.9, 20.9]),
      },
      {
        time: 10,
        T: Float32Array.from([45, 60]),
        vis: Float32Array.from([12, 4]),
        co: Float32Array.from([50, 120]),
        soot: Float32Array.from([30, 80]),
        co2: Float32Array.from([0.5, 1.2]),
        o2: Float32Array.from([20.1, 19.2]),
      },
    ],
  };
  const expectedCsv = [...runTableChunks(run)].join("");
  const { blob, extension } = await runTableBlob(run);
  assert.ok(blob instanceof Blob);
  assert.equal(extension, "csv.gz");
  const raw = Buffer.from(await blob.arrayBuffer());
  assert.equal(raw[0], 0x1f);
  assert.equal(raw[1], 0x8b);
  assert.equal(gunzipSync(raw).toString("utf8"), expectedCsv);
});

test("calibrationStatus.js validationSummary and validationBefore summarize tested cells and prior comparison", () => {
  const summary = validationSummary();
  assert.ok(summary.includes("eight test series"));
  for (const c of TESTED_CELLS) {
    assert.ok(summary.includes(c.toFixed(2)), `summary missing cell size ${c}`);
  }
  for (const v of VALIDATION) {
    assert.ok(summary.includes(v.quantity), `summary missing quantity ${v.quantity}`);
  }
  assert.ok(summary.includes("not calibrated on any"));

  const before = validationBefore();
  assert.ok(before.includes("2026-11-12"));
  assert.ok(before.includes("read "));
});

test("rsetPresets.js presetOf, measuredOf, criterionOf and cross-links pin occupancy presets", () => {
  assert.equal(presetOf("office").id, "office");
  assert.equal(presetOf("hotel").values.perfAlarm, 120);
  assert.equal(presetOf("unknown-id").id, "custom");
  assert.equal(presetOf("custom").values, null);

  for (const preset of RSET_PRESETS) {
    if (!preset.values) continue;
    assert.ok(preset.values.perfPre99 > preset.values.perfPre1);
    assert.ok(preset.values.perfOccupantArea > 0);
    const m = measuredOf(preset.values.perfMeasured);
    assert.ok(m !== null, `preset ${preset.id} references unknown measured cluster ${preset.values.perfMeasured}`);
    assert.ok(m.scale > 0 && m.shape > 0);
  }
  assert.equal(measuredOf("missing-cluster"), null);
  assert.equal(MEASURED_PRE.length, 9);

  assert.equal(criterionOf("base").factor, 2);
  assert.equal(criterionOf("sensitivity").factor, 1.2);
  assert.equal(criterionOf("percentile").factor, 1);
  assert.equal(criterionOf("unknown").id, RSET_CRITERIA[0].id);
  assert.ok(NO_RESPONSE_SOURCE.includes("ABCB FSVM"));
});

test("solverVersions.js SOLVERS are frozen and solverOptionsFor falls back to validated", () => {
  assert.equal(Object.isFrozen(SOLVERS), true);
  assert.equal(Object.isFrozen(SOLVERS.validated), true);
  assert.equal(Object.isFrozen(SOLVERS.previous.options), true);
  assert.deepEqual(solverOptionsFor("validated"), {});
  assert.deepEqual(solverOptionsFor("previous"), {
    conservative: 0,
    expansion: 0,
    vorticity: 10,
    cfl: 0,
    vorticityStep: 0,
  });
  assert.equal(solverOptionsFor("anything-else"), SOLVERS.validated.options);
  assert.equal(solverOptionsFor(undefined), SOLVERS.validated.options);
});

test("centroid.js centroidOf returns null for empty input and exact vertex mean across meshes", () => {
  assert.equal(centroidOf(null), null);
  assert.equal(centroidOf([]), null);
  assert.equal(centroidOf([{ positions: new Float32Array(0) }]), null);

  const c = centroidOf([
    { positions: Float32Array.from([0, 0, 0, 2, 4, 6]) },
    { positions: Float32Array.from([4, 2, 0]) },
  ]);
  assert.deepEqual(c, [2, 2, 2]);
});

test("settingsMigration.js migrateSettings and withoutSessionOnly sanitize stored keys", () => {
  assert.deepEqual(migrateSettings(null), {});
  assert.deepEqual(GRID_POLICIES, ["standard", "speed", "finest"]);
  assert.deepEqual(SOLVER_NAMES, ["validated", "previous"]);
  assert.deepEqual(HEAT_SCALES, ["fixed", "run"]);
  assert.deepEqual(SESSION_ONLY, ["crowd"]);

  // Legacy flamescapesGrid="finest" promotes when flamescapesGridPolicy absent; crowdStairRunner dropped.
  const m1 = migrateSettings({ flamescapesGrid: "finest", crowdStairRunner: true });
  assert.equal(m1.flamescapesGridPolicy, "finest");
  assert.equal("flamescapesGrid" in m1, false);
  assert.equal("crowdStairRunner" in m1, false);

  // Legacy "calibrated" grid policy sets calibrated flag and resets policy to "standard".
  const m2 = migrateSettings({ flamescapesGridPolicy: "calibrated" });
  assert.equal(m2.flamescapesCalibratedGrid, true);
  assert.equal(m2.flamescapesGridPolicy, "standard");

  // Unknown grid/solver/untilService/serviceResponse/servicePreset/heatScale dropped or reset.
  const m3 = migrateSettings({
    flamescapesGridPolicy: "ultra",
    flamescapesSolver: "bogus",
    flamescapesUntilService: "yes",
    flamescapesServiceResponse: -5,
    flamescapesServicePreset: "invalid",
    flamescapesHeatScale: "log",
  });
  assert.equal(m3.flamescapesGridPolicy, "standard");
  assert.equal("flamescapesSolver" in m3, false);
  assert.equal("flamescapesUntilService" in m3, false);
  assert.equal("flamescapesServiceResponse" in m3, false);
  assert.equal("flamescapesServicePreset" in m3, false);
  assert.equal("flamescapesHeatScale" in m3, false);

  // Pre-preset non-default service response becomes "custom".
  const m4 = migrateSettings({ flamescapesServiceResponse: 600 });
  assert.equal(m4.flamescapesServicePreset, "custom");

  // Valid settings pass through unchanged; withoutSessionOnly strips "crowd".
  const kept = withoutSessionOnly({ crowd: true, flamescapesSolver: "previous", flamescapesHeatScale: "run" });
  assert.deepEqual(kept, { flamescapesSolver: "previous", flamescapesHeatScale: "run" });
  assert.deepEqual(withoutSessionOnly(null), {});
});

test("fireClasses.js pure helpers (co2FromCarbon, waterResponse, fuelsFor, designFireFor) across all 6 classes", () => {
  assert.deepEqual(FIRE_CLASS_KEYS, ["A", "B", "C", "D", "K", "L"]);
  assert.ok(Math.abs(co2FromCarbon(0.444, 0.01, 0.015) - (44 / 12) * (0.444 - (12 / 28) * 0.01 - 0.015)) < 1e-12);
  assert.equal(co2FromCarbon(0.01, 0.05, 0.05), 0);

  assert.deepEqual(waterResponse(FIRE_CLASSES.A.fuel), { wets: true, evans: true, dry: false, note: null });
  assert.equal(waterResponse(FIRE_CLASSES.B.fuel).wets, false);
  assert.equal(waterResponse(FIRE_CLASSES.B.fuel).dry, true);
  assert.equal(waterResponse(FIRE_CLASSES.C.fuel).wets, true);
  assert.equal(waterResponse(FIRE_CLASSES.D.fuel).wets, false);
  assert.equal(waterResponse(FIRE_CLASSES.K.fuel).wets, false);
  assert.equal(waterResponse(FIRE_CLASSES.L.fuel).wets, false);

  // fuelsFor always pairs class A room contents with the chosen ignition class (fallback A).
  const fK = fuelsFor("K");
  assert.equal(fK.contentsFuel, FIRE_CLASSES.A.fuel);
  assert.equal(fK.ignitionFuel, FIRE_CLASSES.K.fuel);
  assert.equal(fuelsFor("Z").ignitionFuel, FIRE_CLASSES.A.fuel);

  // designFireFor returns alpha/growth for wettable solids and liquid pools, null for D, L, or "solver".
  assert.deepEqual(designFireFor("A"), { alpha: GROWTH_CLASSES.medium, growth: "medium" });
  assert.deepEqual(designFireFor("B"), { alpha: GROWTH_CLASSES["ultra-fast"], growth: "ultra-fast" });
  assert.deepEqual(designFireFor("K"), { alpha: GROWTH_CLASSES["ultra-fast"], growth: "ultra-fast" });
  assert.deepEqual(designFireFor("A", "fast"), { alpha: GROWTH_CLASSES.fast, growth: "fast" });
  assert.equal(designFireFor("A", "solver"), null);
  assert.equal(designFireFor("D"), null);
  assert.equal(designFireFor("L"), null);
  assert.equal(designFireFor("A", "not-a-growth"), null);
});

test("runCache.js pure helpers and graceful no-IndexedDB async fallbacks", async () => {
  assert.equal(RUN_CACHE_VERSION, 13);
  assert.ok(BUDGET > MAX_RUN);
  assert.ok(KEYED_SWITCHES.includes("thickWalls"));

  assert.deepEqual(switchesKey({}), []);
  assert.deepEqual(switchesKey({ gasRadiation: 1, thickWalls: true, unknownFlag: 1 }), [
    ["gasRadiation", 1],
    ["thickWalls", true],
  ]);

  const a = Float32Array.from([1, 2, 3, 4]);
  const b = Float32Array.from([1, 2, 3, 5]);
  const fpA = fingerprint([a, null]);
  assert.equal(fpA.length, 8);
  assert.equal(fpA, fingerprint([a]));
  assert.notEqual(fpA, fingerprint([b]));
  assert.equal(fingerprint([a], 2).length, 8);

  const bytes = runBytes([
    { T: new Float32Array(10), particles: { positions: new Float32Array(12), kinds: new Uint8Array(4) } },
  ]);
  assert.equal(bytes, 40 + 48 + 4);
  assert.equal(runBytes(null), 0);

  // LRU eviction drops oldest usedAt first until incoming fits in budget.
  const drop = evictionPlan(
    [
      { key: "k2", bytes: 40, usedAt: 200 },
      { key: "k1", bytes: 50, usedAt: 100 },
      { key: "k3", bytes: 30, usedAt: 300 },
    ],
    45,
    100,
  );
  assert.deepEqual(drop, ["k1", "k2"]);

  // Without IndexedDB in Node, async cache wrappers fail gracefully without throwing.
  assert.equal(await readRun("missing"), null);
  assert.equal(await writeRun("small", { info: {}, frames: [{ T: new Float32Array(4) }], result: {} }), false);
  // Oversized run (> MAX_RUN) rejected before attempting IDB open.
  assert.equal(await writeRun("huge", { info: {}, frames: [{ T: new Uint8Array(MAX_RUN + 1) }], result: {} }), false);
  assert.deepEqual(await storedRuns(), { count: 0, bytes: 0 });
  await assert.doesNotReject(() => clearRuns());
});
