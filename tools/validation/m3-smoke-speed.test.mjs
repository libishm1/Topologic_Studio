import test from "node:test";
import assert from "node:assert/strict";
import { FREE_SPEED, SMOKE_SPEED, smokeSpeedFactor } from "../../topologicpy-web-frontend/src/core/crowd.js";
import { SIGN_CONSTANT } from "../../topologicpy-web-frontend/src/core/tenability.js";
import {
  M3_LABEL,
  frantzichNilsson2003Regression,
  fridolf2019Speed,
  loadSeike2017Data,
  measureSimSpeedInSmoke,
  runStageM3,
} from "./m3-smoke-speed.mjs";

test("SMOKE_SPEED.fridolf2019 matches Fridolf et al. (2019) Eq. 7 at FREE_SPEED = 1.19 m/s", () => {
  for (const V of [0.05, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]) {
    const K = SIGN_CONSTANT / V;
    const expected = fridolf2019Speed(V, FREE_SPEED);
    const actual = FREE_SPEED * smokeSpeedFactor(SMOKE_SPEED.fridolf2019, K);
    assert.ok(Math.abs(actual - expected) < 1e-6, `mismatch at V=${V}: actual=${actual}, expected=${expected}`);
  }
});

test("Seike et al. (2017) digitised dataset has n = 40 per bin and Fig. 7 histograms match Fig. 5 means within 0.02 m/s", () => {
  const data = loadSeike2017Data();
  assert.equal(data.basis, M3_LABEL);
  assert.equal(data.normalWalkingBins.length, 3);
  assert.equal(data.emergencyEvacuationBins.length, 3);

  for (const bin of data.normalWalkingBins) {
    assert.equal(bin.basis, M3_LABEL);
    assert.equal(bin.n, 40);
    const total = bin.histogramCounts.reduce((s, x) => s + x.count, 0);
    assert.equal(total, 40, `${bin.stage} histogram count sum must equal 40`);
    const histMean = bin.histogramCounts.reduce((s, x) => s + x.center_mps * x.count, 0) / total;
    assert.ok(Math.abs(histMean - bin.histogramMean_mps) < 1e-6);
    assert.ok(Math.abs(histMean - bin.meanSpeed_mps) <= 0.02, `${bin.stage} Fig. 7 mean ${histMean} vs Fig. 5 ${bin.meanSpeed_mps}`);
  }
});

test("Stage M3 runner scores Seike et al. (2017) held-out bins, labels digitised figures, and verifies simulateCrowd", () => {
  const report = runStageM3();
  assert.equal(report.basis, M3_LABEL);
  assert.equal(report.defaultsUnchanged, true);

  // Every calibration and held-out row carries the mandatory digitised-figures label.
  for (const row of report.frantzichComparison) assert.equal(row.basis, M3_LABEL);
  for (const row of report.fridolfComparison) {
    assert.equal(row.basis, M3_LABEL);
    assert.equal(row.fridolf2019_errVsEq7Pct, 0);
  }

  const ho = report.heldOutSeike2017;
  assert.equal(ho.basis, M3_LABEL);
  assert.equal(ho.testableBinsWithAtLeast10People, 3);
  for (const row of ho.normalWalkingPrimary.bins) {
    assert.equal(row.basis, M3_LABEL);
    assert.equal(row.testable, true);
    assert.equal(row.simCheck.frantzichNilsson.matchesWithin1Pct, true);
    assert.equal(row.simCheck.fridolf2019.matchesWithin1Pct, true);
  }
  for (const row of ho.emergencyEvacuationSecondary.bins) {
    assert.equal(row.basis, M3_LABEL);
    assert.equal(row.testable, true);
  }

  // Primary normal-walking held-out verdicts (low extinction Cs = 0.31 to 0.97 /m).
  assert.equal(ho.normalWalkingPrimary.summary.frantzichNilsson.verdict, "PASS");
  assert.equal(ho.normalWalkingPrimary.summary.frantzichNilsson.binsPassed, 3);
  assert.equal(ho.normalWalkingPrimary.summary.fridolf2019.verdict, "PASS");
  assert.equal(ho.normalWalkingPrimary.summary.fridolf2019.binsPassed, 3);
  assert.equal(ho.normalWalkingPrimary.summary.fridolf2019_C2.verdict, "FAIL");
  assert.equal(ho.normalWalkingPrimary.summary.fridolf2019_C2.binsPassed, 2);
  assert.equal(ho.normalWalkingPrimary.summary.akizukiDark.verdict, "FAIL");
  assert.equal(ho.normalWalkingPrimary.summary.akizukiDark.binsPassed, 0);

  // Secondary emergency-evacuation held-out verdicts (semi-jogging 1.46 to 1.83 m/s).
  assert.equal(ho.emergencyEvacuationSecondary.summary.frantzichNilsson.verdict, "FAIL");
  assert.equal(ho.emergencyEvacuationSecondary.summary.fridolf2019.verdict, "FAIL");
  assert.equal(ho.verdict.denseSmokeSlowingTested, false);

  // Calibration check preserved: FDS+Evac multiplier inflates dense-smoke speeds ~68.6 %, fridolf2019 < 15 %.
  const maeFN = report.calibrationSummary.frantzich2003MeanAbsErrPct.frantzichNilsson_crowdJsMultiplier;
  const maeF19 = report.calibrationSummary.frantzich2003MeanAbsErrPct.fridolf2019_C3;
  assert.ok(maeFN > 65 && maeFN < 72, `expected ~68.6% MAE for frantzichNilsson multiplier, got ${maeFN}`);
  assert.ok(maeF19 < 15, `expected <15% MAE for fridolf2019 (C=3), got ${maeF19}`);

  // End-to-end simulateCrowd smoke speed matches analytic factors within 1 %.
  assert.ok(report.simVerification.every((r) => r.matchesWithin1Pct));
  assert.ok(Math.abs(frantzichNilsson2003Regression(2.0) - 0.592) < 1e-6);
  const sim = measureSimSpeedInSmoke("fridolf2019", 2.0, FREE_SPEED);
  assert.ok(Math.abs(sim.simSpeedMps - 0.68) < 0.01);
});
