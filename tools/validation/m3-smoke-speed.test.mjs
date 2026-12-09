import test from "node:test";
import assert from "node:assert/strict";
import { FREE_SPEED, SMOKE_SPEED, smokeSpeedFactor } from "../../topologicpy-web-frontend/src/core/crowd.js";
import { SIGN_CONSTANT } from "../../topologicpy-web-frontend/src/core/tenability.js";
import {
  M3_LABEL,
  frantzichNilsson2003Regression,
  fridolf2019Speed,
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

test("Stage M3 smoke speed runner verifies simulateCrowd, labels digitised figures, and marks held-out Seike 2017 not testable", () => {
  const report = runStageM3();
  assert.equal(report.basis, M3_LABEL);
  assert.equal(report.stageM3Verdict, "not testable");
  assert.equal(report.heldOutSeike2017.verdict, "not testable");
  assert.equal(report.heldOutSeike2017.testableBinsWithAtLeast10People, 0);

  // Every calibration row carries the mandatory digitised-figures label.
  for (const row of report.frantzichComparison) {
    assert.equal(row.basis, M3_LABEL);
  }
  for (const row of report.fridolfComparison) {
    assert.equal(row.basis, M3_LABEL);
    assert.equal(row.fridolf2019_errVsEq7Pct, 0);
  }

  // Verify FDS+Evac frantzichNilsson multiplier inflates speed ~68.6 % above raw Frantzich-Nilsson regression.
  const maeFN = report.calibrationSummary.frantzich2003MeanAbsErrPct.frantzichNilsson_crowdJsMultiplier;
  const maeF19 = report.calibrationSummary.frantzich2003MeanAbsErrPct.fridolf2019_C3;
  assert.ok(maeFN > 65 && maeFN < 72, `expected ~68.6% MAE for frantzichNilsson multiplier, got ${maeFN}`);
  assert.ok(maeF19 < 15, `expected <15% MAE for fridolf2019 (C=3), got ${maeF19}`);

  // End-to-end simulateCrowd smoke speed matches analytic factors within 1 %.
  assert.ok(report.simVerification.every((r) => r.matchesWithin1Pct));

  // Direct smoke-speed check at K = 2 /m against Frantzich and Nilsson regression.
  const fnAt2 = frantzichNilsson2003Regression(2.0);
  assert.ok(Math.abs(fnAt2 - 0.592) < 1e-6);
  const sim = measureSimSpeedInSmoke("fridolf2019", 2.0, FREE_SPEED);
  assert.ok(Math.abs(sim.simSpeedMps - 0.68) < 0.01);
});
