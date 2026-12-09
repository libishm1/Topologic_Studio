/**
 * Targeted unit tests for Stage M2 pre-movement calibration and held-out
 * scoring (tools/validation/m2-premovement.mjs). Pure computation (~0.3 s).
 *
 *   node --test tools/validation/m2-premovement.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { analyticQuantiles, evaluatePerPerson, quantile, readHeldOutCsv, runCalibrationAudit, sampleModel, scoreBand } from "./m2-premovement.mjs";
import { MEASURED_PRE, measuredOf } from "../../topologicpy-web-frontend/src/core/rsetPresets.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));

test("crowd.js drawPreMovement reproduces every MEASURED_PRE Weibull p50 and p90 within 2 %", () => {
  for (const m of MEASURED_PRE) {
    const a = analyticQuantiles({ scale: m.scale, shape: m.shape });
    const mc = sampleModel({ scale: m.scale, shape: m.shape }, { draws: 40000, seed: 12345 });
    const sc = scoreBand(mc.p50, mc.p90, a.p50, a.p90);
    assert.ok(Math.abs(sc.err50Pct) < 2.0, `${m.id} p50 error ${sc.err50Pct}%`);
    assert.ok(Math.abs(sc.err90Pct) < 2.0, `${m.id} p90 error ${sc.err90Pct}%`);
    assert.equal(sc.verdict, "pass");
  }
});

test("calibration audit flags PD 7974-6 design tail shortfall vs Lovreglio 2019 and passes library false-alarm cross-check", () => {
  const res = runCalibrationAudit({ draws: 30000, seed: 20261208 });
  const office = res.designVsLovreglio.find((r) => r.preset === "office");
  assert.ok(office);
  assert.equal(office.designScoreVsLovreglio.pass50, true, "office median matches business-1 within 20 %");
  assert.equal(office.designScoreVsLovreglio.pass90, false, "office design p90 underpredicts business-1 p90 by >30 %");
  assert.equal(office.designScoreVsLovreglio.verdict, "fail");
  assert.equal(office.weibullSamplerScore.verdict, "pass");
  const libFalse = res.libraryCrossChecks.find((c) => c.target === "library-false-alarm");
  assert.equal(libFalse.score.verdict, "pass");
});

test("evaluatePerPerson scores Addendum 1 bands and attaches N=34 small-tail note", () => {
  const sample34 = Array.from({ length: 34 }, (_, i) => 20 + i * 5);
  const p50 = quantile(sample34, 0.5);
  const p90 = quantile(sample34, 0.9);
  assert.equal(p50, 102.5);
  assert.ok(Math.abs(p90 - 168.5) < 0.01);
  const ev = evaluatePerPerson({ scale: 110, shape: 2.0 }, sample34, { draws: 20000, seed: 7 });
  assert.equal(ev.n, 34);
  assert.match(ev.score.note, /N=34/);
  assert.match(ev.score.note, /3 people/);
  assert.equal(ev.score.verdict, "pass");
  const evFail = evaluatePerPerson({ scale: 300, shape: 2.0 }, sample34, { draws: 20000, seed: 7 });
  assert.equal(evFail.score.verdict, "fail");
});

test("Geoerg et al. (2025) Table 4 held-out CSV loads 18 valid pre-movement times and scores cleanly", () => {
  const csvPath = path.join(HERE, "data", "m2-geoerg2025-table4.csv");
  const vals = readHeldOutCsv(csvPath);
  assert.equal(vals.length, 18, "18 of 26 tabulated resident rows have recorded preparation times (8 GF rows blank)");
  assert.equal(Math.min(...vals), 2);
  assert.equal(Math.max(...vals), 905);
  assert.equal(quantile(vals, 0.5), 103.5);
  assert.ok(Math.abs(quantile(vals, 0.9) - 730.6) < 0.01);

  const res1 = measuredOf("residential-1");
  const ev = evaluatePerPerson({ scale: res1.scale, shape: res1.shape }, vals, { draws: 50000, seed: 20261208 });
  assert.equal(ev.n, 18);
  assert.equal(ev.measured.mean, 282.33);
  assert.equal(ev.measured.p50, 103.5);
  assert.equal(ev.measured.p90, 730.6);
  assert.equal(ev.score.verdict, "fail");
  assert.match(ev.score.note, /N=18/);
  assert.match(ev.score.note, /2 people/);

  // Sensitivity reconciling Participant ID 17 (printed 341 s > total 110 s; total - horizontal = 13 s, matching p. 4324 mean 264 s).
  const reconciled = vals.map((x) => (x === 341 ? 13 : x));
  const evRec = evaluatePerPerson({ scale: res1.scale, shape: res1.shape }, reconciled, { draws: 50000, seed: 20261208 });
  assert.equal(evRec.measured.mean, 264.11);
  assert.equal(evRec.measured.p50, 62.5);
  assert.equal(evRec.measured.p90, 730.6);
  assert.equal(evRec.score.pass50, true, "reconciled median 62.5 s matches residential-1 p50 ~63.6 s within 20 %");
  assert.equal(evRec.score.pass90, false, "assisted tail p90 730.6 s remains >30 % above residential-1 p90");
  assert.equal(evRec.score.verdict, "fail");
});
