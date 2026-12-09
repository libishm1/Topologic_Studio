/**
 * Unit tests for TASK-049 packaged held-out retest datasets
 * (tools/validation/heldout-retest-data.mjs and tools/validation/data/*.json).
 * Pure data/schema/physics-identity verification (~0.1 s; zero solver runs).
 *
 *   node --test tools/validation/heldout-retest-data.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import {
  FORBIDDEN_LICENCE_RE,
  HELDOUT_DATASET_CATALOG,
  M2_PACKAGING_STATUS,
  PERMISSIVE_LICENCES,
  getHeldOutFilePath,
  loadAllHeldOutDatasets,
  loadHeldOutDataset,
  loadStageM1HeldOut,
  loadStageVHeldOut,
  validateHeldOutDataset,
} from "./heldout-retest-data.mjs";

test("all 8 packaged held-out datasets pass schema, provenance, permissive-licence, and compact-size checks", () => {
  const all = loadAllHeldOutDatasets();
  assert.equal(all.length, 8);
  assert.equal(loadStageVHeldOut().length, 3);
  assert.equal(loadStageM1HeldOut().length, 5);

  for (const entry of HELDOUT_DATASET_CATALOG) {
    const fp = getHeldOutFilePath(entry.id);
    const bytes = statSync(fp).size;
    assert.ok(bytes > 500 && bytes < 100_000, `${entry.file} must be a compact numeric summary table (got ${bytes} B)`);

    const raw = readFileSync(fp, "utf8");
    assert.equal(raw.includes("\u2014"), false, `${entry.file} must not contain em dashes`);
    assert.equal(raw.includes("\u2013"), false, `${entry.file} must not contain en dashes`);
    assert.equal(/[A-Za-z]:\\|\/home\/|\/Users\//.test(raw), false, `${entry.file} must not contain local absolute paths`);
    assert.equal(FORBIDDEN_LICENCE_RE.test(raw), false, `${entry.file} must not carry NC-ND or proprietary licence text`);

    const ds = loadHeldOutDataset(entry.id);
    const res = validateHeldOutDataset(ds, entry);
    assert.equal(res.ok, true, `${entry.id} failed validation: ${res.errors.join("; ")}`);
    assert.equal(PERMISSIVE_LICENCES.has(ds.licence), true);
  }
});

test("M2 packaging status explicitly documents zero new M2 files due to NC-ND exclusion and anti-bot/paywall blocks", () => {
  assert.equal(M2_PACKAGING_STATUS.stage, "M2");
  assert.equal(M2_PACKAGING_STATUS.packagedDatasets, 0);
  assert.ok(M2_PACKAGING_STATUS.excludedNcNdDois.includes("10.1016/j.firesaf.2023.103798"));
  assert.ok(M2_PACKAGING_STATUS.blockedDois.includes("10.1007/s10694-019-00881-1"));
  assert.ok(M2_PACKAGING_STATUS.blockedDois.includes("10.1016/j.firesaf.2021.103403"));
  for (const entry of HELDOUT_DATASET_CATALOG) {
    assert.notEqual(entry.stage, "M2", "no NC-ND or unverified M2 table may be packaged into tools/validation/data/");
  }
});

test("V-01 Boerger 2022 MIREX has 11 dual-height runs with exact Beer-Lambert obscuration identity and vertical stratification", () => {
  const ds = loadHeldOutDataset("v2-boerger2022-mirex");
  assert.equal(ds.doi, "10.5281/zenodo.7016689");
  assert.equal(ds.runs.length, 11);
  assert.equal(ds.summary.heptaneRuns, 9);
  assert.equal(ds.summary.heptaneTolueneRuns, 2);
  assert.ok(ds.summary.heptanePeakK_z330_mean > ds.summary.heptanePeakK_z230_mean);
  assert.ok(ds.summary.heptanePeakK_z230_mean > ds.summary.heptanePeakK_zLow_mean);
  assert.ok(ds.summary.heptaneLowerToUpperRatio_mean > 0.2 && ds.summary.heptaneLowerToUpperRatio_mean < 0.8);

  for (const r of ds.runs) {
    for (const ch of [r.mirex1_ceiling, r.mirex2_upper, r.mirex3_lower]) {
      assert.ok(ch.peakExtinction_per_m > 0);
      const expectedObs = 100 * (1 - Math.exp(-ch.peakExtinction_per_m));
      assert.ok(Math.abs(ch.peakObscuration_pct_per_m - expectedObs) < 0.05, `${r.run} obscuration conversion mismatch`);
    }
  }
});

test("V-02 NIST Smoke Alarms has 8 residential tests, 107 clean + 2 NIST drift-excluded channels, and exact OD-to-K conversion", () => {
  const ds = loadHeldOutDataset("v2-nist-smoke-alarms");
  assert.equal(ds.doi, "10.6028/NIST.TN.1455-1r2008");
  assert.equal(ds.tests.length, 8);
  assert.equal(ds.summary.totalSmokeChannels, 109);
  assert.equal(ds.summary.cleanSmokeChannels, 107);
  assert.equal(ds.summary.driftExcludedChannels, 2);

  let driftCount = 0;
  for (const t of ds.tests) {
    assert.ok(t.channels.length >= 10);
    for (const ch of t.channels) {
      if (ch.excludedDrift) driftCount += 1;
      const expectedK = Math.LN10 * ch.peakOpticalDensity_OD_per_m;
      assert.ok(Math.abs(ch.peakExtinction_per_m - expectedK) < 0.002, `${t.test} ${ch.channel} OD->K mismatch`);
      const expectedObs = 100 * (1 - Math.pow(10, -ch.peakOpticalDensity_OD_per_m));
      assert.ok(Math.abs(ch.peakObscuration_pct_per_m - expectedObs) < 0.05, `${t.test} ${ch.channel} OD->obs mismatch`);
    }
  }
  assert.equal(driftCount, 2);
});

test("V-03 Cheung 2026 Jin visibility reappraisal spans 5.5, 10.5, 15.5 m and consistent K*V products", () => {
  const ds = loadHeldOutDataset("v3-cheung2026-jin-visibility");
  assert.equal(ds.doi, "10.5281/zenodo.22299855");
  assert.deepEqual(ds.summary.distancesM, [5.5, 10.5, 15.5]);
  assert.equal(ds.summary.totalVisibleThresholdRows, 136);
  assert.equal(ds.summary.plumeGraphSignConstant, 3.0);
  assert.ok(ds.summary.overallProductKV_median > 5 && ds.summary.overallProductKV_median < 12);

  for (const g of ds.byDistanceAndAmbientLight) {
    assert.ok(g.n >= 1);
    const expectedMid = g.extinctionMedian_per_m * g.visibilityDistance_m;
    assert.ok(Math.abs(g.productKV_median - expectedMid) < 0.02, `${g.sheet} K*V mismatch`);
    assert.ok(g.productKV_min <= g.productKV_median && g.productKV_median <= g.productKV_max);
  }
});

test("M1 held-out datasets preserve Js = J/w, ordered 10-90 % bands, and expected pace/heterogeneity ordering", () => {
  // M1-01 CTU 25-Representation
  const ctu = loadHeldOutDataset("m1-ctu2026-representation");
  assert.equal(ctu.runs.length, 11);
  assert.equal(ctu.summary.controlRuns, 2);
  assert.equal(ctu.summary.heterogeneousRuns, 9);
  assert.ok(ctu.summary.controlSpecificFlowMean > ctu.summary.heterogeneousSpecificFlowMean);
  for (const r of ctu.runs) {
    assert.ok(Math.abs(r.specificFlow - r.flowPerS / r.widthM) < 0.005);
    assert.ok(r.band10to90[0] <= r.band10to90[1]);
  }

  // M1-02 LEMTA 146 drills
  const lemta = loadHeldOutDataset("m1-lemta2023-evacuations");
  assert.equal(lemta.summary.totalDrills, 146);
  assert.equal(lemta.multiCompartmentRuns.length, 6);
  assert.equal(lemta.singleRoom10pRuns.length, 20);
  assert.ok(lemta.summary.multi60pSingleExitSpecificFlowMean > 1.2 && lemta.summary.multi60pSingleExitSpecificFlowMean < 2.2);

  // M1-03 Wuppertal crowdqueue motivation ordering (h0 > h-)
  const wup = loadHeldOutDataset("m1-wuppertal2018-crowdqueue");
  assert.equal(wup.runs.length, 24);
  assert.equal(
    wup.summary.extremeMotivation_hPlus_runs + wup.summary.highMotivation_h0_runs + wup.summary.normalMotivation_hMinus_runs,
    24,
  );
  assert.ok(wup.summary.highMotivation_h0_specificFlowMean > wup.summary.normalMotivation_hMinus_specificFlowMean);
  for (const r of wup.runs) {
    assert.ok(Math.abs(r.specificFlow - r.flowPerS / r.bottleneckWidthM) < 0.01);
    assert.ok(r.band10to90[0] <= r.band10to90[1]);
  }

  // M1-04 BaSiGo 2013 corridor monotonic speed drop from free flow to congested density
  const basigo = loadHeldOutDataset("m1-basigo2013-corridor");
  assert.equal(basigo.runs.length, 9);
  assert.equal(basigo.bins.length, 14);
  assert.ok(basigo.bins[0].median > 1.0, "low-density free speed should exceed 1.0 m/s");
  assert.ok(basigo.bins[basigo.bins.length - 1].median < 0.3, "high-density speed at 3.25 to 3.5 p/m2 should drop below 0.3 m/s");
  for (const b of basigo.bins) {
    assert.ok(b.p10 <= b.median && b.median <= b.p90);
    assert.ok(Math.abs(b.specificFlowMedian - b.densityMid * b.median) < 0.01);
  }

  // M1-05 Ottawa 2022 pace & mobility-profile ordering (urgent > baseline; Control > Luggage > Wheelchair)
  const ott = loadHeldOutDataset("m1-ottawa2022-bottleneck");
  assert.equal(ott.summary.totalReducedRuns, 200);
  assert.equal(ott.controlRuns.length, 67);
  assert.ok(ott.summary.controlUrgentSpecificFlowMean > ott.summary.controlBaselineSpecificFlowMean);
  const byKey = new Map(ott.byCondition.map((c) => [`${c.mobilityProfile}:${c.pace}`, c]));
  assert.ok(byKey.get("Control:baseline").specificFlow_mean > byKey.get("Luggage:baseline").specificFlow_mean);
  assert.ok(byKey.get("Luggage:baseline").specificFlow_mean > byKey.get("Wheelchair:baseline").specificFlow_mean);
  assert.ok(byKey.get("Control:urgent").specificFlow_mean > byKey.get("Luggage:urgent").specificFlow_mean);
  assert.ok(byKey.get("Luggage:urgent").specificFlow_mean > byKey.get("Wheelchair:urgent").specificFlow_mean);
});

test("validateHeldOutDataset rejects NC-ND licences and missing provenance fields", () => {
  const sample = structuredClone(loadHeldOutDataset("m1-ctu2026-representation"));
  sample.licence = "CC BY-NC-ND 4.0";
  const res = validateHeldOutDataset(sample);
  assert.equal(res.ok, false);
  assert.ok(res.errors.some((e) => /Forbidden non-permissive licence/.test(e)));

  const sample2 = structuredClone(loadHeldOutDataset("v2-boerger2022-mirex"));
  sample2.doi = "not-a-doi";
  sample2.role = "calibration";
  const res2 = validateHeldOutDataset(sample2);
  assert.equal(res2.ok, false);
  assert.ok(res2.errors.some((e) => /Invalid DOI/.test(e)));
  assert.ok(res2.errors.some((e) => /Expected role "held_out"/.test(e)));
});
