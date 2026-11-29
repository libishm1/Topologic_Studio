/**
 * The slower cases of the verification suite of calibration plan 16.61,
 * "Items 2 and 7" (tools/verification/lib/cases.mjs): cases 1, 2, 3, 7, 8 and
 * 9, each running its judged part alone, with the same rule for a KNOWN
 * FAILURE as the frontend's src/core/flamescapes.verification.test.mjs, which
 * holds the checks of the expected answers and cases 4, 5, 6 and 10 and runs with
 * npm test. This file takes several minutes (case 9 casts some 150 million
 * rays), so it is run by hand:
 *   node --test tools/verification/verification-suite.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { case1, case2, case3, case7, case8, case9 } from "./lib/cases.mjs";

const within = (x, lo, hi, what) => assert.ok(x >= lo && x <= hi, `${what}: ${x} outside ${lo} to ${hi}`);
const say = (r) => console.log(`case ${r.id}, ${r.name}: expected ${r.expected}; got ${r.got}; error ${r.error}; ${r.verdict}`);

test("16.61 case 1, the divergence after the pressure step: KNOWN FAILURE, recorded", () => {
  // Known failure: round three blocks the pressure step leaves 0.56 1/s in its first step and 0.078 1/s at the median, against the bound of 0.016 1/s.
  const r = case1({ recorded: false });
  say(r);
  assert.equal(r.verdict, "fail");
  // With no block the flow is uniform and the step leaves round-off only.
  assert.ok(r.details.largestEmpty <= r.details.bound, `empty: ${r.details.largestEmpty}`);
  within(r.details.largestWithBlocks, 0.3, 0.8, "largest divergence left with the blocks, 1/s");
  within(r.details.medianWithBlocks, 0.04, 0.12, "median divergence left with the blocks, 1/s");
});

test("16.61 case 2, a block carried by a uniform velocity: passes", () => {
  const r = case2({ recorded: false });
  say(r);
  assert.equal(r.verdict, "pass");
  // Recorded: the L2 error of the two slugs after 1 m, 0.045.
  within(r.details.l2, 0.03, 0.06, "L2 error");
});

test("16.61 case 3, solid-body rotation: the observed orders, recorded", () => {
  const r = case3({ recorded: false });
  say(r);
  assert.equal(r.verdict, "recorded");
  // Recorded: the scalar's order 1.88 and 1.68; the velocity's 0.45 and 0.60.
  for (const p of r.details.scalarOrder) within(p, 1.4, 2.1, "the scalar's order");
  for (const p of r.details.velocityOrderCourant025) within(p, 0.3, 0.8, "the velocity's order");
});

test("16.61 case 7, a reacting flow's species: KNOWN FAILURE, recorded", () => {
  // Known failure: every product is found 5.5 % short in the sealed room (oxygen's loss 5.8 % short) and 3.5 % short in the open, against 1 %.
  const r = case7();
  say(r);
  assert.equal(r.verdict, "fail");
  within(r.details.worstSealedPercent, 4.5, 7, "largest residual, sealed, %");
  within(r.details.worstOpenPercent, 2.5, 4.5, "largest residual, open, %");
});

test("16.61 case 8, a fire in a room with adiabatic walls: KNOWN FAILURE, recorded", () => {
  // Known failure: over 120 to 180 s the door and the vent carry out 1090 of 1200 kW, 9.2 % low, the room's gas still taking 82 kW.
  const r = case8({ recorded: false });
  say(r);
  assert.equal(r.verdict, "fail");
  within(r.details.errorPercent, -12, -6.5, "enthalpy flow's error, %");
});

test("16.61 case 9, radiation: KNOWN FAILURE, recorded", () => {
  // Known failure, with the default rays cast from the cells' centres: the box's factors 13 % low on average, the bead 8.4 K low, the layer 60 % high at an optical depth of 10 (and 5.3 % high at 1).
  const r = case9({ recorded: false });
  say(r);
  assert.equal(r.verdict, "fail");
  assert.deepEqual({ box: r.details.parts.box, bead: r.details.parts.bead, layer: r.details.parts.layer }, { box: false, bead: false, layer: false });
  within(r.details.at8Rays.boxMeanAbsErrorPercent, 11, 15, "the factors' mean error, %");
  within(r.details.at8Rays.beadErrorK, -10.5, -6.5, "the bead's error, K");
  within(r.details.at8Rays.layerLargestErrorPercent, 50, 70, "the layer's largest error, %");
});

