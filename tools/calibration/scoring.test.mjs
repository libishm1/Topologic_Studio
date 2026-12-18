import test from "node:test";
import assert from "node:assert/strict";
import { agreeOrUnsettled, deltaCensored, gateAtMost, medianCensored, signCensored, signCounts } from "./lib/scoring.mjs";

test("censored values rank above the observed ones and never vanish", () => {
  assert.equal(medianCensored([3, 1, null]), 3);
  assert.equal(medianCensored([1, null, Infinity]), Infinity);
  assert.equal(medianCensored([1, 2, 3, null]), 2.5);
  assert.equal(medianCensored([]), null);
});

test("sheltering that never turns untenable is the later time, not minus infinity", () => {
  assert.equal(signCensored(100, null), 1);
  assert.equal(deltaCensored(100, null), Infinity);
  assert.equal(deltaCensored(null, 100), -Infinity);
  assert.equal(deltaCensored(null, null), null);
});

test("the tie band turns small differences into ties", () => {
  assert.deepEqual(signCounts([[10, 10.4], [10, 12], [10, 8], [null, null]], 0.5), { pos: 1, neg: 1, ties: 2 });
});

test("a missing gate input fails, and a claim needs both readouts to agree", () => {
  assert.equal(gateAtMost(null, 1), false);
  assert.equal(gateAtMost(NaN, 1), false);
  assert.equal(gateAtMost(0.5, 1), true);
  assert.equal(agreeOrUnsettled("Settled sign", "Equivalent"), "Unsettled");
  assert.equal(agreeOrUnsettled("Equivalent", "Equivalent"), "Equivalent");
});
