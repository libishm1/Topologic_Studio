/**
 * The 2026-12-02 egress additions: Lovreglio and Kuligowski 2022's library
 * fits among the measured pre-movement presets, and Akizuki 2024's walking
 * speed in smoke as a relation by name (neither is a default).
 * Run with npm test, or alone: node --test src/core/egressSources2026.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { MEASURED_PRE } from "./rsetPresets.js";
import { SMOKE_SPEED, smokeSpeedFactor } from "./crowd.js";

test("the 2022 library fits are measured presets, Weibull scale and shape as published", () => {
  const drill = MEASURED_PRE.find((p) => p.id === "library-drill");
  const alarm = MEASURED_PRE.find((p) => p.id === "library-false-alarm");
  assert.deepEqual([drill.scale, drill.shape, alarm.scale, alarm.shape], [57.0, 2.53, 78.5, 1.92]);
  // Their medians, scale (ln 2)^(1/shape), against the paper's means (51.7 s drills, 68.6 s false alarms).
  const median = (p) => p.scale * Math.log(2) ** (1 / p.shape);
  assert.ok(Math.abs(median(drill) - 49.3) < 0.5 && Math.abs(median(alarm) - 64.9) < 0.5);
});

test("Akizuki's relation: none slowed in clear air, read by straight lines, held past its last point", () => {
  const r = SMOKE_SPEED.akizukiDark;
  assert.equal(smokeSpeedFactor(r, 0), 1);
  assert.equal(smokeSpeedFactor(r, 0.5), 0.92);
  assert.ok(Math.abs(smokeSpeedFactor(r, 0.75) - 0.89) < 1e-9);
  assert.equal(smokeSpeedFactor(r, 1.0), 0.86);
  assert.equal(smokeSpeedFactor(r, 1.5), 0.63);
  assert.equal(smokeSpeedFactor(r, 6), 0.63);
  for (let K = 0; K < 3; K += 0.1) assert.ok(smokeSpeedFactor(r, K + 0.1) <= smokeSpeedFactor(r, K) + 1e-12, "never faster in thicker smoke");
});
