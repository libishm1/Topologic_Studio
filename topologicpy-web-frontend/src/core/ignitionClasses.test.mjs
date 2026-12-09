/**
 * Unit tests for ignitionClasses.js and ignitionContexts.js, cross-checked
 * against ignitionCatalog.js and fireClasses.js.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { IGNITION_CLASSES } from "./ignitionClasses.js";
import { IGNITION_CONTEXTS } from "./ignitionContexts.js";
import { IGNITION_SCENARIOS, RANKING } from "./ignitionCatalog.js";
import { FIRE_CLASSES } from "./fireClasses.js";

test("IGNITION_CLASSES lists unique sorted uppercase IFC classes covering catalog entities", () => {
  assert.equal(IGNITION_CLASSES.length, 21);
  assert.equal(new Set(IGNITION_CLASSES).size, IGNITION_CLASSES.length);
  assert.deepEqual(IGNITION_CLASSES, [...IGNITION_CLASSES].sort());
  for (const cls of IGNITION_CLASSES) {
    assert.ok(/^IFC[A-Z]+$/.test(cls), `unexpected class token ${cls}`);
  }

  // Every non-TYPE IFC entity referenced in IGNITION_SCENARIOS appears in IGNITION_CLASSES
  // (excluding IFCSPACE / type entities that are handled separately by the extractor).
  const classSet = new Set(IGNITION_CLASSES);
  for (const sc of IGNITION_SCENARIOS) {
    for (const ent of sc.entities || []) {
      if (ent.entity.endsWith("TYPE")) continue;
      assert.ok(classSet.has(ent.entity), `catalog entity ${ent.entity} missing from IGNITION_CLASSES`);
    }
  }
});

test("IGNITION_CONTEXTS ids are unique and every scenario reference resolves in IGNITION_SCENARIOS", () => {
  assert.equal(IGNITION_CONTEXTS.length, 9);
  const ids = IGNITION_CONTEXTS.map((c) => c.id);
  assert.equal(new Set(ids).size, ids.length);
  assert.equal(IGNITION_CONTEXTS[0].id, "any");
  assert.equal(IGNITION_CONTEXTS[0].scenarios, undefined);

  const scenarioById = new Map(IGNITION_SCENARIOS.map((s) => [s.id, s]));
  for (const ctx of IGNITION_CONTEXTS) {
    assert.ok(typeof ctx.label === "string" && ctx.label.length > 0);
    if (ctx.scenarios) {
      assert.ok(ctx.scenarios.length > 0);
      for (const sid of ctx.scenarios) {
        assert.ok(scenarioById.has(sid), `context ${ctx.id} references unknown scenario ${sid}`);
      }
    }
    if (ctx.fireClass) {
      assert.ok(Object.hasOwn(FIRE_CLASSES, ctx.fireClass), `unknown fireClass ${ctx.fireClass}`);
    }
    if (ctx.labels) {
      for (const sid of Object.keys(ctx.labels)) {
        assert.ok(ctx.scenarios.includes(sid), `label override ${sid} not in context ${ctx.id} scenarios`);
      }
    }
  }

  const gas = IGNITION_CONTEXTS.find((c) => c.id === "gas");
  assert.equal(gas.fireClass, "B");
  assert.equal(gas.labels["cooking-range"], "Gas hob or oven");

  const deliberate = IGNITION_CONTEXTS.find((c) => c.id === "deliberate");
  assert.deepEqual(deliberate.scenarios, ["intentional-accelerant"]);
  assert.ok(RANKING.matchConfidence.typedPredefinedType === 1);
});
