import { test } from "node:test";
import assert from "node:assert/strict";
import {
  WORKFLOW_TABS,
  RESEARCH_ONLY_SETTINGS,
  classifyRunConfig,
  fireModelPatch,
  hiddenSettingsPatch,
  exitSourceText,
  firstHazardCrossing,
  isGraphFireModel,
  itemGrowthHint,
  itemGrowthOptions,
  orderExamples,
  pickAutoPoints,
  resolveWorkflowTab,
  solverOptionsWithRun,
  summarizeResults,
  syncSprinklerSettings,
  visibleFireModels,
} from "./workflowMode.js";
import { FIRE_CLASSES } from "./fireClasses.js";

test("workflow exposes exactly three tabs and maps legacy tab ids", () => {
  assert.deepEqual(WORKFLOW_TABS.map((t) => t.id), ["load", "run", "results"]);
  assert.equal(resolveWorkflowTab("model"), "load");
  assert.equal(resolveWorkflowTab("graph"), "run");
  assert.equal(resolveWorkflowTab("route"), "results");
  assert.equal(resolveWorkflowTab("simulate"), "results");
  assert.equal(resolveWorkflowTab("unknown"), "load");
});

test("Q3 fire model visibility follows Basic, Advanced (rooms only), and Research tiers", () => {
  const basic = visibleFireModels({ hasRooms: true, advanced: false, research: false }).map((m) => m.value);
  assert.deepEqual(basic, ["flamescapes"]);

  const advNoRooms = visibleFireModels({ hasRooms: false, advanced: true, research: false }).map((m) => m.value);
  assert.deepEqual(advNoRooms, ["flamescapes"]);

  const advWithRooms = visibleFireModels({ hasRooms: true, advanced: true, research: false }).map((m) => m.value);
  assert.deepEqual(advWithRooms, ["flamescapes", "zone"]);

  const res = visibleFireModels({ hasRooms: true, advanced: false, research: true }).map((m) => m.value);
  assert.deepEqual(res, ["flamescapes", "zone", "flamescapes-embers", "temperature", "flood", "radial"]);
  assert.equal(isGraphFireModel("temperature"), true);
  assert.equal(isGraphFireModel("flamescapes"), false);
});

test("Q2 solverOptionsWithRun enables burnerVapour by default and never enables conserveMass", () => {
  const def = solverOptionsWithRun({ flamescapesSolver: "validated", flamescapesVapourBurner: true });
  assert.equal(def.burnerVapour, 1);
  assert.equal(def.conserveMass, undefined);

  const off = solverOptionsWithRun({ flamescapesSolver: "validated", flamescapesVapourBurner: false });
  assert.equal(off.burnerVapour, undefined);
  assert.equal(off.conserveMass, undefined);
});

test("Q1 syncSprinklerSettings keeps fire and code check sprinkler flags unified", () => {
  assert.deepEqual(syncSprinklerSettings({ sprinklers: true }), { sprinklers: true, codeSprinklered: true });
  assert.deepEqual(syncSprinklerSettings({ codeSprinklered: false }), { codeSprinklered: false, sprinklers: false });
  assert.deepEqual(syncSprinklerSettings({ flamescapesDoors: "closed" }), { flamescapesDoors: "closed" });
});

test("classifyRunConfig gives validated badge ONLY for exact validated Flamescapes setup", () => {
  const base = {
    flamescapesSolver: "validated",
    flamescapesSnapDoors: true,
    flamescapesVapourBurner: true,
    flamescapesSource: "solver",
  };
  const ok = classifyRunConfig({ fireModel: "flamescapes", settings: base, preview: false });
  assert.equal(ok.isValidated, true);
  assert.equal(ok.kind, "validated");

  const preview = classifyRunConfig({ fireModel: "flamescapes", settings: base, preview: true });
  assert.equal(preview.isValidated, false);
  assert.equal(preview.kind, "preview");

  const noSnap = classifyRunConfig({ fireModel: "flamescapes", settings: { ...base, flamescapesSnapDoors: false } });
  assert.equal(noSnap.isValidated, false);
  assert.match(noSnap.detail, /door snapping off/);

  const noVapour = classifyRunConfig({ fireModel: "flamescapes", settings: { ...base, flamescapesVapourBurner: false } });
  assert.equal(noVapour.isValidated, false);
  assert.match(noVapour.detail, /vapour burner off/);

  const graphMod = classifyRunConfig({ fireModel: "temperature", settings: base });
  assert.equal(graphMod.isValidated, false);
  assert.equal(graphMod.kind, "unvalidated");

  const zoneMod = classifyRunConfig({ fireModel: "zone", settings: base });
  assert.equal(zoneMod.isValidated, false);
  assert.equal(zoneMod.kind, "unvalidated");

  const fdsMod = classifyRunConfig({ fireModel: "flamescapes", settings: { ...base, flamescapesSource: "fds" } });
  assert.equal(fdsMod.isValidated, false);
  assert.equal(fdsMod.kind, "modified");
  assert.match(fdsMod.detail, /PlumeGraph/);
});

test("pickAutoPoints picks start, exit, and fire automatically while preserving manual points", () => {
  // Simple 5-node corridor: 0 - 1 - 2 - 3 - 4 (exit at node 4)
  const graph = {
    nodes: new Float32Array([0, 0, 0, 2, 0, 0, 4, 0, 0, 6, 0, 0, 8, 0, 0]),
    edges: new Uint32Array([0, 1, 1, 2, 2, 3, 3, 4]),
    kinds: new Uint8Array([0, 0, 0, 0, 2]),
    upAxis: "y",
  };
  const exits = { final: [4], nodes: [4] };
  const auto = pickAutoPoints(graph, exits);
  assert.deepEqual(auto.start, [0, 0, 0]);
  assert.deepEqual(auto.exit, [8, 0, 0]);
  assert.ok(Array.isArray(auto.fire) && auto.fire.length === 3);

  const manual = pickAutoPoints(graph, exits, { existing: { fire: [2, 0, 0] } });
  assert.deepEqual(manual.fire, [2, 0, 0]);
});

test("firstHazardCrossing and summarizeResults report exit time, cut-off, hazard range, and not-simulated spaces", () => {
  const frames = [
    { time: 10, T: new Float32Array([22, 30]), vis: new Float32Array([30, 28]) },
    { time: 40, T: new Float32Array([25, 65]), vis: new Float32Array([25, 12]) },
  ];
  assert.equal(firstHazardCrossing(frames, { untenableC: 60, smoke: true, visibilityLimit: 10 }), 40);

  const summary = summarizeResults({
    graph: {
      stats: { nodes: 100, components: 2, largest_component: 80 },
      outdoorSpaces: [{ id: 1, name: "Roof", why: "no door" }],
    },
    path: { found: true, length: 24 },
    fire: { running: false, step: 10, model: "flamescapes" },
    fireFrames: frames,
    combustionInfo: { clipped: true, policy: "preview" },
    crowdResult: { lastOut: 48, people: 20, cutOff: 2, inside: 2, trapped: 3 },
    codeResult: { limit: 60.96, storeys: [{ checks: [{ status: "pass" }] }] },
    preview: true,
    settings: { walkSpeed: 1.2, flamescapesUntenableC: 60, flamescapesSmoke: true, flamescapesVisibility: 10 },
  });
  assert.match(summary.exitTimeLabel, /48 s/);
  assert.equal(summary.cutOffCount, 5);
  assert.match(summary.peopleCutOffLabel, /5 of 23/);
  assert.equal(summary.outThroughFireCount, 0);
  assert.doesNotMatch(summary.peopleCutOffLabel, /untenable/);
  assert.equal(summary.hazardLabel, "40 s");
  assert.match(summary.hazardInterval, /25 to 87 s/);
  assert.equal(summary.config.kind, "preview");
  assert.equal(summary.config.isValidated, false);
  assert.equal(summary.codePass, true);
  assert.equal(summary.notSimulated.length, 3);
  assert.match(summary.notSimulated[0], /not simulated/i);
  assert.match(summary.notSimulated[2], /not simulated/i);
});

test("orderExamples puts Duplex first and helper text formatters work cleanly", () => {
  const ordered = orderExamples([
    { id: "clinic", name: "Dental clinic" },
    { id: "duplex", name: "Duplex apartment" },
    { id: "office", name: "Office A" },
  ]);
  assert.equal(ordered[0].id, "duplex");
  assert.equal(ordered.length, 3);
  assert.equal(exitSourceText("Pset_DoorCommon.IsExternal"), "the model's IsExternal flags");
  assert.equal(exitSourceText("IfcRelSpaceBoundary"), "the model's external space boundaries");
  assert.equal(exitSourceText(""), "nowhere");
  assert.ok(itemGrowthOptions(FIRE_CLASSES.A).length >= 5);
  assert.match(itemGrowthHint("A", "class"), /t-squared fire/);
  assert.match(itemGrowthHint("A", "solver"), /500 kW/);
});

test("hiddenSettingsPatch: a run uses only what the interface offers at this level", () => {
  const defaults = { fireModel: "flamescapes", flamescapes: true, flamescapesSolver: "validated", flamescapesSource: "solver", flamescapesSnapDoors: true, engine: "fast" };
  // Already consistent: nothing to change.
  assert.equal(hiddenSettingsPatch(defaults, defaults), null);
  // A Research model with Research off would show as Flamescapes and run hidden.
  assert.deepEqual(hiddenSettingsPatch({ ...defaults, fireModel: "temperature", flamescapes: false }, defaults), { fireModel: "flamescapes", flamescapes: true });
  assert.deepEqual(hiddenSettingsPatch({ ...defaults, fireModel: "flamescapes-embers" }, defaults), { fireModel: "flamescapes" });
  // Kept in Research.
  assert.equal(hiddenSettingsPatch({ ...defaults, fireModel: "temperature", flamescapes: false }, defaults, { research: true }), null);
  // The old switch saved off: the flag follows the model.
  assert.deepEqual(hiddenSettingsPatch({ ...defaults, flamescapes: false }, defaults), { flamescapes: true });
  // Two-zone keeps Flamescapes as its fallback, not a graph model.
  assert.deepEqual(hiddenSettingsPatch({ ...defaults, fireModel: "zone", flamescapes: false }, defaults), { flamescapes: true });
  // Research-only settings go back to their defaults off Research, and stay in it.
  const left = { ...defaults, flamescapesSolver: "previous", flamescapesSnapDoors: false, engine: "topologicpy" };
  assert.deepEqual(hiddenSettingsPatch(left, defaults), { flamescapesSolver: "validated", flamescapesSnapDoors: true, engine: "fast" });
  assert.equal(hiddenSettingsPatch(left, defaults, { research: true }), null);
  assert.ok(RESEARCH_ONLY_SETTINGS.includes("flamescapesSolver"));
  // The FDS replay is in Advanced (for the examples that have one), not Research.
  assert.ok(!RESEARCH_ONLY_SETTINGS.includes("flamescapesSource"));
});

test("fireModelPatch: the Flamescapes flag is off only for the graph models", () => {
  assert.deepEqual(fireModelPatch("zone"), { fireModel: "zone", flamescapes: true });
  assert.deepEqual(fireModelPatch("flamescapes-embers"), { fireModel: "flamescapes-embers", flamescapes: true });
  assert.deepEqual(fireModelPatch("radial"), { fireModel: "radial", flamescapes: false });
});

test("the Results card says how many got out only through untenable places, with nobody cut off", () => {
  const crowd = { lastOut: 48, people: 41, cutOff: 0, inside: 0, trapped: 0, outThroughFire: 37 };
  const s = summarizeResults({ crowdResult: crowd });
  assert.equal(s.cutOffCount, 0);
  assert.equal(s.outThroughFireCount, 37);
  assert.equal(s.peopleCutOffLabel, "0 of 41 (0%); 37 got out only through untenable places");
  assert.equal(summarizeResults({ crowdResult: { ...crowd, outThroughFire: 0 } }).peopleCutOffLabel, "0 of 41 (0%)");
  assert.equal(summarizeResults({}).outThroughFireCount, 0);
});

test("the Results card says when people were still walking as the fire run ended", () => {
  const crowd = { lastOut: 96, people: 143, cutOff: 0, inside: 0, trapped: 0, outThroughFire: 0, fireEnds: 60, afterFire: 59 };
  assert.match(summarizeResults({ crowdResult: crowd }).afterFireNote, /^The fire run ended at 60 s, with 59 people still on the way out/);
  assert.equal(summarizeResults({ crowdResult: { ...crowd, afterFire: 0 } }).afterFireNote, "");
  assert.equal(summarizeResults({}).afterFireNote, "");
});
