/**
 * A result stays with what it was made from: the fire on screen, the checks,
 * the kept runs and the guided runs, whatever the page is set to later.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as mode from "./workflowMode.js";
import * as report from "./perfReport.js";
import * as presets from "./rsetPresets.js";
import * as zone from "./zone.js";
import * as view from "./suppressionView.js";
import * as guided from "./guided.js";
import * as cache from "./runCache.js";
import { GRAPH_FIRE_SETTINGS, ZONE_FIRE_SETTINGS, changedSince, changedText, fireInputs, mapStale, otherCase } from "./madeWith.js";
import { runShown, shownTime, startedWith } from "./fireShown.js";

const { classifyRunConfig, summarizeResults } = mode;
const app = readFileSync(new URL("../App.jsx", import.meta.url), "utf8").replace(/\r\n/g, "\n");
const base = { flamescapesSolver: "validated", flamescapesSnapDoors: true, flamescapesVapourBurner: true, flamescapesSource: "solver", crowd: true };
/** What a finished run records of itself. */
const info = { snapDoors: true, burnerVapour: true, solver: "validated", cell: 0.27, horizon: 180, peak: 900 };

test("a result names what has changed since it was made, and nothing when it is current or kept nothing", () => {
  const made = { occupants: "office", alarm: 30, exits: [1, 2], place: Float32Array.of(1, 2, 3) };
  assert.deepEqual(changedSince(made, { ...made, exits: [1, 2], place: Float32Array.of(1, 2, 3) }), []);
  assert.deepEqual(changedSince(made, { ...made, occupants: "hotel", alarm: 120 }), ["occupants", "alarm"]);
  assert.deepEqual(changedSince(made, { ...made, exits: [1], place: Float32Array.of(1, 2, 4) }), ["exits", "place"]);
  assert.deepEqual(changedSince(null, made), []);
  assert.equal(changedText([], "Check again."), "");
  assert.equal(changedText(["occupants", "alarm"], "Check again."), "Made with other settings. Changed since: occupants and alarm. Check again.");
  assert.match(changedText(["a", "b", "c", "d"], "x"), /a, b, c and more/);
});

test("a map made again says so when its fine measure is still of other settings", () => {
  const now = { sprinklers: true, walls: true }, old = { sprinklers: false, walls: true };
  const fine = (made) => ({ made: { profile: "icc", ...made } });
  assert.equal(mapStale({ result: {}, made: now, fine: fine(now) }, now), "");
  assert.equal(mapStale({ result: {}, made: now }, now), "");
  assert.equal(mapStale({ result: null }, now), "");
  assert.equal(mapStale({ result: {}, made: old, fine: fine(old) }, now), "Made with other settings. Changed since: sprinklers. Map again.");
  assert.equal(mapStale({ result: {}, made: now, fine: fine(old) }, now), "The fine measure was made with other settings. Changed since: sprinklers. Measure finely again.");
  assert.match(app, /const egressStale = mapStale\(egress, egressInputs\);/);
});

test("a fire's inputs are the ones its own model reads", () => {
  const s = { fireModel: "zone", fireMaxSteps: 60, zoneGrowth: "fast", zonePeakKw: 5000, zoneHorizon: 600, zoneSmoke: true, zoneUntenableC: 60, sprinklers: true };
  const of = (x, point = [0, 0, 0]) => fireInputs(x, { keys: ZONE_FIRE_SETTINGS, point });
  assert.deepEqual(changedSince(of(s), of({ ...s, sprinklers: false })), []);
  assert.deepEqual(changedSince(of(s), of({ ...s, zoneGrowth: "slow" }, [1, 0, 0])), ["the fire's place", "the fire's growth"]);
  assert.ok(GRAPH_FIRE_SETTINGS.includes("untenableAbove"));
});

test("the hazard arrival is read from the fire on screen only, and never 'None crossed' where nothing was read", () => {
  // Left over from an earlier PlumeGraph run, which crossed at 9 s.
  const old = [{ time: 9, T: Float32Array.of(20, 700), vis: Float32Array.of(30, 1) }];
  const say = (fire, fireFrames = old) => summarizeResults({ fire: { running: false, step: 60, ...fire }, fireFrames, settings: base });
  const rooms = say({ model: "zone", zone: { first: 29.5, horizon: 600 } });
  assert.equal(rooms.hazardLabel, "30 s (two-zone rooms)");
  assert.equal(rooms.firstUntenableSec, 29.5);
  assert.equal(rooms.hazardInterval, null);
  assert.equal(say({ model: "zone", zone: { first: Infinity, horizon: 600 } }).hazardLabel, "None crossed in 600 s (two-zone rooms)");
  assert.equal(say({ model: "flood" }).hazardLabel, "Not read for this fire model");
  assert.equal(say({ model: "flamescapes" }, []).hazardLabel, "The run gave no result");
  assert.equal(say({ model: "flamescapes" }, []).config, null);
  assert.equal(say({ model: "flamescapes" }).hazardLabel, "9 s");
  assert.equal(say({ model: "flamescapes" }, [{ time: 180, T: Float32Array.of(20), vis: Float32Array.of(30) }]).hazardLabel, "None crossed in 180 s");
  assert.equal(say({ model: null, step: 0 }).hazardLabel, "Fire not run");
  // The page: no run is playing once a fire of another model is, and the people keep out of a two-zone fire's rooms.
  assert.match(app, /\n {4}playingRunRef\.current = combustion;\n/);
  assert.match(app, /\n {6}return crowdZone;\n/);
});

test("the live two-zone fire and the plan close a place at the same time", () => {
  const room = (id) => ({ itemId: id, floorArea: 20, height: 2.7, AT: 90 });
  const rooms = { rooms: [room(1), room(2)], nodeRoom: Int32Array.of(0, 1, -1), doors: [{ a: 0, b: 1, width: 0.9, height: 2.1 }], stats: {} };
  const graph = { nodes: new Float32Array(9), edges: Uint32Array.of(0, 1, 1, 2) };
  for (const smoke of [true, false]) {
    const f = zone.buildZoneForecast(graph, rooms, { seed: 0, growth: "fast", peak: 3000, untenableC: 60, smoke, horizon: 300 });
    const live = zone.nodeUntenableTimes(rooms.nodeRoom, zone.roomUntenableTimes(f.sim, rooms.rooms, { untenableC: 60, smoke, horizon: 300 }));
    assert.deepEqual([...live.untenable], [...f.untenable]);
    assert.equal(live.first, Math.min(...f.untenable));
    assert.ok(Number.isFinite(live.first));
    assert.equal(live.untenable[2], Infinity);
  }
});

test("the report lists each fire's own inputs, whatever the page is set to later", () => {
  const made = (id) => report.checkInputs({ perfOccupancy: id, perfCriterion: "base", ...presets.presetOf(id).values }, presets, { walkSpeed: 1.2, doseLimit: 0.3, doorFlow: 1.32, doorWidth: 0.813 });
  const entry = (inputs) => ({ label: "Fire", model: "m", detectionFrom: "set", inputs, cases: [{ id: "base", label: "Base case", criterion: "c", detection: 60, result: { status: "pass", start: 1, cue: 1, storeys: [] } }] });
  const meta = { title: "R", model: "M", date: "D", limits: [] };
  const one = report.reportHtml([entry(made("office")), entry(made("office"))], meta);
  assert.match(one, /Office: awake and familiar/);
  assert.equal((one.match(/<th>Occupants<\/th>/g) || []).length, 1);
  assert.doesNotMatch(one, /different sets of inputs/);
  const two = report.reportHtml([entry(made("office")), entry(made("hotel"))], meta);
  assert.equal((two.match(/<th>Occupants<\/th>/g) || []).length, 2);
  assert.match(two, /<h3>Fire 1<\/h3>[\s\S]*Office: awake[\s\S]*<h3>Fire 2<\/h3>[\s\S]*Hotel: asleep/);
  assert.match(two, /2 different sets of inputs/);
  // The exits it was checked with, and the doors left out of them.
  const exits = (x) => report.checkInputs({ perfOccupancy: "office", perfCriterion: "base" }, presets, { doorFlow: 1.32, doorWidth: 0.813, exits: x }).find(([name]) => name === "Exits")[1];
  assert.equal(exits({ picked: false, of: 5, source: "flags", unsure: "1 door may or may not be a way out" }), "5 exits out of the building. Not counted: 1 door may or may not be a way out");
  assert.equal(exits({ picked: true, of: 5, source: "flags", unsure: null }), "The exit picked, of 5 out of the building");
});

test("a check is not made on a plan to other exits or round other walls", () => {
  const plan = { forecastExits: "model", useWalls: true, doseLimit: 0.3 };
  assert.equal(otherCase(plan, { ...plan, doseLimit: 0.1 }), "");
  assert.equal(otherCase(null, plan), "");
  assert.equal(otherCase(plan, { ...plan, forecastExits: "picked" }), "The plan leads to other exits than are set now. Plan again, then check.");
  assert.equal(otherCase(plan, { ...plan, forecastExits: "picked", useWalls: false }), "The plan leads to other exits, round other walls, than are set now. Plan again, then check.");
  assert.match(app, /const other = otherCase\(forecastPlan\.inputs, settings\);\n {4}if \(other\) \{/);
});

test("the performance check fails no storey for want of a door the model does not settle", () => {
  const storey = (index, status) => ({ index, name: `Storey ${index + 1}`, status, text: "2 of 9 places fall short", worstMargin: 1, worstRatio: 1, share: 1, worstWait: null, measured: null });
  // The first map fails both storeys; with the unsettled door as an exit too, the upper one passes.
  const check = (graph, deadlines, opts) => {
    const list = [storey(0, "fail"), storey(1, deadlines === "with" && opts.exits.includes(9) ? "pass" : "fail")];
    return { status: "fail", storeys: list, measured: null };
  };
  const criterion = { label: "Base", factor: 2, margin: 30 };
  const opts = { criterion, sensitivity: criterion, exits: [3], detection: 60, unsure: { nodes: [9], why: "1 door may or may not be a way out" } };
  const [c] = report.planCases(check, {}, { deadlines: "without", deadlinesMaybe: "with" }, opts);
  assert.deepEqual(c.result.storeys.map((s) => s.status), ["fail", "cannot tell"]);
  assert.match(c.result.storeys[1].text, /; cannot tell: 1 door may or may not be a way out$/);
  assert.equal(c.result.status, "fail");
  // Nothing unsettled: as before.
  assert.deepEqual(report.planCases(check, {}, { deadlines: "without" }, { ...opts, unsure: null })[0].result.storeys.map((s) => s.status), ["fail", "fail"]);
  // The only sure exit blocked: with a door that may lead out, nobody can say there is no way.
  const blocked = report.planCases(check, {}, { deadlines: "without", noOtherExit: true }, { ...opts, blockedAsked: true })[1];
  assert.equal(blocked.status, "cannot tell");
  assert.match(blocked.note, /1 door may or may not be a way out/);
  assert.equal(report.planCases(check, {}, { deadlines: "without", noOtherExit: true }, { ...opts, blockedAsked: true, unsure: null })[1].status, "fail");
});

test("the code check is worked out from what it reads now, not kept from the last press", () => {
  const made = /const codeMade = useMemo\(\(\) => \{[\s\S]*?\n {2}\}, \[([^\]]*)\]\);/.exec(app);
  assert.ok(made, "the result is worked out in a memo");
  for (const input of ["graph", "exits", "levels", "studio.semantics", "settings.codeSprinklered", "settings.useWalls"]) assert.ok(made[1].split(", ").includes(input), `${input} makes it again`);
  assert.doesNotMatch(app, /setCodeState\(\{ result/);
});

test("a kept run played again reads its sprinklers and systems as it did when computed", () => {
  const payload = { sprinklers: { heads: [1, 2], source: "rooms", mode: "spray", openOn: "estimate" }, systems: { rooms: [1, 2, 3] } };
  const frames = [
    { sprinklers: { open: [], opened: [], water: 0 }, systems: { detected: [], discharged: [] } },
    { sprinklers: { open: [1], opened: [{ time: 31 }], water: 2 }, systems: { detected: [1], discharged: [] } },
    { sprinklers: { open: [1], opened: [], water: 5 }, systems: { detected: [2], discharged: [1] } },
  ];
  const live = frames.reduce((before, f) => view.suppressionSoFar(payload, before, f), null);
  assert.deepEqual(view.suppressionOf(payload, frames), live);
  assert.deepEqual([live.sprinklers.first, live.sprinklers.open, live.sprinklers.water], [31, 1, 5]);
  assert.deepEqual(live.systems, { rooms: 3, detected: 2, discharged: 1 });
  // Frames with no reading (results from FDS): nothing is said, not "none opened".
  assert.equal(view.suppressionOf(payload, [{ T: 1 }]).sprinklers, null);
  const run = { ...guided.GUIDED_RUNS.find((r) => r.fire?.sprinklers), fire: { model: "flamescapes", sprinklers: true } };
  assert.equal(guided.guidedHeadline(run, { combustion: { peak: 780 } }), "Peak 780 kW.");
  assert.equal(guided.guidedHeadline(run, { combustion: { peak: 780, firstSprinkler: null } }), "Peak 780 kW; no sprinkler opens.");
  assert.equal(guided.guidedHeadline(run, { combustion: { peak: 780, firstSprinkler: 31 } }), "Peak 780 kW; the first sprinkler opens at 31 s.");
  assert.match(app, /detectedAt: firstDetection\(stored\.frames\),\n\s*\.\.\.suppressionOf\(payload, stored\.frames\)/);
});

test("a finished run's badge is of the run, not of the settings now", () => {
  const badge = (combustionInfo, settings = base) => classifyRunConfig({ fireModel: "flamescapes", settings, combustionInfo }).badge;
  assert.equal(badge(info, { ...base, flamescapesSource: "fds" }), mode.SAME_SET_UP);
  assert.equal(badge({ ...info, imported: "FDS", solver: "fds" }), "FDS imported replay");
  assert.equal(badge({ ...info, solver: "previous" }), "Modified configuration");
  // A run kept before its record named the solver: by the settings it was started with.
  assert.equal(badge({ ...info, solver: undefined }, { ...base, flamescapesSolver: "previous" }), "Modified configuration");
  assert.equal(badge(info, { ...base, flamescapesSmokeExhaust: true }), mode.SAME_SET_UP);
  assert.equal(classifyRunConfig({ settings: { ...base, flamescapesSource: "fds" } }).badge, "FDS imported replay");
  // The summary gives the settings the fire was started with, and no badge before a fire.
  const fire = { running: false, step: 60, model: "flamescapes", started: { settings: { ...base, flamescapesSolver: "previous" }, fire: [0, 0, 0] } };
  assert.equal(summarizeResults({ fire, fireFrames: [{ time: 3, T: [], vis: [] }], combustionInfo: { ...info, solver: undefined }, settings: base }).config.badge, "Modified configuration");
  assert.equal(summarizeResults({ path: { found: true, length: 9 }, settings: base }).config, null);
});

test("the badge of the tests' set-up goes only to cells, a length and a peak the tests covered, and says what they support", () => {
  const of = (x) => classifyRunConfig({ settings: base, combustionInfo: { ...info, ...x } });
  assert.equal(of({}).badge, "Same solver settings as the measured-fire tests");
  assert.equal(of({}).isValidated, true);
  assert.match(of({}).detail, /visibility and temperature drawn are not calibrated/);
  for (const x of [{ cell: 0.4 }, { cell: 0.12 }, { horizon: 3600 }, { peak: 9000 }]) assert.deepEqual([of(x).badge, of(x).isValidated], ["Outside the tested range", false], JSON.stringify(x));
  assert.match(of({ cell: 0.4 }).detail, /Not compared with measured fires on 0\.40 m cells/);
  assert.match(classifyRunConfig({ settings: base }).detail, /known once the run starts/);
  assert.doesNotMatch(classifyRunConfig({ settings: base }).detail, /thermal quantities/);
});

test("the figure and the export read the fire on screen as it was run", () => {
  const nodes = new Float32Array(6);
  const run = { graph: { nodes }, frames: [{ time: 3, T: [700] }, { time: 6, T: [650] }], result: { horizon: 180 }, made: { fire: [2, 3, 0], settings: { flamescapesClass: "A" } } };
  const plume = { model: "flamescapes", step: 1, started: { fire: [2, 3, 0], settings: { flamescapesClass: "A" } } };
  const rooms = { model: "zone", step: 10, zone: { frameSeconds: 10 }, started: { fire: [5, 5, 0], settings: {} } };
  assert.equal(runShown(plume, run, nodes), run);
  assert.equal(shownTime(plume, run), 6);
  // A two-zone fire since: neither the earlier run's colours nor its clock.
  assert.equal(runShown(rooms, run, nodes), null);
  assert.equal(shownTime(rooms, null), 100);
  assert.equal(shownTime({ model: "flood", step: 4 }, null), null);
  assert.equal(runShown(plume, run, new Float32Array(6)), null, "a run on another graph");
  // The marker moved and another class was chosen: the run keeps its own.
  const now = { fire: [12, 3, 0], settings: { flamescapesClass: "K" } };
  assert.equal(startedWith(plume, run, now), run.made);
  assert.equal(startedWith(rooms, null, now), rooms.started);
  assert.equal(startedWith({ model: null }, null, now), now);
  assert.match(app, /const run = runShown\(fire, playingRunRef\.current, graph\?\.nodes\);/);
  // So do the results' details, the description and the exports: not a newer run that a plan has made since.
  assert.match(app, /combustion: fireInfo,/);
  assert.match(app, /fireInfo=\{fireInfo\}/);
  assert.match(app, /const run = playingRunRef\.current;\n\s*const flamescapesRun = /);
  assert.match(app, /const exportTable = useCallback\(async \(\) => \{\n\s*const run = playingRunRef\.current;/);
  assert.match(app, /fire_class: ran\.flamescapesClass,\n\s*horizon_s: flamescapesRun\.result\?\.horizon/);
});

test("an extinguisher attempt is asked for again when what it was judged on changes", () => {
  const block = /const attemptInputs = \{([\s\S]*?)\n {2}\};/.exec(app);
  assert.ok(block, "the attempt keeps its inputs");
  for (const input of ["points.fire", "settings.flamescapesClass", "attemptRun.key", "settings.extinguisherUnit", "settings.extinguisherTrained", "attemptCue.tGo", "settings.walkSpeed", "extinguisherPlan?.sites", "planExitNodes()", "settings.useWalls"]) assert.ok(block[1].includes(input), input);
  // Laid out again at the same places is not a change.
  const made = { "what burns first": "A", "the extinguishers": [[4, 2, "abc"]] };
  assert.deepEqual(changedSince(made, { "what burns first": "K", "the extinguishers": [[4, 2, "abc"]] }), ["what burns first"]);
});

test("a kept run is found only for the same air terminals, the same wall layers and the same links", () => {
  assert.notEqual(cache.fingerprint([Uint8Array.of(0, 0, 0, 0, 0)]), cache.fingerprint([Uint8Array.of(0, 0, 0, 0, 1)]));
  assert.notEqual(cache.fingerprint([Uint8Array.of(0, 0, 0, 0)]), cache.fingerprint([Uint8Array.of(0, 0, 0, 0, 0)]));
  const at = (x) => JSON.stringify(cache.terminalsKey({ terminals: [[x, 2.7, 1]], flow: 0.1 }));
  assert.equal(at(1), at(1.001));
  assert.notEqual(at(1), at(6));
  assert.deepEqual(cache.terminalsKey(null), []);
  const walls = (a, b) => cache.wallSlotsKey({ slotByItemId: { 11: a, 12: b } });
  assert.equal(walls(1, 2), walls(1, 2));
  assert.notEqual(walls(1, 2), walls(2, 1));
  assert.match(app, /\.\.\.terminalsKey\(payload\.ventilation\)/);
  assert.match(app, /wallSlotsKey\(layeredWalls\)/);
});

test("a guided run gives back only what is still as it set it, and ends when the user opens a file", () => {
  const kept = { flamescapesClass: { was: "B", set: "A" }, sprinklers: { was: true, set: true }, flamescapesHorizon: { was: 600, set: 180 } };
  assert.deepEqual(guided.settingsBack(kept, { flamescapesClass: "K", sprinklers: false, flamescapesHorizon: 180 }), { flamescapesHorizon: 600 });
  assert.deepEqual(guided.settingsBack(null, {}), {});
  // Every way the user opens a file or an example goes through the one that ends it.
  assert.doesNotMatch(app, /on(File|Example|OpenRooms)=\{(handleFile|openExample)\}/);
  for (const own of ["openOwnFile", "openOwnExample"]) assert.match(app, new RegExp(`const ${own} = useCallback\\(\\s*\\(\\w+\\) => \\{\\s*if \\(guided\\) stopGuided\\(\\);`));
});

test("nobody counted is not nobody cut off", () => {
  const path = { found: true, length: 12 };
  assert.equal(summarizeResults({ path, settings: { ...base, crowd: false } }).peopleCutOffLabel, "Not worked out (people leaving is off)");
  assert.equal(summarizeResults({ path, settings: base }).peopleCutOffLabel, "Not worked out yet");
  const crowdResult = { people: 26, inside: 0, cutOff: 0, trapped: 0, lastOut: 28 };
  assert.equal(summarizeResults({ crowdResult, crowdWithFire: false, fire: { model: "flood", step: 9 }, settings: base }).peopleCutOffLabel, "0 of 26 (0%); the fire is not counted");
  assert.equal(summarizeResults({ crowdResult, crowdWithFire: true, fire: { model: "flood", step: 9 }, settings: base }).peopleCutOffLabel, "0 of 26 (0%)");
});

test("the second check, with the doors that may lead out, takes its own map's bound for a longer forecast", () => {
  const calls = [];
  const check = (graph, deadlines, opts) => {
    calls.push([deadlines, opts.beyond, "beyondMaybe" in opts]);
    return { status: "fail", storeys: [{ index: 0, status: "fail", text: "" }] };
  };
  const criterion = { id: "base", label: "Base", factor: 2, margin: 0 };
  const plan = { deadlines: "map", deadlinesMaybe: "map+", beyond: "b", beyondMaybe: "b+", deadlinesBlocked: "cut", deadlinesBlockedMaybe: "cut+", beyondBlocked: "c", beyondBlockedMaybe: "c+", exitsLeft: [3] };
  report.planCases(check, {}, plan, { criterion, sensitivity: criterion, exits: [3, 4], detection: 60, unsure: { nodes: [9], why: "one door" } });
  assert.deepEqual(calls, [["map", "b", false], ["map+", "b+", false], ["cut", "c", false], ["cut+", "c+", false]]);
  // A plan kept from before holds none: never the sure exits' bound in its place.
  calls.length = 0;
  report.planCases(check, {}, { deadlines: "map", deadlinesMaybe: "map+", beyond: "b" }, { criterion, sensitivity: criterion, exits: [3], detection: 60, unsure: { nodes: [9], why: "one door" } });
  assert.deepEqual(calls[1], ["map+", null, false]);
});
