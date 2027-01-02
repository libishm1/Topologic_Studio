/** What the page says of the ways out: how a walk ended, why a plan found no route, what the fire does to one, and what the audit left out. */
import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import * as mode from "./workflowMode.js";
import { clockNote, exitTimeText, lastOutText, walkEnd, walkShown } from "./crowdWords.js";
import { runFire } from "./fire.js";
import { planWithForecast } from "./forecast.js";
import { doseDeadlineMap } from "./deadline.js";
import { placesTooLate, whyNoRoute } from "./noRoute.js";
import { noRouteText } from "./planWords.js";
import { simulateCrowd } from "./crowd.js";
import { slimeEgress } from "./slimeEgress.js";
import { guidedHeadline, GUIDED_RUNS } from "./guided.js";

/** A corridor of n places a metre apart, a door at its end. */
const corridor = (n, { y = () => 0 } = {}) => ({
  nodes: Float32Array.from({ length: n * 3 }, (_, i) => (i % 3 === 0 ? i / 3 : i % 3 === 1 ? y((i - 1) / 3) : 0)),
  edges: Uint32Array.from({ length: (n - 1) * 2 }, (_, i) => (i >> 1) + (i & 1)),
  kinds: Uint8Array.from({ length: n }, (_, i) => (i === n - 1 ? 2 : 0)),
  upAxis: "y",
  spacing: 1,
  agentHeight: 0,
});

// The panels as the page draws them, their folded sections open: bundled with
// the build's own esbuild, so what is checked is the text a reader sees.
const esbuild = await import("esbuild").catch(() => null);
const src = resolve(dirname(fileURLToPath(import.meta.url)), "..");
let ui = null;
async function drawn(name, props) {
  if (!ui) {
    const open = {
      name: "open-sections",
      setup: (b) => {
        b.onLoad({ filter: /Panels\.jsx$/ }, (f) => ({ contents: readFileSync(f.path, "utf8").replaceAll("defaultOpen={false}", "defaultOpen"), loader: "jsx" }));
        // The store that opens a section from outside has no reading without a browser.
        b.onLoad({ filter: /ui.reveal\.js$/ }, () => ({ contents: "export const useReveal = () => null; export const revealSections = () => {};", loader: "js" }));
      },
    };
    const built = await esbuild.build({
      stdin: { contents: 'export * from "./ui/Panels.jsx"; export { ResultsPanel } from "./ui/WorkflowPanels.jsx"; export { renderToStaticMarkup } from "react-dom/server"; export { createElement } from "react";', resolveDir: src, loader: "js" },
      bundle: true, write: false, format: "cjs", platform: "node", jsx: "automatic", logLevel: "error", plugins: [open],
      define: { "import.meta.env": "{}", "import.meta.url": '"file:///page"', "process.env.NODE_ENV": '"production"' },
    });
    const m = { exports: {} };
    new Function("module", "exports", "require", built.outputFiles[0].text)(m, m.exports, createRequire(import.meta.url));
    ui = m.exports;
  }
  return ui.renderToStaticMarkup(ui.createElement(ui[name], props)).replace(/<[^>]+>/g, "").replace(/&#x27;/g, "'").replace(/\s+/g, " ");
}
const page = { skip: esbuild ? false : "esbuild is not installed" };

/** A walk that ended with everyone cut off, one that stopped with a queue, one that let everyone out. */
const cut = { people: 12, inside: 12, cutOff: 12, trapped: 0, lastOut: 0, lastMove: 35, stoppedAt: 122, longestWait: 3, exits: [], goneAt: [] };
const queue = { people: 1981, inside: 301, cutOff: 0, trapped: 0, lastOut: 901, lastMove: 901, stoppedAt: 900, longestWait: 40, exits: [{ people: 1680, above: 0 }], goneAt: [] };
const out = { people: 5, inside: 0, cutOff: 0, trapped: 0, lastOut: 9, lastMove: 9, stoppedAt: null, longestWait: 0, exits: [{ people: 5, above: 0 }], goneAt: [] };

test("everyone is out only when nobody is inside, and a queue is not a fire", () => {
  assert.deepEqual(walkEnd(cut), { out: 0, inside: 12, cutOff: 12, walking: 0 });
  assert.equal(exitTimeText(cut), "Nobody gets out (crowd)");
  assert.equal(walkShown(cut), 35);
  assert.equal(clockNote(cut, 36), " (12 still inside, cut off by the fire)");
  assert.match(lastOutText(cut), /nobody gets out: 12 cut off by the fire/);
  assert.equal(exitTimeText({ ...cut, people: 26, inside: 3, cutOff: 3, lastOut: 92 }), "92 s for the 23 who get out (crowd)");
  assert.equal(exitTimeText(queue), "More than 900 s (crowd): 301 still on the way");
  assert.equal(clockNote(out, 10), " (everyone is out)");
  assert.equal(clockNote(out, 8), "");
  // People on floor that reaches no exit are not in the walk, and have not left.
  const island = { ...out, trapped: 4 };
  assert.equal(clockNote(island, 10), " (everyone who can reach an exit is out)");
  assert.equal(exitTimeText(island), "9 s for the 5 who get out (crowd)");
  assert.equal(exitTimeText({ ...island, people: 0, lastOut: 0 }), "Nobody gets out (crowd)");
  const card = (crowdResult) => mode.summarizeResults({ crowdResult });
  assert.equal(card(cut).exitTimeLabel, "Nobody gets out (crowd)");
  assert.equal(card(queue).cutOffCount, 0);
  assert.equal(card(queue).onTheWayCount, 301);
  assert.equal(card(queue).peopleCutOffLabel, "0 of 1981 (0%); 301 more still on the way");
  const walk = { ...GUIDED_RUNS.find((r) => r.people === "walk") };
  assert.match(guidedHeadline(walk, { route: { found: true, length: 20 }, crowd: { people: 26, inside: 3, lastOut: 92 } }), /23 of 26 people walk out, the last at 92 s/);
  assert.match(guidedHeadline(walk, { route: { found: true, length: 20 }, crowd: { people: 12, inside: 12, lastOut: 0 } }), /Nobody of the 12 people gets out\./);
});

test("the people's panel says who is still inside", page, async () => {
  const say = (result) => drawn("PeopleLeaving", { crowd: { result, time: 9999 }, settings: { crowd: true, crowdWithFire: true, crowdLeaveAtExit: true, perfOccupantArea: 9 }, ready: true, exitCount: 1 });
  const trapped = await say(cut);
  assert.match(trapped, /35 s of 35 s \(12 still inside, cut off by the fire\)/);
  assert.match(trapped, /nobody gets out: 12 cut off by the fire; the longest hold-up 3 s/);
  assert.doesNotMatch(trapped, /everyone is out/);
  assert.match(await say(queue), /301 still inside when the walk stopped/);
  assert.match(await say(out), /9 s of 9 s \(everyone is out\)/);
});

test("a walk whose people are all cut off ends once nothing more can change, with the same count", () => {
  const g = corridor(12);
  const closes = new Float64Array(12).fill(Infinity).fill(0, 8, 12);
  const run = (horizon, extra = {}) => simulateCrowd(g, { exits: [11], occupantArea: 1, start: [0, 0], leaveAtExit: true, closes, fireEnds: 100, horizon, ...extra });
  const r = run(3600);
  assert.ok(r.inside > 0 && r.cutOff === r.inside, `${r.inside} inside, ${r.cutOff} cut off`);
  assert.ok(r.stoppedAt < 300, `stopped at ${r.stoppedAt}`);
  assert.equal(run(200).cutOff, r.cutOff);
  // Not while a place may still close, nor before the last person may set off.
  assert.ok(run(3600, { closes: Float64Array.from(closes, (t, v) => (v === 1 ? 700 : t)) }).stoppedAt > 700);
  assert.ok(run(3600, { start: [900, 900] }).stoppedAt > 900);
  // With random steps the cut off mill about for good: the walk ends all the same, with the same count.
  for (const kS of [10, 2, 0.4]) {
    const mill = run(3600, { kS });
    assert.ok(mill.stoppedAt < 300, `random steps ${kS}: stopped at ${mill.stoppedAt}`);
    assert.equal(mill.cutOff, run(900, { kS }).cutOff);
    assert.equal(mill.inside, run(900, { kS }).inside);
  }
});

test("an exit's height is told from street level when it is known", page, async () => {
  // The exit at one end three metres below the one at the other.
  const g = corridor(12, { y: (v) => (v < 3 ? -3 : 0) });
  g.kinds[0] = 2;
  const walk = (streetElevation) => simulateCrowd(g, { exits: [0, 11], occupantArea: 1, start: [0, 0], leaveAtExit: true, streetElevation });
  const above = (r) => r.exits.find((e) => e.node === 11).above;
  assert.equal(above(walk(null)), 3);
  assert.equal(above(walk(0)), 0);
  const say = (result, leave) => drawn("PeopleLeaving", { crowd: { result, time: 0 }, settings: { crowd: true, crowdLeaveAtExit: leave, perfOccupantArea: 1 }, ready: true, exitCount: 2 });
  assert.doesNotMatch(await say(walk(0), true), /no way down/);
  assert.match(await say(walk(-3), true), /more than 1\.5 m above street level: the model shows no way down from it\./);
  assert.match(await say(walk(null), false), /above the lowest: the model shows no way down from it, so they stand at its level\./);
});

test("the route during the fire is checked once more on its last step, and the title names the step checked", page, async () => {
  const g = corridor(12);
  const checks = [];
  let last = -1;
  await new Promise((done) => runFire(g, { model: "flood", firePoint: [0, 0, 0], startPoint: [6, 0, 0], exitPoint: [11, 0, 0], maxSteps: 9, delayMs: 0, reroute: true, interval: 5 }, { onMessage: (m) => (m.type === "path_update" ? checks.push([m.step, m.found]) : (last = m.step)), onDone: done }));
  assert.equal(last, 8);
  assert.deepEqual(checks, [[0, true], [5, true], [8, false]]);
  assert.match(await drawn("RerouteResult", { dynamicPath: { found: true, step: 55, cost: 9 }, step: 59 }), /Route still clear at step 55/);
});

/** A forecast of clear air, but for the places given. */
const forecastOf = (n, horizon, untenable = new Float64Array(n).fill(Infinity)) => ({ n, K: 1, frameSeconds: horizon, horizon, rate: new Float32Array(n), untenable, closes: Float64Array.from(untenable, (u) => Math.min(u, horizon)) });

test("a plan with no way out says whether the fire, the forecast's length or the graph is why", () => {
  const n = 101, g = corridor(n), exits = [100];
  const plan = (forecast, graph = g) => ({ ...planWithForecast(graph, { start: 0, exits, forecast, speed: 1 }), horizon: forecast.horizon, noRoute: whyNoRoute(graph, 0, 0, { exits, forecast, speed: 1 }) });
  const short = plan(forecastOf(n, 60));
  assert.deepEqual(short.noRoute, { why: "forecast", arrival: 100 });
  assert.match(noRouteText(short).heading, /^Cannot tell: the forecast is too short/);
  assert.match(noRouteText(short).text, /end at 100 s and the forecast ends at 60 s/);
  assert.equal(plan(forecastOf(n, 200)).noRoute, null);
  const burnt = new Float64Array(n).fill(Infinity);
  burnt[50] = 0;
  assert.equal(plan(forecastOf(n, 200, burnt)).noRoute.why, "fire");
  assert.equal(noRouteText(plan(forecastOf(n, 200, burnt))).leave, "too late");
  const split = corridor(n);
  split.edges = split.edges.filter((_, i) => i >> 1 !== 50);
  assert.equal(plan(forecastOf(n, 200), split).noRoute.why, "connection");
  // Places with no safe time: those the fire cuts off, not those too far for the forecast.
  const late = (forecast) => placesTooLate(g, doseDeadlineMap(g, { exits, forecast, limit: 0.3, speed: 1 }).deadline, { exits, forecast, speed: 1 });
  assert.equal(late(forecastOf(n, 60)), 0);
  assert.equal(late(forecastOf(n, 200, burnt)), 51);
  // The worker asks when no route was found, and counts those places for the field note.
  const worker = readFileSync(resolve(src, "workers/forecast.worker.js"), "utf8");
  assert.match(worker, /plan\.earliest \? null : whyNoRoute\(graph, start, depart,/);
  assert.match(worker, /placesTooLate\(graph, map\.deadline,/);
});

test("the plan's card gives the reason, and claims no route it did not find", page, async () => {
  const inputs = { departAfter: 0, doseLimit: 0.3, forecastSecondsPerStep: 5 };
  const settings = { ...inputs, forecastExits: "model", fireModel: "flood" };
  const snapshot = { safe: false, beyondForecast: false, lateBy: 4, nodes: [] };
  const none = { front: [], earliest: null, leaveBy: null, leastDose: null, horizon: 180, model: "flood", snapshot };
  const say = (result) => drawn("ForecastSection", { studio: { graph: {}, points: {}, settings, setSettings() {}, forecastPlan: { result, inputs }, fire: {}, modelInfo: {}, semantics: null }, exits: { final: [1] } });
  const fire = await say({ ...none, noRoute: { why: "fire", arrival: null } });
  assert.match(fire, /No safe route within the forecast/);
  assert.match(fire, /untenable\. No other route is safe either\./);
  assert.doesNotMatch(fire, /The forecast route avoids it/);
  const short = await say({ ...none, noRoute: { why: "forecast", arrival: 208.3 } });
  assert.match(short, /Leave withinnot known/);
  assert.match(short, /would end at 209 s and the forecast ends at 180 s/);
  assert.doesNotMatch(short, /too late|No other route is safe/);
});

test("the slime's way out counts the places already closed when a walker gets there", page, async () => {
  const g = corridor(40);
  const closes = new Float64Array(40).fill(Infinity);
  closes[20] = 5;
  closes[2] = 1000;
  const r = slimeEgress(g, { exits: [39], start: 0, closes, fire: "soft", seed: 1, walkSpeed: 1.2 });
  assert.equal(r.route.met, 1);
  assert.equal(slimeEgress(g, { exits: [39], start: 0, seed: 1 }).route.met, 0);
  const say = (route) => drawn("SlimeMould", { slime: { result: { ...r, route: { ...r.route, ...route } } }, settings: { slimeFire: "soft" }, ready: true, hasStart: true, fireReady: true });
  assert.match(await say({}), /Not a safe way out: 1 of its 40 places is already untenable when someone leaving at once gets there\./);
  assert.match(await say({ met: 0, closed: 35 }), /Leaving at once keeps ahead of the fire; by \d+ s 35 of its 40 places are untenable\./);
});

test("the audit lists the worst first, names each storey and counts what it leaves out", page, async () => {
  const issue = (severity, name) => ({ severity, kind: "Door too narrow", name, measured: "0.70 m", required: "0.815 m" });
  const storey = (label, issues) => ({ storey: label, label, audit: { rooms: { onFoot: 9, byChair: 0, turnable: 0 }, egress: [], required: 1, issues, act: [] } });
  const fine = { storeys: [storey("Ground floor", Array.from({ length: 6 }, (_, k) => issue("medium", `G${k}`))), storey("First floor", Array.from({ length: 7 }, (_, k) => issue("high", `F${k}`)))] };
  const say = (props = {}) => drawn("Accessibility", { egress: { fine }, settings: { accessProfile: "icc" }, ready: true, ...props });
  const text = await say();
  assert.ok(text.indexOf("First floor, F0") >= 0 && text.indexOf("First floor, F0") < text.indexOf("Ground floor, G0"));
  assert.match(text, /and 5 more \(0 of them high\), all in the CSV below\./);
  assert.match(await say({ stale: "Made with other settings. Changed since: sprinklers. Audit again." }), /Changed since: sprinklers\. Audit again\./);
  // The lift sentence: only when the building has lifts that are switched off does it point to the switch.
  const noWay = { storeys: [storey("First floor", [])] };
  assert.match(await say({ egress: { fine: noWay } }), /no lift on the graph reaches it;/);
  assert.match(await say({ egress: { fine: noWay }, liftsOff: true }), /the lifts are switched off \(Use lifts and escalators, in Run\)/);
});

test("a card made with other settings says so before its verdict", page, async () => {
  const stale = "Made with other settings. Changed since: what burns first. Try again.";
  const attempt = { outcome: "success", reasons: [], source: "the PlumeGraph run", tGo: 30, fireClass: "A", unit: "abc-2.3" };
  assert.match(await drawn("ExtinguisherAttempt", { attempt }), /Put out/);
  assert.match(await drawn("ExtinguisherAttempt", { attempt }), /ABC dry chemical, 2\.3 kg/);
  assert.equal(await drawn("ExtinguisherAttempt", { attempt: { ...attempt, stale } }), stale);
  const map = { result: { rooms: [], summary: { farthest: 20 }, limit: 60, critical: {}, sweep: [] } };
  assert.match(await drawn("EgressMap", { egress: map, settings: {}, ready: true, stale: "Made with other settings. Changed since: sprinklers. Map again." }), /Changed since: sprinklers\. Map again\.Farthest walk 20\.0 m/);
});

test("the results tell the details of the run on screen, not of a newer one a plan has made", page, async () => {
  const card = (kw, x = {}) => ({ peak: kw, step: 60, steps: 60, horizon: 180, cell: 0.27, grid: [10, 10, 10], cells: 1000, done: true, solver: "validated", snapDoors: true, burnerVapour: true, ...x });
  const studio = {
    graph: { stats: { nodes: 2 } }, points: {}, path: null, forecastPlan: {}, settings: { fireModel: "flamescapes", flamescapes: true, crowd: false, doseLimit: 0.3 }, setSettings() {}, modelInfo: {},
    fire: { model: "flamescapes", step: 60, running: false, combustion: card(4321, { smokeExhaust: { active: true } }), started: { settings: {}, fire: [0, 0, 0] } },
  };
  const say = (fireInfo) => drawn("ResultsPanel", { studio, fireFrames: [{ time: 3, T: [20], vis: [30] }], fireInfo, advanced: true, slime: {}, egress: {}, crowd: {}, code: {}, sprinklers: {}, perfReport: [], perfBatch: {} });
  const text = await say(card(1234));
  assert.match(text, /1,?234/);
  assert.doesNotMatch(text, /4,?321|Smoke exhaust/);
});

test("people left out of the simulation and people still inside are both said, in Results and in the guided run", () => {
  const all = { people: 50, wanted: 200, capped: true, inside: 0, lastOut: 80 };
  assert.equal(exitTimeText(all), "over 80 s (crowd, 50 of 200 people)");
  assert.equal(exitTimeText({ ...all, inside: 10, cutOff: 10 }), "over 80 s for the 40 who get out (crowd, 50 of 200 people)");
  assert.equal(exitTimeText({ ...all, inside: 10, stoppedAt: 3600 }), "More than 3,600 s (crowd, 50 of 200 people): 10 still on the way");
  assert.equal(exitTimeText({ ...all, inside: 50, cutOff: 50 }), "Nobody gets out (crowd, 50 of 200 people)");
  const said = (crowd) => guidedHeadline({ path: true, people: true }, { route: { found: true, length: 12 }, crowd });
  assert.match(said(all), /50 of 200 people were simulated and walk out, the last at 80 s; everyone would take longer\./);
  assert.match(said({ ...all, inside: 10 }), /50 of 200 people were simulated; 40 of them walk out, the last at 80 s; everyone would take longer\./);
  assert.match(said({ ...all, inside: 50 }), /50 of 200 people were simulated and none of them gets out\./);
  assert.match(said({ people: 50, wanted: 50, inside: 50, lastOut: 0 }), /Nobody of the 50 people gets out\./);
  assert.match(said({ people: 50, wanted: 50, inside: 5, lastOut: 80 }), /45 of 50 people walk out, the last at 80 s\./);
});
