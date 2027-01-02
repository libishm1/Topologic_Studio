// Run with: node --test src/core/fireRoutesAndForecast.test.mjs
// The route during a fire, the plan with the forecast, the performance check
// and the learned escape: what each may call safe, and when it cannot tell.
import assert from "node:assert/strict";
import { test } from "node:test";
import { runFire, untenableRule } from "./fire.js";
import { followRoute, routeHeading } from "./lostRoute.js";
import { guidedHeadline } from "./guided.js";
import { summarizeResults } from "./workflowMode.js";
import { doseFront, forecastFromFrames, linkDose, planWithForecast } from "./forecast.js";
import { doseDeadline, doseDeadlineMap } from "./deadline.js";
import { beyondForecast } from "./beyondForecast.js";
import { performanceCheck } from "./performanceCheck.js";
import { caseFigures, planCases } from "./perfReport.js";
import { trainSafeRl } from "./rlSafe.js";
import { trainRl } from "./rl.js";
import { successiveHalving } from "./scenarioScreen.js";

/** A grid of w x h places `s` m apart on one floor, y up, node j * w + i at (i s, 0.75, j s). */
function grid(w, h, s = 1) {
  const nodes = [], edges = [];
  for (let j = 0; j < h; j += 1) for (let i = 0; i < w; i += 1) nodes.push(i * s, 0.75, j * s);
  for (let j = 0; j < h; j += 1) {
    for (let i = 0; i < w; i += 1) {
      if (i < w - 1) edges.push(j * w + i, j * w + i + 1);
      if (j < h - 1) edges.push(j * w + i, j * w + i + w);
    }
  }
  return { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: new Uint8Array(w * h), blocked: new Uint8Array(edges.length / 2), upAxis: "y", agentHeight: 0.75, spacing: s };
}
const point = (g, v) => [g.nodes[v * 3], g.nodes[v * 3 + 1], g.nodes[v * 3 + 2]];
/** A small seeded generator, so a failure can be run again. */
const seeded = (seed) => () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;

// ------------------------------------------------ the route during the fire

const LIMITS = { untenableAbove: 80, zoneUntenableC: 60, zoneSmoke: true, flamescapesUntenableC: 60, flamescapesVisibility: 10, flamescapesSmoke: true };
/** The first answer of the route during a fire whose one frame is given, a value a node. */
const during = (g, frame, opts) =>
  new Promise((resolve) => {
    runFire(g, { model: "flamescapes", zoneFrames: [frame].values(), firePoint: point(g, 0), delayMs: 0, reroute: true, interval: 1, ...opts }, { onMessage: (m) => m.type === "path_update" && resolve(m) });
  });
/** Three rows of nine, the middle column at T: the way from 9 to 17 has to cross it. */
const across = (T) => Float64Array.from({ length: 27 }, (_, v) => (v % 9 === 4 ? T : 20));

test("a route through gas over the plan's limit is not reported as clear, with no limit of one's own", async () => {
  const g = grid(9, 3), ends = { startPoint: point(g, 9), exitPoint: point(g, 17) };
  const seen = (vis) => untenableRule("flamescapes", LIMITS, () => new Float32Array(27).fill(vis));
  const cut = await during(g, across(110), { ...ends, untenable: seen(100) });
  assert.equal(cut.found, false);
  assert.ok(cut.path.length > 0, "the least-hazard route is still drawn");
  assert.match(cut.note, /60 °C or more.*reaches 110 °C.*not a safe route/);
  // Warm, and under the limit: only a cost, as before.
  assert.equal((await during(g, across(50), { ...ends, untenable: seen(100) })).found, true);
  const dark = await during(g, across(25), { ...ends, untenable: seen(4) });
  assert.equal(dark.found, false, "too dark to see 10 m");
  assert.match(dark.note, /start itself is untenable now.*visibility below 10 m.*visibility down to 4 m/);
  // Round it where there is a way round.
  const gap = across(110);
  gap[4] = 20;
  const round = await during(g, gap, { ...ends, untenable: seen(100) });
  assert.equal(round.found, true);
  assert.ok(round.node_ids.includes(4));
});

test("the limit typed in closes a link by its hotter end, not by the mean of the two", async () => {
  const g = grid(9, 3), ends = { startPoint: point(g, 9), exitPoint: point(g, 17) };
  // 110 beside 20 has a mean of 65: under both limits, though the place is over them.
  for (const lethality of [100, 70]) assert.equal((await during(g, across(110), { ...ends, lethality })).found, false, `${lethality} °C`);
  assert.equal((await during(g, across(110), { ...ends, lethality: 120 })).found, true);
  // A stricter limit than the plan's is named as the user's.
  const own = await during(g, across(50), { ...ends, lethality: 40, untenable: untenableRule("zone", { ...LIMITS, zoneSmoke: false }) });
  assert.equal(own.found, false);
  assert.match(own.note, /above the 40 °C you set\)/);
});

test("the route's limits are the plan's for each fire model", () => {
  assert.equal(untenableRule("flood", LIMITS), null);
  assert.equal(untenableRule("radial", LIMITS), null);
  assert.equal(untenableRule("temperature", LIMITS).above, 80);
  assert.match(untenableRule("temperature", LIMITS).what, /heat index of 80/, "an index is not called a temperature");
  assert.equal(untenableRule("zone", LIMITS).smoky(0, 0, 35), true, "in the smoke layer");
  assert.equal(untenableRule("zone", LIMITS).smoky(0, 0, 20), false);
  assert.equal(untenableRule("zone", { ...LIMITS, zoneSmoke: false }).smoky, null);
  assert.equal(untenableRule("flamescapes", { ...LIMITS, flamescapesSmoke: false }, () => null).smoky, null);
});

test("a route that had no safe way for a time is not called still clear once the smoke has gone", async () => {
  const g = grid(9, 3), T = [20, 110, 110, 20].map(across), checks = [], follow = followRoute();
  await new Promise((done) => {
    runFire(g, { model: "flamescapes", zoneFrames: T.values(), firePoint: point(g, 0), startPoint: point(g, 9), exitPoint: point(g, 17), maxSteps: 4, delayMs: 0, reroute: true, interval: 1, untenable: untenableRule("zone", LIMITS) }, { onMessage: (m) => m.type === "path_update" && checks.push({ ...m, ...follow(m.found, m.step) }), onDone: done });
  });
  const [first, last] = [checks[0], checks.at(-1)];
  assert.equal(routeHeading(first, first.step).text, `Route still clear at step ${first.step}`);
  assert.equal(last.found, true);
  assert.deepEqual(last.node_ids, first.node_ids, "the same way, open again");
  const lost = checks.find((c) => !c.found).step;
  assert.deepEqual(routeHeading(last, last.step), { ok: false, text: `No safe route from step ${lost}; one again by step ${last.step}` });
  assert.match(guidedHeadline({ fire: { model: "zone" } }, { reroute: last }), new RegExp(`no safe route from step ${lost}; one again by step ${last.step}`));
  assert.equal(summarizeResults({ path: { found: true, length: 8 }, dynamicPath: last }).peopleCutOffLabel, `No safe route from step ${lost} to step ${last.step}`);
  // A route never lost reads as before.
  assert.equal(routeHeading({ found: true, lostAt: null, firstChange: 5, clearBy: 20 }, 30).text, "Changed at step 5; clear again by step 20");
});

// ------------------------------------------------------- the learned escape

test("a start in the fire has no escape, and a step limit too short for the way round says so", () => {
  const g = grid(9, 5), at = (v) => point(g, v);
  const lit = { startPoint: at(0), exitPoint: at(8), firePoint: at(0) };
  for (const r of [trainSafeRl(g, lit), trainRl(g, { ...lit, episodes: 3, seed: 1 })]) {
    assert.equal(r.escape_steps, null);
    assert.equal(r.reached_exit, false);
    assert.match(r.note, /The start is in the fire/);
  }
  assert.ok(!trainSafeRl(g, lit).certified);
  // A slow fire across the straight way forces a way round of more than its 8 moves.
  const slow = { startPoint: at(18), exitPoint: at(26), firePoint: at(22), fireSpeed: 0.2 };
  const far = trainSafeRl(g, slow).escape_steps;
  assert.ok(far > 8);
  assert.match(trainSafeRl(g, { ...slow, maxSteps: far - 1 }).note, new RegExp(`raise the step limit to ${far}`));
  assert.match(trainRl(g, { ...slow, maxSteps: far - 1, episodes: 2, seed: 1 }).note, new RegExp(`raise the step limit to ${far}`));
  // Where no limit helps, the fire is what stops it.
  const line = grid(9, 1), shut = { startPoint: point(line, 0), exitPoint: point(line, 8), firePoint: point(line, 6) };
  assert.match(trainSafeRl(line, { ...shut, maxSteps: 9 }).note, /No route escapes this fire/);
  assert.match(trainRl(line, { ...shut, maxSteps: 9, episodes: 2, seed: 1 }).note, /No route escapes this fire/);
});

// ------------------------------------------------------ the forecast's end

const frames = (n, seconds, fill = () => {}) => {
  const K = seconds / 10, f = { n, K, frameSeconds: 10, T: new Float32Array(n * K).fill(20), vis: new Float32Array(n * K).fill(100), co: new Float32Array(n * K) };
  fill(f, K);
  return f;
};
const RSET = { levels: [0], detection: 60, alarm: 30, pre1: 60, pre99: 180 };
/** The map and the check on one forecast. */
const judge = (g, exits, forecast, opts = {}) => {
  const o = { exits, forecast, limit: opts.limit ?? 0.3, standFrom: 0 };
  const map = doseDeadlineMap(g, o), beyond = beyondForecast(g, { ...o, step: map.step, deadline: map.deadline });
  return { map, beyond, check: performanceCheck(g, map.deadline, { ...RSET, exits, horizon: forecast.horizon, step: map.step, beyond, ...opts.rset }) };
};

test("a forecast that is too short never fails a building with no fire, and the length it advises passes", () => {
  // 1.7 m links do not divide by the map's step, so its walking times are rounded up on every one.
  const g = grid(30, 4, 1.7), clear = (seconds) => judge(g, [0], forecastFromFrames(frames(120, seconds))).check;
  for (const seconds of [120, 200, 280]) {
    const r = clear(seconds);
    assert.equal(r.status, "cannot tell", `${seconds} s`);
    assert.equal(r.storeys[0].fail, 0);
    assert.equal(r.storeys[0].worstMargin, Infinity, "not known, so none is given");
  }
  assert.equal(clear(10 * Math.ceil(clear(120).needHorizon / 10)).status, "pass");
});

test("a place the fire cuts off fails however short the forecast", () => {
  const g = grid(30, 1);
  // The only way out closes at place 10 after 30 s.
  const f = forecastFromFrames(frames(30, 200, ({ n, T }, K) => { for (let k = 3; k < K; k += 1) T[k * n + 10] = 200; }));
  const { check } = judge(g, [0], f);
  assert.equal(check.status, "fail");
  assert.equal(check.storeys[0].fail, 20);
  assert.equal(check.storeys[0].open, 10);
  assert.ok(check.storeys[0].worstMargin < 0);
});

test("a deadline the dose sets is not final while a cleaner way ends after the forecast", () => {
  // Exits at both ends of a corridor; places 1 to 19 hot from 60 s, never closed. From 20 to 63 the
  // short way costs more dose than the limit, and the long clean way may end after a short forecast.
  const g = grid(100, 1), exits = [0, 99];
  const run = (seconds) => judge(g, exits, forecastFromFrames(frames(100, seconds, ({ n, T }, K) => { for (let k = 6; k < K; k += 1) T.fill(100, k * n + 1, k * n + 20); }), { threshold: 120, doses: false }), { limit: 0.02, rset: { detection: 40, pre1: 20, pre99: 80 } }).check.storeys[0];
  const long = run(900), short = run(180);
  assert.equal(long.open, 0);
  assert.equal(short.fail, long.fail, "the short forecast fails no place the long one passes");
  assert.ok(short.open > 0);
  assert.equal(run(10 * Math.ceil(short.needHorizon / 10)).open, 0, "the length it advises is enough to tell");
});

test("standing in thin gas after the forecast's end counts towards the limit, from ignition", () => {
  // The same gas everywhere from the start: a longer forecast of it is the fire held.
  const g = grid(12, 1), run = (seconds) => judge(g, [0], forecastFromFrames(frames(12, seconds, ({ co }) => co.fill(1200)), { doses: false }));
  const short = run(60), long = run(1200);
  for (let v = 1; v < 12; v += 1) {
    assert.ok(short.map.deadline[v] < 60 && long.map.deadline[v] > 120 && long.map.deadline[v] < 1100);
    assert.ok(Math.abs(short.beyond.latest[v] - long.map.deadline[v]) < 2, `place ${v}: ${short.beyond.latest[v]} against ${long.map.deadline[v]}`);
  }
});

test("the forecast worker counts the dose from ignition in all it returns, and sends each map's bound", async () => {
  const g = grid(30, 2), n = 60, f = frames(n, 300, ({ co }) => co.fill(3000)), exits = [0, 29], limit = 0.15;
  const sent = [];
  globalThis.self = { postMessage: (m) => sent.push(m) };
  await import("../workers/forecast.worker.js");
  const payload = { graph: g, start: 15, exits, seed: 40, model: "flamescapes", threshold: 60, speed: 1.2, depart: 30, limit, useWalls: true, withMap: true, blockNearExit: true, frames: { ...f, smoke: true, visibilityLimit: 10 } };
  globalThis.self.onmessage({ data: { id: 1, payload } });
  delete globalThis.self;
  assert.equal(sent[0].error, undefined);
  const r = sent[0].result, forecast = forecastFromFrames(f, { fedCrit: limit }), o = { exits, forecast, limit, standFrom: 0 };
  assert.ok(Math.abs(r.leaveBy.good - doseDeadline(g, 15, { ...o, tolerance: 0.1 }).good) < 1e-9);
  assert.ok(r.leastDose.dose > doseFront(g, 15, { exits, forecast, depart: 30 }).front.at(-1).dose, "the half minute of waiting is in the plan's dose");
  assert.deepEqual(r.deadlines, doseDeadlineMap(g, o).deadline);
  assert.equal(r.beyond.latest.length, n);
  assert.deepEqual(r.beyondBlocked, beyondForecast(g, { ...o, exits: r.exitsLeft, step: r.mapStep, deadline: r.deadlinesBlocked }));
  assert.equal(r.unsure, false);
});

test("what a longer forecast could give is the deadline of the same fire held for longer", () => {
  const rnd = seeded(11);
  let set = 0, settled = 0;
  for (let c = 0; c < 60; c += 1) {
    const w = 12 + Math.floor(rnd() * 28), h = 1 + Math.floor(rnd() * 3), g = grid(w, h), n = w * h, exits = [0, n - 1];
    for (let e = 0; e < g.blocked.length; e += 1) g.blocked[e] = h > 1 && rnd() < 0.1 ? 1 : 0;
    const from = Array.from({ length: n }, () => (rnd() < 0.4 ? 1 + Math.floor(rnd() * 5) : 99)), hot = Array.from({ length: n }, () => 60 + rnd() * 90);
    const at = (seconds) => forecastFromFrames(frames(n, seconds, ({ T }, K) => { for (let k = 0; k < K; k += 1) for (let v = 0; v < n; v += 1) if (k >= from[v]) T[k * n + v] = hot[v]; }), { threshold: 130, doses: false });
    const o = { exits, limit: 0.03 + rnd() * 0.1, blocked: g.blocked, standFrom: 0, step: 0.25 };
    const short = at(60), map = doseDeadlineMap(g, { ...o, forecast: short }), beyond = beyondForecast(g, { ...o, forecast: short, deadline: map.deadline });
    const long = doseDeadlineMap(g, { ...o, forecast: at(600) }).deadline;
    for (let v = 0; v < n; v += 1) {
      assert.ok(beyond.latest[v] >= long[v] - 1e-9 || long[v] > 500, `case ${c} place ${v}: ${beyond.latest[v]} against ${long[v]}`);
      if (beyond.latest[v] < 60 && beyond.latest[v] > map.deadline[v]) {
        set += 1;
        assert.equal(beyond.latest[v], long[v], `case ${c} place ${v}`);
      }
      // Asked to start between the two, the length it advises is enough to tell.
      if (map.deadline[v] < 50 && beyond.latest[v] >= 50) {
        const enough = at(10 * Math.ceil((50 + beyond.walk[v] + 2 * o.step) / 10));
        const then = doseDeadlineMap(g, { ...o, forecast: enough }).deadline;
        assert.ok(then[v] >= 50 || beyondForecast(g, { ...o, forecast: enough, deadline: then }).latest[v] < 50, `case ${c} place ${v} at ${enough.horizon} s`);
        settled += 1;
      }
    }
  }
  assert.ok(set > 20 && settled > 100, `${set} set by the dose, ${settled} settled by a longer forecast`);
});

test("a plan's cases hand each map its own bound to the check, and no worst margin is printed where none is known", () => {
  const got = [];
  const check = (graph, deadlines, opts) => {
    got.push(opts.beyond);
    return { status: "cannot tell", storeys: [{ worstMargin: Infinity, worstRatio: Infinity, share: 1, worstWait: null }] };
  };
  const criterion = { label: "c", factor: 1, margin: 0 };
  const cases = planCases(check, {}, { deadlines: "a", deadlinesBlocked: "b", exitsLeft: [1], beyond: "A", beyondBlocked: "B", detectionSlowest: 80 }, { criterion, sensitivity: criterion, fromCeiling: true, exits: [0, 1], detection: 60 });
  assert.deepEqual(got, ["A", "B", "A"]);
  assert.equal(caseFigures(cases[0]).worstMargin, Infinity);
  // One storey passes and another cannot be told: the margin of the first is not the worst.
  const storey = (open, worstMargin) => ({ open, worstMargin, worstRatio: 1.2, share: 1, worstWait: null });
  assert.equal(caseFigures({ result: { status: "cannot tell", storeys: [storey(0, 40), storey(3, Infinity)] } }).worstMargin, Infinity);
  assert.equal(caseFigures({ result: { status: "fail", storeys: [storey(0, -20), storey(3, Infinity)] } }).worstMargin, -20);
});

// --------------------------------------------------------- the dose search

/** Uneven gas: every place has its own CO, so nearly every route has its own dose. */
const uneven = (n, seconds = 200) => forecastFromFrames(frames(n, seconds, ({ co }, K) => { for (let v = 0; v < n; v += 1) for (let k = 0; k < K; k += 1) co[k * n + v] = 1500 * Math.abs(Math.sin(v * 78.233)); }));

test("a dose search out of labels still gives the earliest route with its dose, and the leaving time stays certain", () => {
  const g = grid(30, 30), n = 900, o = { exits: [n - 1], forecast: uneven(n) };
  const whole = doseFront(g, 0, o), short = doseFront(g, 0, { ...o, maxLabels: 500 });
  assert.equal(whole.truncated, false);
  assert.equal(short.truncated, true);
  assert.ok(short.front.length > 0);
  assert.ok(Math.abs(short.front[0].arrival - whole.front[0].arrival) < 1e-9);
  assert.ok(short.front.at(-1).dose >= whole.front.at(-1).dose - 1e-12, "never better than the least");
  short.front.forEach((r, i) => {
    if (i) assert.ok(r.arrival > short.front[i - 1].arrival && r.dose < short.front[i - 1].dose);
    let dose = 0;
    for (let k = 1; k < r.nodes.length; k += 1) dose += linkDose(o.forecast, r.nodes[k - 1], r.nodes[k], r.times[k - 1], r.times[k]);
    assert.ok(Math.abs(dose - r.dose) < 1e-9, "the dose given is the route's");
  });
  const by = doseDeadline(g, 0, { ...o, limit: 0.3 });
  assert.equal(by.truncated, false);
  const least = (t) => doseFront(g, 0, { ...o, depart: t }).front.at(-1)?.dose ?? Infinity;
  assert.ok(least(by.good) <= 0.3 && !(least(by.bad) <= 0.3));
});

test("a dose search cut short finds the route within the limit for the plan too, or says it cannot tell", () => {
  const g = grid(30, 30), o = { exits: [899], forecast: uneven(900) }, least = doseFront(g, 0, o).front.at(-1).dose;
  const plan = (limit) => planWithForecast(g, { start: 0, ...o, limit, maxLabels: 500 });
  // The rougher trade-off alone has nothing as low as this limit, though a route within it exists.
  assert.ok(doseFront(g, 0, { ...o, maxLabels: 500 }).front.at(-1).dose > least * 1.05);
  const found = plan(least * 1.05);
  assert.ok(found.leastDose.dose <= least * 1.05);
  assert.ok(!found.unsure);
  found.front.forEach((r, i) => i && assert.ok(r.arrival > found.front[i - 1].arrival && r.dose < found.front[i - 1].dose));
  // Out of labels again: neither "above the limit" nor "too late" is known.
  const open = plan(least * 1.2);
  assert.ok(open.leastDose.dose > least * 1.2 && open.unsure);
  const by = doseDeadline(g, 0, { ...o, limit: least * 1.2, maxLabels: 500 });
  assert.equal(by.good, null);
  assert.ok(by.truncated);
  // Below what any route can have, the answer is no, and certain.
  assert.ok(!plan(least * 0.9).unsure);
  assert.equal(doseDeadline(g, 0, { ...o, limit: least * 0.9, maxLabels: 500 }), null);
});

test("asked only whether a route is within a dose, the search answers as the whole trade-off does", () => {
  const g = grid(12, 12), n = 144, rnd = seeded(5);
  let yes = 0, no = 0;
  for (let c = 0; c < 60; c += 1) {
    const co = Array.from({ length: n }, () => 4000 * rnd()), start = Math.floor(rnd() * n), depart = 60 * rnd();
    const forecast = forecastFromFrames(frames(n, 200, (f, K) => { for (let k = 0; k < K; k += 1) for (let v = 0; v < n; v += 1) f.co[k * n + v] = (co[v] * k) / K; }));
    const o = { exits: [n - 1], forecast, depart, standFrom: 0 }, front = doseFront(g, start, o).front;
    if (!front.length) continue;
    // Just under and just over the least dose, and just under the earliest route's.
    for (const enough of [front.at(-1).dose * 0.99, front.at(-1).dose * 1.01, front[0].dose * 0.999]) {
      const got = doseFront(g, start, { ...o, enough }).front, right = front.at(-1).dose <= enough;
      assert.equal(got.length > 0, right, `case ${c} at ${enough}`);
      if (got.length) assert.ok(got.at(-1).dose <= enough);
      if (right) yes += 1;
      else no += 1;
    }
  }
  assert.ok(yes > 20 && no > 20);
});

test("the dose breathed while waiting counts in the leaving time and in the plan", () => {
  const g = grid(30, 1), n = 30, forecast = forecastFromFrames(frames(n, 400, ({ co }) => co.fill(3000)), { doses: false });
  const o = { exits: [n - 1], forecast, limit: 0.15 };
  const walk = doseDeadline(g, 0, o), stand = doseDeadline(g, 0, { ...o, standFrom: 0 });
  assert.ok(stand.good < walk.good - 5);
  // Leaving at the time given, the dose from ignition is at the limit and not over it.
  const total = linkDose(forecast, 0, 0, 0, stand.good) + doseFront(g, 0, { ...o, depart: stand.good }).front.at(-1).dose;
  assert.ok(total <= 0.15 + 1e-9 && total > 0.149, `${total}`);
  const plan = (standFrom) => planWithForecast(g, { start: 0, exits: o.exits, forecast, depart: 60, standFrom }).leastDose.dose;
  assert.ok(plan(0) > plan(null));
});

// ------------------------------------------------------- the screening tool

test("failed screening runs go on without taking a scored fire's place", async () => {
  const cheap = { a: null, b: null, c: null, d: 5, e: 40, f: 50, g: 60, h: 70, i: 80 };
  const screen = (scores) =>
    successiveHalving(Object.keys(scores).map((id) => ({ id })), [{ id: "zone" }, { id: "fine" }], (arm, rung) => {
      if (rung.id === "fine") return scores[arm.id] ?? 200;
      if (scores[arm.id] === null) throw new Error("no run");
      return scores[arm.id];
    });
  const r = await screen(cheap);
  assert.deepEqual(r.rungs[0].kept, ["a", "b", "c", "d", "e"]);
  assert.equal(r.ranking[0].id, "d");
  // All failed: nothing is known of any, so all go on.
  assert.deepEqual((await screen({ a: null, b: null, c: null })).rungs[0].kept, ["a", "b", "c"]);
});
