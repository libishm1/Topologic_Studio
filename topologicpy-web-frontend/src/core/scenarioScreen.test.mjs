/** Screening fire scenarios: successive halving, Hyperband and the pilot's measures (scenarioScreen.js). */
import test from "node:test";
import assert from "node:assert/strict";
import { cutSurvival, hyperband, hyperbandBrackets, ranks, sampleArms, scenarioScore, spearman, successiveHalving } from "./scenarioScreen.js";
import { seeded } from "./doorStates.js";

const armsOf = (n) => Array.from({ length: n }, (_, i) => ({ id: `a${String(i).padStart(2, "0")}`, truth: i }));
const RUNGS = [{ id: "r0", cost: 1 }, { id: "r1", cost: 3 }, { id: "r2", cost: 9 }, { id: "r3", cost: 27 }];

test("with rungs that rank truly, halving finds the worst arms and spends far less than running all", async () => {
  const arms = armsOf(81);
  const res = await successiveHalving(arms, RUNGS, (arm) => arm.truth);
  assert.deepEqual(res.rungs.map((r) => r.evaluated.length), [81, 27, 9, 3]);
  assert.deepEqual(res.ranking.map((e) => e.id), ["a00", "a01", "a02"]);
  assert.equal(res.runs, 81 + 27 + 9 + 3);
  assert.equal(res.cost, 81 + 27 * 3 + 9 * 9 + 3 * 27);
  assert.ok(res.cost < 81 * 27 / 6);
  // Every arm is either ranked or listed as eliminated, once, with its rung.
  assert.equal(res.eliminated.length, 78);
  assert.equal(new Set([...res.eliminated.map((e) => e.id), ...res.ranking.map((e) => e.id)]).size, 81);
  assert.deepEqual(res.eliminated.filter((e) => e.rung === "r0").length, 54);
});

test("keep sets the survivors of each rung", async () => {
  const res = await successiveHalving(armsOf(30), RUNGS.slice(0, 3), (arm) => arm.truth, { keep: [10, 2] });
  assert.deepEqual(res.rungs.map((r) => r.evaluated.length), [30, 10, 2]);
});

test("ties with the cutoff and arms within the band go on", async () => {
  const arms = armsOf(9);
  const tied = await successiveHalving(arms, RUNGS.slice(0, 2), (arm, rung) => (rung.id === "r0" ? Math.floor(arm.truth / 4) : arm.truth));
  assert.equal(tied.rungs[0].kept.length, 4); // a00..a03 all score 0
  const banded = await successiveHalving(arms, RUNGS.slice(0, 2), (arm) => arm.truth, { band: 2 });
  assert.deepEqual(banded.rungs[0].kept, ["a00", "a01", "a02", "a03", "a04"]);
  assert.equal(banded.rungs[0].band, 2);
});

test("the worst seed scores an arm, and the auto band is the median spread between seeds", async () => {
  const rungs = [{ id: "r0", seeds: 3 }, { id: "r1" }];
  const res = await successiveHalving(armsOf(6), rungs, (arm, rung, seed) => (rung.id === "r0" ? arm.truth * 10 + seed * 4 : arm.truth), { band: "auto" });
  assert.deepEqual(res.rungs[0].evaluated[1].scores, [10, 14, 18]);
  assert.equal(res.rungs[0].evaluated[1].score, 10);
  assert.equal(res.rungs[0].band, 8);
  assert.deepEqual(res.rungs[0].kept, ["a00", "a01"]); // cutoff 10, band 8: scores 0 and 10
  assert.equal(res.runs, 18 + 2);
});

test("protected arms skip the screen and are ranked at the last rung", async () => {
  const arms = armsOf(9);
  arms[8].protected = true;
  const seen = [];
  const res = await successiveHalving(arms, RUNGS.slice(0, 3), (arm) => arm.truth, { onRun: (r) => seen.push(`${r.arm.id}@${r.rung.id}`) });
  assert.ok(res.ranking.some((e) => e.id === "a08"));
  assert.deepEqual(seen.filter((s) => s.startsWith("a08")), ["a08@r2"]);
  assert.ok(!res.eliminated.some((e) => e.id === "a08"));
});

test("a run that fails or gives no score keeps its arm and is marked", async () => {
  const res = await successiveHalving(armsOf(9), RUNGS.slice(0, 2), (arm, rung) => {
    if (arm.id === "a07" && rung.id === "r0") throw new Error("the GPU was lost");
    if (arm.id === "a06" && rung.id === "r0") return { score: NaN };
    return arm.truth;
  });
  const first = res.rungs[0];
  assert.ok(first.kept.includes("a07") && first.kept.includes("a06"));
  assert.equal(first.evaluated.find((e) => e.id === "a07").details[0].failed, "the GPU was lost");
  assert.ok(first.evaluated.find((e) => e.id === "a06").failed);
});

test("runs are kept: a second screen on the same cache runs nothing new", async () => {
  const cache = new Map();
  let calls = 0;
  const run = (arm) => { calls += 1; return arm.truth; };
  await successiveHalving(armsOf(27), RUNGS, run, { cache });
  const again = await successiveHalving(armsOf(27), RUNGS, run, { cache });
  assert.equal(again.runs, 0);
  assert.equal(calls, 27 + 9 + 3 + 1);
});

test("duplicate arm ids and no rungs are refused", async () => {
  await assert.rejects(successiveHalving([{ id: "x" }, { id: "x" }], RUNGS, () => 0), /unique/);
  await assert.rejects(successiveHalving(armsOf(3), [], () => 0), /rung/);
});

test("Hyperband's brackets start later with fewer arms, within the pool", () => {
  assert.deepEqual(hyperbandBrackets(4), [{ start: 0, arms: 81 }, { start: 1, arms: 27 }, { start: 2, arms: 9 }, { start: 3, arms: 3 }]);
  assert.deepEqual(hyperbandBrackets(4, { pool: 30, final: 4 }).map((b) => b.arms), [30, 30, 12, 4]);
});

test("arms are drawn in turn from each stratum, the same for the same seed", () => {
  const arms = armsOf(30).map((a, i) => ({ ...a, stratum: i < 20 ? "ground" : "upper" }));
  const a = sampleArms(arms, 8, 5);
  assert.equal(a.filter((x) => x.stratum === "upper").length, 4);
  assert.deepEqual(a.map((x) => x.id), sampleArms(arms, 8, 5).map((x) => x.id));
  assert.notDeepEqual(a.map((x) => x.id), sampleArms(arms, 8, 6).map((x) => x.id));
  assert.equal(sampleArms(arms, 99, 1).length, 30);
  assert.equal(new Set(sampleArms(arms, 30, 1).map((x) => x.id)).size, 30);
});

test("Hyperband catches a slow fire the cheapest rung misranks, and says which cut missed it", async () => {
  // a00 is the worst at the dearer rungs but looks harmless at r0 (a slow fire in a short run).
  const arms = armsOf(27);
  const run = (arm, rung) => (arm.id === "a00" && rung.id === "r0" ? 1000 : arm.truth);
  const rungs = RUNGS.slice(0, 3);
  const halving = await successiveHalving(arms, rungs, run);
  assert.ok(halving.eliminated.some((e) => e.id === "a00" && e.rung === "r0"));
  const res = await hyperband(arms, rungs, run, { seed: 3 });
  assert.equal(res.brackets.length, 3);
  assert.equal(res.ranking[0].id, "a00");
  assert.deepEqual(res.misses.map((m) => [m.id, m.rung]), [["a00", "r0"]]);
  // Shared runs: fewer than the brackets' sum run alone.
  assert.ok(res.runs < 27 + 9 + 3 + 9 + 3 + 3);
  assert.ok(!res.eliminated.some((e) => e.id === "a00"));
});

test("Hyperband keeps protected arms for the last rung without screening them out", async () => {
  const arms = armsOf(9);
  arms[8].protected = true;
  const seen = [];
  const res = await hyperband(arms, RUNGS.slice(0, 3), (arm, rung) => {
    seen.push(`${arm.id}@${rung.id}`);
    return arm.truth;
  }, { seed: 2 });
  assert.ok(res.ranking.some((e) => e.id === "a08"), "protected arm reaches final ranking");
  assert.deepEqual(seen.filter((s) => s.startsWith("a08")), ["a08@r2"], "protected arm runs only at last rung");
  assert.ok(!res.eliminated.some((e) => e.id === "a08"));
});

test("ranks share ties; Spearman is 1, -1 and near 0 as it should be", () => {
  assert.deepEqual([...ranks([10, 20, 10, 30])], [1.5, 3, 1.5, 4]);
  assert.equal(spearman([1, 2, 3, 4], [10, 20, 30, 45]), 1);
  assert.equal(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1);
  assert.ok(Number.isNaN(spearman([1, 1, 1], [1, 2, 3])));
  const next = seeded(9);
  const a = Array.from({ length: 2000 }, () => next()), b = Array.from({ length: 2000 }, () => next());
  assert.ok(Math.abs(spearman(a, b)) < 0.08);
});

test("cutSurvival: the share of the truly worst arms a cheap cut lets through", () => {
  const dear = [0, 1, 2, 3, 4, 5, 6, 7, 8];
  assert.deepEqual(cutSurvival(dear, dear, { keep: 3, k: 3 }), { share: 1, kept: 3, of: 3, lost: [], passed: 3 });
  const cheap = [50, 1, 2, 3, 4, 5, 6, 7, 8]; // the worst arm looks harmless
  const s = cutSurvival(cheap, dear, { keep: 3, k: 3 });
  assert.deepEqual([s.kept, s.of, s.lost], [2, 3, [0]]);
  assert.equal(cutSurvival(cheap, dear, { keep: 3, k: 3, band: 100 }).share, 1);
  // A rung that cannot tell arms apart keeps them all.
  assert.equal(cutSurvival(new Array(9).fill(7), dear, { keep: 3, k: 3 }).passed, 9);
});

test("scenarioScore: a fire across the only way out scores worse than one in a dead end", () => {
  // A corridor of 21 nodes, 0.5 m apart, the exit at node 0.
  const n = 21;
  const nodes = new Float32Array(n * 3);
  const edges = [];
  for (let v = 0; v < n; v += 1) {
    nodes[v * 3] = v * 0.5;
    if (v) edges.push(v - 1, v);
  }
  const graph = { nodes, edges: Uint32Array.from(edges), blocked: null };
  const H = 600;
  const forecastOf = (at) => {
    const untenable = new Float64Array(n).fill(Infinity);
    for (let v = 0; v < n; v += 1) if (Math.abs(v - at) <= 2) untenable[v] = 100;
    const closes = untenable.map((t) => Math.min(t, H));
    return { n, K: 1, stride: 1, dt: H, frameSeconds: H, horizon: H, rate: new Float32Array(n), untenable, closes };
  };
  const opts = { exits: [0], detection: 60, alarm: 30, pre1: 60, pre99: 180 };
  const nearExit = scenarioScore(graph, forecastOf(3), opts);
  const deadEnd = scenarioScore(graph, forecastOf(18), opts);
  const none = scenarioScore(graph, { ...forecastOf(3), untenable: new Float64Array(n).fill(Infinity), closes: new Float64Array(n).fill(H) }, opts);
  assert.ok(nearExit.score < deadEnd.score, `${nearExit.score} ${deadEnd.score}`);
  assert.ok(deadEnd.score < none.score);
  assert.equal(nearExit.untenable, 5);
  assert.equal(nearExit.places, n);
  assert.ok(nearExit.exposure > 0 && nearExit.exposure < 1);
  // With no fire, a place's time is the run's length less its walk.
  const meanWalk = ((n - 1) / 2) * 0.5 / 1.2;
  assert.ok(Math.abs(none.score - (H - meanWalk)) < 2, `${none.score}`);
  assert.equal(none.exposure, 0);
  assert.equal(none.trapped, 0);
  assert.equal(none.censored, true);
  assert.equal(nearExit.censored, false);
  assert.equal(none.status, "pass");
  assert.ok(none.margin > 0 && Math.abs(none.share - 1) < 1e-6);
  assert.equal(nearExit.status, "fail");
  assert.ok(nearExit.margin < 0 && nearExit.margin < none.margin);
  assert.ok(nearExit.share > 0 && nearExit.share < deadEnd.share && deadEnd.share < 1);
  assert.ok(nearExit.score >= 0 && nearExit.score < 200, `${nearExit.score}`);
  assert.ok(Number.isNaN(scenarioScore(graph, forecastOf(3), { ...opts, exits: [] }).score));
});
