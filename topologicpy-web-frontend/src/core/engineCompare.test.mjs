/** The engine comparison in words (core/engineCompare.js), and the key of what is read from linked models. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { comparisonFacts } from "./engineCompare.js";
import { linkedKey } from "./linkedKey.js";

const run = (more) => comparisonFacts({ same_route: false, cost_delta: 0, fast_ms: 1.23, topologicpy_ms: 4.5, ...more });

test("two routes of one length are agreement, whatever way they take", () => {
  for (const r of [run({ equal_cost: true }), run({}), run({ cost_delta: 4e-4 })]) {
    assert.equal(r.agree, true);
    assert.match(r.text, /same length, by different ways/);
    assert.deepEqual(r.rows.slice(0, 2), [["Same length", "yes"], ["Same route", "no"]]);
  }
  assert.match(run({ same_route: true, equal_cost: true }).text, /the same route/);
});

test("a real difference and a missing route are still warnings", () => {
  const off = run({ equal_cost: false, cost_delta: 0.52 });
  assert.equal(off.agree, false);
  assert.match(off.text, /disagree: .* by 0\.520/);
  const none = run({ equal_cost: false, cost_delta: null });
  assert.equal(none.agree, false);
  assert.match(none.text, /found no route/);
});

test("building TopologicPy's graph is shown apart from its route, when it was built", () => {
  assert.deepEqual(run({ topologicpy_build_ms: 89 }).rows.at(-1), ["TopologicPy graph, built once", "89.0 ms"]);
  assert.equal(run({ topologicpy_build_ms: 0 }).rows.length, 5);
});

test("a linked model that was moved is read again", () => {
  const list = [{ id: "linked:mep" }, { id: "linked:str", moved: 1 }];
  assert.equal(linkedKey(list), "linked:mep@0,linked:str@1");
  assert.notEqual(linkedKey(list), linkedKey([{ ...list[0], moved: 1 }, list[1]]));
  assert.equal(linkedKey(null), "");
});
