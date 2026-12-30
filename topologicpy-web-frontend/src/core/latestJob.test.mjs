/** One job per set of inputs, shared by all who ask (latestJob.js). */
import test from "node:test";
import assert from "node:assert/strict";
import { latestJob } from "./latestJob.js";

const later = () => {
  let done;
  const promise = new Promise((resolve) => (done = resolve));
  return { promise, done };
};

test("the same inputs share one job, running or done", async () => {
  const jobs = latestJob(), graph = {}, gate = later();
  let made = 0;
  const work = () => ((made += 1), gate.promise);
  const a = jobs.run([graph, "light"], work), b = jobs.run([graph, "light"], work);
  gate.done("plan");
  assert.deepEqual([await a, await b, await jobs.run([graph, "light"], work)], ["plan", "plan", "plan"]);
  assert.equal(made, 1);
});

test("other inputs start anew, and the older job knows it is not the latest", async () => {
  const jobs = latestJob(), first = later(), shown = [];
  const work = (gate, name) => async (isLatest) => {
    await gate;
    if (isLatest()) shown.push(name);
    return name;
  };
  const old = jobs.run([{}], work(first.promise, "old"));
  await jobs.run([{}], work(null, "new"));
  first.done();
  assert.equal(await old, "old", "who asked for it still gets its answer");
  assert.deepEqual(shown, ["new"]);
});

test("a failed job is not kept, and asking again starts anew", async () => {
  const jobs = latestJob();
  let made = 0;
  const work = async () => ((made += 1) === 1 ? null : `plan ${made}`);
  assert.equal(await jobs.run([1], work), null);
  assert.equal(await jobs.run([1], work), "plan 2");
  assert.equal(await jobs.run([1], work), "plan 2");
  assert.equal(await jobs.run([1], work, { again: true }), "plan 3");
  await assert.rejects(jobs.run([2], async () => { throw new Error("no"); }));
  assert.equal(await jobs.run([2], work), "plan 4");
});
