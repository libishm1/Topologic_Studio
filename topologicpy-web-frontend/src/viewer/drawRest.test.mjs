/** When the 3D view stops drawing every frame, and what wakes it (drawRest.js). */
import test from "node:test";
import assert from "node:assert/strict";
import { DrawRest, REST_AFTER_MS } from "./drawRest.js";

function view({ moving = () => false } = {}) {
  let clock = 0;
  const said = [];
  const rest = new DrawRest({ change: (r) => said.push(r), moving, now: () => clock });
  return { rest, said, wait: (ms) => { clock += ms; rest.look(); } };
}

test("the view rests once nothing has moved for a while, and wakes at the first stir", () => {
  const { rest, said, wait } = view();
  wait(REST_AFTER_MS);
  assert.deepEqual(said, []);
  wait(100);
  wait(5000);
  assert.deepEqual(said, [true], "told once");
  rest.stir();
  rest.stir();
  assert.deepEqual(said, [true, false]);
  wait(REST_AFTER_MS - 1);
  assert.equal(rest.resting, false, "counted from the last stir");
  wait(2);
  assert.equal(rest.resting, true);
});

test("people walking, spray or a recording keep it awake, and wake it", () => {
  let walking = true;
  const { said, wait } = view({ moving: () => walking });
  for (let k = 0; k < 10; k += 1) wait(1000);
  assert.deepEqual(said, []);
  walking = false;
  wait(REST_AFTER_MS + 1);
  assert.deepEqual(said, [true]);
  walking = true;
  wait(500);
  assert.deepEqual(said, [true, false]);
});

test("while a fire computes the view keeps the rate it was given", () => {
  const { rest, said, wait } = view();
  rest.hold(true);
  wait(10000);
  assert.deepEqual(said, []);
  rest.hold(false);
  wait(REST_AFTER_MS + 1);
  assert.deepEqual(said, [true], "and rests again some time after it");
});
