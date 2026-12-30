/** The storey cut (viewer/clip.js): linked models are cut and made whole with the first one. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { applyClip, clippedObjects } from "./clip.js";

/** An object as three.js walks it: itself and its parts, one part with two materials. */
const object = () => {
  const parts = [{ material: {} }, { material: [{}, {}] }, {}];
  return { parts, traverse: (visit) => parts.forEach(visit), planes: () => parts.flatMap((p) => [p.material || []].flat()).map((m) => m.clippingPlanes?.length ?? 0) };
};

test("a cut reaches the first model, the linked ones and the overlays named, and going back clears them all", () => {
  const main = object(), mep = object(), late = object(), graph = object(), route = object();
  const linked = new Map([["mep", { object: mep }]]);
  const overlays = new Map([["graph", graph], ["path", route]]);
  const cut = (plane) => clippedObjects({ main, linked, overlays, names: new Set(["graph", "outlines"]) }).forEach((o) => applyClip(o, plane));
  cut({ height: 1.2 });
  assert.deepEqual([main, mep, graph].map((o) => o.planes()), [[1, 1, 1], [1, 1, 1], [1, 1, 1]]);
  assert.deepEqual(route.planes(), [0, 0, 0], "routes are not cut");
  // Linked while the cut is on, as loadLinkedIfc does.
  applyClip(late, { height: 1.2 });
  linked.set("late", { object: late });
  const higher = { height: 4 };
  cut(higher);
  assert.equal(late.parts[0].material.clippingPlanes[0], higher, "a later cut moves its plane too");
  cut(null);
  for (const o of [main, mep, late, graph]) assert.deepEqual(o.planes(), [0, 0, 0]);
});

test("nothing loaded, nothing to cut", () => {
  assert.deepEqual(clippedObjects({ names: ["graph"] }), []);
});
