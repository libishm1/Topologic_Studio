/** The building's outlines are three.js's own, line for line (outlines.js). */
import test from "node:test";
import assert from "node:assert/strict";
import { BufferAttribute, BufferGeometry, EdgesGeometry } from "three";
import { addOutline } from "./outlines.js";

const theirs = ({ positions, indices }) => {
  const g = new BufferGeometry();
  g.setAttribute("position", new BufferAttribute(positions, 3));
  g.setIndex(new BufferAttribute(indices, 1));
  return Array.from(new EdgesGeometry(g, 30).getAttribute("position").array);
};
const ours = (...meshes) => {
  const out = [];
  for (const m of meshes) addOutline(m.positions, m.indices, out);
  return Array.from(Float32Array.from(out));
};
const mesh = (positions, indices) => ({ positions: Float32Array.from(positions), indices: Uint32Array.from(indices) });
/** The same numbers every run. */
const dice = (seed) => () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;

test("a box with a corner of its own for each face has its twelve edges", () => {
  const P = [], I = [];
  for (const axis of [0, 1, 2]) for (const side of [0, 1]) {
    const at = P.length / 3;
    for (const [u, v] of [[0, 0], [1, 0], [1, 1], [0, 1]]) {
      const p = [0, 0, 0];
      p[axis] = side;
      p[(axis + 1) % 3] = u;
      p[(axis + 2) % 3] = v;
      P.push(...p);
    }
    I.push(...(side ? [at, at + 1, at + 2, at, at + 2, at + 3] : [at, at + 2, at + 1, at, at + 3, at + 2]));
  }
  const box = mesh(P, I);
  assert.equal(ours(box).length, 12 * 6);
  assert.deepEqual(ours(box), theirs(box));
});

test("slivers, corners a hair apart, three faces on one edge and faces wound the wrong way", () => {
  const odd = mesh(
    [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0.00004, 0, 0, 0.5, 0, 0.5, 0.5, 0, -0.5, -0, 0, 0, 1, 0, 0, 2, 0.0002, 0],
    [0, 1, 2, 0, 2, 3, 0, 4, 1, 4, 1, 5, 0, 1, 6, 1, 0, 6, 7, 8, 5, 8, 9, 2, 1, 1, 2, 0, 1, 2],
  );
  assert.deepEqual(ours(odd), theirs(odd));
});

test("four hundred random meshes on a coarse grid, one after another in the same table", () => {
  const roll = dice(7);
  const list = Array.from({ length: 400 }, (_, k) => {
    const n = 4 + Math.floor(roll() * 60), t = 1 + Math.floor(roll() * 140);
    const step = k % 3 ? 0.5 : 0.00007;
    return mesh(Array.from({ length: n * 3 }, () => Math.floor(roll() * 5 - 2) * step), Array.from({ length: t * 3 }, () => Math.floor(roll() * n)));
  });
  for (const m of list) assert.deepEqual(ours(m), theirs(m));
  assert.deepEqual(ours(...list), list.flatMap(theirs));
});
