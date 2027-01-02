import { test } from "node:test";
import assert from "node:assert/strict";
import { heatMapSVG, storeysOf } from "./heatFigure.js";

// Two storeys of a 10 m x 4 m strip, viewer frame (x, up, z); a stair edge between them.
const nodes = [0, 0, 0, 10, 0, 0, 10, 0, -4, 0, 3, 0, 10, 3, 0];
const edges = [0, 1, 1, 2, 3, 4, 0, 3];

test("storeys split on a gap in elevation", () => {
  assert.deepEqual(storeysOf(nodes), [{ min: 0, max: 0 }, { min: 3, max: 3 }]);
});

test("one panel per storey, hot nodes as coloured cells, cold ones grey", () => {
  const fig = heatMapSVG({ nodes, edges, temperatures: new Map([[1, 100], [2, 100]]), ambient: 20, peak: 120, caption: "test" });
  assert.equal(fig.storeys, 2);
  assert.match(fig.svg, /Storey 1 \(\+0\.0 m\)/);
  assert.match(fig.svg, /Storey 2 \(\+3\.0 m\)/);
  // Two hot cells of one colour in one path; grey cells on both storeys.
  const hot = fig.svg.match(/<path d="([^"]*)" fill="#(?!e4e4e7|18181b)[0-9a-f]{6}"/g);
  assert.equal(hot.length, 1);
  assert.equal((hot[0].match(/M/g) || []).length, 2);
  assert.equal((fig.svg.match(/<path d="[^"]*" fill="#e4e4e7"/g) || []).length, 2);
  // And the legend says what grey is.
  assert.match(fig.svg, /<rect [^>]*fill="#e4e4e7"\/><text [^>]*>walkable, within 1 °C of ambient</);
  assert.match(fig.svg, />120</);
  assert.ok(!/NaN|undefined|Infinity/.test(fig.svg));
});

test("nothing to draw gives null", () => {
  assert.equal(heatMapSVG({ nodes, edges, temperatures: new Map() }), null);
});

test("stair nodes between floors do not merge the storeys", () => {
  const n = [];
  for (let i = 0; i < 40; i += 1) n.push(i % 10, 0, -Math.floor(i / 10), i % 10, 3, -Math.floor(i / 10));
  for (let k = 1; k < 10; k += 1) n.push(0, k * 0.3, 0); // a stair, one node per 0.3 m
  assert.deepEqual(storeysOf(n), [{ min: 0, max: 0 }, { min: 3, max: 3 }]);
});

test("empty nodes and degenerate peak <= ambient do not throw or hang", () => {
  assert.deepEqual(storeysOf([]), []);
  const fig = heatMapSVG({ nodes, edges, temperatures: new Map([[1, 20]]), ambient: 20, peak: 20 });
  assert.ok(fig && fig.svg.length > 0);
  assert.ok(!/NaN|undefined|Infinity/.test(fig.svg));
});

test("single-storey figure keeps width wide enough for legend label and accepts custom measureLabel", () => {
  const oneFloorNodes = [0, 0, 0, 10, 0, 0, 10, 0, -4];
  const oneFloorEdges = [0, 1, 1, 2];
  const fig = heatMapSVG({
    nodes: oneFloorNodes,
    edges: oneFloorEdges,
    temperatures: new Map([[1, 80]]),
    ambient: 20,
    peak: 120,
    measureLabel: "Model temperature index (not physical °C)",
  });
  assert.equal(fig.storeys, 1);
  assert.ok(fig.width >= 460);
  assert.match(fig.svg, /Model temperature index \(not physical °C\)/);
});

test("the panels are the app's storeys, and what they leave out is said", () => {
  // Two floors, a pit too small to be a storey by its count, and a stair place at 1.5 m.
  const n = [], storeyOf = [];
  for (const [level, s] of [[0, 0], [3, 1]]) for (let i = 0; i < 200; i += 1) (n.push((i % 20) * 0.5, level + 0.75, -Math.floor(i / 20) * 0.5), storeyOf.push(s));
  const pit = n.length / 3;
  n.push(20, -1.2 + 0.75, 0);
  storeyOf.push(0);
  const stair = n.length / 3;
  n.push(20, 1.5 + 0.75, 0);
  storeyOf.push(-1);
  const draw = (hot, given = {}) => heatMapSVG({ nodes: n, edges, temperatures: new Map([[hot, 700], [3, 60]]), ambient: 20, peak: 600, fireNode: hot, ...given });
  const app = { storeyOf, levels: [0, 3], lift: 0.75 };
  assert.match(draw(pit, app).svg, /hottest node, 700 °C/);
  assert.match(draw(pit, app).svg, />fire origin</);
  const s = draw(stair, app).svg;
  assert.doesNotMatch(s, /hottest node/, "no cooler place is named as the hottest");
  assert.match(s, /Not drawn: the hottest place, 700 °C, on a stair or landing, 1\.5 m above storey 1\./);
  assert.match(s, /Not drawn: the fire's start, on a stair or landing, 1\.5 m above storey 1\./);
  assert.match(s, /1 of 402 places are on stairs or landings and are not drawn\./);
  // As hot on the floor as on the stair, which a room with one gas temperature has: the place that is drawn is named.
  const level = heatMapSVG({ nodes: n.slice(stair * 3).concat(n.slice(0, stair * 3)), edges, temperatures: new Map([[0, 700], [1, 700]]), ambient: 20, peak: 600, fireNode: 1, ...app, storeyOf: [-1, ...storeyOf.slice(0, stair)] }).svg;
  assert.match(level, /hottest node, 700 °C/);
  assert.doesNotMatch(level, /Not drawn: the hottest place/);
  // Without the app's storeys a place outside the guessed ones is not passed over either.
  assert.match(draw(pit).svg, /Not drawn: the hottest place, 700 °C/);
});
