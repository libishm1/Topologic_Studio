/**
 * What the 3D view draws and where a click lands, with the real ViewerManager
 * on a scene that has no graphics card: a camera, and layers read back from
 * the scene's own arrays and cutting planes.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import * as THREE from "three";

// Vite's import.meta.env does not exist in Node.
registerHooks({
  load(url, context, next) {
    const out = next(url, context);
    return /\/src\/(viewer|lib)\/[^/]*\.js$/.test(url) ? { ...out, source: String(out.source).replaceAll("import.meta.env", "({})") } : out;
  },
});
globalThis.OffscreenCanvas ??= class {
  getContext() {
    return { createRadialGradient: () => ({ addColorStop() {} }), fillRect() {} };
  }
};
const { ViewerManager } = await import("../viewer/ViewerManager.js");
const sections = await import("../viewer/sectionConstants.js");

const W = 1000, H = 800;
const LIFT = 0.75; // the agent height: nodes stand this far over their floors

function viewer({ from = [12, 10, 12], to = [0, 0, 0] } = {}) {
  const v = new ViewerManager();
  const camera = new THREE.PerspectiveCamera(60, W / H, 1, 1000);
  const target = new THREE.Vector3();
  const controls = {
    setLookAt(x, y, z, a, b, c) {
      camera.position.set(x, y, z);
      target.set(a, b, c);
      camera.lookAt(target);
      camera.updateMatrixWorld(true);
    },
    getTarget: (out) => out.copy(target),
  };
  v.world = { scene: { three: new THREE.Scene() }, camera: { three: camera, controls }, renderer: {} };
  v._container = { getBoundingClientRect: () => ({ left: 0, top: 0, width: W, height: H }) };
  controls.setLookAt(...from, ...to);
  return v;
}

/** A click on a point of the model, as the browser gives it. */
function clickOn(v, x, y, z) {
  const p = new THREE.Vector3(x, y, z).project(v.world.camera.three);
  return { clientX: ((p.x + 1) / 2) * W, clientY: ((1 - p.y) / 2) * H };
}

/** Square floors of n x n places at a 0.5 m step, one at each height, each place linked to its neighbours and across. */
function floors(heights, n = 16) {
  const nodes = [], edges = [];
  heights.forEach((h, f) => {
    for (let k = 0; k < n * n; k += 1) nodes.push((k % n) * 0.5, h + LIFT, Math.floor(k / n) * 0.5);
    const at = (i, j) => f * n * n + j * n + i;
    for (let j = 0; j < n; j += 1)
      for (let i = 0; i < n; i += 1) {
        if (i + 1 < n) edges.push(at(i, j), at(i + 1, j));
        if (j + 1 < n) edges.push(at(i, j), at(i, j + 1));
        if (i + 1 < n && j + 1 < n) edges.push(at(i, j), at(i + 1, j + 1));
      }
  });
  return { nodes: Float32Array.from(nodes), edges: Uint32Array.from(edges), kinds: new Uint8Array(nodes.length / 3) };
}
const GRAPH = { spacing: 0.5, agentHeight: LIFT };
const planes = (v, name) => {
  const out = [];
  v.overlays.get(name).traverse((o) => o.material && out.push(o.material.clippingPlanes ?? []));
  return out;
};
/** The height a layer is cut at: null when whole; it must be the same for all its parts. */
const cutAt = (v, name) => {
  const all = planes(v, name).map((p) => (p.length ? p[0].constant : null));
  assert.ok(all.length && all.every((c) => c === all[0]), `${name} is cut as one`);
  return all[0];
};

test("zoomed in, a click between two places takes the floor it lands on, not the storey below", () => {
  const g = floors([0, 3]);
  // 6 m over the upper floor, looking 50 degrees down: a grid square is some 60 px wide.
  const v = viewer({ from: [3.75, 9, 8.8], to: [3.75, 3, 3.75] });
  v.setGraph(g.nodes, g.edges, g.kinds, GRAPH);
  const landed = { right: 0, below: 0, nothing: 0 };
  for (let k = 0; k < 40; k += 1) {
    const x = 1.75 + 0.5 * (k % 8), z = 1.75 + 0.5 * Math.floor(k / 8);
    v.setGraphVisible(k % 2 === 0); // aimed at the grid while it is drawn, at the slab when it is not
    const p = v._pickGraphNode(clickOn(v, x, k % 2 === 0 ? 3 + LIFT : 3, z));
    if (!p) landed.nothing += 1;
    else if (p[1] < 3) landed.below += 1;
    else if (Math.abs(p[0] - x) < 0.26 && Math.abs(p[2] - z) < 0.26) landed.right += 1;
  }
  assert.deepEqual(landed, { right: 40, below: 0, nothing: 0 });
});

test("the grid is drawn whole where many links end at a wall face", () => {
  // A row of places 0.5 m apart, each with a place against the wall 0.3 m off: half the links are short.
  const n = 20, nodes = [], edges = [];
  for (let i = 0; i < n; i += 1) nodes.push(i * 0.5, LIFT, 0);
  for (let i = 0; i < n; i += 1) nodes.push(i * 0.5, LIFT, 0.3);
  for (let i = 0; i + 1 < n; i += 1) edges.push(i, i + 1);
  for (let i = 0; i < n; i += 1) edges.push(i, n + i);
  edges.push(0, 2); // twice the step: never drawn
  const v = viewer();
  v.setGraph(Float32Array.from(nodes), Uint32Array.from(edges), new Uint8Array(2 * n), GRAPH);
  const p = v.overlays.get("graph").geometry.getAttribute("position").array;
  const long = (e) => Math.hypot(p[e * 6] - p[e * 6 + 3], p[e * 6 + 2] - p[e * 6 + 5]);
  for (let e = 0; e + 1 < n; e += 1) assert.ok(Math.abs(long(e) - 0.5) < 1e-6, `link ${e} of one step is drawn`);
  assert.equal(long(edges.length / 2 - 1), 0, "a link of two steps is not");
});

test("a floor under the storey cut keeps its grid, its rings and its clicks, however high the nodes stand over it", () => {
  for (const agentHeight of [LIFT, 1.5]) {
    // The level at 0 m, its main floor at 0.9 m, the next storey at 3 m.
    const g = floors([0.9, 3]);
    for (let i = 1; i < g.nodes.length; i += 3) g.nodes[i] += agentHeight - LIFT;
    const v = viewer({ from: [3.75, 14, 3.9], to: [3.75, 0, 3.75] });
    v.setSectionHeight(1.2, { nextFloor: 3 });
    v.setGraph(g.nodes, g.edges, g.kinds, { spacing: 0.5, agentHeight });
    v.setExitDoors([[1, 0.9 + agentHeight, 1]]);
    for (const layer of ["graph", "exits"]) {
      const [[plane]] = planes(v, layer);
      assert.ok(plane.distanceToPoint(new THREE.Vector3(0, 0.9 + agentHeight, 0)) > 0, `${layer} of the floor under the cut is drawn`);
      assert.ok(plane.distanceToPoint(new THREE.Vector3(0, 3 + agentHeight, 0)) < 0, `${layer} of the storey above is not`);
    }
    const p = v._pickGraphNode(clickOn(v, 3.75, 0.9 + agentHeight, 3.75));
    assert.ok(p && Math.abs(p[1] - 0.9 - agentHeight) < 1e-5, "and a click on it lands on it");
  }
});

test("the storey cut takes the results of the storeys above with it, and leaves the storey its own smoke", () => {
  const v = viewer();
  const image = { a0: 0, b0: 0, cell: 1, w: 2, h: 2, level: 3, rgba: new Uint8Array(16) };
  const layers = () => {
    v.setFloorImages("egressFine", [image]);
    v.setFloorImages("accessAudit", [image]);
    v.setMarkers("accessIssues", [[1, 3.7, 1]]);
    v.setMarkers("egressCritical", [[1, 3.7, 1]]);
    v.setSkeleton("egressContours", Float32Array.of(0, 3.7, 0, 1, 3.7, 0));
    v.setSkeleton("egressRoutes", Float32Array.of(0, 3.7, 0, 1, 3.7, 0), { arrows: true });
    v.setSmokeCloud({ opacity: Uint8Array.of(200), positions: Float32Array.of(1, 2.6, 1), size: 0.5 });
    v.setParticles({ temps: Float32Array.of(1200, 1300), kinds: Uint8Array.of(0, 1), positions: new Float32Array(6) });
    v.setSprinklers([[1, 2.7, 1]], new Set([0]));
    v.setExtinguishers([[1, 3.7, 1]]);
    v.setSystemRooms([{ id: 1, system: "foam", floor: 3, ceiling: 5.8, rect: { centre: [1, 1], half: [1, 1], axis: [1, 0] } }]);
  };
  const flat = ["egressFine", "accessAudit"];
  const filling = ["accessIssues", "egressCritical", "egressContours", "smoke", "flames", "embers", "sprinklers", "spray", "extinguishers", "systems"];
  const expect = (low, high) => {
    for (const name of flat) assert.equal(cutAt(v, name), low, name);
    for (const name of filling) assert.equal(cutAt(v, name), high, name);
    for (const name of ["egressRoutes", "egressRoutes:arrows"]) assert.equal(cutAt(v, name), null, "a way out is drawn whole");
  };
  layers();
  expect(null, null);
  v.setSectionHeight(1.2, { nextFloor: 3 }); // on layers already drawn
  expect(1.2, 2.98);
  for (const name of [...v.overlays.keys()]) v._setOverlay(name, null);
  v._systemsKey = null;
  layers(); // and on layers drawn while it is on
  expect(1.2, 2.98);
  v.setSectionHeight(4.2, { nextFloor: null }); // the top storey has nothing over it
  expect(4.2, null);
  v.setSectionHeight(null);
  expect(null, null);
  // The spray draws with a shader of its own, which must read the plane.
  const { material } = v.overlays.get("spray");
  assert.equal(material.clipping, true);
  assert.match(material.vertexShader, /#include <clipping_planes_vertex>/);
  assert.match(material.fragmentShader, /#include <clipping_planes_fragment>/);
});

test("where the next level is still in view under the cut, the storey keeps its smoke up to the first floor cut away", () => {
  // A pit 1 m under the ground floor, as the NIBS Clinic has: cut at the pit, both floors are seen from above.
  const levels = [-1, 0, 4.57];
  const v = viewer();
  v.setSmokeCloud({ opacity: Uint8Array.of(200), positions: Float32Array.of(1, 2.6, 1), size: 0.5 });
  const choose = (index) => {
    const { height, nextFloor } = sections.storeyCut(levels, index);
    v.setSectionHeight(height, { nextFloor });
    return [v._section.constant, cutAt(v, "smoke")].map((h) => h && +h.toFixed(2));
  };
  assert.deepEqual(choose(0), [0.2, 4.55], "not at the ground floor, 1 m up, which is not cut away");
  assert.deepEqual(choose(1), [1.2, 4.55]);
  assert.deepEqual(choose(2), [5.77, null], "nothing lies over the top storey");
});

/** Places 0 to 3 along a strip: floor, door, floor, stair. */
const strip = { nodes: Float32Array.of(0, LIFT, 0, 0.5, LIFT, 0, 1, LIFT, 0, 1.5, 1, 0), edges: Uint32Array.of(0, 1, 1, 2, 2, 3), kinds: Uint8Array.of(0, 2, 0, 1) };
const colourAt = (v, end) => new THREE.Color().fromArray(v.overlays.get("graph").geometry.getAttribute("color").array, end * 3).getHexString();
const FLOOR = "3b82f6", DOOR = "f59e0b", STAIR = "8b5cf6";

test("a cold door has the cold floor's colour while a fire layer is on, and its own again after", () => {
  for (const theme of ["light", "dark"]) {
    const v = viewer();
    v._theme = theme;
    v.setGraph(strip.nodes, strip.edges, strip.kinds, GRAPH);
    v.setExitDoors([[0.5, LIFT, 0]]);
    const ring = () => v.overlays.get("exits").material.color.getHexString();
    assert.deepEqual([colourAt(v, 1), ring()], [DOOR, "f97316"]);
    const neutral = theme === "dark" ? "f8fafc" : "111827";
    for (const [layer, show] of [
      ["heat", () => v.setTemperatures(new Map([[0, 300]]), { peak: 600 })],
      ["gas and tenability", () => v.setNodeLevels(Float32Array.of(0.5, 0, 0, 0))],
      ["burning", () => v.setBurningNodes(new Set([0]))],
    ]) {
      show();
      assert.notEqual(colourAt(v, 0), FLOOR, `${layer}: the hot place is coloured`);
      assert.deepEqual([colourAt(v, 1), colourAt(v, 2), colourAt(v, 3), colourAt(v, 5), ring()], [FLOOR, FLOOR, FLOOR, STAIR, neutral], layer);
      v.setTemperatures(null);
      assert.deepEqual([colourAt(v, 0), colourAt(v, 1), ring()], [FLOOR, DOOR, "f97316"], `after ${layer}`);
    }
    // The smoke view's scale is grey: an amber door cannot be misread there.
    v.setSmoke(Float32Array.of(2, 30, 30, 30));
    assert.equal(colourAt(v, 1), DOOR);
  }
});

test("a fire step's own array colours the grid as its warm places as a Map did, value for value", () => {
  const g = floors([0, 3], 12);
  g.kinds[5] = 2;
  g.kinds[40] = 1;
  let seed = 11;
  const roll = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const T = Float32Array.from({ length: g.kinds.length }, () => 20 + (roll() < 0.4 ? 0 : 900 * roll() ** 4));
  T.set([21, 21.004, 20.996, 21.001, NaN, 600.0001]);
  const colours = (temperatures, options) => {
    const v = viewer();
    v.setGraph(g.nodes, g.edges, g.kinds, GRAPH);
    v.setTemperatures(temperatures, options);
    return { v, colors: v.overlays.get("graph").geometry.getAttribute("color").array };
  };
  for (const cents of [false, true]) {
    const warm = new Map();
    for (let i = 0; i < T.length; i += 1) if (T[i] > 21) warm.set(i, cents ? Math.round(T[i] * 100) / 100 : T[i]);
    const fromMap = colours(warm, { peak: 600 }), fromArray = colours(T, { peak: 600, cents });
    assert.deepEqual(fromArray.colors, fromMap.colors);
    assert.ok(fromArray.colors.some((c, i) => c !== fromArray.v._baseColors[i]), "and it is not the grid's own");
    const figure = (v) => v.heatFigure("", { measureLabel: "T" })?.svg;
    assert.ok(figure(fromArray.v));
    assert.equal(figure(fromArray.v), figure(fromMap.v), "the exported heat map too");
  }
  // Nothing warm yet: the grid's own colours, and no heat map.
  const cold = colours(new Float32Array(g.kinds.length).fill(20), { peak: 600 });
  assert.deepEqual(cold.colors, cold.v._baseColors);
  assert.equal(cold.v.heatFigure(), null);
});

const box = (x, y, z, w = 1, h = 1, d = 1) => {
  const { attributes, index } = new THREE.BoxGeometry(w, h, d).translate(x, y, z);
  return { positions: Float32Array.from(attributes.position.array), indices: Uint32Array.from(index.array) };
};

test("Fit and Top frame the building when something in the file lies far away", () => {
  // Walls round a 20 m square and one stray wall 300 m off; in the model also an object 5 km away.
  const walls = [];
  for (let i = 0; i <= 10; i += 1) walls.push(box(i * 2 - 10, 1.5, -10, 2, 3, 0.2), box(i * 2 - 10, 1.5, 10, 2, 3, 0.2));
  walls.push(box(0, 1.5, 300, 2, 3, 0.2));
  const show = (v, ...far) => {
    const model = new THREE.Group();
    for (const m of [box(0, 1.5, 0, 22, 3, 21), ...far]) {
      const geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(m.positions, 3));
      model.add(new THREE.Mesh(geometry));
    }
    v.modelObject = model;
    v.setOutlines(walls);
    v.fitToModel();
  };
  /** The building's width on screen, in px. */
  const width = (v) => {
    v.world.camera.three.updateMatrixWorld(true);
    const xs = [-11, 11].flatMap((x) => [-10.5, 10.5].map((z) => clickOn(v, x, 0, z).clientX));
    return Math.max(...xs) - Math.min(...xs);
  };
  const near = viewer();
  show(near);
  const v = viewer();
  show(v, box(4300, 0, 2500));
  assert.ok(Math.abs(width(v) / width(near) - 1) < 0.05, `the building fills the view as it does alone, ${width(v).toFixed(0)} px and ${width(near).toFixed(0)}`);
  assert.ok(v.farObjects() > 4200 && v.farObjects() < 4400);
  assert.equal(near.farObjects(), null, "and nothing is said of a model that is all there");
  v.setStandardView("top");
  assert.ok(width(v) > 400);
  // The near plane set for a model 200 km wide comes back with the building.
  const wide = viewer();
  wide.modelObject = new THREE.Mesh(new THREE.BoxGeometry(200000, 10, 10));
  wide.fitToModel();
  assert.ok(wide.world.camera.three.near > 20);
  show(wide, box(200000, 0, 0));
  assert.equal(wide.world.camera.three.near, 1);
});
