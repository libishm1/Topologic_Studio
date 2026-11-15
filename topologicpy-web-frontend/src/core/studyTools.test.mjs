/**
 * The materials study's tools (fire-calibration-plan-2026-11-11.md, 16.9,
 * features (a) to (c); tools/studies): (a) a material per element, through
 * the solver's inert list; (b) furniture as contents; (c) a smoke layer
 * height at named points with the harness's reduction. Off is off: with none
 * of their options, buildScene and runScene give what they gave.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { INERT, createSolver, step } from "./flamescapes.js";
import { MATERIAL, MATERIALS } from "./voxelize.js";
import { buildScene, furnitureContents, runScene } from "./flamescapesRun.js";
import { designFireFor, fuelsFor } from "./fireClasses.js";
import { LININGS, layered, liningForName, materialFromIfc, materialFromSpec, resolveLinings } from "../../../tools/studies/lib/linings.mjs";
import { FURNITURE_LOADS, furnitureClass, furnitureItems, isFurniture } from "../../../tools/studies/lib/furniture.mjs";
import { layerAt, layerRecorder, layerTree } from "../../../tools/studies/lib/layer.mjs";
import { janssensTran } from "../../../tools/calibration/lib/stats.mjs";

function box(x0, y0, z0, x1, y1, z1, extra = {}) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: MATERIAL.STONE, ...extra };
}

/** A 5 x 4 x 2.7 m room with a door, y up, its elements numbered as IFC items. */
function room(t = 0.2) {
  const W = 5, D = 4, H = 2.7;
  return {
    walls: [
      box(-t, 0, -t, W + t, H, 0, { itemId: 1 }),
      box(-t, 0, D, W + t, H, D + t, { itemId: 2 }),
      box(-t, 0, 0, 0, H, D, { itemId: 3 }),
      box(W, 0, 0, W + t, H, 1.5, { itemId: 4 }),
      box(W, 0, 2.4, W + t, H, D, { itemId: 5 }),
      box(W, 2.0, 1.5, W + t, H, 2.4, { itemId: 6 }),
    ],
    floors: [box(-t, -t, -t, W + t, 0, D + t, { itemId: 7 })],
    roofs: [box(-t, H, -t, W + t, H + t, D + t, { itemId: 8 })],
    stairs: [],
    obstacles: [],
  };
}

const fuels = fuelsFor("A");
const options = (extra = {}) => ({ fire: [1.5, 0.75, 2], maxCells: 20000, minCell: 0.3, maxCell: 0.3, ...fuels, ...extra });

// ------------------------------------------------------------------ (a) linings

test("(a) IFC material names map to the lining table, first rule first", () => {
  assert.equal(liningForName("Gypsum board"), "gypsum");
  assert.equal(liningForName("Gipskartonplatte"), "gypsum");
  assert.equal(liningForName("Glass wool insulation"), "mineralWool");
  assert.equal(liningForName("Float glass"), "glass");
  assert.equal(liningForName("Concrete C30/37"), "concrete");
  assert.equal(liningForName("Brick, common"), "brick");
  assert.equal(liningForName("Softwood timber"), "softwood");
  assert.equal(liningForName("Structural steel"), "steel");
  assert.equal(liningForName("Aluminium"), null);
  assert.equal(liningForName(""), null);
  // The solver's own stone is the table's default.
  assert.deepEqual([LININGS.stone.rho, LININGS.stone.c, LININGS.stone.k, LININGS.stone.eps], [INERT[0].rho, INERT[0].c, INERT[0].k, INERT[0].eps]);
});

test("(a) the lining table holds the values checked against their sources (plan 17.5, 2026-11-15)", () => {
  const checked = {
    gypsum: [790, 900, 0.16, 0.9],
    concrete: [2280, 1040, 1.8, 0.9],
    brick: [1900, 750, 0.72, 0.93],
    glass: [2500, 750, 1.0, 0.837],
    steel: [7850, 440, 53.3, 0.7],
    softwood: [400, 1630, 0.12, 0.9],
    mineralWool: [130, 900, 0.036, 0.9],
  };
  for (const [key, want] of Object.entries(checked)) assert.deepEqual([LININGS[key].rho, LININGS[key].c, LININGS[key].k, LININGS[key].eps], want, key);
  assert.deepEqual(Object.keys(LININGS).sort(), ["stone", ...Object.keys(checked)].sort());
});

test("(a) a layered lining lumps as the harness does, rho over the layers' own thickness", () => {
  const m = layered([{ key: "gypsum", thickness: 0.0125 }, { key: "concrete", thickness: 0.15 }]);
  const mass = 790 * 0.0125 + 2280 * 0.15;
  const heat = 790 * 900 * 0.0125 + 2280 * 1040 * 0.15;
  assert.ok(Math.abs(m.rho - mass / 0.1625) < 1e-9);
  assert.ok(Math.abs(m.c - heat / mass) < 1e-9);
  assert.equal(m.k, LININGS.gypsum.k); // the exposed layer's
  assert.equal(m.eps, LININGS.gypsum.eps);
  assert.deepEqual(m.layers, [{ thickness: 0.0125, rho: 790, c: 900, k: 0.16 }, { thickness: 0.15, rho: 2280, c: 1040, k: 1.8 }]);
  assert.deepEqual(materialFromSpec({ layers: [["gypsum", 0.0125], ["concrete", 0.15]] }).layers, m.layers);
  // An IFC layer set by its layers' names; a name nothing matches is stone, and said.
  const notes = new Set();
  const ifc = materialFromIfc({ kind: "layerSet", name: "W1", layers: [{ name: "Plasterboard", thickness: 0.0125 }, { name: "Unobtainium", thickness: 0.1 }] }, notes);
  assert.equal(ifc.layers[1].rho, INERT[0].rho);
  assert.equal(notes.size, 1);
  assert.throws(() => materialFromSpec("adamantium"), /Unknown lining/);
});

test("(a) resolveLinings: none asked is null; groups get slots; at most MATERIALS materials", () => {
  assert.equal(resolveLinings(null), null);
  assert.equal(resolveLinings(undefined), null);
  const lin = resolveLinings({ walls: "gypsum", roofs: { layers: [["mineralWool", 0.05], ["concrete", 0.2]] } });
  const geo = room();
  assert.equal(lin.materialOf(geo.walls[0], "walls"), 0);
  assert.equal(lin.materialOf(geo.walls[1], "walls"), 0);
  assert.equal(lin.materialOf(geo.floors[0], "floors"), 1); // not named: stone
  assert.equal(lin.materialOf(geo.roofs[0], "roofs"), 2);
  assert.equal(lin.inert[0].rho, 790);
  assert.equal(lin.inert[1].rho, INERT[0].rho);
  assert.equal(lin.inert[2].layers.length, 2);
  assert.equal(lin.slots()[0].elements, 2);
  // "ifc": each element its own material, by item.
  const ifc = resolveLinings("ifc", new Map([[1, { kind: "material", name: "Brick", materials: ["Brick"] }]]));
  assert.equal(ifc.inert[ifc.materialOf(geo.walls[0], "walls")].rho, 1900);
  assert.equal(ifc.inert[ifc.materialOf(geo.walls[1], "walls")].rho, INERT[0].rho);
  // Six distinct materials cannot fit the solver's five slots.
  const six = resolveLinings({ walls: "gypsum", floors: "concrete", roofs: "brick", stairs: "glass", obstacles: "steel", doors: "softwood" });
  const order = ["walls", "floors", "roofs", "stairs", "obstacles"];
  order.forEach((g) => six.materialOf({ itemId: g }, g));
  assert.throws(() => six.materialOf({ itemId: "d" }, "doors"), new RegExp(`at most ${MATERIALS}`));
  assert.throws(() => resolveLinings({ windows: "glass" }), /Unknown element group/);
});

test("(a) off is off: no materialOf tags every mesh stone; an all-stone mapping runs bit-identically", () => {
  const plain = buildScene(room(), options());
  const lin = resolveLinings({ "*": "stone" });
  const mapped = buildScene(room(), options({ materialOf: lin.materialOf }));
  assert.deepEqual(Array.from(mapped.fraction), Array.from(plain.fraction));
  assert.equal(lin.inert.length, 1);
  const a = createSolver(plain, { contentsFuel: fuels.contentsFuel, ignitionFuel: fuels.ignitionFuel, seed: 1 });
  const b = createSolver(mapped, { contentsFuel: fuels.contentsFuel, ignitionFuel: fuels.ignitionFuel, seed: 1, inert: lin.inert });
  for (let s = 0; s < 15; s += 1) {
    step(a, 0.1);
    step(b, 0.1);
  }
  assert.deepEqual(Array.from(b.inertC), Array.from(a.inertC));
  assert.deepEqual(Array.from(b.T), Array.from(a.T));
  assert.deepEqual(Array.from(b.Ts), Array.from(a.Ts));
});

test("(a) the solver takes the walls' lining: heat capacity f rho c V, and layers make one-dimensional walls", () => {
  const lin = resolveLinings({ walls: "gypsum" });
  const scene = buildScene(room(), options({ materialOf: lin.materialOf }));
  const sim = createSolver(scene, { contentsFuel: fuels.contentsFuel, seed: 1, inert: lin.inert, wallLayers: 0 });
  const slot = lin.materialOf(room().walls[0], "walls");
  let checked = 0;
  for (let c = 0; c < scene.grid.cells; c += 1) {
    if (!scene.solid[c]) continue;
    let expect = 0;
    for (let m = 0; m < lin.inert.length; m += 1) expect += scene.fraction[c * MATERIALS + m] * lin.inert[m].rho * lin.inert[m].c * scene.grid.h ** 3;
    assert.ok(Math.abs(sim.inertC[c] - expect) <= 1e-6 * Math.max(expect, 1));
    if (scene.fraction[c * MATERIALS + slot] > 0.5) checked += 1;
  }
  assert.ok(checked > 10, "gypsum wall cells");
  // A layered wall lining: the walls one cell thick conduct through its layers.
  const lay = resolveLinings({ walls: { layers: [["gypsum", 0.0125], ["concrete", 0.175], ["gypsum", 0.0125]] } });
  const scene2 = buildScene(room(), options({ materialOf: lay.materialOf }));
  const sim2 = createSolver(scene2, { contentsFuel: fuels.contentsFuel, seed: 1, inert: lay.inert });
  assert.ok(sim2.wall && sim2.wall.cells.length > 10, "one-dimensional walls");
  const stone = createSolver(buildScene(room(), options()), { contentsFuel: fuels.contentsFuel, seed: 1 });
  assert.equal(stone.wall, null, "the app's stone lists no layers");
});

// ------------------------------------------------------------------ (b) furniture

test("(b) furniture classes and loads, by name then PredefinedType; identify's furniture", () => {
  assert.equal(furnitureClass({ name: "Sofa" }), "sofa");
  assert.equal(furnitureClass({ name: "M_Chair-Breuer" }), "chair");
  assert.equal(furnitureClass({ name: "Easy chair" }), "armchair");
  assert.equal(furnitureClass({ name: "Dining table" }), "table");
  assert.equal(furnitureClass({ name: "Element 7", predefined: "BED" }), "bed");
  assert.equal(furnitureClass({ name: "Wardrobe 2-door" }), "wardrobe");
  assert.equal(furnitureClass({ name: "Thing" }), "other");
  assert.ok(isFurniture({ type: "IFCFURNITURE", name: "x" }));
  assert.ok(isFurniture({ type: "IFCBUILDINGELEMENTPROXY", name: "Sofa 3-seat" }));
  assert.ok(!isFurniture({ type: "IFCBUILDINGELEMENTPROXY", name: "Fire extinguisher" }));
  const items = furnitureItems([box(1, 0, 1, 3, 0.85, 1.9, { itemId: 10, name: "Sofa" }), box(3, 0, 2, 4.2, 0.75, 2.8, { itemId: 11, name: "Table" })], { loads: { sofa: { mass: 40 } } });
  assert.equal(items[0].mass, 40);
  assert.ok(Math.abs(items[1].mass - FURNITURE_LOADS.table.perArea * 1.2 * 0.8) < 1e-5);
  assert.equal(furnitureItems([box(1, 0, 1, 3, 0.85, 1.9, { itemId: 10, name: "Sofa" })])[0].mass, 51.5);
});

test("(b) furnitureContents puts each item's mass on the open cells it fills", () => {
  const scene = buildScene(room(), options());
  const sofa = { id: "sofa", mass: 51.5, meshes: [box(1, 0.01, 1, 3, 0.85, 1.9)] };
  const inWall = { id: "wall", mass: 10, meshes: [box(-0.15, 0.5, 1, -0.05, 1, 2)] };
  const out = furnitureContents(scene.grid, scene.solid, [sofa, inWall]);
  const sum = out.masses.reduce((a, m) => a + m, 0);
  assert.ok(Math.abs(sum - 51.5) < 1e-3);
  assert.ok(out.cells.length >= 20 && out.cells.every((c) => !scene.solid[c]));
  assert.deepEqual(out.cells, [...out.cells].sort((a, b) => a - b));
  assert.equal(out.items[0].placed, 51.5);
  assert.equal(out.items[1].placed, 0);
  assert.equal(out.items[1].solidShare, 1);
  // Every cell inside the sofa's box (centres) holds some of it.
  const g = scene.grid;
  for (const c of out.cells) {
    const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
    const x = g.origin[0] + (i + 0.5) * g.h, y = g.origin[1] + (j + 0.5) * g.h, z = g.origin[2] + (k + 0.5) * g.h;
    assert.ok(x > 1 - g.h && x < 3 + g.h && y < 0.85 + g.h && z > 1 - g.h && z < 1.9 + g.h);
  }
});

test("(b) contents modes: the default spread is unchanged; none; furniture; the first item placed alike", () => {
  const plain = buildScene(room(), options({ designFire: designFireFor("A", "class") }));
  const spread = buildScene(room(), options({ designFire: designFireFor("A", "class"), contents: null }));
  assert.deepEqual(spread.contents.cells, plain.contents.cells);
  assert.deepEqual(Array.from(spread.contents.masses), Array.from(plain.contents.masses));
  assert.deepEqual(Object.keys(plain.contentsSummary), ["cells", "area", "mass", "energy"]);
  const none = buildScene(room(), options({ designFire: designFireFor("A", "class"), contents: { mode: "none" } }));
  assert.equal(none.contents.cells.length, 0);
  assert.equal(none.contentsSummary.mass, 0);
  assert.equal(none.ignition.cell, plain.ignition.cell);
  // The sofa beside the fire, the table under it: the item's burner takes the table's cells.
  const items = [
    { id: "sofa", mass: 51.5, meshes: [box(3.2, 0.01, 2.5, 4.8, 0.85, 3.6)] },
    { id: "table", mass: 10, meshes: [box(1.2, 0.01, 1.7, 1.8, 0.75, 2.3)] },
  ];
  const furn = buildScene(room(), options({ designFire: designFireFor("A", "class"), contents: { mode: "furniture", items } }));
  assert.equal(furn.ignition.cell, plain.ignition.cell);
  assert.equal(furn.contentsSummary.mode, "furniture");
  assert.ok(Math.abs(furn.contentsSummary.mass - 61.5) < 1e-3);
  assert.ok(Math.abs(furn.contentsSummary.energy - 61.5 * fuels.contentsFuel.heatOfCombustion) < 1);
  const left = furn.contents.masses.reduce((a, m) => a + m, 0);
  assert.ok(furn.contentsSummary.underItem > 0, "the table under the first item left the grid");
  assert.ok(Math.abs(left + furn.contentsSummary.underItem - 61.5) < 1e-3);
  assert.throws(() => buildScene(room(), options({ contents: { mode: "piles" } })), /Unknown contents mode/);
});

// ------------------------------------------------------------------ (c) layer

test("(c) a tree runs from the floor to the ceiling, and its layer is the harness's Janssens and Tran", () => {
  const scene = buildScene(room(), options());
  const tree = layerTree(scene.grid, scene.solid, [2.5, 0, 2], "centre");
  const h = scene.grid.h;
  assert.ok(tree.cells.length >= 8);
  assert.ok(Math.abs(tree.H - 2.7) <= h + 1e-9, `tree height ${tree.H}`);
  const T = new Float32Array(scene.grid.cells).fill(293.15);
  // Uniform: no layer, the interface at the top.
  assert.deepEqual(layerAt(tree, T), { height: tree.H, upper: Math.fround(293.15), lower: Math.fround(293.15), layer: false });
  // A hot layer over 1.5 m: the interface there, within a cell, and the very numbers janssensTran gives.
  tree.cells.forEach((c, n) => (T[c] = tree.z[n] > 1.5 ? 420 : 300));
  const r = layerAt(tree, T);
  assert.ok(r.layer && Math.abs(r.height - 1.5) <= h, `interface ${r.height}`);
  const jt = janssensTran(tree.z, tree.cells.map((c) => T[c]), tree.H);
  assert.equal(r.height, jt.height);
  assert.equal(r.upper, jt.upper);
  // Off the grid: no tree.
  assert.equal(layerTree(scene.grid, scene.solid, [80, 0, 2]).cells.length, 0);
});

test("(c) the recorder gives the interface against time and the first time below the threshold", () => {
  const scene = buildScene(room(), options());
  const tree = layerTree(scene.grid, scene.solid, [2.5, 0, 2], "centre");
  const rec = layerRecorder([tree]);
  const T = new Float32Array(scene.grid.cells).fill(293.15);
  const interfaces = [null, 2.4, 2.0, 1.6, 1.2];
  interfaces.forEach((zi, n) => {
    tree.cells.forEach((c, q) => (T[c] = zi != null && tree.z[q] > zi ? 400 : 293.15));
    rec.record(T, (n + 1) * 5);
  });
  const [s] = rec.summary(1.8);
  assert.equal(s.layer[0], false);
  assert.equal(s.timeBelow, 20);
  assert.ok(s.height[3] < 1.8 && s.height[2] >= 1.8);
  assert.equal(rec.summary(1.0)[0].timeBelow, null);
  // A weak early profile reads a low interface: the time below hangs on minRise, and each rise asked is given.
  const weak = layerRecorder([tree], { minRise: 1, rises: [1, 5] });
  [[1.2, 296], [2.4, 400], [1.6, 400]].forEach(([zi, hot], n) => {
    tree.cells.forEach((c, q) => (T[c] = tree.z[q] > zi ? hot : 293.15));
    weak.record(T, n + 1);
  });
  const [w] = weak.summary(1.8);
  assert.equal(w.timeBelow, 1);
  assert.deepEqual(w.timeBelowByMinRise, { 1: 1, 5: 3 });
  assert.ok(Math.abs(w.spreadK[0] - (296 - 293.15)) < 1e-3);
});

test("(c) runScene's inspect reads each frame and changes nothing", () => {
  const scene = () => buildScene(room(), options({ designFire: designFireFor("A", "class") }));
  const nodes = Float32Array.of(2.5, 0.75, 2);
  const plain = runScene(scene(), { nodes, horizon: 4, frameSeconds: 1, particles: 0 });
  const seen = [];
  const read = runScene(scene(), { nodes, horizon: 4, frameSeconds: 1, particles: 0, inspect: (sim, f) => seen.push([f.k, f.time, sim.T.length > 0, f.reading.gasHeat >= 0]) });
  assert.deepEqual(seen.map((s) => s[1]), [1, 2, 3, 4]);
  assert.deepEqual(Array.from(read.T), Array.from(plain.T));
  assert.deepEqual(Array.from(read.hrr), Array.from(plain.hrr));
  assert.equal(read.stats.released, plain.stats.released);
});
