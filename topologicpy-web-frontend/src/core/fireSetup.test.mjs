/**
 * How the app sets a fire run up from a model (buildScene's setup "app"), on
 * small rooms built here: node --test src/core/fireSetup.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { buildScene, headCells, runScene } from "./flamescapesRun.js";
import { designFireFor, fuelsFor } from "./fireClasses.js";
import { coversOver, openCellAt, placeItem, sealLeaves } from "./fireSetup.js";
import { unreadPlaces } from "./fireCoverage.js";
import { placeCandidates } from "./ignition.js";
import { floorsFromSpaces, roomsWithoutSlab } from "./spaceFloors.js";
import { MATERIALS, gridFor, interiorCells, occupancy, raysFor, snapHoles, solidFraction, volumeFractions } from "./voxelize.js";

let id = 0;
const FACES = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
const box = (x0, y0, z0, x1, y1, z1, more = {}) => {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  return { itemId: (id += 1), positions: Float32Array.from(p), indices: Uint32Array.from(FACES), ...more };
};
/** The same mesh with each point moved: (x, y, z) -> [x, y, z]. */
const moved = (mesh, to) => {
  const positions = mesh.positions.slice();
  for (let o = 0; o < positions.length; o += 3) positions.set(to(...positions.slice(o, o + 3)), o);
  return { ...mesh, positions };
};
const { contentsFuel, ignitionFuel, item } = fuelsFor("B");
const scene = (geometry, fire, more = {}) => buildScene(geometry, { fire, contentsFuel, ignitionFuel, item, designFire: designFireFor("B", "class"), setup: "app", ...more });
/** A room of w x d m, h high, with 0.2 m walls, slab and roof, its inside corner at (x, y, z). */
const room = (x, y, z, w, h, d) => ({
  floors: [box(x - 0.2, y - 0.3, z - 0.2, x + w + 0.2, y, z + d + 0.2)],
  roofs: [box(x - 0.2, y + h, z - 0.2, x + w + 0.2, y + h + 0.3, z + d + 0.2)],
  walls: [box(x - 0.2, y, z - 0.2, x + w + 0.2, y + h, z), box(x - 0.2, y, z + d, x + w + 0.2, y + h, z + d + 0.2), box(x - 0.2, y, z, x, y + h, z + d), box(x + w, y, z, x + w + 0.2, y + h, z + d)],
});
const join = (...parts) => Object.fromEntries(["floors", "roofs", "walls"].map((k) => [k, parts.flatMap((p) => p[k])]));
const at = (g, x, y, z) => Math.floor((x - g.origin[0]) / g.h) + g.nx * (Math.floor((y - g.origin[1]) / g.h) + g.ny * Math.floor((z - g.origin[2]) / g.h));
const heightOf = (g, c) => g.origin[1] + (Math.floor(c / g.nx) % g.ny) * g.h;
const covered = (sc, x, y, z) => {
  const top = at(sc.grid, x, sc.grid.origin[1] + (sc.grid.ny - 0.5) * sc.grid.h, z);
  for (let c = at(sc.grid, x, y, z); c <= top; c += sc.grid.nx) if (sc.solid[c]) return true;
  return false;
};
/** The open cells joined to a point, within plan and height bounds [x0, x1, y0, y1, z0, z1]. */
const flood = (g, solid, from, [x0, x1, y0, y1, z0, z1]) => {
  const seen = new Set([at(g, ...from)]);
  const ok = (v, o, lo, hi) => o + (v + 0.5) * g.h > lo && o + (v + 0.5) * g.h < hi;
  for (const c of seen) {
    const [i, j, k] = [c % g.nx, Math.floor(c / g.nx) % g.ny, Math.floor(c / (g.nx * g.ny))];
    for (const [di, dj, dk] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
      const [x, y, z] = [i + di, j + dj, k + dk];
      if (x < 0 || y < 0 || z < 0 || x >= g.nx || y >= g.ny || z >= g.nz) continue;
      if (!ok(x, g.origin[0], x0, x1) || !ok(y, g.origin[1], y0, y1) || !ok(z, g.origin[2], z0, z1)) continue;
      const n = x + g.nx * (y + g.ny * z);
      if (!solid[n]) seen.add(n);
    }
  }
  return seen;
};

// ---------------------------------------------------------------- places beside walls

test("a place 0.2 m from a wall reads the open cell beside it, never clear air for want of one", () => {
  const nodes = [];
  for (let a = 0.2; a <= 5.8; a += 0.4) nodes.push(a, 0.75, 0.2, a, 0.75, 3.8, 0.2, 0.75, Math.min(3.8, a), 5.8, 0.75, Math.min(3.8, a));
  const sc = scene(room(0, 0, 0, 6, 2.6, 4), [3, 0.75, 2], { minCell: 0.33, maxCell: 0.34 });
  const sim = { grid: sc.grid, kind: Uint8Array.from(sc.solid, (s) => (s ? 2 : 0)) };
  assert.ok([...headCells(sim, Float32Array.from(nodes))].some((c) => c < 0), "the old rule leaves some unread");
  const cells = headCells(sim, Float32Array.from(nodes), { sight: sc.sight });
  assert.ok([...cells].every((c) => c >= 0 && !sc.solid[c]));
  // Each in the room itself, not behind its wall.
  const g = sc.grid;
  for (const c of cells) {
    const x = g.origin[0] + ((c % g.nx) + 0.5) * g.h, z = g.origin[2] + (Math.floor(c / (g.nx * g.ny)) + 0.5) * g.h;
    assert.ok(x > 0 && x < 6 && z > 0 && z < 4, `${x}, ${z}`);
  }
});

test("a place is never read through a wall, nor from the grid's outer layer", () => {
  const g = { nx: 9, ny: 7, nz: 5, h: 0.3, origin: [0, 0, 0] };
  // Columns 3 and 4 solid; the wall itself on their left edge, so the only cell in sight is to the right.
  const solid = (c) => c % 9 === 3 || c % 9 === 4;
  const sight = (y, a, c, a2) => a2 > 0.95;
  assert.equal(openCellAt(g, solid, sight, [1.0, 1.0, 0.7]) % 9, 5);
  assert.equal(openCellAt(g, solid, () => false, [1.0, 1.0, 0.7]), -1);
  assert.equal(openCellAt(g, () => false, () => true, [0.1, 1.0, 0.7]), -1, "in the outer layer");
  assert.equal(openCellAt(g, (c) => c % 9 !== 0, () => true, [0.4, 1.0, 0.7]), -1, "only the outer layer is open");
});

test("a place in a shut doorway reads a cell beside the door; a place inside a wall reads none", () => {
  for (const turn of [0, 0.6]) {
    const to = (x, y, z) => [x * Math.cos(turn) - z * Math.sin(turn), y, x * Math.sin(turn) + z * Math.cos(turn)];
    const spin = (list) => list.map((m) => moved(m, to));
    const a = room(0, 0, 0, 4, 2.6, 4), b = room(4.3, 0, 0, 4, 2.6, 4);
    const walls = [...a.walls.slice(0, 3), ...b.walls.slice(0, 2), b.walls[3], box(4, 0, -0.2, 4.3, 2.6, 1.5), box(4, 0, 2.5, 4.3, 2.6, 4.2), box(4, 2.1, 1.5, 4.3, 2.6, 2.5)];
    const leaf = spin([box(4.05, 0, 1.5, 4.25, 2.1, 2.5)]);
    const sc = scene({ floors: spin([...a.floors, ...b.floors]), roofs: spin([...a.roofs, ...b.roofs]), walls: spin(walls), doors: leaf, leaves: leaf }, to(2, 0.75, 2), { minCell: 0.34, maxCell: 0.35 });
    const sim = { grid: sc.grid, kind: Uint8Array.from(sc.solid, (s) => (s ? 2 : 0)) };
    const cells = headCells(sim, Float32Array.from([...to(4.14, 0.75, 2), ...to(4.15, 0.75, 0.7)]), { sight: sc.sight });
    assert.ok(cells[0] >= 0 && !sc.solid[cells[0]], `turned ${turn}`);
    assert.equal(cells[1], -1);
  }
});

test("in a short fire a place beside the wall warms with its neighbours, and one out of the grid is told apart", () => {
  // The first is beside the wall in its solid column, the second half a metre into the room, the third far outside.
  const nodes = Float32Array.from([3, 0.75, 0.15, 3, 0.75, 0.7, 60, 0.75, 2]);
  const sc = scene(room(0, 0, 0, 6, 2.6, 4), [3, 0.75, 1.2], { minCell: 0.36, maxCell: 0.38, maxCells: 6000 });
  const run = runScene(sc, { nodes, horizon: 15, frameSeconds: 5, particles: 0, smoke: false });
  const last = (run.K - 1) * 3;
  assert.ok(run.T[last + 1] > 40, `the room has warmed: ${run.T[last + 1]}`);
  assert.ok(run.T[last] > 40, `beside the wall: ${run.T[last]}`);
  assert.ok(run.vis[last] < 60, `visibility beside the wall: ${run.vis[last]}`);
  assert.deepEqual([...run.unread], [2]);
  assert.deepEqual([...unreadPlaces(3, run.unread)], [0, 0, 1]);
  assert.equal(unreadPlaces(3, undefined), null, "a run that does not say");
});

// ---------------------------------------------------------------- floors and the first item

test("a room with no slab gets a floor; a stair room, a room over a stair and a room with a slab do not", () => {
  const slab = box(0, -0.3, 0, 4, 0, 4);
  const rooms = [box(0, 0, 0, 4, 2.6, 4), box(5, 0, 0, 9, 2.6, 4), box(10, 0, 0, 14, 2.6, 4), box(15, 0, 0, 19, 2.6, 4), box(20, 0, 0, 24, 2.6, 4), box(25, 0, 0, 29, 2.6, 4)];
  const names = new Map([["Office", 0], ["Store", 1], ["Stair 2", 2], ["Hall", 3], ["Open to below", 4], ["Raised floor", 5]].map(([n, q]) => [rooms[q].itemId, n]));
  const flight = box(16, -3, 1, 17, 0, 3);
  const deep = box(25, -0.9, 0, 29, -0.6, 4);  // 0.6 m under the room: not its floor
  const bare = roomsWithoutSlab(rooms, [slab, deep, flight], { names, stairs: [flight] });
  assert.deepEqual(bare.map((m) => m.itemId), [rooms[1].itemId, rooms[5].itemId]);
  // Half a slab is enough, less is not.
  assert.equal(roomsWithoutSlab([rooms[0]], [box(0, -0.3, 0, 2.2, 0, 4)], { names }).length, 0);
  assert.equal(roomsWithoutSlab([rooms[0]], [box(0, -0.3, 0, 1.5, 0, 4)], { names }).length, 1);
  // The upper half of a hall, drawn as a room that meets the one under it with nothing between: no floor is made up.
  const hall = box(0, 0, 0, 8, 3.3, 8), upper = box(0, 3.3, 0, 8, 6.3, 8), over = box(0, 3.3, 0, 8, 6.3, 3), apart = box(0, 3.6, 0, 8, 6.3, 8);
  const ground = [box(0, -0.3, 0, 8, 0, 8)];
  assert.equal(roomsWithoutSlab([hall, upper], ground).length, 0);
  assert.equal(roomsWithoutSlab([hall, apart], ground).length, 1);
  // Not by a room that meets it at the side, nor by one under less than half of it.
  assert.deepEqual(roomsWithoutSlab([box(8, 0, 0, 16, 3.3, 8), upper, box(0, 0, 0, 8, 3.3, 3)], [box(0, -0.3, 0, 16, 0, 8)]).map((m) => m.itemId), [upper.itemId]);
  assert.equal(roomsWithoutSlab([hall, over], ground).length, 0);
});

test("in a room with no slab the item stands on the room's floor, and with no floor at all the run refuses", () => {
  const a = room(0, 0, 0, 5, 2.6, 5);
  const space = box(0, 0, 0, 5, 2.6, 5);
  const made = scene({ ...a, floors: floorsFromSpaces(roomsWithoutSlab([space], a.roofs)) }, [2.5, 0.75, 2.5]);
  assert.ok(Math.abs(heightOf(made.grid, made.ignition.cell)) < made.grid.h);
  // Without: never on the roof over it.
  assert.equal(scene({ ...a, floors: [] }, [2.5, 0.75, 2.5]).ignition, null);
});

test("the item stands on its floor, on its own side of a wall", () => {
  const geometry = join(room(0, 0, 0, 4, 2.6, 4), room(4.2, 0, 0, 4, 2.6, 4));
  for (const cls of ["B", "D"]) {
    const f = fuelsFor(cls);
    for (const x of [3.7, 3.8, 3.9, 4.3, 4.4, 4.5]) {
      const sc = buildScene(geometry, { fire: [x, 0.75, 2], contentsFuel: f.contentsFuel, ignitionFuel: f.ignitionFuel, item: f.item, designFire: designFireFor(cls, "class"), setup: "app" });
      const g = sc.grid, c = sc.ignition.cell;
      assert.equal(g.origin[0] + ((c % g.nx) + 0.5) * g.h < 4.1, x < 4.1, `${cls} at ${x}`);
      assert.equal(sc.solid[c - g.nx], 1);
    }
  }
});

test("the item is not placed across a wall where only the far side has contents", () => {
  // The place is outdoors, 0.15 m from the wall of a room; the ground there has no roof, so no contents.
  const geometry = join(room(0, 0, 0, 5, 2.6, 5), { floors: [box(-5, -0.3, -0.2, -0.2, 0, 5.2)], roofs: [], walls: [] });
  const sc = scene(geometry, [-0.35, 0.75, 2.5], { minCell: 0.3 });
  const g = sc.grid;
  assert.ok(g.origin[0] + ((sc.ignition.cell % g.nx) + 0.5) * g.h < -0.1);
  const old = buildScene(geometry, { fire: [-0.35, 0.75, 2.5], contentsFuel, ignitionFuel, item, designFire: designFireFor("B", "class"), minCell: 0.3 });
  assert.ok(old.grid.origin[0] + ((old.ignition.cell % old.grid.nx) + 0.5) * old.grid.h > 0, "the default set-up lights the room");
});

test("the item stands on the place's side of a thin wall though a doorway beside it joins the two", () => {
  for (let k = 0; k < 8; k += 1) {
    const w = 3 + k * 0.045;  // the wall's middle, at eight positions on the grid
    const shell = room(0, 0, 0, 7, 2.6, 4);
    shell.walls.push(box(w - 0.05, 0, 0, w + 0.05, 2.6, 1.6), box(w - 0.05, 0, 2.5, w + 0.05, 2.6, 4), box(w - 0.05, 2.1, 1.6, w + 0.05, 2.6, 2.5));
    for (const side of [-1, 1]) for (const at of [0.8, 1.1, 1.4]) {
      const sc = scene(shell, [w + 0.12 * side, 0.75, at], { minCell: 0.34, maxCell: 0.35 }), g = sc.grid;
      const x = g.origin[0] + ((sc.ignition.cell % g.nx) + 0.5) * g.h, z = g.origin[2] + (Math.floor(sc.ignition.cell / (g.nx * g.ny)) + 0.5) * g.h;
      assert.ok((x - w) * side > 0, `wall at ${w.toFixed(2)}, side ${side}, ${at}: item at ${x.toFixed(2)}, ${z.toFixed(2)}`);
    }
  }
});

test("the height the graph is drawn at changes nothing in the set-up", () => {
  const geometry = room(0, 0, 0, 30, 2.6, 30);
  const low = scene(geometry, [15, 0.75, 15]);
  for (const lift of [0, 2]) {
    const sc = scene(geometry, [15, lift, 15], { fireLift: lift });
    assert.deepEqual([sc.grid, sc.ignition.cell, sc.covered], [low.grid, low.ignition.cell, true]);
  }
});

test("a place shut in by solids has no item", () => {
  const g = { nx: 8, ny: 8, nz: 8, cells: 512, h: 0.3, origin: [0, 0, 0] };
  const solid = new Uint8Array(512).fill(1);
  assert.equal(placeItem(g, solid, [], () => true, [1.2, 1.2, 1.2]), -1);
});

// ---------------------------------------------------------------- how far up the grid reaches

test("in the middle of a high hall the grid reaches the roof", () => {
  const sc = scene(room(0, 0, 0, 32, 8, 32), [16, 0.75, 16]);
  assert.equal(sc.clipped, true);
  assert.ok(covered(sc, 16, 1, 16));
  assert.equal(sc.covered, true);
});

test("a fire in a low room beside a hall keeps the hall's roof", () => {
  const low = room(0, 0, 13, 6, 2.6, 6), hall = room(-13, 0, -20, 34, 10, 32.6);
  const sc = scene(join(low, hall), [3, 0.75, 14.5]);
  assert.equal(sc.clipped, true);
  assert.ok(covered(sc, 3, 1, 11));
});

test("under a rooflight the fire still has the roof round it over it; in a yard it has none", () => {
  const roof = (x0, z0, x1, z1) => box(x0, 8, z0, x1, 8.3, z1);
  const lids = [roof(0, 0, 32, 15.5), roof(0, 16.5, 32, 32), roof(0, 15.5, 15.5, 16.5), roof(16.5, 15.5, 32, 16.5)];
  assert.ok(Math.abs(coversOver(lids, [0, 1, 2], [16, 0.75, 16], 12).over - 8) < 1e-6);
  assert.equal(coversOver([roof(0, 0, 14.6, 32)], [0, 1, 2], [16, 0.75, 16], 12).over, null);
});

test("with nothing over the fire the grid still stands over people's heads, and the run says so", () => {
  const sc = scene({ floors: [box(-20, -0.3, -20, 20, 0, 20)], walls: [], roofs: [] }, [0, 0.75, 0]);
  const g = sc.grid;
  assert.ok(g.origin[1] + (g.ny - 1) * g.h > 2.4, `${g.origin[1] + (g.ny - 1) * g.h}`);
  assert.equal(sc.covered, false);
});

test("the storey over the fire keeps its ceiling with storeys 4.3 m apart", () => {
  const low = room(0, 0, 0, 30, 4, 30), high = room(0, 4.3, 0, 30, 4, 30);
  const sc = scene({ floors: low.floors, roofs: [...high.roofs, ...low.roofs], walls: [...low.walls, ...high.walls] }, [15, 0.75, 15]);
  for (const [x, z] of [[15, 15], [12, 17], [17, 12]]) assert.ok(covered(sc, x, 5.5, z), `${x}, ${z}`);
});

test("a slab the box cuts between its two faces is still a slab", () => {
  // The storey above ends 6.6 to 6.9 m up: the box, 6 m over the fire's point, ends at 6.75 m.
  const low = room(0, 0, 0, 30, 3, 30), high = room(0, 3.3, 0, 30, 3.3, 30);
  const sc = scene({ floors: low.floors, roofs: [...high.roofs, ...low.roofs], walls: [...low.walls, ...high.walls] }, [15, 0.75, 15]);
  assert.ok(covered(sc, 15, 4.5, 15));
});

// ---------------------------------------------------------------- shut doors and windows

/** Two rooms' dividing wall with one opening, the leaf's middle at z; and the grid, sealed or not. */
const divided = (z, half, { turn = 0, seal = true } = {}) => {
  const spin = (m) => (turn ? moved(m, (x, y, q) => { const a = x - 2.5, b = q - 2; return [2.5 + a * Math.cos(turn) - b * Math.sin(turn), y, 2 + a * Math.sin(turn) + b * Math.cos(turn)]; }) : m);
  const wall = [box(-3, 0, z - 0.1, 2, 2.6, z + 0.1), box(3, 0, z - 0.1, 8, 2.6, z + 0.1), box(2, 2.1, z - 0.1, 3, 2.6, z + 0.1)].map(spin);
  const shell = [box(-3, -0.3, -4, 8, 0, 8), box(-3, 2.6, -4, 8, 2.9, 8)];
  const leaf = { ...spin(box(2, 0.01, z - half, 3, 2.1, z + half)), material: 0 };
  const meshes = [...wall, ...shell].map((m) => ({ ...m, material: 0 }));
  const grid = gridFor([...meshes, leaf], { cell: 0.343, maxCells: 1e6 });
  const fraction = volumeFractions(grid, [...meshes, leaf], { rays: raysFor(grid) });
  const solid = occupancy(grid, fraction);
  const found = seal ? sealLeaves(grid, solid, fraction, [[leaf]]) : null;
  const seen = flood(grid, solid, [2.5, 1, 0.6], [0.2, 4.8, 0.1, 2.5, -1, 5]);
  return { grid, solid, fraction, found, open: seen.has(at(grid, 2.5, 1, 3.4)) };
};

test("a thin shut leaf is airtight wherever it falls between the grid's rays, and at any turn", () => {
  let leaked = 0;
  for (let k = 0; k < 24; k += 1) {
    const z = 2 + (k - 12) * 0.013;
    leaked += divided(z, 0.012, { seal: false }).open;
    const { open, found } = divided(z, 0.012);
    assert.equal(open, false, `open with the leaf at ${z.toFixed(3)}`);
    assert.deepEqual([found.sealed, found.skipped], [1, 0]);
  }
  assert.ok(leaked > 0, "without it some are open");
  for (const turn of [0.2, 0.5, Math.PI / 4]) for (const half of [0.003, 0.02]) assert.equal(divided(2, half, { turn }).open, false, `turned ${turn}`);
});

test("sealing thickens nothing away from the leaf and leaves an open door beside it open", () => {
  const plain = divided(2, 0.012, { seal: false }), shut = divided(2, 0.012);
  const g = shut.grid;
  for (let c = 0; c < g.cells; c += 1) {
    if (shut.solid[c] === plain.solid[c]) continue;
    const x = g.origin[0] + ((c % g.nx) + 0.5) * g.h, z = g.origin[2] + (Math.floor(c / (g.nx * g.ny)) + 0.5) * g.h;
    assert.ok(x > 2 - g.h && x < 3 + g.h && Math.abs(z - 2) < g.h, `${x}, ${z}`);
    assert.ok(solidFraction(shut.fraction, c) >= 0.08 - 1e-6);
  }
});

test("an open door between a shut leaf and a glass wall keeps its width", () => {
  // A wall at z 2: solid to x 2, a shut leaf to 3, an open door to 4, and from there a pane with a 60 mm post beside the door.
  const wall = [box(0, 0, 1.95, 2, 2.6, 2.05), box(2, 2.1, 1.95, 4, 2.6, 2.05), box(4, 0, 1.97, 4.06, 2.6, 2.03)];
  const pane = box(4.06, 0, 1.996, 8, 2.6, 2.004, { pane: true }), leaf = box(2, 0.01, 1.98, 3, 2.1, 2.02), door = box(3, 0, 1.98, 4, 2.1, 2.02);
  for (const minCell of [0.25, 0.3, 0.35]) {
    const sc = scene({ floors: [box(0, -0.3, 0, 8, 0, 4)], roofs: [box(0, 2.6, 0, 8, 2.9, 4)], walls: wall, obstacles: [pane], doors: [leaf], leaves: [leaf, pane], openings: [door] }, [1, 0.75, 1], { minCell, maxCell: 0.4 });
    const g = sc.grid, z = g.origin[2];
    const free = (x) => [1.95, 2.05].every((q) => !sc.solid[at(g, x, 1, q)]);
    const lo = Math.round((3 - g.origin[0]) / g.h), hi = Math.round((4 - g.origin[0]) / g.h);
    for (let i = lo; i < hi; i += 1) assert.ok(free(g.origin[0] + (i + 0.5) * g.h), `the open door's cell ${i} at ${minCell}`);
    for (const x of [2.3, 6]) assert.ok(Array.from({ length: g.nz }, (_, k) => sc.solid[at(g, x, 1, z + (k + 0.5) * g.h)]).some((q, k) => q && Math.abs(z + (k + 0.5) * g.h - 2) < g.h), `shut at ${x}`);
  }
});

test("an open door in a glass wall stays open at any turn, cut to width or not", () => {
  // The same glass wall, between panes that meet the door's edges, in a building turned on the grid. A door's box at
  // 45 degrees is too deep to be cut, so only the sealing itself can keep clear of it.
  for (const turn of [0, 0.5, Math.PI / 4]) {
    const spin = (m) => moved(m, (x, y, z) => [x * Math.cos(turn) - z * Math.sin(turn), y, x * Math.sin(turn) + z * Math.cos(turn)]);
    const to = (x, y, z) => [x * Math.cos(turn) - z * Math.sin(turn), y, x * Math.sin(turn) + z * Math.cos(turn)];
    for (const snapOpenings of [true, false]) for (let k = 0; k < 8; k += 1) {
      const x = 0.05 * k, X = x + 0.9;
      const shell = { floors: [box(-4, -0.3, -4, 5, 0, 4)], roofs: [box(-4, 2.6, -4, 5, 2.9, 4)], walls: [box(x, 2.1, -0.05, X, 2.6, 0.05)] };
      const panes = [box(-4, 0, -0.01, x, 2.6, 0.01, { pane: true }), box(X, 0, -0.01, 5, 2.6, 0.01, { pane: true })].map(spin);
      const sc = scene({ ...Object.fromEntries(Object.entries(shell).map(([l, m]) => [l, m.map(spin)])), obstacles: panes, leaves: panes, openings: [spin(box(x, 0, -0.02, X, 2.1, 0.02))] }, to(0.5, 0.75, -2), { minCell: 0.34, maxCell: 0.35, maxCells: 60000, snapOpenings });
      const g = sc.grid, m = (x + X) / 2, mid = to(m, 1, 0);
      const seen = flood(g, sc.solid, to(m, 1, -0.9), [mid[0] - 1.1, mid[0] + 1.1, 0, 2.1, mid[2] - 1.1, mid[2] + 1.1]);
      assert.ok(seen.has(at(g, ...to(m, 1, 0.9))), `turned ${turn}, cut ${snapOpenings}, door at ${x}`);
      // Well along the glass it is airtight.
      const off = to(m + 2.2, 1, 0);
      assert.ok(!flood(g, sc.solid, to(m + 2.2, 1, -0.9), [off[0] - 1.1, off[0] + 1.1, 0, 2.1, off[2] - 1.1, off[2] + 1.1]).has(at(g, ...to(m + 2.2, 1, 0.9))), "the pane is shut");
    }
  }
});

test("a window in a pitched roof is sealed along the slope; an element with no plane is counted, not guessed", () => {
  // A roof at 40 degrees over a room, with a 1 x 1 m hole and a 20 mm pane in it.
  const tilt = (40 * Math.PI) / 180;
  const slope = (m) => moved(m, (x, y, z) => [x, 2 + z * Math.sin(tilt) + y * Math.cos(tilt), z * Math.cos(tilt) - y * Math.sin(tilt)]);
  const roof = [box(-1, 0, -1, 5, 0.3, 2), box(-1, 0, 3, 5, 0.3, 6), box(-1, 0, 2, 2, 0.3, 3), box(3, 0, 2, 5, 0.3, 3)].map(slope);
  const pane = slope(box(2, 0.13, 2, 3, 0.15, 3));
  const meshes = [...roof, pane].map((m) => ({ ...m, material: 0 }));
  const grid = gridFor(meshes, { cell: 0.25, maxCells: 1e6 });
  const fraction = volumeFractions(grid, meshes.slice(0, 4), { rays: raysFor(grid) });
  const solid = occupancy(grid, fraction);
  const under = [2.5, 2 + 2.5 * Math.sin(tilt) - 0.7, 2.5 * Math.cos(tilt) + 0.4], over = [2.5, 2 + 2.5 * Math.sin(tilt) + 1.2, 2.5 * Math.cos(tilt) - 0.4];
  const within = [0, 4, 0, 9, 0.5, 4];
  assert.ok(flood(grid, solid, under, within).has(at(grid, ...over)), "open before");
  assert.equal(sealLeaves(grid, solid, fraction, [[pane]]).sealed, 1);
  assert.ok(!flood(grid, solid, under, within).has(at(grid, ...over)), "airtight after");
  // An element with no one plane is counted, unless it is far from the grid and no matter.
  const block = [box(2, 0, 1.2, 3, 2.1, 2.2)];
  assert.deepEqual(sealLeaves(grid, solid.slice(), fraction, [block, block.map((m) => moved(m, (x, y, z) => [x + 80, y, z]))]), { sealed: 0, cells: 0, skipped: 1 });
  // A small steel plate is no pane.
  assert.equal(sealLeaves(grid, solid.slice(), fraction, [[{ ...box(1, 1, 1, 1.2, 1.2, 1.01), pane: true }]]).cells, 0);
});

test("a shut door drawn with its leaf standing open is closed by its frame; a leaf alone is counted", () => {
  const { grid, solid: walls } = divided(2, 0, { seal: false });
  const across = [0.2, 4.8, 0.1, 2.5, -1, 5];
  const passes = (solid) => flood(grid, solid, [2.5, 1, 0.6], across).has(at(grid, 2.5, 1, 3.4));
  const frame = box(2, 0, 1.92, 3, 2.1, 2.08), leaf = box(2, 0, 1.1, 2.04, 2.05, 1.95), jamb = box(2.95, 0, 1.92, 3, 2.1, 2.08);
  assert.ok(passes(walls));
  const shut = walls.slice(), blank = () => new Float32Array(grid.cells * MATERIALS);
  assert.deepEqual([sealLeaves(grid, shut, blank(), [[frame, leaf]]).skipped, passes(shut)], [0, false]);
  const alone = walls.slice();
  assert.equal(sealLeaves(grid, alone, blank(), [[leaf, jamb]]).skipped, 1);
  assert.deepEqual(alone, walls);
});

test("smoke does not pass a shut 24 mm door in the app's set-up", () => {
  const a = room(0, 0, 0, 4, 2.6, 3), b = room(4.2, 0, 0, 3, 2.6, 3);
  const walls = [...a.walls.slice(0, 3), ...b.walls.slice(0, 2), b.walls[3], box(4, 0, 0, 4.2, 2.6, 1), box(4, 0, 2, 4.2, 2.6, 3), box(4, 2.1, 1, 4.2, 2.6, 2)];
  const leaf = box(4.09, 0.01, 1, 4.114, 2.1, 2);
  const geometry = { floors: [...a.floors, ...b.floors], roofs: [...a.roofs, ...b.roofs], walls, doors: [leaf], leaves: [leaf] };
  const nodes = Float32Array.from([1, 0.75, 1.5, 5.5, 0.75, 1.5]);
  const options = { minCell: 0.3, maxCells: 6000 };
  const run = runScene(scene(geometry, [2, 0.75, 1.5], options), { nodes, horizon: 15, frameSeconds: 5, particles: 0, smoke: false });
  const last = (run.K - 1) * 2;
  assert.ok(run.vis[last] < 60, `the fire's room fills: ${run.vis[last]}`);
  assert.equal(run.vis[last + 1], 100);
  // The default set-up has it open: the same leaf falls between the rays.
  const open = scene(geometry, [2, 0.75, 1.5], { ...options, setup: "locked" }), g = open.grid;
  assert.ok(flood(g, open.solid, [3.6, 1, 1.5], [3, 5, 0.1, 2.4, 1, 2]).has(at(g, 4.6, 1, 1.5)));
});

// ---------------------------------------------------------------- doors cut beside a partition

test("an open door does not cut a slot into the room behind the partition at its frame", () => {
  // A corridor (z < 2), and north of its wall two rooms parted at x 3; the door stands against the partition, x 3.05 to 3.95.
  let joined = 0;
  for (let k = 0; k < 16; k += 1) {
    const dx = k * 0.021;
    const meshes = [
      box(0, -0.3, 0, 8, 0, 6), box(0, 2.6, 0, 8, 2.9, 6),
      box(0, 0, 2, 3.05 + dx, 2.6, 2.1), box(3.95 + dx, 0, 2, 8, 2.6, 2.1), box(3.05 + dx, 2.1, 2, 3.95 + dx, 2.6, 2.1),
      box(2.9 + dx, 0, 2.1, 3 + dx, 2.6, 6),
    ].map((m) => ({ ...m, material: 0 }));
    const hole = [3.05 + dx, 3.95 + dx, 0, 2.1, 1.85, 2.25];
    const reached = (options) => {
      const grid = gridFor(meshes, { cell: 0.27, maxCells: 1e6 });
      const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) }), solid = occupancy(grid, fraction);
      snapHoles(grid, solid, fraction, [hole], options);
      const seen = flood(grid, solid, [6, 1, 1], [0.2, 7.8, 0.1, 2.5, 0.2, 5.8]);
      return [seen.has(at(grid, 3.5 + dx, 1, 4)), seen.has(at(grid, 1.5, 1, 4))];
    };
    joined += reached({})[1];
    assert.deepEqual(reached({ keepJambs: true }), [true, false], `at ${dx.toFixed(3)}`);
  }
  assert.ok(joined > 0, "the plain rule joins the third room at some positions");
});

test("two open doors side by side keep their widths", () => {
  const meshes = [box(0, 0, 2, 2, 2.6, 2.1), box(4.1, 0, 2, 6, 2.6, 2.1), box(3, 0, 2, 3.1, 2.6, 2.1), box(2, 2.1, 2, 4.1, 2.6, 2.1), box(0, -0.3, 0, 6, 0, 4)].map((m) => ({ ...m, material: 0 }));
  const holes = [[2, 3, 0, 2.1, 1.85, 2.25], [3.1, 4.1, 0, 2.1, 1.85, 2.25]];
  const cut = (options) => {
    const grid = gridFor(meshes, { cell: 0.27, maxCells: 1e6 });
    const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) }), solid = occupancy(grid, fraction);
    snapHoles(grid, solid, fraction, holes, options);
    return solid;
  };
  assert.deepEqual(cut({ keepJambs: true }), cut({}));
});

// ---------------------------------------------------------------- room contents

test("the app's set-up keeps the partition at a door's frame, and the contents of a low room", () => {
  // The two options of voxelize.js above and below, as buildScene gives them.
  let joined = 0;
  for (let k = 0; k < 8; k += 1) {
    const dx = k * 0.04, slab = [box(0, -0.3, 0, 8, 0, 6)], roof = [box(0, 2.3, 0, 8, 2.6, 6)];
    const walls = [box(0, 0, 0, 8, 2.3, 0.1), box(0, 0, 5.9, 8, 2.3, 6), box(0, 0, 0, 0.1, 2.3, 6), box(7.9, 0, 0, 8, 2.3, 6),
      box(0, 0, 2, 3.05 + dx, 2.3, 2.1), box(3.95 + dx, 0, 2, 8, 2.3, 2.1), box(3.05 + dx, 2.1, 2, 3.95 + dx, 2.3, 2.1), box(2.9 + dx, 0, 2.1, 3 + dx, 2.3, 6)];
    const geometry = { floors: slab, roofs: roof, walls, openings: [box(3.05 + dx, 0, 2.03, 3.95 + dx, 2.1, 2.07)] };
    const made = (more) => {
      const sc = scene(geometry, [6, 0.75, 1], { minCell: 0.27, maxCell: 0.3, maxCells: 60000, ...more }), g = sc.grid;
      const seen = flood(g, sc.solid, [6, 1, 1], [0.2, 7.8, 0.1, 2.2, 0.2, 5.8]);
      return { door: seen.has(at(g, 3.5 + dx, 1, 4)), third: seen.has(at(g, 1.5, 1, 4)), contents: (sc.contents.cells.length / 2) * g.h ** 2 };
    };
    const app = made({}), plain = made({ setup: "locked" });
    joined += plain.third;
    assert.deepEqual([app.door, app.third], [true, false], `at ${dx.toFixed(2)}`);
    assert.ok(app.contents > 30, `${app.contents} m2 of 46`);
  }
  assert.ok(joined > 0);
});

test("a 2.3 m room keeps its contents wherever its floor and ceiling fall on the grid", () => {
  let bare = 0;
  for (let k = 0; k < 14; k += 1) {
    const meshes = [box(0, -0.2 - k * 0.025, 0, 5, 0, 5), box(0, 2.3, 0, 5, 2.6, 5)].map((m) => ({ ...m, material: 0 }));
    const grid = gridFor(meshes, { cell: 0.343, maxCells: 1e6 });
    const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) }), solid = occupancy(grid, fraction);
    // Of its 25 m2 of floor, in cells two layers deep.
    const share = (options) => (interiorCells(grid, fraction, { solidMask: solid, ...options }).length * grid.h ** 2) / 50;
    bare += share({}) < 0.5;
    assert.ok(share({ snap: grid.h }) > 0.8, `slab ${0.2 + k * 0.025}: ${share({ snap: grid.h })}`);
  }
  assert.ok(bare > 0, "the plain rule leaves it bare at some");
});

test("contents stand in the rooms and in what else is indoors, not under the eaves", () => {
  const a = room(0, 0, 0, 5, 2.7, 8);
  // The roof reaches 1.5 m past the walls, over paving, and the room is drawn over half of the house only. A door stands open.
  const roofs = [box(-1.7, 2.7, -1.7, 6.7, 3, 9.7)], floors = [box(-3, -0.3, -3, 8, 0, 11)];
  const walls = [...a.walls.slice(1), box(-0.2, 0, -0.2, 2, 2.7, 0), box(3, 0, -0.2, 5.2, 2.7, 0), box(2, 2.1, -0.2, 3, 2.7, 0)];
  const geometry = { floors, roofs, walls, openings: [box(2, 0, -0.12, 3, 2.1, -0.08)] };
  const plan = (sc) => {
    const g = sc.grid;
    let indoors = 0, out = 0, unnamed = 0;
    for (const c of sc.contents.cells) {
      const x = g.origin[0] + ((c % g.nx) + 0.5) * g.h, z = g.origin[2] + (Math.floor(c / (g.nx * g.ny)) + 0.5) * g.h;
      if (x > -0.2 && x < 5.2 && z > -0.2 && z < 8.2) [indoors, unnamed] = [indoors + 1, unnamed + (z > 4.5)];
      else out += 1;
    }
    return { indoors, out, unnamed };
  };
  const before = plan(scene(geometry, [2.5, 0.75, 2])), after = plan(scene({ ...geometry, rooms: [box(0, 0, 0, 5, 2.7, 4)] }, [2.5, 0.75, 2]));
  assert.ok(before.out > 50, "without rooms to go by, the eaves are taken for a room");
  assert.equal(after.out, 0);
  assert.ok(after.unnamed > 50, "indoors with no room drawn");
  assert.ok(after.indoors >= before.indoors);
});

// ---------------------------------------------------------------- likely ignition points

test("where the grid's box cuts a building is not open sky: indoor floor there keeps its contents", () => {
  // Floor area of contents (m2) between plan bounds, near one height.
  const on = (sc, x0, x1, z0, z1, y = 0) => {
    const g = sc.grid, set = new Set(sc.contents.cells);
    return [...set].filter((c) => {
      const x = g.origin[0] + ((c % g.nx) + 0.5) * g.h, z = g.origin[2] + (Math.floor(c / (g.nx * g.ny)) + 0.5) * g.h;
      return !set.has(c - g.nx) && Math.abs(heightOf(g, c) - y) < 0.3 && x > x0 && x < x1 && z > z0 && z < z1;
    }).length * g.h * g.h;
  };
  // A corridor 2 m wide and 60 m long that is no room of the model, beside a row of rooms that are: the box cuts it twice.
  const long = room(0, 0, 0, 60, 2.6, 6);
  long.walls.push(box(0, 0, 2, 60, 2.6, 2.2));
  // Its ceiling is in short pieces, so none reaches far past the box.
  long.roofs = Array.from({ length: 200 }, (_, q) => box(0.3 * q, 2.6, -0.2, 0.3 * q + 0.3, 2.9, 6.2));
  const spaces = [0, 10, 20, 30, 40, 50].map((x) => box(x, 0, 2.2, x + 10, 2.6, 6));
  const corridor = scene({ ...long, rooms: spaces }, [30, 0.75, 1], { reach: 10, minCell: 0.34, maxCell: 0.35 });
  assert.ok(corridor.clipped);
  assert.ok(on(corridor, 25, 35, 0, 2) > 12, `${on(corridor, 25, 35, 0, 2)} m2 in the corridor`);
  // The ground under a porch beyond the same corridor's outer wall is still out of doors.
  const porch = scene({ ...long, roofs: [...long.roofs, box(-0.2, 2.6, -2.5, 60.2, 2.9, -0.2)], floors: [box(-0.2, -0.3, -9, 60.2, 0, 6.2)], rooms: spaces }, [30, 0.75, 1], { reach: 10, minCell: 0.34, maxCell: 0.35 });
  assert.ok(on(porch, 25, 35, 0, 2) > 12);
  assert.equal(on(porch, 26, 34, -2.3, -0.4), 0);
  // A stairwell with no doors, up through six storeys to the roof: the top of the box cuts it.
  const H = 3, tower = room(0, 0, 0, 12, 6 * H, 8);
  for (let s = 1; s < 6; s += 1) tower.floors.push(box(0, s * H - 0.3, 0, 9, s * H, 8), box(9, s * H - 0.3, 3, 12, s * H, 8));
  const office = [0, 1, 2, 3, 4, 5].map((s) => box(0, s * H, 4, 6, s * H + 2.7, 8));
  const where = [[6, 0.75, 2], { reach: 15, minCell: 0.34, maxCell: 0.35, maxCells: 60000 }];
  const well = scene({ ...tower, rooms: office }, ...where);
  assert.ok(well.clipped && well.grid.origin[1] + well.grid.ny * well.grid.h < 17, "the box ends under the roof");
  assert.ok(on(well, 0, 8, 0, 4) > 20, `${on(well, 0, 8, 0, 4)} m2 on the ground floor`);
  // The same with no roof is open to the sky, and the floor under the well's foot with it.
  assert.equal(on(scene({ ...tower, roofs: [], rooms: office }, ...where), 0, 8, 0, 4), 0);
});

test("a likely ignition point starts on a floor of its own room, or is not offered", () => {
  // An L-shaped corridor whose middle lies in the office it wraps, a stair by it, and a cupboard with no walkable floor.
  const hall = box(0, 0, 0, 8, 2.6, 1.2), leg = { ...box(0, 0, 1.2, 1.2, 2.6, 8), itemId: hall.itemId };
  const office = box(1.4, 0, 1.4, 8, 2.6, 8), cupboard = box(20, 0, 0, 20.5, 2.6, 0.5);
  const nodes = [], kinds = [];
  const node = (x, y, z, kind = 0) => { nodes.push(x, y, z); kinds.push(kind); };
  for (let q = 0.25; q < 8; q += 0.5) { node(q, 0.75, 0.6); node(0.6, 0.75, q); }
  for (let x = 1.75; x < 8; x += 0.5) for (let z = 1.75; z < 8; z += 0.5) node(x, 0.75, z);
  node(2.4, 1.3, 2.4, 1);
  const graph = { nodes: Float32Array.from(nodes), kinds: Uint8Array.from(kinds), agentHeight: 0.75, upAxis: "y" };
  const ranked = [
    { itemId: hall.itemId, byRoom: true, position: [2.4, 1.3, 2.4] },
    { itemId: cupboard.itemId, byRoom: true, position: [20.2, 1.3, 0.2] },
    { itemId: 901, byRoom: false, position: [1.3, 1.0, 5] },   // on the office's wall, from the corridor's side
    { itemId: 902, byRoom: false, position: [7.5, 2.4, 7.5] }, // high on a wall of the office
    { itemId: 903, byRoom: false, position: [40, 1, 40] },     // in the garden
    { itemId: 904, byRoom: false, position: undefined },       // no geometry
  ];
  const { candidates, left } = placeCandidates(graph, ranked, [hall, leg, office, cupboard]);
  assert.deepEqual(candidates.map((c) => c.itemId), [hall.itemId, 901, 902]);
  assert.equal(left, 2);
  for (const c of candidates) {
    assert.equal(kinds[c.place], 0);
    assert.deepEqual(c.position, [0, 1, 2].map((d) => graph.nodes[c.place * 3 + d]));
  }
  const [x, , z] = candidates[0].position;
  assert.ok(x < 1.2 || z < 1.2, "the corridor's fire is in the corridor");
  assert.ok(candidates[2].position[0] > 6 && candidates[2].position[2] > 6);
  assert.equal(placeCandidates(graph, ranked, [hall, leg, office, cupboard], { limit: 1 }).left, 0);
});

// ---------------------------------------------------------------- the default stays as it was

test("without `setup` a scene has none of this", () => {
  const geometry = { ...room(0, 0, 0, 6, 2.6, 4), leaves: [box(2, 0, 2, 3, 2, 2.02)], rooms: [box(0, 0, 0, 1, 2.6, 1)] };
  const options = { fire: [3, 0.75, 2], contentsFuel, ignitionFuel, item, designFire: designFireFor("B", "class"), minCell: 0.33 };
  const plain = buildScene(geometry, options), bare = buildScene({ ...geometry, leaves: undefined, rooms: undefined }, options);
  for (const key of ["sight", "leaves", "covered"]) assert.equal(plain[key], undefined);
  assert.deepEqual(plain.solid, bare.solid);
  assert.deepEqual(plain.contents, bare.contents);
  assert.equal(runScene(plain, { nodes: Float32Array.from([3, 0.75, 2]), horizon: 1, frameSeconds: 1, particles: 0, smoke: false }).unread, undefined);
});
