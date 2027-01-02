// Spaces left out of the walkable floors (core/outdoorSpaces.js): roofs
// drawn as rooms that no door opens onto, and voids.
import test from "node:test";
import assert from "node:assert/strict";

import { VOID_NAME, outdoorSpaces } from "./outdoorSpaces.js";

/** A box mesh over the plan rectangle [x0, z0, x1, z1] from y0 to y1, faces down at y0 and up at y1. */
function box(itemId, [x0, z0, x1, z1], y0, y1) {
  const positions = [], indices = [];
  const vertex = (x, y, z) => {
    positions.push(x, y, z);
    return positions.length / 3 - 1;
  };
  for (const [y, down] of [[y0, true], [y1, false]]) {
    const a = vertex(x0, y, z0), b = vertex(x1, y, z0), d = vertex(x1, y, z1), e = vertex(x0, y, z1);
    if (down) indices.push(a, b, d, a, d, e);
    else indices.push(a, d, b, a, e, d);
  }
  return { itemId, positions: Float32Array.from(positions), indices: Uint32Array.from(indices) };
}

/**
 * A storey's room under a slab, a roof space on the slab with a parapet
 * 1 m high round it, a balcony beside the room at its floor's level with a
 * door onto it, and a space named as a void over the room.
 */
function building() {
  const names = new Map([[1, "Office"], [2, "ROOF"], [3, "Balcony"], [4, "OPEN TO BELOW"], [5, "Plant"]]);
  const spaces = [
    box(1, [0, 0, 6, 4], 0, 3),
    box(2, [0, 0, 6, 4], 3.2, 6.2),
    box(3, [0, 4.1, 6, 5.5], 0, 3),
    box(4, [2, 1, 4, 3], 3.2, 6.2),
    // A plant room on the roof with walls round it 2.6 m high: a room whose slab is not in the model.
    box(5, [10, 0, 14, 4], 3.2, 5.8),
  ];
  const overhead = [box("slab", [-0.2, -0.2, 6.2, 4.1], 3.0, 3.2)];
  const walls = [
    box("wall", [-0.2, -0.2, 6.2, 0], 0, 3.2),
    // The parapet: 1 m over the roof.
    box("parapet", [-0.2, -0.2, 6.2, 0], 3.2, 4.2),
    box("plant-wall", [9.8, -0.2, 14.2, 0], 3.2, 5.8),
  ];
  // The balcony door: in the room's wall on the balcony side, its sill at the floor.
  const doors = [box("door", [2.5, 3.95, 3.4, 4.15], 0, 2.1)];
  return { spaces, names, overhead, walls, doors };
}

test("a roof drawn as a room with only a parapet round it and no door onto it is not walked on", () => {
  const { spaces, names, overhead, walls, doors } = building();
  const out = outdoorSpaces(spaces, { names, overhead, walls, doors });
  const roof = out.find((s) => s.id === 2);
  assert.ok(roof, "the roof is left out");
  assert.match(roof.why, /outside the building with no door onto it/);
  assert.ok(!out.some((s) => s.id === 1), "the room under the slab stays");
  assert.ok(!out.some((s) => s.id === 5), "a plant room with walls round it stays");
});

test("a balcony with a door onto it stays walkable, so its door is not taken for an exit to the open air", () => {
  const { spaces, names, overhead, walls, doors } = building();
  assert.ok(!outdoorSpaces(spaces, { names, overhead, walls, doors }).some((s) => s.id === 3));
  // Without the door it is left out, as the roof is.
  assert.ok(outdoorSpaces(spaces, { names, overhead, walls, doors: [] }).some((s) => s.id === 3));
  // A door a storey up does not open onto it.
  const upstairs = [box("door", [2.5, 3.95, 3.4, 4.15], 3.2, 5.3)];
  assert.ok(outdoorSpaces(spaces, { names, overhead, walls, doors: upstairs }).some((s) => s.id === 3));
});

test("a space named as a void is not walked on, whatever is over it", () => {
  const { spaces, names, overhead, walls, doors } = building();
  const out = outdoorSpaces(spaces, { names, overhead, walls, doors });
  assert.match(out.find((s) => s.id === 4)?.why || "", /void/);
  assert.equal(out.filter((s) => s.id === 4).length, 1, "listed once");
  for (const name of ["OPEN TO BELOW", "Void", "Luftraum"]) assert.ok(VOID_NAME.test(name), name);
  for (const name of ["Office", "Avoidance lobby", "Lobby"]) assert.ok(!VOID_NAME.test(name), name);
});

test("no spaces, nothing left out", () => {
  assert.deepEqual(outdoorSpaces([], {}), []);
  assert.deepEqual(outdoorSpaces(null, {}), []);
});

test("a hall named Plenum with a door onto it is a room; a shaft, and a plenum above a ceiling, are not", () => {
  const door = (x) => box("door", [x, 9.9, x + 1, 10.1], 0, 2.1);
  const left = (name, plan, y0, y1, doors) => outdoorSpaces([box(1, plan, y0, y1)], { names: new Map([[1, name]]), overhead: [box("slab", [-1, -1, 21, 21], y1, y1 + 0.2)], doors }).length;
  assert.equal(left("Plenum", [0, 0, 12, 10], 0, 3, [door(4)]), 0, "an assembly hall");
  assert.equal(left("The Shaft Bar", [0, 0, 12, 10], 0, 3, [door(4)]), 0);
  assert.equal(left("Schacht 1", [4, 9, 5, 10], 0, 3, [door(4)]), 1, "a hallway door beside a small shaft");
  assert.equal(left("Elevator shaft", [0, 0, 6, 3], 0, 12, [door(4)]), 1, "a lift shaft, whose landing doors open onto it");
  assert.equal(left("Schacht Ost", [0, 0, 4, 5], 0, 8, [door(12)]), 1, "a large shaft with no door");
  assert.equal(left("Shaft", [5.3, 6, 9.3, 10], 0, 3, [door(4)]), 1, "a large shaft beside the door of the room next to it");
  assert.equal(left("Shaft", [4.4, 6, 8.4, 10], 0, 3, [door(4)]), 0, "a door in the shaft's own wall");
  assert.equal(left("Plenum", [0, 0, 12, 10], 0, 0.4, [door(4)]), 1, "under a raised floor: no standing height");
  // However the building lies: the box round a turned shaft reaches the next room's door, its walls do not.
  const turned = (b, deg) => {
    const [c, s] = [Math.cos((deg * Math.PI) / 180), Math.sin((deg * Math.PI) / 180)];
    return { ...b, positions: b.positions.map((v, k, p) => (k % 3 === 0 ? v * c - p[k + 2] * s : k % 3 === 2 ? p[k - 2] * s + v * c : v)) };
  };
  for (const deg of [15, 30, 45, 60, 120, 200, 330]) {
    const out = (x) => outdoorSpaces([turned(box(1, [x, 6, x + 4, 10], 0, 3), deg)], { names: new Map([[1, "Shaft"]]), overhead: [turned(box("slab", [-1, -1, 21, 21], 3, 3.2), deg)], doors: [turned(door(4), deg)] }).length;
    assert.equal(out(5.3), 1, `a large shaft beside the next room's door, turned ${deg} degrees`);
    assert.equal(out(4.1), 0, `a door in the shaft's own wall, turned ${deg} degrees`);
  }
});
