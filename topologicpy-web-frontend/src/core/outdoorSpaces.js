/**
 * IfcSpaces that are not floors to walk on, for the walkable graph
 * (lattice.js takes room bottoms as floor, for models with rooms but no
 * slabs).
 *
 * A space outside the building that no door opens onto: the sprinkler rule
 * (sprinklers.js roomsFromSpaces `outside`: nothing over it, and either no
 * wall round it rising 1.5 m over its floor, so a parapet does not enclose
 * it, or a name for an outdoor area) and no door whose sill is within
 * DOOR_LEVEL of its floor stands within DOOR_REACH of it in plan. The NIBS
 * Clinic draws five of its six "ROOF" spaces so, on roofs no stair or door
 * reaches: 7,940 of its places reached no exit, 817 without them. A
 * balcony or terrace with a door stays walkable: without its floor its door
 * would open onto nothing and be taken for a fire exit to the open air
 * (ifcSemantics.js exitDoors), as two of Vienna's balcony doors were.
 *
 * And a space named as a void ("open to below"): its bottom is the floor
 * of nothing, in the air over the atrium or stair it opens onto (the
 * Clinic's 3AC1).
 */
import { CORE_LIFT, coreKind } from "./cores.js";
import { roomsFromSpaces } from "./sprinklers.js";
import { VOID_NAME } from "./spaceFloors.js";
import { ALWAYS_NON_WALKABLE_SPACE_NAME, DEFAULT_MIN_HEADROOM, NON_WALKABLE_SPACE_NAME } from "./walkableFilter.js";

/** A name for a void drawn as a space: its bottom is no floor (spaceFloors.js, which the fire grid and the sprinklers share). */
export { VOID_NAME };

/** Metres between a door's sill and a space's floor for the door to open onto it. */
export const DOOR_LEVEL = 0.5;

/** Metres in plan a door may stand off a space's box and still open onto it. */
export const DOOR_REACH = 0.6;

/**
 * From this plan area (m2), with a door onto it and standing height, a space
 * named as a shaft or plenum is a room: "Plenum" is also a German assembly
 * hall, and a bar may be "The Shaft". The shafts of the 44 models checked are
 * 4.5 m2 at most. A lift shaft never is one, whatever its size: the lifts'
 * own doors open onto it.
 */
export const ROOM_SIZE = 10;

const UP = { x: 0, y: 1, z: 2 };

/** The axis-aligned box of meshes grouped by itemId. */
function boxes(meshes) {
  const out = new Map();
  for (const m of meshes || []) {
    const p = m.positions;
    if (!p) continue;
    let b = out.get(m.itemId);
    if (!b) out.set(m.itemId, (b = { lo: [Infinity, Infinity, Infinity], hi: [-Infinity, -Infinity, -Infinity] }));
    for (let i = 0; i + 2 < p.length; i += 3) {
      for (let c = 0; c < 3; c += 1) {
        if (p[i + c] < b.lo[c]) b.lo[c] = p[i + c];
        if (p[i + c] > b.hi[c]) b.hi[c] = p[i + c];
      }
    }
  }
  return out;
}

/** Plan area (m2) of a space: half of what its faces cover seen from above, its top and its bottom together. */
function planArea(meshes, id, h0, h1) {
  let twice = 0;
  for (const { itemId, positions: p, indices: ix } of meshes) {
    if (itemId !== id) continue;
    for (let t = 0; t + 2 < ix.length; t += 3) {
      const [a, b, c] = [ix[t] * 3, ix[t + 1] * 3, ix[t + 2] * 3];
      twice += Math.abs((p[b + h0] - p[a + h0]) * (p[c + h1] - p[a + h1]) - (p[c + h0] - p[a + h0]) * (p[b + h1] - p[a + h1])) / 2;
    }
  }
  return twice / 2;
}

/**
 * Whether one of the points [h0, h1] stands in a space's own wall: beside one
 * of its edges in plan, not past the edge's end. The box round a space would
 * not do: the office door next to a shaft is within reach of it, and the box
 * round a turned shaft takes that door in.
 */
function besideWall(meshes, id, h0, h1, points) {
  for (const { itemId, positions: p, indices: ix } of meshes) {
    if (itemId !== id) continue;
    for (let t = 0; t < ix.length; t += 1) {
      const a = ix[t] * 3, b = ix[t % 3 === 2 ? t - 2 : t + 1] * 3;
      const dx = p[b + h0] - p[a + h0], dy = p[b + h1] - p[a + h1], length = Math.hypot(dx, dy);
      if (!(length > 0)) continue;
      for (const [x, y] of points) {
        const along = ((x - p[a + h0]) * dx + (y - p[a + h1]) * dy) / length, off = Math.abs((x - p[a + h0]) * dy - (y - p[a + h1]) * dx) / length;
        // The 0.1 m bridges the corners of a round wall drawn in short pieces.
        if (off <= DOOR_REACH && along >= -0.1 && along <= length + 0.1) return true;
      }
    }
  }
  return false;
}

/**
 * The spaces to leave out of the walkable floors.
 *
 * @param {Array<{itemId, positions, indices}>} spaces  the IfcSpace meshes
 * @param {object} opts  names: Map itemId -> name; overhead: slab and roof
 *                       meshes; ceilings, walls, doors: meshes; upAxis
 * @returns {Array<{id, name: string|null, why: string}>}
 */
export function outdoorSpaces(
  spaces,
  { names = null, overhead = [], ceilings = [], walls = [], doors = [], upAxis = "y", minHeadroom = DEFAULT_MIN_HEADROOM } = {},
) {
  if (!spaces?.length) return [];
  const up = UP[upAxis] ?? 1;
  const [h0, h1] = [0, 1, 2].filter((c) => c !== up);
  const nameOf = (id) => (names instanceof Map ? names.get(id) : names?.[id]) ?? null;
  const out = [];
  const excluded = new Set();
  const spaceBox = boxes(spaces);
  const doorBoxes = [...boxes(doors).values()];
  const hasDoorOnto = (s) =>
    doorBoxes.some(
      (d) =>
        Math.abs(d.lo[up] - s.lo[up]) < DOOR_LEVEL &&
        d.hi[h0] >= s.lo[h0] - DOOR_REACH &&
        d.lo[h0] <= s.hi[h0] + DOOR_REACH &&
        d.hi[h1] >= s.lo[h1] - DOOR_REACH &&
        d.lo[h1] <= s.hi[h1] + DOOR_REACH,
    );
  const doorsAt = (s) => doorBoxes.filter((d) => Math.abs(d.lo[up] - s.lo[up]) < DOOR_LEVEL).map((d) => [h0, h1].map((h) => (d.lo[h] + d.hi[h]) / 2));
  for (const id of new Set(spaces.map((m) => m.itemId))) {
    const name = nameOf(id);
    if (name && VOID_NAME.test(name)) {
      excluded.add(id);
      out.push({ id, name, why: "named as a void: its bottom is no floor" });
      continue;
    }
    const s = spaceBox.get(id);
    const isRoom = () => s && coreKind({ type: "IFCSPACE", name }) !== CORE_LIFT && s.hi[up] - s.lo[up] >= minHeadroom && planArea(spaces, id, h0, h1) >= ROOM_SIZE && besideWall(spaces, id, h0, h1, doorsAt(s));
    if (name && ALWAYS_NON_WALKABLE_SPACE_NAME.test(name) && !isRoom()) {
      excluded.add(id);
      out.push({ id, name, why: "service shaft or plenum: not a walkable room" });
      continue;
    }
    if (!s) continue;
    const height = s.hi[up] - s.lo[up];
    if (doorBoxes.length > 0 && !hasDoorOnto(s)) {
      if (name && NON_WALKABLE_SPACE_NAME.test(name)) {
        excluded.add(id);
        out.push({ id, name, why: "inaccessible attic or crawl void with no door onto it" });
        continue;
      }
      if (height > 0.05 && height < minHeadroom) {
        excluded.add(id);
        out.push({ id, name, why: `low-headroom space (${height.toFixed(2)} m) with no door onto it` });
        continue;
      }
    }
  }
  const found = roomsFromSpaces(spaces, { upAxis, names, overhead, ceilings, walls });
  const rooms = (found?.rooms ? found.rooms : found) || [];
  const outside = rooms.filter((r) => r.outside && !excluded.has(r.id));
  if (!outside.length) return out;
  for (const room of outside) {
    const s = spaceBox.get(room.id);
    if (!s) continue;
    if (!hasDoorOnto(s)) out.push({ id: room.id, name: room.name ?? nameOf(room.id), why: "outside the building with no door onto it" });
  }
  return out;
}
