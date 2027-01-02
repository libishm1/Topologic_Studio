/**
 * Floor the graph would leave out without a word (lattice.js).
 *
 * Two rules take floor away. The storey rule drops floor that is at no
 * declared storey's height and in no room, which clears foundations and the
 * tops of things. The access rule drops parts with no door or stair that lie
 * outside the rooms or are open to the sky, which clears canopies and roofs.
 * Both also catch real floors: half a storey sunk 0.5 m with the street door
 * in it, a mezzanine, the upper storeys of a tower whose stairs were never
 * drawn. Those used to vanish, and the code check then passed the rest.
 *
 * - `joinedFloor` gives back what the storey rule took where a door opens onto
 *   it, a stair ends on it, or it runs on from kept floor.
 * - `lostFloor` lists what is still left out and looks like a floor people
 *   stand on, so the code check can say so instead of passing without it.
 */

/** Less than this is a ledge or a pocket, as in the exit rules (codeCheck.js smallPocketM2). */
export const LOST_FLOOR_M2 = 10;
/** A wall is met this high above a floor's surface; a parapet or a railing is not. */
export const WALL_CUT_M = 1.7;

const FULL_STEPS = [[2, 0], [0, 2], [2, 2], [2, -2]];

/** Lattice cells of a list of samples: key -> the samples there. */
function cellMap(list, at) {
  const cells = new Map();
  for (const n of list) {
    const k = at(n);
    const there = cells.get(k);
    if (there) there.push(n);
    else cells.set(k, [n]);
  }
  return cells;
}

/**
 * The samples the storey rule turned away, as patches of joined floor, each
 * marked with whether something leads to it.
 *
 * @param {object} o
 *   turned, kept   sample numbers
 *   i, j, h        a sample's lattice indices (half steps) and height
 *   key            (i, j) -> number
 *   plan           (i, j) -> [x, y]
 *   half           metres a half step
 *   crosses        (x0, y0, x1, y1, height) -> whether a wall is between
 *   maxEdgeRise    the step a floor link may take, m
 *   doors          doorWaypoints: [x, y, sill, ux, uy, width]
 *   ends           a staircase's bottom and top treads: [{x, y, h}]
 *   endReach, endRise   how far, and how much higher or lower, a stair's end joins a floor
 * @returns {Array<{nodes: number[], joined: boolean}>}
 */
export function joinedFloor({ turned, kept, i, j, h, key, plan, half, crosses, maxEdgeRise, doors, ends, endReach = 1.5, endRise = 0.36 }) {
  const at = (n) => key(i[n], j[n]);
  const mine = cellMap(turned, at);
  const others = cellMap(kept, at);
  const index = new Map(turned.map((n, k) => [n, k]));
  const parent = Int32Array.from({ length: turned.length }, (_, k) => k);
  const find = (k) => {
    while (parent[k] !== k) k = parent[k] = parent[parent[k]];
    return k;
  };
  const reached = new Uint8Array(turned.length);
  const open = (a, b) => {
    if (Math.abs(h[a] - h[b]) > maxEdgeRise + 1e-6) return false;
    const [x0, y0] = plan(i[a], j[a]);
    const [x1, y1] = plan(i[b], j[b]);
    return !crosses(x0, y0, x1, y1, h[a]);
  };
  for (const n of turned) {
    const a = index.get(n);
    for (const [di, dj] of FULL_STEPS) {
      for (const m of mine.get(key(i[n] + di, j[n] + dj)) || []) if (find(a) !== find(index.get(m)) && open(n, m)) parent[find(a)] = find(index.get(m));
      for (const sign of [1, -1]) {
        if (reached[a]) break;
        for (const m of others.get(key(i[n] + sign * di, j[n] + sign * dj)) || []) if (open(n, m)) reached[a] = 1;
      }
    }
  }
  // Samples turned away within `reach` metres of a point in plan.
  const near = (x, y, reach, fn) => {
    const [ax, ay] = plan(1, 0);
    const cos = ax / half, sin = ay / half;
    const ci = (x * cos + y * sin) / half, cj = (-x * sin + y * cos) / half;
    const r = Math.ceil(reach / half) + 1;
    for (let p = Math.floor(ci) - r; p <= Math.ceil(ci) + r; p += 1) {
      for (let q = Math.floor(cj) - r; q <= Math.ceil(cj) + r; q += 1) for (const n of mine.get(key(p, q)) || []) fn(n, ...plan(p, q));
    }
  };
  // A door opens onto it: the band the door's own links search (lattice.js).
  for (const [dx, dy, sill, ux, uy, width] of doors) {
    const along = Math.max(width / 2, half) + 1e-6;
    const across = 1 + 2 * half;
    near(dx, dy, Math.hypot(along, across), (n, x, y) => {
      if (Math.abs(h[n] - sill) > maxEdgeRise + 0.05) return;
      const rx = x - dx, ry = y - dy;
      if (Math.abs(rx * ux + ry * uy) <= along && Math.abs(ry * ux - rx * uy) <= across) reached[index.get(n)] = 1;
    });
  }
  for (const end of ends) {
    near(end.x, end.y, endReach, (n, x, y) => {
      if (Math.abs(h[n] - end.h) <= endRise && Math.hypot(x - end.x, y - end.y) <= endReach && !crosses(x, y, end.x, end.y, h[n])) reached[index.get(n)] = 1;
    });
  }
  const patches = new Map();
  turned.forEach((n, a) => {
    const r = find(a);
    let p = patches.get(r);
    if (!p) patches.set(r, (p = { nodes: [], joined: false }));
    p.nodes.push(n);
    if (reached[a]) p.joined = true;
  });
  return [...patches.values()];
}

/**
 * Of the parts left out of the graph, those that look like a floor people
 * stand on: 10 m² or more, headroom over it where there is anything over it,
 * and walls round it or rooms drawn on it. A roof, a canopy and a foundation
 * are not.
 *
 * @param {Array<{at: Array<[number, number, number]>, area: number, why: string}>} parts
 *   `at`: [x, y, height] of the part's places
 * @param {object} o
 *   wallsAt(height)       the walls cut at that height (SegmentIndex)
 *   overhead(x, y, h)     height of the first surface above h, or Infinity
 *   inRoom(x, y, h)       whether a room's floor is there
 *   minHeadroom           metres
 * @returns {Array<{height: number, area: number, why: string}>} highest first
 */
export function lostFloor(parts, { wallsAt, overhead, inRoom, minHeadroom = 2, reach = 40, most = 64 }) {
  const out = [];
  for (const { at, area, why } of parts) {
    if (!(area >= LOST_FLOOR_M2) || !at.length) continue;
    const step = Math.max(1, Math.floor(at.length / most));
    let seen = 0, walled = 0, low = 0, room = 0, height = 0, sx = 0, sy = 0;
    for (let k = 0; k < at.length; k += step) {
      const [x, y, h] = at[k];
      seen += 1;
      height += h;
      sx += x;
      sy += y;
      const over = overhead(x, y, h);
      if (Number.isFinite(over) && over - h < minHeadroom) low += 1;
      if (inRoom(x, y, h)) room += 1;
      const walls = wallsAt(h + WALL_CUT_M);
      let sides = 0;
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) if (Number.isFinite(walls.firstHit(x, y, x + dx * reach, y + dy * reach))) sides += 1;
      if (sides >= 3) walled += 1;
    }
    if (low * 2 >= seen || (walled * 2 < seen && room * 2 < seen)) continue;
    out.push({ height: height / seen, area, why, walled: walled / seen, inRoom: room / seen, x: sx / seen, y: sy / seen });
  }
  return out.sort((a, b) => b.height - a.height);
}

/** Parts at one level together: [{height, area, parts}], highest first. */
export function lostLevels(lost, within = 0.6) {
  const out = [];
  for (const p of [...(lost || [])].sort((a, b) => b.height - a.height)) {
    const last = out[out.length - 1];
    if (last && last.low - p.height <= within) {
      last.height = (last.height * last.area + p.height * p.area) / (last.area + p.area);
      last.area += p.area;
      last.low = p.height;
      last.parts += 1;
    } else out.push({ height: p.height, low: p.height, area: p.area, parts: 1 });
  }
  return out.map(({ height, area, parts }) => ({ height, area, parts }));
}

/** The floor left out, in a sentence for the graph's and the Results card; null when there is none. */
export function lostFloorText(lost, base = 0) {
  const levels = lostLevels(lost);
  if (!levels.length) return null;
  const area = levels.reduce((a, l) => a + l.area, 0);
  const shown = levels.slice(0, 4).map((l) => `${(l.height - base).toFixed(1)} m`);
  const where = `${levels.length > 4 ? `${levels.length} levels, among them ` : ""}${shown.length > 1 ? `${shown.slice(0, -1).join(", ")} and ${shown.at(-1)}` : shown[0]}`;
  return `${Math.round(area)} m² of floor at ${where} is not on the graph: no door or stair leads to it in the model`;
}

/** Paving is walked on this far beyond the building when the grid would otherwise turn coarse, m. */
export const PAVING_REACH_M = 10;

/** Plan box and top of a mesh: [x0, y0, x1, y1, top], or null. */
function planBox(mesh, up, h0, h1) {
  const p = mesh?.positions;
  if (!p?.length) return null;
  const b = [Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (let k = 0; k + 2 < p.length; k += 3) {
    if (p[k + h0] < b[0]) b[0] = p[k + h0];
    if (p[k + h1] < b[1]) b[1] = p[k + h1];
    if (p[k + h0] > b[2]) b[2] = p[k + h0];
    if (p[k + h1] > b[3]) b[3] = p[k + h1];
    if (p[k + up] > b[4]) b[4] = p[k + up];
  }
  return b;
}

/**
 * Site slabs that would make the whole grid coarse. The grid is coarsened
 * until it fits its budget of points, so 300 m of paving gave 1.6 m between
 * points indoors and doors no longer met floor on both sides. When the floors
 * hold more points than the budget, a slab that runs more than 10 m past
 * every wall, door, stair and room, with nothing above it out there and no
 * other floor as wide over or under it, is sampled only that far. A floor
 * plate of a tower has the next one over or under it, so it is never cut.
 *
 * @returns {null | {box: [number, number, number, number], meshes: Set, area: number}}
 *   area: the paving left out, m²
 */
export function farPaving({ floors, building, covers, up, h0, h1, spacing, maxPoints }) {
  let points = 0;
  const boxes = floors.map((m) => planBox(m, up, h0, h1));
  for (const b of boxes) if (b) points += ((b[2] - b[0]) * (b[3] - b[1])) / (spacing * spacing);
  if (!(points > maxPoints)) return null;
  const box = [Infinity, Infinity, -Infinity, -Infinity];
  for (const m of building) {
    const b = planBox(m, up, h0, h1);
    if (!b) continue;
    box[0] = Math.min(box[0], b[0] - PAVING_REACH_M);
    box[1] = Math.min(box[1], b[1] - PAVING_REACH_M);
    box[2] = Math.max(box[2], b[2] + PAVING_REACH_M);
    box[3] = Math.max(box[3], b[3] + PAVING_REACH_M);
  }
  if (!(box[2] > box[0])) return null;
  const beyond = (b) => b && (b[0] < box[0] - 1e-6 || b[1] < box[1] - 1e-6 || b[2] > box[2] + 1e-6 || b[3] > box[3] + 1e-6);
  const above = covers.map((m) => planBox(m, up, h0, h1)).filter(beyond);
  const meshes = new Set();
  let area = 0;
  floors.forEach((m, k) => {
    const b = boxes[k];
    if (!beyond(b)) return;
    const overlaps = (c) => c !== b && c[0] < b[2] && c[2] > b[0] && c[1] < b[3] && c[3] > b[1];
    if (above.some((c) => c[4] > b[4] + 1.5 && overlaps(c)) || boxes.some((c) => beyond(c) && Math.abs(c[4] - b[4]) > 1.5 && overlaps(c))) return;
    meshes.add(m);
    const inside = Math.max(0, Math.min(b[2], box[2]) - Math.max(b[0], box[0])) * Math.max(0, Math.min(b[3], box[3]) - Math.max(b[1], box[1]));
    area += (b[2] - b[0]) * (b[3] - b[1]) - inside;
  });
  return meshes.size ? { box, meshes, area } : null;
}

/** What the graph step says when the grid is coarser than asked, or paving was left out; null when neither. */
export function gridText({ spacing, coarsened, pavingLeftOut, doorsThroughWall } = {}, asked) {
  const parts = [];
  if (coarsened && asked > 0) parts.push(`The grid is ${spacing.toFixed(2)} m, not the ${asked.toFixed(2)} m asked for: the floor holds more points than the limit. Narrow doors and passages may be missed`);
  if (doorsThroughWall > 0)
    parts.push(
      `At ${doorsThroughWall} door${doorsThroughWall === 1 ? "" : "s"} the ${spacing.toFixed(2)} m grid has no point in the space behind the door, so routes there run through a wall${spacing > 0.5 && !(coarsened && asked <= 0.5) ? ". Build at 0.5 m or finer" : ""}`,
    );
  if (pavingLeftOut > 0) parts.push(`Paving more than ${PAVING_REACH_M} m from the building is not in the grid (about ${Math.round(pavingLeftOut)} m²)`);
  return parts.length ? `${parts.join(". ")}.` : null;
}
