/**
 * The wheelchair accessibility audit and accessible means of egress, on a
 * storey's measuring grid (floorRaster.js; wiki/roadmap/evacuation-map-and-accessibility-audit-plan-2026-11-11.md).
 *
 * - Reach: where a wheelchair's centre can go from the building's accessible
 *   ways in (exit doors on the storey with them, lifts elsewhere): the floor
 *   at least half the passage width clear, a door's own clear width at its
 *   doorway, no stairs, no change of level beyond a lip or a 1 in 12 slope.
 *   Rooms reached by a wheelchair against rooms reached on foot.
 * - Each room reached on foot but not by a wheelchair is diagnosed by
 *   relaxing one rule at a time: the doors (a door too narrow), the changes of
 *   level (a step or stairs only), the passage width (a passage too narrow,
 *   with the narrowest place on the way).
 * - Turning space: the floor the profile's turning circle sweeps, an opening
 *   by a disc (Matheron 1975; Serra 1982).
 * - The act step (after Poux 2026): the change that lets a wheelchair into the
 *   most rooms (a door widened, a ramp at a step), taken first, then the
 *   next, greedily.
 * - Accessible means of egress (IBC 2021 1009): from each room a wheelchair
 *   reaches, the exits, stairs (as areas of refuge) and lifts a wheelchair can
 *   get to; two where the storey needs two ways out. A stair counts as an area
 *   of refuge for assisted rescue only if 48 in (1.219 m) wide between
 *   handrails (1009.3.2); its enclosure and an elevator's standby power are
 *   not read.
 */
import { cellsNear, gridField, gridReach, opening, SLOPING } from "./floorRaster.js";
import { edt } from "./floorRaster.js";
import { passageAt, wideEnough } from "./passageWidth.js";

/**
 * Wheelchair profiles. The ICC A117.1-2017 / 2010 ADA values: accessible
 * route 36 in (403.5.1), door clear width 32 in (404.2.3), turning circle
 * 60 in (304.3.1), changes in level up to 1/2 in (303), ramps up to 1:12
 * (405.2); to check against the texts. The metric set is the one Poux's
 * audit uses; neither is SBC 201, which is to be read before any claim.
 */
export const PROFILES = Object.freeze({
  icc: { label: "Wheelchair, ICC A117.1-2017 and 2010 ADA", passage: 0.915, door: 0.815, turn: 1.525, levelChange: 0.013, slope: 1 / 12, clause: "ICC A117.1-2017 / 2010 ADA 403.5.1, 404.2.3, 304.3.1, 303, 405.2 (to check against the texts)" },
  metric: { label: "Wheelchair, 0.90 m passage, 0.80 m door, 1.50 m turning circle", passage: 0.9, door: 0.8, turn: 1.5, levelChange: 0.015, slope: 1 / 12, clause: "values as Poux's 2026 audit uses them; check the code that applies" },
});

/** IBC 2021 1009.3.2: an exit stair for assisted rescue, 48 in (1.219 m) clear between handrails. */
export const REFUGE_STAIR_WIDTH = 1.219;
/** How far round a door's position (m) its doorway's own clear width governs. */
const DOOR_REACH = 0.6;
/** The least clearance (m) a doorway cell must still have, however wide the door is declared. */
const DOOR_MIN_CLEAR = 0.3;
/** A walking body's radius (m), for the on-foot reach. */
const BODY = 0.25;

/** The cells within DOOR_REACH of each door, each door's throat cells across its opening, and its clear/frame widths. */
function doorCells(R, doors) {
  const N = R.w * R.h;
  const owner = new Int32Array(N).fill(-1);
  const throatOwner = new Int32Array(N).fill(-1);
  const isWalk = (x, y) => {
    const i = Math.floor((x - R.a0) / R.cell);
    const j = Math.floor((y - R.b0) / R.cell);
    return i >= 0 && j >= 0 && i < R.w && j < R.h && Boolean(R.walk[j * R.w + i]);
  };
  const rayToWall = (x0, y0, ux, uy, maxDist) => {
    const step = R.cell * 0.5;
    for (let t = step; t <= maxDist + 1e-9; t += step) {
      if (!isWalk(x0 + t * ux, y0 + t * uy)) return t;
    }
    return Infinity;
  };
  const MAX_HALF_SPAN = 4.0;
  const THROAT_HALF = Math.max(0.15, R.cell * 2.5);
  const DIRS = 16;
  const throatCells = [];
  const widths = doors.map((d, i) => {
    const { cells } = cellsNear(R, d.x, d.y, DOOR_REACH);
    let widestNear = 0;
    let widestFar = 0;
    for (const k of cells) {
      if (owner[k] < 0) owner[k] = i;
      const dist = Math.hypot(...cellOffset(R, k, d.x, d.y));
      if (dist <= 0.15) widestNear = Math.max(widestNear, R.clear[k]);
      if (dist <= 0.3) widestFar = Math.max(widestFar, R.clear[k]);
    }
    const widest = widestNear > 0 ? widestNear : widestFar;
    // Find the doorway jamb-to-jamb wall axis (u) vs walk-through normal (v)
    // so blocking a narrow door seals the full rough opening (including glazed
    // sidelights up to 4 m each side) without encroaching into an adjacent
    // 1.0 m corridor. When the far jamb cannot be found, leave throat empty
    // (no 0.6 m disc fallback) and flag throatFound: false -> "cannot tell".
    let best = null;
    const ownWidth = Math.max(Number(d.frameWidth) || 0, Number(d.overallWidth) || 0, (Number(d.width) || 0) + 0.14);
    // From the door's centre; failing that from its graph node, which may stand clear of a leaf drawn askew.
    for (const [x0, y0] of d.nodeAt ? [[d.x, d.y], d.nodeAt] : [[d.x, d.y]]) for (let m = best ? DIRS : 0; m < DIRS; m += 1) {
      const a = (m * Math.PI) / DIRS;
      const ux = Math.cos(a), uy = Math.sin(a);
      const vx = -uy, vy = ux;
      for (const shift of [0, 0.15, -0.15]) {
        const ox = x0 + shift * vx;
        const oy = y0 + shift * vy;
        if (!isWalk(ox, oy)) continue;
        const pos = rayToWall(ox, oy, ux, uy, MAX_HALF_SPAN);
        const neg = rayToWall(ox, oy, -ux, -uy, MAX_HALF_SPAN);
        if (!Number.isFinite(pos) || !Number.isFinite(neg)) continue;
        const span = pos + neg;
        if (span < R.cell) continue;
        // True doorway jambs: just inside the opening at each end, both sides
        // (+/- v) of the opening are walkable (checking 0.25 m up to 0.65 m so
        // thick masonry walls up to ~0.8 m still resolve, WC-1, while requiring
        // an unobstructed line through the throat so we never jump across a wall),
        // and behind the jamb face at least one end is a real partition jamb.
        let posScore = 0;
        let negScore = 0;
        let openBothSides = true;
        const rayWalk = (x0, y0, dx, dy) => {
          const steps = Math.max(2, Math.ceil(Math.hypot(dx, dy) / Math.max(R.cell, 0.05)));
          for (let q = 1; q <= steps; q += 1) {
            const f = q / steps;
            if (!isWalk(x0 + f * dx, y0 + f * dy)) return false;
          }
          return true;
        };
        for (const [sign, dist] of [[1, pos], [-1, neg]]) {
          const tin = Math.max(0, dist - R.cell * 2);
          const ix = ox + sign * tin * ux;
          const iy = oy + sign * tin * uy;
          const jx = ox + sign * (dist + Math.max(0.12, R.cell * 2)) * ux;
          const jy = oy + sign * (dist + Math.max(0.12, R.cell * 2)) * uy;
          let bestS = -1;
          for (const cand of [0.25, 0.45, 0.65]) {
            if (!rayWalk(ix, iy, cand * vx, cand * vy) || !rayWalk(ix, iy, -cand * vx, -cand * vy)) continue;
            let s = 0;
            if (isWalk(jx + cand * vx, jy + cand * vy)) s += 1;
            if (isWalk(jx - cand * vx, jy - cand * vy)) s += 1;
            if (s > bestS) bestS = s;
            if (bestS === 2) break;
          }
          if (bestS < 0) {
            openBothSides = false;
            break;
          }
          if (sign > 0) posScore = bestS;
          else negScore = bestS;
        }
        // A WC hardly wider than its door has its side walls at the jambs, so
        // each jamb is free on one side only: enough where the opening is the
        // door's own width.
        const needed = ownWidth > 0.14 && span <= ownWidth + 0.3 ? 2 : 3;
        if (!openBothSides || posScore < 1 || negScore < 1 || posScore + negScore < needed) continue;
        const jambScore = posScore + negScore;
        // The doorway is the shortest such line. A longer one with better
        // jambs runs through the door, from wall to wall of the rooms beside it.
        if (!best || span < best.span - 1e-9 || (span < best.span + 1e-9 && jambScore > best.jambScore)) {
          best = { ox, oy, ux, uy, vx, vy, pos, neg, span, jambScore };
        }
        if (shift === 0) break;
      }
    }
    const throat = [];
    if (best) {
      const reach = Math.max(best.pos, best.neg) + THROAT_HALF + R.cell * 2;
      const box = cellsNear(R, best.ox, best.oy, reach, R.walk).cells;
      const padU = R.cell * 1.5;
      for (const k of box) {
        const [dx, dy] = cellOffset(R, k, best.ox, best.oy);
        const projU = dx * best.ux + dy * best.uy;
        const projV = dx * best.vx + dy * best.vy;
        if (projU >= -best.neg - padU && projU <= best.pos + padU && Math.abs(projV) <= THROAT_HALF) {
          throat.push(k);
          if (throatOwner[k] < 0) throatOwner[k] = i;
        }
      }
    }
    const throatFound = throat.length > 0;
    throatCells.push(throat);
    const measured = widest > 0 ? 2 * widest + R.cell / 2 : null;
    const declared = Number.isFinite(d.width) && d.width >= 0 ? d.width : null;
    const frameProp = Number.isFinite(d.frameWidth) && d.frameWidth > 0 ? d.frameWidth : Number.isFinite(d.overallWidth) && d.overallWidth > 0 ? d.overallWidth : null;
    let width = null;
    let frame = frameProp;
    let estimated = Boolean(d.widthEstimated);
    let fromGeometry = false;
    if (declared !== null) {
      width = declared;
    } else if (measured !== null) {
      // Geometry-measured opening width follows the same estimate rule (0.14 m deduction).
      frame = measured;
      width = Math.max(0, measured - 0.14);
      estimated = true;
      fromGeometry = true;
    }
    return { declared, measured, width, frame, estimated, fromGeometry, throatFound };
  });
  // Two doors in one opening share its throat: each cell belongs to the nearer.
  const throatNearest = throatCells.map((cells, i) => {
    const set = new Set(cells);
    const rivals = doors
      .map((d, j) => ({ d, j }))
      .filter(({ d, j }) => j !== i && cellsNear(R, d.x, d.y, 0.15, R.walk).cells.some((k) => set.has(k)));
    if (!rivals.length) return null;
    return Int32Array.from(cells, (k) => {
      let near = i, best = Math.hypot(...cellOffset(R, k, doors[i].x, doors[i].y));
      for (const { d, j } of rivals) {
        const dist = Math.hypot(...cellOffset(R, k, d.x, d.y));
        if (dist < best) {
          best = dist;
          near = j;
        }
      }
      return near;
    });
  });
  return { owner, throatOwner, throatCells, throatNearest, widths };
}

const cellOffset = (R, k, x, y) => [R.a0 + ((k % R.w) + 0.5) * R.cell - x, R.b0 + (Math.floor(k / R.w) + 0.5) * R.cell - y];

/** The leaf the model draws for a door, nearest its point, or null. */
const leafOf = (R, { x, y }) => (R.doors || []).reduce((b, q) => (Math.hypot(q.x - x, q.y - y) < Math.min(0.6, b ? Math.hypot(b.x - x, b.y - y) : Infinity) ? q : b), null);

/** The cells of a door's leaf, 0.25 m to each side of it; round its point where the model draws no leaf. */
function leafCells(R, { x, y }) {
  const near = leafOf(R, { x, y });
  if (!near) return cellsNear(R, x, y, 0.25, R.walk).cells;
  return cellsNear(R, near.x, near.y, near.half + 0.35, R.walk).cells.filter((k) => {
    const [dx, dy] = cellOffset(R, k, near.x, near.y);
    return Math.abs(dx * near.ux + dy * near.uy) <= near.half + 0.1 && Math.abs(-dx * near.uy + dy * near.ux) <= 0.25;
  });
}

/**
 * A mask with some doors shut, though their jambs were not found: the floor
 * round each, and its drawn leaf's line on from both ends to the next wall.
 * `closed`: the doors for which both ends met one within 4 m. What is reached
 * past those is reached by another way.
 */
function shutOff(R, mask, doors, which) {
  const out = mask.slice(), closed = new Set();
  for (const i of which) {
    const leaf = leafOf(R, doors[i]);
    for (const k of cellsNear(R, doors[i].x, doors[i].y, DOOR_REACH, mask).cells) out[k] = 0;
    let ends = 0;
    if (leaf) for (const way of [1, -1]) {
      for (let t = 0; t <= leaf.half + 4; t += R.cell) {
        const x = leaf.x + way * t * leaf.ux, y = leaf.y + way * t * leaf.uy;
        if (t > leaf.half + 0.1 && !cellsNear(R, x, y, R.cell).cells.length) {
          ends += 1;
          break;
        }
        for (const k of cellsNear(R, x, y, 0.2, mask).cells) out[k] = 0;
      }
    }
    if (ends === 2) closed.add(i);
  }
  return { mask: out, closed };
}

/** A drawn 1 in 12 ramp is not always 1 in 12 to the last digit. */
const SLOPE_TOL = 1.02;

/**
 * Where a wheelchair may be: the passage rule away from doors, the door's own
 * width at them, never on a stair, nor on floor steeper than the profile's
 * ramp unless `steep`. `fits`: the cells the passage rule allows (wideEnough).
 */
function chairMask(R, profile, owner, doorOK, throatCells = null, throatNearest = null, { fits, steep = false } = {}) {
  const N = R.w * R.h;
  const out = new Uint8Array(N);
  const grade = steep ? null : R.grade;
  for (let k = 0; k < N; k += 1) {
    if (!R.walk[k] || R.stair[k]) continue;
    if (grade && grade[k] > profile.slope * SLOPE_TOL) continue;
    const d = owner[k];
    out[k] = (d >= 0 && doorOK[d] && R.clear[k] >= DOOR_MIN_CLEAR - 1e-9) || fits[k] ? 1 : 0;
  }
  // A door narrower than the profile minimum (or unmeasured) must block the
  // doorway throat without falling back to the rough opening's clearance (P710-01).
  if (throatCells) {
    for (let i = 0; i < doorOK.length; i += 1) {
      if (doorOK[i]) continue;
      // A wide enough door in the same opening stays open.
      throatCells[i].forEach((k, c) => {
        if (!doorOK[throatNearest?.[i]?.[c] ?? i]) out[k] = 0;
      });
    }
  }
  return out;
}

/** Sources at plan points: the passable cells within `radius` of each, with their step to it. */
const sourcesAt = (R, points, mask, radius = 0.75) => points.map((p, i) => ({ ...cellsNear(R, p.x, p.y, radius, mask), id: p.id ?? i }));

/**
 * When a stair entrance starts inside the stair's own raster footprint (where
 * R.body is 0), flood through connected R.stair cells (never crossing walls)
 * to find the nearest walkable R.body cell adjacent to that stair.
 */
export function snapStairToBody(R, x, y, maxDist = 3.0) {
  const near = cellsNear(R, x, y, 0.75, R.body);
  if (near.cells.length) return { x, y, snapped: false };
  const i0 = Math.floor((x - R.a0) / R.cell);
  const j0 = Math.floor((y - R.b0) / R.cell);
  const { w, h, cell } = R;
  const startSeeds = [];
  if (i0 >= 0 && j0 >= 0 && i0 < w && j0 < h && R.stair[j0 * w + i0]) {
    startSeeds.push(j0 * w + i0);
  } else {
    for (const k of cellsNear(R, x, y, 0.75, R.stair).cells) startSeeds.push(k);
  }
  if (!startSeeds.length) return { x, y, snapped: false };
  const seen = new Uint8Array(w * h);
  const q = [];
  for (const s of startSeeds) {
    if (!seen[s]) {
      seen[s] = 1;
      q.push(s);
    }
  }
  let bestK = -1;
  let bestD = Infinity;
  const maxSteps = Math.ceil(maxDist / cell);
  for (let head = 0; head < q.length; head += 1) {
    const c = q[head];
    const ci = c % w, cj = (c - ci) / w;
    if (Math.hypot(ci - i0, cj - j0) > maxSteps) continue;
    for (let dj = -1; dj <= 1; dj += 1) {
      for (let di = -1; di <= 1; di += 1) {
        if (!di && !dj) continue;
        const ni = ci + di, nj = cj + dj;
        if (ni < 0 || nj < 0 || ni >= w || nj >= h) continue;
        const nc = nj * w + ni;
        if (seen[nc]) continue;
        if (R.body[nc]) {
          const d = Math.hypot((ni + 0.5) * cell + R.a0 - x, (nj + 0.5) * cell + R.b0 - y);
          if (d < bestD) {
            bestD = d;
            bestK = nc;
          }
          seen[nc] = 1;
          continue;
        }
        if (R.stair[nc] || R.walk[nc]) {
          seen[nc] = 1;
          q.push(nc);
        }
      }
    }
  }
  if (bestK < 0) return { x, y, snapped: false };
  return {
    x: R.a0 + ((bestK % w) + 0.5) * cell,
    y: R.b0 + (Math.floor(bestK / w) + 0.5) * cell,
    snapped: true,
  };
}

/**
 * The rooms reached in a field. `fits`: a wheelchair is in a room where the
 * passage rule itself holds, not in the doorway where it is waived; a room with
 * hardly any floor beyond its doorways (`shallow`) counts at the door.
 */
function roomsReached(R, dist, fits = null, shallow = null) {
  const out = new Set();
  for (let k = 0; k < dist.length; k += 1) {
    const r = R.room[k];
    if (r >= 0 && Number.isFinite(dist[k]) && (!fits || fits[k] || shallow.has(r))) out.add(r);
  }
  return out;
}

/** Connected pieces of a mask (8 neighbours, the level rule), labelled from 0; -1 outside it. */
function components(R, mask, { levelChange = Infinity, slope = 0 } = {}) {
  const { w, h, height, cell, grade } = R;
  const label = new Int32Array(w * h).fill(-1);
  let next = 0;
  const stack = [];
  for (let s = 0; s < w * h; s += 1) {
    if (!mask[s] || label[s] >= 0) continue;
    label[s] = next;
    stack.push(s);
    while (stack.length) {
      const c = stack.pop();
      const i = c % w, j = (c - i) / w;
      for (let dj = -1; dj <= 1; dj += 1) {
        for (let di = -1; di <= 1; di += 1) {
          if (!di && !dj) continue;
          const ni = i + di, nj = j + dj;
          if (ni < 0 || nj < 0 || ni >= w || nj >= h) continue;
          const nc = nj * w + ni;
          if (!mask[nc] || label[nc] >= 0) continue;
          if (di && dj && (!mask[j * w + ni] || !mask[nj * w + i])) continue;
          const ramp = grade && (grade[c] > SLOPING || grade[nc] > SLOPING) ? slope * (di && dj ? Math.SQRT2 : 1) * cell : 0;
          if (Math.abs(height[nc] - height[c]) > Math.max(levelChange, ramp) + 1e-9) continue;
          label[nc] = next;
          stack.push(nc);
        }
      }
    }
    next += 1;
  }
  return { label, count: next };
}

/** The narrowest place on a field's route from a cell back to its source: [cell, width]. A doorway only where nothing else on it is under `needed`. */
function narrowestOnRoute(R, field, start, owner, needed) {
  let byCells = [-1, Infinity], byWalls = [-1, Infinity], atDoors = [-1, Infinity];
  for (let c = start, guard = 0; c >= 0 && guard < R.w * R.h; c = field.parent[c], guard += 1) {
    const across = 2 * R.clear[c];
    if (owner[c] >= 0) {
      if (across < atDoors[1]) atDoors = [c, across];
      continue;
    }
    if (across < byCells[1]) byCells = [c, across];
    const wide = across < 1.5 ? passageAt(R, c) : null;
    // Between two walls that face each other, not in a room's corner.
    if (wide && wide.facing > 0.9 && wide.width < byWalls[1]) byWalls = [c, wide.width];
  }
  // Whole cells take up to three off a passage: its walls say how wide it is, unless something else (a stair) narrows it.
  if (byWalls[1] < needed && byWalls[1] <= byCells[1] + 4 * R.cell) return byWalls;
  return byCells[1] < needed || atDoors[0] < 0 ? byCells : atDoors;
}

/** The worst of several verdicts. */
const worstOf = (list) => (list.includes("fail") ? "fail" : list.includes("cannot tell") ? "cannot tell" : "pass");

/** Where a field's route from a cell crosses a change of level above the rule: plan points. */
function stepsOnRoute(R, field, start, profile) {
  const out = [];
  for (let c = start, guard = 0; c >= 0 && field.parent[c] >= 0 && guard < R.w * R.h; c = field.parent[c], guard += 1) {
    const p = field.parent[c];
    const len = Math.hypot((c % R.w) - (p % R.w), Math.floor(c / R.w) - Math.floor(p / R.w)) * R.cell;
    const ramp = R.grade && (R.grade[c] > SLOPING || R.grade[p] > SLOPING) ? profile.slope * len : 0;
    if (Math.abs(R.height[c] - R.height[p]) > Math.max(profile.levelChange, ramp) + 1e-9) out.push(c);
  }
  return out;
}

/**
 * Audit one storey.
 *
 * @param {object} R  storeyRaster's grid
 * @param {object} opts  profile (PROFILES key or object); rooms (roomsFromSpaces, for names and areas);
 *   doors [{x, y, width (declared, m, or null), label}]; entrances [{x, y, label}] (accessible ways in:
 *   exit doors on this storey, else lifts); ways [{x, y, label, kind: "exit"|"stair"|"lift"}] (every way
 *   out a person on foot uses: exits and stair entrances; viaDoors: graph nodes of the doors passed to reach
 *   it, matched to doors[].node, an exit's own door among them, for the ways in too). A lift among them has
 *   `state` (whether a wheelchair gets to it from the entrance: "pass", "cannot tell" or "fail"), `why`,
 *   `shaft` (which lift it is) and `unsure` (no way out of its shaft drawn). lifts: those on the entrance
 *   floor, no way out there, only asked whether a wheelchair gets to them. required (accessible means of
 *   egress needed, 1 or 2; or, by room, [the fewest, the most] where the model leaves the number open).
 *   A door's `doubt` ({kind, text}, doorWidths.js) is what no width settles.
 */
export function auditStorey(R, { profile = "icc", rooms = [], doors = [], entrances = [], ways = [], lifts = [], required = 2, actRounds = 4 } = {}) {
  const P = typeof profile === "string" ? PROFILES[profile] : profile;
  const { owner, throatOwner, throatCells, throatNearest, widths } = doorCells(R, doors);
  // Three-state door classification:
  // - Estimated / geometry-measured doors: frame < limit -> fail; estimated
  //   clear >= limit -> pass (estimated); in between -> "cannot tell".
  // - Narrow/uncertain door whose opening's far side cannot be found ->
  //   "cannot tell" (no 0.6 m disc fallback).
  // - A revolving door is no way through at any width; a door whose opening
  //   width the model leaves open is "cannot tell" (doorWidths.js).
  const doorStatus = widths.map((wd, i) => {
    const doubt = doors[i].doubt?.kind;
    const revolving = doubt === "revolving";
    wd.own = revolving ? "fail" : "cannot tell";
    if (wd.width === null && !revolving) return "cannot tell";
    let status;
    if (revolving) status = "fail";
    else if (doubt && doubt !== "leaves" && !(wd.frame !== null && wd.frame < P.door - 1e-9)) status = "cannot tell";
    else if (wd.estimated) {
      if (wd.frame !== null && wd.frame < P.door - 1e-9) status = "fail";
      else if (wd.width >= P.door - 1e-9) status = "pass";
      else status = "cannot tell";
    } else {
      status = wd.width >= P.door - 1e-9 ? "pass" : "fail";
    }
    // By the width it was given, whether or not its jambs are found: for a way in, at the
    // edge of the floor, where the grid cannot measure the opening.
    if (revolving || wd.declared !== null) wd.own = status;
    if (status === "fail" && !wd.throatFound) {
      wd.unsealed = true;
      // WC-1: a declared width below the limit, or a whole frame below it, remains a
      // confirmed high-severity failure even when the far jamb cannot be found.
      if (!wd.fromGeometry || revolving) {
        wd.confirmedNarrow = true;
        return "fail";
      }
      return "cannot tell";
    }
    // Nor can an undecided door be shut off without its jambs: the room behind it stays undecided too.
    if (status === "cannot tell" && !wd.throatFound) wd.unsealed = true;
    return status;
  });
  widths.forEach((wd, i) => {
    wd.status = doorStatus[i];
  });
  const doorStrictOK = doorStatus.map((s) => s === "pass");
  const doorOptOK = doorStatus.map((s) => s !== "fail");
  // Each way in and out: the worst of the doors passed at it and, for a lift, of the way to it. An
  // exit door measured on the grid alone cannot fail: outside it there is often no floor to measure.
  const doorAt = new Map(doors.map((d, i) => [d.node, i]));
  const viaOf = (p) => (p.viaDoors || []).map((v) => doorAt.get(v)).filter((i) => i !== undefined);
  const inBy = (p, i) => (p.kind !== "lift" && doorStatus[i] === "fail" && widths[i].fromGeometry ? "cannot tell" : doorStatus[i]);
  const starts = entrances.map((p, id) => ({ ...p, id, status: worstOf([p.state || "pass", ...viaOf(p).map((i) => inBy(p, i))]) }));
  const outBy = (p) => worstOf([p.state || "pass", ...viaOf(p).map((i) => (p.kind === "exit" ? widths[i].own : doorStatus[i]))]);
  // What is sure holds on the heights the model draws; a finish guessed on floor with no room only makes it possible.
  const sure = R.drawnHeight ? { ...R, height: R.drawnHeight } : R;
  const doorsUnsure = doorStatus.some((s) => s === "cannot tell") || starts.some((p) => p.status === "cannot tell") || ways.some((p) => outBy(p) === "cannot tell");
  const unsure = doorsUnsure || sure !== R;
  // With no way in at all (an upper floor, lifts off) no wheelchair stands anywhere.
  const fits = starts.length ? wideEnough(R, P.passage) : new Uint8Array(R.w * R.h);
  const mask = chairMask(R, P, owner, doorStrictOK, throatCells, throatNearest, { fits });
  const optMask = unsure ? chairMask(R, P, owner, doorOptOK, throatCells, throatNearest, { fits }) : mask;
  const rule = { levelChange: P.levelChange, slope: P.slope };
  const chair = gridField(sure, sourcesAt(R, starts.filter((p) => p.status === "pass"), mask), { passable: mask, ...rule });
  const chairOpt = unsure ? gridField(R, sourcesAt(R, starts.filter((p) => p.status !== "fail"), optMask), { passable: optMask, ...rule }) : chair;
  // Each room's cells, in the grid's order.
  const cellsOf = new Map();
  for (let k = 0; k < R.room.length; k += 1) {
    if (R.room[k] < 0) continue;
    const list = cellsOf.get(R.room[k]);
    if (list) list.push(k);
    else cellsOf.set(R.room[k], [k]);
  }
  // Rooms with hardly any floor (0.5 m²) beyond their doorways: a cupboard is used from its door.
  const shallow = new Set([...cellsOf].filter(([, cells]) => cells.reduce((n, k) => n + (R.walk[k] && owner[k] < 0 ? 1 : 0), 0) * R.cell * R.cell < 0.5).map(([r]) => r));
  const footSources = [...entrances, ...ways].map((p) => (p.kind === "stair" ? { ...p, ...snapStairToBody(R, p.x, p.y) } : p));
  const foot = gridField(R, sourcesAt(R, footSources, R.body), { passable: R.body, levelChange: 0.35, links: R.links });
  const byChair = roomsReached(R, chair.dist, fits, shallow);
  const byChairOpt = unsure ? roomsReached(R, chairOpt.dist, fits, shallow) : byChair;
  const onFoot = roomsReached(R, foot.dist);

  // The cell of a room a field reaches first, or -1.
  const nearestCell = (field, room) => {
    let best = -1;
    for (const k of cellsOf.get(room) || []) if (Number.isFinite(field.dist[k]) && (best < 0 || field.dist[k] < field.dist[best])) best = k;
    return best;
  };
  // Unsealed narrow doors (far opening jamb not found): rooms whose wheelchair
  // route passes across that door's leaf (all of its length: within 0.25 m of
  // one point of it, a route through its other half was missed) or whose
  // boundary holds that door are removed from byChair. If the door has a
  // confirmed (not estimated) width below the limit (WC-1), the room is a
  // high-severity narrow-door failure; if estimated, it becomes "cannot tell".
  // In both cases chair.dist inside the room is cleared so the overlay matches
  // the text (WC-3).
  // A room with another way in than such a door is not judged by it.
  const unsealedDoors = widths.map((wd, i) => ({ wd, i })).filter(({ wd }) => wd.unsealed);
  const unsealedRoomDoor = new Map();
  const confirmedNarrowRoomDoor = new Map();
  const leafOwner = unsealedDoors.length ? new Int32Array(R.w * R.h).fill(-1) : null;
  // The unsealed door a wheelchair's route from a cell passes through, or -1.
  const leafOnRoute = (k, field = chair) => {
    for (let c = k; leafOwner && c >= 0; c = field.parent[c]) if (leafOwner[c] >= 0) return leafOwner[c];
    return -1;
  };
  const once = (make) => {
    let value;
    return () => (value ??= make());
  };
  // What a wheelchair reaches with those doors shut: surely, with all of them; and perhaps, with the narrow ones.
  const round = (passable, from, which, on = R) => {
    const { mask: open, closed } = shutOff(R, passable, doors, which.map(({ i }) => i));
    const field = gridField(on, sourcesAt(R, from, open), { passable: open, ...rule });
    const reached = roomsReached(R, field.dist, fits, shallow);
    return { field, room: (i, r) => closed.has(i) && reached.has(r), cell: (i, k) => closed.has(i) && Number.isFinite(field.dist[k]) };
  };
  const surely = once(() => round(mask, starts.filter((p) => p.status === "pass"), unsealedDoors, sure));
  const perhaps = once(() => round(optMask, starts.filter((p) => p.status !== "fail"), unsealedDoors.filter(({ wd }) => wd.confirmedNarrow)));
  const byOther = new Map(); // room -> the field that reaches it, perhaps, past its narrow door
  if (unsealedDoors.length) {
    const adjRooms = new Map();
    for (const { i } of unsealedDoors) {
      for (const k of leafCells(R, doors[i])) {
        if (leafOwner[k] < 0) leafOwner[k] = i;
      }
      const rSet = new Set();
      for (const k of cellsNear(R, doors[i].x, doors[i].y, 0.35, R.walk).cells) {
        if (R.room[k] >= 0) rSet.add(R.room[k]);
      }
      adjRooms.set(i, rSet);
    }
    for (const r of [...byChair]) {
      const bestK = nearestCell(chair, r);
      let hit = leafOnRoute(bestK);
      if (hit < 0) {
        // Entered by a door that is wide enough: a narrow cupboard door inside the room does not matter.
        let byWideDoor = false;
        for (let c = bestK; c >= 0 && chair.dist[bestK] - chair.dist[c] <= 2 * DOOR_REACH; c = chair.parent[c]) {
          if (owner[c] >= 0 && doorStatus[owner[c]] === "pass") byWideDoor = true;
        }
        for (const [i, rSet] of adjRooms) {
          if (!byWideDoor && rSet.has(r) && bestK >= 0 && chair.dist[bestK] > 0.5) {
            hit = i;
            break;
          }
        }
      }
      if (hit >= 0 && !surely().room(hit, r)) {
        byChair.delete(r);
        for (const k of cellsOf.get(r)) chair.dist[k] = Infinity;
        if (!widths[hit].confirmedNarrow) unsealedRoomDoor.set(r, hit);
        else if (perhaps().room(hit, r)) byOther.set(r, perhaps().field);
        else {
          confirmedNarrowRoomDoor.set(r, hit);
          for (const k of cellsOf.get(r)) chairOpt.dist[k] = Infinity;
        }
      }
    }
  }
  const cannotTell = new Set();
  for (const r of onFoot) {
    if (!byChair.has(r) && !confirmedNarrowRoomDoor.has(r) && (byChairOpt.has(r) || unsealedRoomDoor.has(r))) cannotTell.add(r);
  }
  // Turning space a wheelchair can definitely reach.
  const turn = opening(R, R.clear, P.turn / 2, mask);
  const turnable = new Set();
  for (let k = 0; k < turn.length; k += 1) if (turn[k] && Number.isFinite(chair.dist[k]) && R.room[k] >= 0 && byChair.has(R.room[k])) turnable.add(R.room[k]);
  // Diagnose: one rule relaxed at a time (starting from optMask so confirmed
  // failures are separated from "cannot tell" estimated doors).
  const allDoors = doors.map(() => true);
  // Each worked out only when a room needs its reason, from every way in, whatever its own door or lift:
  // what stops the wheelchair past it is another question.
  const relaxedDoorMask = once(() => chairMask(R, P, owner, allDoors, throatCells, throatNearest, { fits }));
  const relaxedPassageMask = once(() => chairMask(R, P, owner, allDoors, throatCells, throatNearest, { fits: R.body }));
  const steepMask = once(() => (R.grade ? chairMask(R, P, owner, doorOptOK, throatCells, throatNearest, { fits, steep: true }) : optMask));
  const relaxedFrom = (list, passable, more = rule) => gridField(R, sourcesAt(R, list, passable), { passable, ...more });
  const relaxed = {
    lift: once(() => relaxedFrom(starts.filter((p) => viaOf(p).every((i) => inBy(p, i) !== "fail")), optMask)),
    door: once(() => relaxedFrom(starts, relaxedDoorMask())),
    ramp: once(() => relaxedFrom(starts, steepMask())),
    level: once(() => relaxedFrom(starts, steepMask(), { levelChange: 0.35 })),
    passage: once(() => relaxedFrom(starts, relaxedPassageMask())),
  };
  const possible = { lift: starts.some((p) => p.state === "fail"), door: true, ramp: Boolean(R.grade), level: true, passage: true };
  const reachedBy = Object.fromEntries(Object.entries(relaxed).map(([k, f]) => [k, once(() => (possible[k] && starts.length ? roomsReached(R, f().dist, k === "passage" ? R.body : fits, shallow) : new Set()))]));
  // The way in a field's route from a cell started at.
  const startOf = (field, k) => starts[field.source[k]] || null;
  // The widest way, for a passage's width: the route whose narrowest place is widest, doorways apart.
  let widest = null;
  const widestTo = (r) => {
    widest ||= gridField(R, starts.map((p) => ({ ...cellsNear(R, p.x, p.y, 0.75, relaxedPassageMask()), offsets: null, id: p.id })), {
      passable: relaxedPassageMask(),
      ...rule,
      cost: Float32Array.from(R.clear, (c, k) => (owner[k] >= 0 ? 0 : Math.max(0, 10 - c))),
    });
    let best = -1;
    for (const k of cellsOf.get(r) || []) {
      if (Number.isFinite(widest.dist[k]) && (owner[k] < 0 || shallow.has(r)) && (best < 0 || widest.dist[k] < widest.dist[best])) best = k;
    }
    return best < 0 ? [-1, 0] : narrowestOnRoute(R, widest, best, owner, P.passage);
  };
  const centre = (k) => [R.a0 + ((k % R.w) + 0.5) * R.cell, R.b0 + (Math.floor(k / R.w) + 0.5) * R.cell];
  const name = (r) => rooms[r]?.name || `Room ${r}`;
  const issues = [];
  const stepPoints = [];
  const cannotTellReasons = new Set();
  // An undecided door in words: what was read or worked out, and how far from the limit it is.
  const undecided = (i) => {
    const wd = widths[i];
    const d = doors[i];
    if (d.doubt) return d.doubt.text;
    if (wd.width === null) return "door width not measured";
    const from = d.sizesStated ? ", from the file's frame and leaf sizes" : wd.fromGeometry ? ", measured from geometry" : "";
    const short = Math.max(1, Math.round((P.door - wd.width) * 1000));
    if (d.pairWidth > wd.width) {
      return `one leaf of a double door opens ${wd.width.toFixed(3)} m (estimated${from}), ${short} mm short; both leaves ${d.pairWidth.toFixed(3)} m`;
    }
    return wd.frame !== null ? `frame ${wd.frame.toFixed(3)} m (estimated clear ${wd.width.toFixed(3)} m${from}), ${short} mm short` : `estimated clear ${wd.width.toFixed(3)} m${from}, ${short} mm short`;
  };
  // A door no wheelchair gets through, in words.
  const shutBy = (i, measured) =>
    doors[i].doubt?.kind === "revolving"
      ? { kind: "Revolving door", measured: doors[i].doubt.text, required: "a swinging or sliding door beside it" }
      : { kind: "Door too narrow", measured, required: `${P.door.toFixed(3)} m` };
  for (const r of onFoot) {
    if (byChair.has(r)) {
      if (!turnable.has(r)) issues.push({ kind: "No turning space", severity: "medium", room: r, name: name(r), measured: `no ${P.turn.toFixed(2)} m circle`, required: `${P.turn.toFixed(2)} m circle` });
      continue;
    }
    if (confirmedNarrowRoomDoor.has(r)) {
      const i = confirmedNarrowRoomDoor.get(r);
      issues.push({
        severity: "high",
        room: r,
        name: name(r),
        door: i,
        at: [doors[i].x, doors[i].y],
        ...shutBy(i, `${widths[i].width?.toFixed(3)} m`),
      });
      continue;
    }
    if (cannotTell.has(r)) {
      // A width too close to call is the reason, whether or not the door's jambs were found.
      const closeCall = (wd) => wd.width !== null && wd.frame !== null && wd.frame >= P.door - 1e-9;
      if (unsealedRoomDoor.has(r) && !closeCall(widths[unsealedRoomDoor.get(r)])) {
        const i = unsealedRoomDoor.get(r);
        const wd = widths[i];
        cannotTellReasons.add("door opening unsealed");
        issues.push({
          kind: "Door opening unsealed (cannot tell)",
          severity: "medium",
          room: r,
          name: name(r),
          door: i,
          at: [doors[i].x, doors[i].y],
          measured: `${wd.width === null ? "door not measured" : `${wd.width.toFixed(3)} m door`}; opening jambs not found`,
          required: `${P.door.toFixed(3)} m`,
        });
        continue;
      }
      const field = byOther.get(r) || chairOpt;
      const k = nearestCell(field, r);
      const start = k >= 0 ? startOf(field, k) : null;
      if (start?.state === "cannot tell") {
        cannotTellReasons.add("way to the lift");
        issues.push({ kind: "Way to the lift not certain (cannot tell)", severity: "medium", room: r, name: name(r), at: [start.x, start.y], measured: start.why || "not certain", required: "a lift a wheelchair can get to" });
        continue;
      }
      const on = new Set(unsealedRoomDoor.has(r) ? [unsealedRoomDoor.get(r)] : []);
      for (const i of start ? viaOf(start) : []) if (inBy(start, i) === "cannot tell") on.add(i);
      for (let c = k; c >= 0; c = field.parent[c]) {
        if (owner[c] >= 0 && doorStatus[owner[c]] === "cannot tell") on.add(owner[c]);
        if (throatOwner[c] >= 0 && doorStatus[throatOwner[c]] === "cannot tell") on.add(throatOwner[c]);
      }
      if (!on.size && sure !== R) {
        const at = stepsOnRoute(sure, field, k, P)[0];
        cannotTellReasons.add("a floor finish not drawn");
        issues.push({ kind: "Floor finish not drawn (cannot tell)", severity: "medium", room: r, name: name(r), at: at === undefined ? null : centre(at), measured: "floor on the way has no room drawn on it: the same finish, or a step", required: "a step-free way" });
        continue;
      }
      const uncertainList = on.size ? [...on] : doors.map((_, i) => i).filter((i) => doorStatus[i] === "cannot tell").slice(0, 1);
      for (const i of uncertainList) {
        cannotTellReasons.add(doors[i].doubt ? "how much of a door opens is not known" : widths[i].width === null ? "door width missing" : "door width estimated");
        issues.push({
          kind: doors[i].doubt ? "Door width unknown (cannot tell)" : "Door width estimated (cannot tell)",
          severity: "medium",
          room: r,
          name: name(r),
          door: i,
          at: [doors[i].x, doors[i].y],
          measured: undecided(i),
          required: `${P.door.toFixed(3)} m`,
        });
      }
      continue;
    }
    if (reachedBy.lift().has(r)) {
      const start = startOf(relaxed.lift(), nearestCell(relaxed.lift(), r));
      issues.push({ kind: "Lift out of reach", severity: "high", room: r, name: name(r), at: [start.x, start.y], measured: start.why || "no way to the lift on the entrance floor", required: "a lift a wheelchair can get to" });
    } else if (reachedBy.door().has(r)) {
      const narrow = doors.map((d, i) => ({ d, i })).filter(({ i }) => doorStatus[i] === "fail");
      // The narrow doors on the way: those whose doorway the relaxed route passes.
      const k = nearestCell(relaxed.door(), r);
      const start = startOf(relaxed.door(), k);
      const on = new Set(start ? viaOf(start).filter((i) => inBy(start, i) === "fail") : []);
      for (let c = k; c >= 0; c = relaxed.door().parent[c]) {
        if (owner[c] >= 0 && doorStatus[owner[c]] === "fail") on.add(owner[c]);
        if (throatOwner[c] >= 0 && doorStatus[throatOwner[c]] === "fail") on.add(throatOwner[c]);
      }
      for (const i of on.size ? on : new Set(narrow.map((x) => x.i).slice(0, 1))) {
        const wd = widths[i];
        const desc =
          wd.estimated && wd.frame !== null
            ? `frame ${wd.frame.toFixed(3)} m (estimated clear ${wd.width.toFixed(3)} m${wd.fromGeometry ? ", geometry" : ""})`
            : wd.width !== null
              ? `${wd.width.toFixed(3)} m${wd.declared !== null ? "" : " (measured)"}`
              : "not measured";
        issues.push({ severity: "high", room: r, name: name(r), door: i, at: [doors[i].x, doors[i].y], ...shutBy(i, desc) });
      }
    } else if (reachedBy.ramp().has(r)) {
      let at = -1;
      for (let c = nearestCell(relaxed.ramp(), r); c >= 0; c = relaxed.ramp().parent[c]) if (at < 0 || R.grade[c] > R.grade[at]) at = c;
      issues.push({ kind: "Ramp too steep", severity: "high", room: r, name: name(r), at: at >= 0 ? centre(at) : null, measured: at >= 0 ? `1 in ${(1 / R.grade[at]).toFixed(1)}` : "steeper", required: `1 in ${Math.round(1 / P.slope)} at most` });
    } else if (reachedBy.level().has(r)) {
      const k = nearestCell(relaxed.level(), r);
      const steps = stepsOnRoute(R, relaxed.level(), k, P);
      if (steps.length) stepPoints.push(...steps.slice(0, 1).map((c) => ({ cell: c, room: r })));
      issues.push({ kind: "Step or stairs only", severity: "high", room: r, name: name(r), at: steps.length ? centre(steps[0]) : null, measured: "no level way in", required: "a step-free way" });
    } else if (reachedBy.passage().has(r)) {
      const [pinch, width] = widestTo(r);
      issues.push({ kind: "Passage too narrow", severity: "high", room: r, name: name(r), at: pinch >= 0 ? centre(pinch) : null, measured: `${width.toFixed(2)} m`, required: `${P.passage.toFixed(3)} m` });
    } else {
      issues.push({ kind: "No step-free way in on this storey", severity: "high", room: r, name: name(r), measured: "reached by stairs only", required: "a lift or a level way" });
    }
  }
  widths.forEach((wd, i) => {
    if (wd.width === null) issues.push({ kind: "Door not measured", severity: "low", door: i, at: [doors[i].x, doors[i].y], measured: "no width in the model, none measurable", required: "check on site" });
  });
  // The act step: widen a confirmed narrow door, or ramp a step; the change that reaches the most rooms first.
  const candidates = [
    ...doors
      .map((d, i) => ({ kind: d.doubt?.kind === "revolving" ? "Put a swinging door beside" : "Widen door", door: i, at: [d.x, d.y], label: d.label || `door ${i + 1}` }))
      .filter((c) => !doorOptOK[c.door]),
    ...stepPoints.map((s, i) => ({ kind: "Ramp the step", cell: s.cell, at: centre(s.cell), label: `step ${i + 1} (to ${name(s.room)})` })),
  ];
  const act = [];
  const applied = { doors: doorOptOK.slice(), ramps: [] };
  const reachWith = (state) => {
    const m = chairMask(R, P, owner, state.doors, throatCells, throatNearest, { fits });
    // A ramp at a step: the level rule waived within a metre of it (the ramp itself is the designer's).
    let waive = null;
    if (state.ramps.length) {
      waive = new Uint8Array(R.w * R.h);
      for (const c of state.ramps) for (const k of cellsNear(R, ...centre(c), 1.0, R.walk).cells) waive[k] = 1;
    }
    const open = starts.filter((p) => p.status !== "fail" || (p.state !== "fail" && viaOf(p).every((i) => state.doors[i])));
    return roomsReached(R, gridReach(R, sourcesAt(R, open, m), { passable: m, ...rule, waive }), fits, shallow);
  };
  let base = byChairOpt.size;
  for (let round = 0; round < actRounds && candidates.length; round += 1) {
    let best = null;
    for (const c of candidates) {
      if (c.done) continue;
      const state = { doors: applied.doors.slice(), ramps: applied.ramps.slice() };
      if (c.door !== undefined) state.doors[c.door] = true;
      else state.ramps.push(c.cell);
      const n = reachWith(state).size;
      if (!best || n > best.n) best = { c, n, state };
    }
    if (!best || best.n <= base) break;
    best.c.done = true;
    applied.doors = best.state.doors;
    applied.ramps = best.state.ramps;
    act.push({ kind: best.c.kind, label: best.c.label, at: best.c.at, rooms: best.n, gain: best.n - base });
    base = best.n;
  }
  // Accessible means of egress: per room a wheelchair reaches, the ways out it can get to.
  // Count each physical stair (and exit) once by its group g so one stair with
  // multiple landing nodes is never counted as two refuges.
  // Also evaluate optMask (passing through estimated/uncertain doors) so a room
  // whose second exit lies behind an estimated 0.915 m door reports "cannot tell"
  // rather than a false "fail".
  const { label } = components(sure, mask, rule);
  const labelOpt = unsure ? components(R, optMask, rule).label : label;
  // A stair behind a door is a refuge only if a wheelchair gets through that door.
  const reachable = ways.map((wy) => {
    const set = new Set();
    if (outBy(wy) !== "pass") return set;
    for (const k of cellsNear(R, wy.x, wy.y, 0.75, mask).cells) set.add(label[k]);
    return set;
  });
  const reachableOpt = unsure
    ? ways.map((wy) => {
        const set = new Set();
        if (outBy(wy) === "fail") return set;
        for (const k of cellsNear(R, wy.x, wy.y, 0.75, optMask).cells) set.add(labelOpt[k]);
        return set;
      })
    : reachable;
  const countWays = (list) => {
    const exitKeys = new Set();
    let exits = 0;
    const stairByGroup = new Map();
    const shafts = new Set();
    list.forEach((x, idx) => {
      if (x.kind === "exit") {
        if (x.g !== undefined && x.g !== null) {
          if (!exitKeys.has(x.g)) {
            exitKeys.add(x.g);
            exits += 1;
          }
        } else {
          exits += 1;
        }
      } else if (x.kind === "stair") {
        const key = x.g !== undefined && x.g !== null ? `g:${x.g}` : `i:${idx}`;
        const prev = stairByGroup.get(key);
        const w = Number.isFinite(x.width) ? x.width : null;
        if (!prev) stairByGroup.set(key, { width: w });
        else if (w !== null && (prev.width === null || w < prev.width)) prev.width = w;
      } else if (x.kind === "lift") {
        // One lift once, however many floor heights it stops at on this storey.
        shafts.add(x.shaft ?? `i:${idx}`);
      }
    });
    const lifts = shafts.size;
    const uniqueStairs = [...stairByGroup.values()];
    const refuges = uniqueStairs.filter((x) => Number.isFinite(x.width) && x.width >= REFUGE_STAIR_WIDTH).length;
    const narrowStairs = uniqueStairs.filter((x) => Number.isFinite(x.width) && x.width < REFUGE_STAIR_WIDTH).length;
    const unmeasuredStairs = uniqueStairs.length - refuges - narrowStairs;
    return { exits, refuges, narrowStairs, unmeasuredStairs, lifts, count: exits + refuges + lifts };
  };
  const meansOf = new Map();
  for (const r of byChair) {
    const comps = new Set();
    const compsOpt = new Set();
    for (const k of cellsOf.get(r)) {
      if (Number.isFinite(chair.dist[k])) {
        if (label[k] >= 0) comps.add(label[k]);
        if (labelOpt[k] >= 0) compsOpt.add(labelOpt[k]);
      }
    }
    const listStrict = ways.map((wy, i) => ({ wy, i })).filter(({ i }) => [...reachable[i]].some((c) => comps.has(c))).map(({ wy }) => wy);
    const listOpt = ways.map((wy, i) => ({ wy, i })).filter(({ i }) => [...reachableOpt[i]].some((c) => compsOpt.has(c))).map(({ wy }) => wy);
    meansOf.set(r, { strict: countWays(listStrict), opt: countWays(listOpt) });
  }
  const egress = [...meansOf].map(([r, { strict: s, opt: o }]) => {
    const [need, most = need] = [].concat(typeof required === "function" ? required(r) : required);
    const status =
      s.count >= most
        ? "pass"
        : s.count + s.unmeasuredStairs >= need || o.count + o.unmeasuredStairs >= need
          ? "cannot tell"
          : "fail";
    let reason = null;
    if (status === "cannot tell") {
      const byFloor = sure !== R && !doorsUnsure; // no door is in doubt: only the finish guessed
      const doubt = sure === R ? "door width estimated" : doorsUnsure ? "door width estimated or floor finish not drawn" : "floor finish not drawn";
      const behind = byFloor ? "over a floor finish not drawn (cannot tell)" : "behind estimated door", ifSo = byFloor ? "the floor there is level" : "estimated doors pass";
      const byNeed = s.count >= need;
      const byStair = !byNeed && s.count + s.unmeasuredStairs >= need;
      const byDoorOnly = !byNeed && !byStair && o.count >= need;
      reason = byNeed
        ? "how many ways out it needs is not certain"
        : byStair
          ? "stair width not measured"
          : byDoorOnly
            ? doubt
            : `${doubt} and stair width not measured`;
      issues.push({
        kind: byNeed
          ? "One accessible way out, and two may be needed (cannot tell)"
          : byStair
            ? "Stair width not measured"
            : byDoorOnly
              ? `Accessible way out ${behind}`
              : `Accessible way out ${behind} and unmeasured stair`,
        severity: "medium",
        room: r,
        name: name(r),
        measured: byNeed
          ? "the code check cannot tell whether this part of the storey needs one exit or two"
          : byStair
            ? "stair width not measured"
            : byDoorOnly
              ? `${s.count} confirmed, ${o.count} if ${ifSo}`
              : `${s.count} confirmed, ${o.count} plus ${o.unmeasuredStairs} unmeasured stair${o.unmeasuredStairs === 1 ? "" : "s"} if ${ifSo}`,
        required: byStair ? `${REFUGE_STAIR_WIDTH.toFixed(3)} m` : `${byNeed ? most : need} accessible way${(byNeed ? most : need) === 1 ? "" : "s"} out`,
      });
    }
    return {
      room: r,
      name: name(r),
      exits: s.exits,
      refuges: s.refuges,
      narrowStairs: s.narrowStairs,
      unmeasuredStairs: s.unmeasuredStairs,
      lifts: s.lifts,
      count: s.count,
      required: most,
      status,
      reason,
      ok: status === "pass",
    };
  });
  // The codes ask it of one leaf (IBC 1010.1.1, ADA 404.2.2), and that is the
  // result above. Many double doors on a corridor stand open, though, so where
  // one leaf is too narrow or too close to call, what both would give is counted too.
  const pairs = entrances.length > 0 && doors.some((d, i) => doorStatus[i] !== "pass" && d.pairWidth > (widths[i].width ?? 0));
  const open = pairs
    ? auditStorey(R, {
        profile: P,
        rooms,
        entrances,
        ways,
        lifts,
        required,
        actRounds: 0,
        doors: doors.map((d) => (d.pairWidth > 0 ? { ...d, width: d.pairWidth, frameWidth: d.pairFrame ?? d.pairWidth, pairWidth: null } : d)),
      })
    : null;
  const bothLeaves = open ? { byChair: open.rooms.byChair, cannotTell: open.rooms.cannotTell, waysOk: open.egress.filter((e) => e.ok).length } : null;
  // Whether a wheelchair gets to each lift of this storey.
  const liftStates = [...ways.filter((wy) => wy.kind === "lift"), ...lifts].map((wy) => {
    const own = worstOf([wy.unsure ? "cannot tell" : "pass", ...viaOf(wy).map((i) => doorStatus[i])]);
    const near = (m, field, ok) => cellsNear(R, wy.x, wy.y, 0.75, m).cells.some((k) => Number.isFinite(field.dist[k]) && ok(leafOnRoute(k, field), k));
    let state = "fail";
    if (near(mask, chair, (i, k) => i < 0 || surely().cell(i, k))) state = own;
    else if (near(optMask, chairOpt, (i, k) => !widths[i]?.confirmedNarrow || perhaps().cell(i, k))) state = worstOf([own, "cannot tell"]);
    return { shaft: wy.shaft, state };
  });
  const unreachableCount = [...onFoot].filter((r) => !byChair.has(r) && !cannotTell.has(r)).length;
  return {
    profile: P,
    rooms: {
      total: new Set([...onFoot, ...byChair]).size,
      onFoot: onFoot.size,
      byChair: byChair.size,
      cannotTell: cannotTell.size,
      cannotTellReasons: [...cannotTellReasons],
      unreachable: unreachableCount,
      turnable: turnable.size,
    },
    bothLeaves,
    lifts: liftStates,
    reached: { chair: byChair, cannotTell, foot: onFoot },
    issues,
    act,
    egress,
    doors: widths,
    fields: { chair, chairOpt, foot },
    turn,
    mask,
  };
}

/**
 * Each stair's clear width on this storey's grid: twice the largest
 * clearance inside its footprint (the walls and handrails cut over it),
 * against REFUGE_STAIR_WIDTH. Returns [{x, y, width}] for the stair pieces.
 */
export function stairWidths(R) {
  const N = R.w * R.h;
  const inside = new Uint8Array(N);
  for (let k = 0; k < N; k += 1) inside[k] = R.stair[k] && Number.isFinite(R.height[k]) ? 1 : 0;
  const sq = edt(inside, R.w, R.h);
  const { label, count } = components({ ...R, height: new Float32Array(N) }, inside);
  const out = Array.from({ length: count }, () => ({ best: 0, at: -1, cells: 0 }));
  for (let k = 0; k < N; k += 1) {
    if (label[k] < 0) continue;
    const s = out[label[k]];
    s.cells += 1;
    const c = Math.sqrt(sq[k]) * R.cell - R.cell / 2;
    if (c > s.best) {
      s.best = c;
      s.at = k;
    }
  }
  return out
    .filter((s) => s.cells * R.cell * R.cell >= 1 && s.at >= 0)
    .map((s) => ({ x: R.a0 + ((s.at % R.w) + 0.5) * R.cell, y: R.b0 + (Math.floor(s.at / R.w) + 0.5) * R.cell, width: 2 * s.best + R.cell / 2 }));
}
