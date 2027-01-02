/**
 * The navigation graph as one lattice for the whole building.
 *
 * Replaces per-triangle sampling plus k-nearest linking, which produced the
 * "diagonals": IFC slabs are tessellated into arbitrary thin triangles, each
 * got its own sheared sample pattern, and linking every point to its 12
 * nearest neighbours turned that irregularity into edges at every angle (54-57%
 * of edges on the Duplex and the buildingSMART sample scene; see
 * wiki/roadmap/browser-core-2026-10-27.md).
 *
 * Here every walkable triangle is sampled at the same lattice positions, a
 * lattice aligned to the building's dominant wall direction, and nodes link to
 * lattice neighbours only: the 4 axis neighbours, plus the 4 diagonals unless
 * `rectilinear`, never cutting a corner. Pure functions on typed arrays, so the
 * worker and node's test runner can both import it.
 */

import { CORE_ESCALATOR, CORE_LIFT, CORE_NAMES, CORE_STAIR, coreStacks, levelsOf, walkingLine } from "./cores.js";
import { doorRooms } from "./exitEvidence.js";
import { LOST_FLOOR_M2, farPaving, joinedFloor, lostFloor } from "./lostFloor.js";
import { distanceToTread, passingTreads, stairLinks, stairPatches } from "./stairs.js";
import { floorUnderStairs } from "./underStairs.js";
import {
  DEFAULT_MIN_HEADROOM,
  DEFAULT_STOREY_STEP,
  SurfaceHeightGrid,
  classifyWalkableElement,
  walkableStoreyElevations,
} from "./walkableFilter.js";

export const KIND_FLOOR = 0;
export const KIND_STAIR = 1;
export const KIND_DOOR = 2;
// A lift stop: a node on the core's centre line at each floor it serves
// (cores.js). Assumed stair lines are KIND_STAIR; escalators are KIND_ESCALATOR
// (walkable when useLifts is on, never counted as an exit stair).
export const KIND_LIFT = 3;
export const KIND_ESCALATOR = 4;

const AXIS = { x: 0, y: 1, z: 2 };
const KEY_OFFSET = 1 << 20;
const key = (i, j) => (i + KEY_OFFSET) * 2 ** 21 + (j + KEY_OFFSET);

export function axisIndex(upAxis) {
  return AXIS[upAxis] ?? 2;
}

export function horizontalAxes(upAxis) {
  const up = axisIndex(upAxis);
  return [0, 1, 2].filter((i) => i !== up);
}

// ----------------------------------------------------------------- walls

/**
 * Each wall mesh as a plan centreline, thickness and vertical extent.
 *
 * The direction is the principal axis of the mesh's plan vertices, not its
 * bounding box: on a building turned off the world axes the box's long side is
 * not the wall, and the old box-based line was simply wrong.
 */
export function wallSegments(meshes, upAxis) {
  const up = axisIndex(upAxis);
  const [h0, h1] = horizontalAxes(upAxis);
  const out = [];
  for (const mesh of meshes) {
    const p = mesh.positions;
    if (!p || p.length < 9) continue;
    const n = Math.floor(p.length / 3);
    let mx = 0, my = 0, lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i += 1) {
      mx += p[i * 3 + h0];
      my += p[i * 3 + h1];
      const u = p[i * 3 + up];
      if (u < lo) lo = u;
      if (u > hi) hi = u;
    }
    mx /= n;
    my /= n;
    let sxx = 0, sxy = 0, syy = 0;
    for (let i = 0; i < n; i += 1) {
      const dx = p[i * 3 + h0] - mx;
      const dy = p[i * 3 + h1] - my;
      sxx += dx * dx;
      sxy += dx * dy;
      syy += dy * dy;
    }
    const angle = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    const ux = Math.cos(angle), uy = Math.sin(angle);
    let a = Infinity, b = -Infinity, c = Infinity, d = -Infinity;
    for (let i = 0; i < n; i += 1) {
      const dx = p[i * 3 + h0] - mx;
      const dy = p[i * 3 + h1] - my;
      const along = dx * ux + dy * uy;
      const across = -dx * uy + dy * ux;
      if (along < a) a = along;
      if (along > b) b = along;
      if (across < c) c = across;
      if (across > d) d = across;
    }
    out.push({
      segment: [
        [mx + ux * a, my + uy * a],
        [mx + ux * b, my + uy * b],
      ],
      thickness: d - c,
      up_min: lo,
      up_max: hi,
    });
  }
  return out;
}

/**
 * The building's grid direction in radians, in [-pi/4, pi/4): the
 * length-weighted mean of wall directions modulo 90 degrees, taken on the
 * circle of 4 * angle so 0 and 90 degrees agree. 0 when there are no walls.
 */
export function dominantAngle(walls) {
  let s = 0, c = 0;
  for (const w of walls) {
    const [[x0, y0], [x1, y1]] = w.segment;
    const len = Math.hypot(x1 - x0, y1 - y0);
    if (len < 0.3) continue;
    const a = Math.atan2(y1 - y0, x1 - x0);
    s += len * Math.sin(4 * a);
    c += len * Math.cos(4 * a);
  }
  if (Math.hypot(s, c) < 1e-9) return 0;
  return Math.atan2(s, c) / 4;
}

// --------------------------------------------------------------- sampling

/**
 * Sample walkable triangles at lattice positions (i * spacing, j * spacing)
 * in the frame turned by `angle`. Returns parallel arrays of i, j, height.
 */
function sampleTriangles(meshes, opts, out, requireUpward) {
  // `scale` maps this group's lattice indices onto the shared half-step index:
  // floors sample every s and use 2i, stairs sample every s/2 and use i.
  const { up, h0, h1, spacing, cos, sin, minUp, excludeAbove, kind, scale = 1, bottomOnly = false, paving = null } = opts;
  const eps = 1e-7;
  let added = 0;
  for (const mesh of meshes) {
    const { positions: p, indices: ix } = mesh;
    if (!p || !ix || ix.length < 3) continue;
    // Rooms (IfcSpace): their floor is the volume's bottom, whichever way the
    // exporter wound it, so take the horizontal faces at the mesh's lowest
    // height and ignore the normal's sign. Trusting "faces pointing down"
    // would pick each room's ceiling on a model wound inside out.
    let bottom = -Infinity;
    if (bottomOnly) {
      bottom = Infinity;
      for (let o = up; o < p.length; o += 3) if (p[o] < bottom) bottom = p[o];
    }
    for (let t = 0; t + 2 < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      if (c + 2 >= p.length || a + 2 >= p.length || b + 2 >= p.length) continue;
      const ah = p[a + up], bh = p[b + up], ch = p[c + up];
      if (excludeAbove !== null && ah >= excludeAbove && bh >= excludeAbove && ch >= excludeAbove) {
        continue;
      }
      // Upward normal, in world axes.
      const e1 = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]];
      const e2 = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
      const nrm = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
      ];
      const mag = Math.hypot(nrm[0], nrm[1], nrm[2]);
      if (mag < 1e-9) continue;
      const nUp = nrm[up] / mag;
      if (bottomOnly) {
        if (Math.abs(nUp) < minUp || Math.max(ah, bh, ch) > bottom + 0.05) continue;
      } else if ((requireUpward ? nUp : Math.abs(nUp)) < minUp) {
        continue;
      }

      // Plan coordinates in the lattice frame.
      const pu = (o) => (p[o + h0] * cos + p[o + h1] * sin) / spacing;
      const pv = (o) => (-p[o + h0] * sin + p[o + h1] * cos) / spacing;
      const au = pu(a), av = pv(a), bu = pu(b), bv = pv(b), cu = pu(c), cv = pv(c);
      const det = (bv - cv) * (au - cu) + (cu - bu) * (av - cv);
      if (Math.abs(det) < 1e-12) continue;
      let i0 = Math.ceil(Math.min(au, bu, cu) - eps);
      let i1 = Math.floor(Math.max(au, bu, cu) + eps);
      let j0 = Math.ceil(Math.min(av, bv, cv) - eps);
      let j1 = Math.floor(Math.max(av, bv, cv) + eps);
      if (paving?.meshes.has(mesh)) {
        // Only as far as the building reaches (lostFloor.js farPaving).
        const [x0, y0, x1, y1] = paving.box;
        const us = [], vs = [];
        for (const x of [x0, x1]) for (const y of [y0, y1]) {
          us.push((x * cos + y * sin) / spacing);
          vs.push((-x * sin + y * cos) / spacing);
        }
        i0 = Math.max(i0, Math.ceil(Math.min(...us)));
        i1 = Math.min(i1, Math.floor(Math.max(...us)));
        j0 = Math.max(j0, Math.ceil(Math.min(...vs)));
        j1 = Math.min(j1, Math.floor(Math.max(...vs)));
      }
      for (let i = i0; i <= i1; i += 1) {
        for (let j = j0; j <= j1; j += 1) {
          const w0 = ((bv - cv) * (i - cu) + (cu - bu) * (j - cv)) / det;
          const w1 = ((cv - av) * (i - cu) + (au - cu) * (j - cv)) / det;
          const w2 = 1 - w0 - w1;
          if (w0 < -eps || w1 < -eps || w2 < -eps) continue;
          out.i.push(i * scale);
          out.j.push(j * scale);
          out.h.push(w0 * ah + w1 * bh + w2 * ch);
          out.kind.push(kind);
          if (out.exempt) out.exempt.push(opts.exempt || mesh.landing ? 1 : 0);
          if (out.landing) out.landing.push(opts.landing || mesh.landing ? 1 : 0);
          if (out.room) out.room.push(bottomOnly ? 1 : 0);
          added += 1;
        }
      }
    }
  }
  return added;
}

/** Sample a group; if insisting on upward normals finds nothing, the model's
 *  winding cannot be trusted, so accept either orientation. */
function sampleGroup(meshes, opts, out) {
  const mark = out.i.length;
  if (sampleTriangles(meshes, opts, out, true) > 0 || meshes.length === 0) return false;
  out.i.length = out.j.length = out.h.length = out.kind.length = mark;
  if (out.exempt) out.exempt.length = mark;
  if (out.landing) out.landing.length = mark;
  if (out.room) out.room.length = mark;
  return sampleTriangles(meshes, opts, out, false) > 0;
}

/**
 * Collapse each lattice column to its walking surfaces: sort by height, split
 * where the gap exceeds `gap`, keep the top of each cluster. A slab's top and
 * underside, or a ceiling under the floor above, merge into one surface; two
 * storeys stay two.
 *
 * `slab`, if given, receives for each kept sample the height of the highest
 * slab in its cluster (NaN: a room floor alone), and `inRoom` whether a room's
 * floor is in it.
 */
function collapse(samples, gap, slab = null, inRoom = null) {
  const columns = new Map();
  for (let n = 0; n < samples.i.length; n += 1) {
    const k = key(samples.i[n], samples.j[n]);
    let list = columns.get(k);
    if (!list) columns.set(k, (list = []));
    list.push(n);
  }
  const nodes = [];
  for (const list of columns.values()) {
    list.sort((x, y) => samples.h[x] - samples.h[y]);
    let top = list[0], under = NaN, room = 0;
    const keep = () => {
      nodes.push(top);
      if (slab) slab.set(top, under);
      if (inRoom && room) inRoom.add(top);
    };
    for (let m = 0; m < list.length; m += 1) {
      if (m && samples.h[list[m]] - samples.h[top] > gap) {
        keep();
        under = NaN;
        room = 0;
      }
      top = list[m];
      if (samples.room[top]) room = 1;
      else under = samples.h[top];
    }
    keep();
  }
  return nodes;
}

/**
 * One floor level where the model gives two. A slab is often drawn bare while
 * the rooms on it (IfcSpace) start at the finished floor, a screed higher: 22 cm
 * on the Vienna model. A grid point inside a room then stands on the finish
 * and one in a doorway, or at a balcony's edge where the space outline stops
 * short, on the bare slab, so the grid dips at every door.
 *
 * The finish carries on over the same slab: a point in no room takes the
 * height above the slab of the nearest point that is in one, walking the grid
 * over that slab and through no wall. A level the model does state is never
 * changed (a terrace room drawn at slab level keeps its step), nor a slab with
 * no room on it, a ramp or a stair landing. Changes samples.h; returns how
 * many points moved.
 */
function carryFinish(kept, samples, slab, inRoom, { maxFinish, crosses }) {
  const sameSlab = 0.03;
  const at = new Map();
  for (const n of kept) {
    const k = key(samples.i[n], samples.j[n]);
    let list = at.get(k);
    if (!list) at.set(k, (list = []));
    list.push(n);
  }
  const finish = new Map();
  const queue = [];
  for (const n of kept) {
    if (samples.exempt[n] || !inRoom.has(n) || Number.isNaN(slab.get(n))) continue;
    const f = samples.h[n] - slab.get(n);
    if (f > maxFinish) continue;
    finish.set(n, f);
    queue.push(n);
  }
  let moved = 0;
  for (let q = 0; q < queue.length; q += 1) {
    const a = queue[q], f = finish.get(a), base = slab.get(a);
    for (const [di, dj] of [[2, 0], [-2, 0], [0, 2], [0, -2]]) {
      for (const b of at.get(key(samples.i[a] + di, samples.j[a] + dj)) || []) {
        if (finish.has(b) || inRoom.has(b) || samples.exempt[b] || !(Math.abs(slab.get(b) - base) <= sameSlab)) continue;
        if (crosses(a, b, samples.h[a])) continue;
        finish.set(b, f);
        queue.push(b);
        if (f > 1e-3) {
          samples.h[b] = slab.get(b) + f;
          moved += 1;
        }
      }
    }
  }
  return moved;
}

// ------------------------------------------------------------- obstacles

/**
 * Plan outline of a group of meshes cut by the horizontal plane at `height`:
 * every triangle that straddles the plane contributes one segment. A
 * watertight wall gives closed loops; a door void gives a gap, whether or not
 * the exporter put an IfcDoor in it.
 *
 * `ranges` (from heightRanges) lets a cut skip the triangles the plane misses
 * without reading their vertices: a model with many floor heights is cut many
 * times, and each cut used to visit every triangle (5 of 8 s on a 70 MB model).
 *
 * `owners`, if given, receives for each segment the index in `meshes` of the
 * mesh it was cut from (SegmentIndex.inside).
 */
export function sectionAt(meshes, height, up, h0, h1, ranges = null, owners = null) {
  const segs = [];
  let k = 0;
  for (let m = 0; m < meshes.length; m += 1) {
    const { positions: p, indices: ix } = meshes[m];
    if (!p || !ix) continue;
    for (let t = 0; t + 2 < ix.length; t += 3, k += 1) {
      if (ranges && (ranges.lo[k] > height || ranges.hi[k] <= height)) continue;
      const va = ix[t] * 3, vb = ix[t + 1] * 3, vc = ix[t + 2] * 3;
      const aa = p[va + up] > height, ab = p[vb + up] > height, ac = p[vc + up] > height;
      const n = aa + ab + ac;
      if (n === 0 || n === 3) continue;
      // The lone vertex on one side, and the two edges leaving it, in the
      // vertex order of the triangle.
      let a, b, c;
      if (n === 1 ? aa : !aa) [a, b, c] = [va, vb, vc];
      else if (n === 1 ? ab : !ab) [a, b, c] = [vb, vc, va];
      else [a, b, c] = [vc, va, vb];
      const s = (height - p[a + up]) / (p[b + up] - p[a + up]);
      const r = (height - p[a + up]) / (p[c + up] - p[a + up]);
      if (owners) owners.push(m);
      segs.push(
        p[a + h0] + s * (p[b + h0] - p[a + h0]),
        p[a + h1] + s * (p[b + h1] - p[a + h1]),
        p[a + h0] + r * (p[c + h0] - p[a + h0]),
        p[a + h1] + r * (p[c + h1] - p[a + h1]),
      );
    }
  }
  return Float64Array.from(segs);
}

/** Each triangle's lowest and highest vertex along `up`, in sectionAt's order. */
function heightRanges(meshes, up) {
  let count = 0;
  for (const { positions: p, indices: ix } of meshes) if (p && ix) count += Math.max(0, Math.floor(ix.length / 3));
  const lo = new Float64Array(count), hi = new Float64Array(count);
  let k = 0;
  for (const { positions: p, indices: ix } of meshes) {
    if (!p || !ix) continue;
    for (let t = 0; t + 2 < ix.length; t += 3, k += 1) {
      const a = p[ix[t] * 3 + up], b = p[ix[t + 1] * 3 + up], c = p[ix[t + 2] * 3 + up];
      lo[k] = Math.min(a, b, c);
      hi[k] = Math.max(a, b, c);
    }
  }
  return { lo, hi };
}

/** Up to this many cells (500 m x 500 m) the index lies in one flat grid; a wall drawn far from the building goes over it. */
const FLAT_CELLS = 250000;
/** A slanting segment whose box holds more cells than this (a wall drawn kilometres long) is put only in those it passes. */
const LONG_BOX = 10000;

/**
 * A uniform grid over plan segments, for edge and point queries. `owners`
 * numbers the element each segment belongs to, from 0; without it all segments
 * count as one element's.
 *
 * A build asks it hundreds of thousands of questions, so the segments of all
 * cells lie in one list (`list`, cell k from start[k] to start[k + 1]) and the
 * questions are plain loops that stop at the first answer.
 */
export class SegmentIndex {
  constructor(segs, cell = 1.0, owners = null) {
    this.segs = segs;
    this.owners = owners;
    this.odd = new Uint8Array(owners ? owners.reduce((m, o) => Math.max(m, o + 1), 0) : 1);
    this.cell = cell;
    const n = Math.floor(segs.length / 4);
    this.stamp = new Int32Array(n);
    this.tick = 0;
    // Each segment's first and last cell in both directions.
    const box = new Int32Array(n * 4);
    let i0 = Infinity, i1 = -Infinity, j0 = Infinity, j1 = -Infinity;
    for (let s = 0; s < n; s += 1) {
      const o = s * 4, x0 = segs[o], y0 = segs[o + 1], x1 = segs[o + 2], y1 = segs[o + 3];
      if (!Number.isFinite(x0 + y0 + x1 + y1)) {
        box[o] = 1; // in no cell
        continue;
      }
      box[o] = Math.floor(Math.min(x0, x1) / cell);
      box[o + 1] = Math.floor(Math.max(x0, x1) / cell);
      box[o + 2] = Math.floor(Math.min(y0, y1) / cell);
      box[o + 3] = Math.floor(Math.max(y0, y1) / cell);
      i0 = Math.min(i0, box[o]);
      i1 = Math.max(i1, box[o + 1]);
      j0 = Math.min(j0, box[o + 2]);
      j1 = Math.max(j1, box[o + 3]);
    }
    if (i1 < i0) {
      i0 = j0 = 0;
      i1 = j1 = -1;
    }
    this.i0 = i0;
    this.i1 = i1;
    this.j0 = j0;
    this.j1 = j1;
    this.wide = i1 - i0 + 1;
    const flat = this.wide * (j1 - j0 + 1);
    // Cell numbers of the filled cells alone, where the flat grid would be too large.
    this.sparse = flat > FLAT_CELLS ? new Map() : null;
    const each = (fn) => {
      for (let s = 0; s < n; s += 1) {
        const o = s * 4;
        if ((box[o + 1] - box[o]) * (box[o + 3] - box[o + 2]) <= LONG_BOX) {
          for (let i = box[o]; i <= box[o + 1]; i += 1) for (let j = box[o + 2]; j <= box[o + 3]; j += 1) fn(i, j, s);
          continue;
        }
        // One cell more to each side, for rounding.
        const slope = (segs[o + 3] - segs[o + 1]) / (segs[o + 2] - segs[o]);
        for (let i = box[o]; i <= box[o + 1]; i += 1) {
          const ya = segs[o + 1] + (i * cell - segs[o]) * slope, yb = ya + cell * slope;
          const to = Math.min(box[o + 3], Math.floor(Math.max(ya, yb) / cell) + 1);
          for (let j = Math.max(box[o + 2], Math.floor(Math.min(ya, yb) / cell) - 1); j <= to; j += 1) fn(i, j, s);
        }
      }
    };
    if (this.sparse) {
      each((i, j) => {
        const k = key(i, j);
        if (!this.sparse.has(k)) this.sparse.set(k, this.sparse.size);
      });
    }
    const start = new Int32Array((this.sparse ? this.sparse.size : flat) + 1);
    each((i, j) => {
      start[this.at(i, j) + 1] += 1;
    });
    for (let k = 1; k < start.length; k += 1) start[k] += start[k - 1];
    const next = start.slice(), list = new Int32Array(start[start.length - 1]);
    each((i, j, s) => {
      list[next[this.at(i, j)]++] = s;
    });
    this.start = start;
    this.list = list;
    // The filled cells of each row, west to east: a ray visits these, not every empty metre on the way to a far wall.
    this.rows = null;
    if (this.sparse) {
      this.rows = new Map();
      for (const k of this.sparse.keys()) {
        const i = Math.floor(k / 2 ** 21) - KEY_OFFSET, j = (k % 2 ** 21) - KEY_OFFSET;
        const row = this.rows.get(j);
        if (row) row.push(i);
        else this.rows.set(j, [i]);
      }
      for (const row of this.rows.values()) row.sort((a, b) => a - b);
    }
  }

  /** The number of cell (i, j), which lies within the index's bounds; -1 for an empty one of a sparse index. */
  at(i, j) {
    if (this.sparse) return this.sparse.get(key(i, j)) ?? -1;
    return (j - this.j0) * this.wide + i - this.i0;
  }

  /** Each segment near the box, once. */
  near(x0, y0, x1, y1, fn) {
    const { cell: c, start, list, stamp } = this;
    const tick = (this.tick += 1);
    const iEnd = Math.min(this.i1, Math.floor(x1 / c)), jFrom = Math.max(this.j0, Math.floor(y0 / c)), jEnd = Math.min(this.j1, Math.floor(y1 / c));
    for (let i = Math.max(this.i0, Math.floor(x0 / c)); i <= iEnd; i += 1) {
      for (let j = jFrom; j <= jEnd; j += 1) {
        const k = this.at(i, j);
        if (k < 0) continue;
        for (let q = start[k]; q < start[k + 1]; q += 1) {
          const s = list[q];
          if (stamp[s] === tick) continue;
          stamp[s] = tick;
          fn(s);
        }
      }
    }
  }

  /** Whether the segment a-b properly crosses any outline segment; only those of elements numbered under `elements`, if given. */
  crosses(ax, ay, bx, by, elements = Infinity) {
    const { cell: c, start, list, segs: g, owners } = this;
    const iEnd = Math.min(this.i1, Math.floor(Math.max(ax, bx) / c)), jFrom = Math.max(this.j0, Math.floor(Math.min(ay, by) / c)), jEnd = Math.min(this.j1, Math.floor(Math.max(ay, by) / c));
    for (let i = Math.max(this.i0, Math.floor(Math.min(ax, bx) / c)); i <= iEnd; i += 1) {
      for (let j = jFrom; j <= jEnd; j += 1) {
        const k = this.at(i, j);
        if (k < 0) continue;
        for (let q = start[k]; q < start[k + 1]; q += 1) {
          const s = list[q], o = s * 4;
          if ((!owners || owners[s] < elements) && segmentsCross(ax, ay, bx, by, g[o], g[o + 1], g[o + 2], g[o + 3])) return true;
        }
      }
    }
    return false;
  }

  /** Fraction along a-b of the first outline crossing, or Infinity. */
  firstHit(ax, ay, bx, by) {
    let best = Infinity;
    const g = this.segs;
    const rx = bx - ax, ry = by - ay;
    this.near(Math.min(ax, bx), Math.min(ay, by), Math.max(ax, bx), Math.max(ay, by), (s) => {
      const cx = g[s * 4], cy = g[s * 4 + 1];
      const sx = g[s * 4 + 2] - cx, sy = g[s * 4 + 3] - cy;
      const den = rx * sy - ry * sx;
      if (Math.abs(den) < 1e-12) return;
      const t = ((cx - ax) * sy - (cy - ay) * sx) / den;
      const u = ((cx - ax) * ry - (cy - ay) * rx) / den;
      if (t > 1e-9 && t <= 1 && u >= -1e-9 && u <= 1 + 1e-9 && t < best) best = t;
    });
    return best;
  }

  /** Whether any outline segment lies within `reach` of (x, y). */
  close(x, y, reach) {
    const { cell: c, start, list, segs: g } = this;
    const iEnd = Math.min(this.i1, Math.floor((x + reach) / c)), jFrom = Math.max(this.j0, Math.floor((y - reach) / c)), jEnd = Math.min(this.j1, Math.floor((y + reach) / c));
    for (let i = Math.max(this.i0, Math.floor((x - reach) / c)); i <= iEnd; i += 1) {
      for (let j = jFrom; j <= jEnd; j += 1) {
        const k = this.at(i, j);
        if (k < 0) continue;
        for (let q = start[k]; q < start[k + 1]; q += 1) {
          const o = list[q] * 4;
          if (withinReach(x, y, g[o], g[o + 1], g[o + 2], g[o + 3], reach)) return true;
        }
      }
    }
    return false;
  }

  /** The elements whose outline the ray from (x, y) to the east or west crosses an odd number of times. */
  oddTo(x, y, east) {
    const { cell: c, start, list, stamp, segs: g, owners, odd } = this;
    const j = Math.floor(y / c);
    if (j < this.j0 || j > this.j1) return NONE;
    const tick = (this.tick += 1);
    const met = [];
    const visit = (k) => {
      for (let q = start[k]; q < start[k + 1]; q += 1) {
        const s = list[q], o = s * 4;
        const y0 = g[o + 1], y1 = g[o + 3];
        if (y0 > y === y1 > y || stamp[s] === tick) continue;
        stamp[s] = tick;
        const x0 = g[o], x1 = g[o + 2];
        if (x0 + ((y - y0) * (x1 - x0)) / (y1 - y0) > x !== east) continue;
        const e = owners ? owners[s] : 0;
        met.push(e);
        odd[e] ^= 1;
      }
    };
    const i = Math.floor(x / c);
    if (this.rows) {
      for (const w of this.rows.get(j) || NONE) if (east ? w >= i : w <= i) visit(this.at(w, j));
    } else {
      const from = this.at(Math.max(this.i0, east ? i : this.i0), j), to = this.at(Math.min(this.i1, east ? this.i1 : i), j);
      for (let k = from; k <= to; k += 1) visit(k);
    }
    if (!met.length) return NONE;
    const out = [];
    for (const e of met) {
      if (odd[e]) out.push(e);
      odd[e] = 0;
    }
    return out;
  }

  /**
   * Whether (x, y) is inside a closed outline: one element's outline crossed
   * an odd number of times on the ray along +x and on the ray along -x. Only
   * trusted within `reach` of an outline segment.
   *
   * Each element is counted by itself, and both ways: counted together, one
   * window drawn as an open surface turned every place west of it in the same
   * rows odd, and floor beside any wall there was dropped, up to 12 m away on
   * the Vienna model. An open outline is crossed oddly on one side only, and
   * two walls that overlap are still solid where they do.
   */
  inside(x, y, reach = 0.6) {
    if (!this.close(x, y, reach)) return false;
    // Elements crossed oddly to one side: few, and mostly none, so the far
    // ray is rarely needed.
    const east = this.oddTo(x, y, true);
    if (!east.length) return false;
    const west = this.oddTo(x, y, false);
    return west.some((e) => east.includes(e));
  }
}
const NONE = Object.freeze([]);

/** A door's frame and lining each side (m): a grid point this near its edge is not in the opening. */
const JAMB = 0.1;

// ---------------------------------------------------------------- linking

/**
 * Whether segments ab and cd cross at a point strictly inside both. Exactly
 * that, in exact arithmetic (formal/fireegress Segments.lean, crossTest_iff):
 * touching at an endpoint, a T-junction and collinear overlap all return
 * false. Signs are compared rather than multiplied, so tiny or huge
 * determinants cannot underflow or overflow the product.
 */
function segmentsCross(ax, ay, bx, by, cx, cy, dx, dy) {
  const d1 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx);
  const d2 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx);
  if (!((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0))) return false;
  const d3 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
  const d4 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax);
  return (d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0);
}

/** Whether (px, py) lies within `reach` of the segment. The root is taken only where squaring could round the other way. */
function withinReach(px, py, x0, y0, x1, y1, reach) {
  const vx = x1 - x0, vy = y1 - y0;
  const len2 = vx * vx + vy * vy;
  const t = len2 > 0 ? Math.max(0, Math.min(1, ((px - x0) * vx + (py - y0) * vy) / len2)) : 0;
  const dx = px - (x0 + t * vx), dy = py - (y0 + t * vy);
  const d2 = dx * dx + dy * dy, r2 = reach * reach;
  if (Math.abs(d2 - r2) > 1e-9 * r2) return d2 < r2;
  return Math.hypot(dx, dy) <= reach;
}

/**
 * Build the lattice navigation graph.
 *
 * @returns {{points: Float32Array, edges: Uint32Array, kinds: Uint8Array, widths: Float32Array,
 *            blocked: Uint8Array, walls: object[], angle: number, spacing: number,
 *            stats: object}}
 */
export function buildLatticeGraph({
  floors = [],
  stairs = [],
  doors = [],
  walls = [],
  spaces = [],
  obstacles = [],
  // Vertical cores (cores.js): items {itemId, kind, name, source, parts},
  // with their meshes found among stairs, spaces and coreMeshes. Lifts and
  // escalators are linked only when useLifts; a fire evacuation does not use
  // them unless they are evacuation lifts.
  cores = [],
  coreMeshes = [],
  // True overhead roof shells (IfcRoof, IfcSlab ROOF) and ceilings for J1
  // headroom and open-sky canopy checks; declared storeys in the geometry frame.
  roofMeshes = [],
  ceilings = [],
  storeys = [],
  storeyStep = DEFAULT_STOREY_STEP,
  minHeadroom = DEFAULT_MIN_HEADROOM,
  useLifts = false,
  sectionHeight = 0.75,
  hugWalls = true,
  // Wall-face nodes sit this far off the face, and are only added when the
  // grid line falls at least minHug short of the wall.
  wallInset = 0.02,
  minHug = 0.05,
  upAxis = "y",
  spacing = 0.5,
  agentHeight = 0.75,
  maxEdgeRise = 0.35,
  // The highest riser a staircase may have: treads link up to this plus a
  // margin, and a staircase's ends link to floors within it.
  stairRiser = 0.3,
  minFragment = 8,
  // Carry a room's floor finish over the bare slab in its doorways and at its
  // edges (carryFinish).
  levelFloor = true,
  columnGap = 0.9,
  rectilinear = false,
  maxPoints = 40000,
}) {
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  const up = axisIndex(upAxis);
  const [h0, h1] = horizontalAxes(upAxis);
  const wallList = wallSegments(walls, upAxis);
  const angle = dominantAngle(wallList);
  const cos = Math.cos(angle), sin = Math.sin(angle);

  // Obstacles are what is solid 0.75 m above the floor, cut from the actual
  // geometry (walls plus windows, railings, columns, curtain walls), as
  // TopologicPy's Navigation does. A wall reduced to one centreline closed
  // every opening without an IfcDoor and got L-shaped and curved walls wrong
  // (HouseZ: rooms that plainly connect stayed apart). Sections are cached per
  // 10 cm of floor height.
  const solid = [...walls, ...obstacles];
  // An element's number for each of its meshes (SegmentIndex.inside counts by element).
  const elements = new Map();
  const elementOf = solid.map((m) => {
    const id = m.itemId ?? m;
    if (!elements.has(id)) elements.set(id, elements.size);
    return elements.get(id);
  });
  const sections = new Map();
  let ranges = null;
  const sectionFor = (floorHeight) => {
    const k = Math.round((floorHeight + sectionHeight) * 10);
    let index = sections.get(k);
    if (!index) {
      ranges ||= heightRanges(solid, up);
      const from = [];
      const segs = sectionAt(solid, k / 10, up, h0, h1, ranges, from);
      sections.set(k, (index = new SegmentIndex(segs, 1.0, Int32Array.from(from, (m) => elementOf[m]))));
    }
    return index;
  };

  // Defensive J1 element filter: drop IfcRoof, roof slabs, roof/canopy-named
  // slabs and plates, non-flooring coverings and glazed curtain panels even
  // when passed directly to buildLatticeGraph.
  const walkableFloors = [];
  const headroomRoofs = [];
  const allRoofs = [];
  for (const m of roofMeshes || []) {
    allRoofs.push(m);
    if (m.trueRoof !== false) headroomRoofs.push(m);
  }
  const extraCeilings = [...(ceilings || [])];
  for (const m of floors || []) {
    const cls = classifyWalkableElement(m);
    if (cls.walkable) {
      walkableFloors.push(cls.landing && !m.landing ? { ...m, landing: true } : m);
    } else if (cls.bucket === "roof") {
      allRoofs.push(m);
      if (cls.trueRoof) headroomRoofs.push(m);
    } else if (cls.bucket === "ceiling") {
      extraCeilings.push(m);
    }
  }

  // Roof slabs are walkable geometry but not floors. Exclude surfaces within a
  // metre of the top of the whole model (walls included), and only when there
  // is floor at least 2 m lower. The old rule measured from the highest floor
  // alone, so a single-storey model lost its only floor and came out empty.
  const extent = (groups) => {
    let lo = Infinity, hi = -Infinity;
    for (const group of groups) {
      for (const mesh of group) {
        const p = mesh.positions;
        for (let i = up; p && i < p.length; i += 3) {
          if (p[i] < lo) lo = p[i];
          if (p[i] > hi) hi = p[i];
        }
      }
    }
    return [lo, hi];
  };
  const [floorLow] = extent([walkableFloors, stairs, spaces]);
  const [, modelTop] = extent([walkableFloors, stairs, walls, doors, allRoofs]);
  const excludeAbove =
    Number.isFinite(modelTop) && modelTop - floorLow >= 2.0 ? modelTop - 1.0 : null;

  const stairParts = stairPatches(stairs, { up, h0, h1 });
  const stacks = cores.length ? coreStacks(cores, [...stairs, ...spaces, ...coreMeshes], { up, h0, h1, cos, sin }) : [];

  // Coarsen until the lattice fits the point budget, but not for paving far
  // from the building.
  let s = Math.max(spacing, 0.05);
  const paving = farPaving({
    floors: walkableFloors,
    building: [...walls, ...obstacles, ...doors, ...stairs, ...spaces, ...coreMeshes],
    covers: [...allRoofs, ...extraCeilings],
    up,
    h0,
    h1,
    spacing: s,
    maxPoints,
  });
  let samples, kept, windingFallback, slabUnder, inRoom;
  for (let attempt = 0; attempt < 6; attempt += 1) {
    samples = { i: [], j: [], h: [], kind: [], exempt: [], landing: [], room: [] };
    slabUnder = new Map();
    inRoom = new Set();
    const base = { up, h0, h1, spacing: s, cos, sin, excludeAbove };
    // Stair treads are not sampled here: each staircase becomes its walking
    // line below (stairs.js). A ramp's sloping surface is sampled as floor.
    // Room floors (IfcSpace bottoms) as well as slabs: some architectural
    // models have no floor slabs at all (Office A has 5 m2 of slab and floors
    // only as spaces), and a space's footprint is the floor inside the walls.
    // Where both exist the column collapse keeps the walking surface.
    sampleTriangles(spaces, { ...base, scale: 2, minUp: Math.cos((10 * Math.PI) / 180), kind: KIND_FLOOR, bottomOnly: true }, samples, false);
    windingFallback = sampleGroup(walkableFloors, { ...base, paving, scale: 2, minUp: Math.cos((10 * Math.PI) / 180), kind: KIND_FLOOR }, samples);
    if (stairParts.ramp.indices.length) {
      sampleGroup([stairParts.ramp], { ...base, scale: 2, minUp: Math.cos((15 * Math.PI) / 180), kind: KIND_FLOOR, exempt: true }, samples);
    }
    if (stairParts.landing.indices.length) {
      sampleGroup([stairParts.landing], { ...base, scale: 2, minUp: Math.cos((10 * Math.PI) / 180), kind: KIND_FLOOR, exempt: true, landing: true }, samples);
    }
    kept = collapse(samples, columnGap, slabUnder, inRoom);
    if (kept.length <= maxPoints) break;
    s *= Math.sqrt(kept.length / maxPoints) * 1.05;
  }

  // Drop nodes standing inside solid wall (the slab runs under it). Door voids
  // have no material at section height, so doorways keep their nodes.
  const doorPoints = doorWaypoints(doors, upAxis);
  const accessHeights = [
    ...doorPoints.map((d) => d[2]),
    ...stairParts.patches.map((p) => p.h),
  ];
  const walkableElevs = walkableStoreyElevations(storeys, accessHeights);
  const maxRise = stairRiser + 0.06;
  // Two stairs either side of a party wall can come within a hand of each other.
  // The wall is looked for ankle high as well as at 0.75 m, which near the head
  // of a flight falls in the gap between two storeys' walls. Walls only: a
  // handrail or a stringer down the middle of a wide stair does not part it.
  const wallElements = new Set(walls.map((m) => m.itemId ?? m)).size;
  const walled = (a, b) => {
    const h = Math.min(a.h, b.h);
    return [0, 0.15 - sectionHeight].some((d) => sectionFor(h + d).crosses(a.x, a.y, b.x, b.y, wallElements));
  };
  const walk = stairLinks(stairParts.patches, { maxRise, walled });
  const roofGrid = headroomRoofs.length ? new SurfaceHeightGrid(headroomRoofs, { up, h0, h1 }) : null;
  const spaceGrid = spaces.length ? new SurfaceHeightGrid(spaces, { up, h0, h1 }) : null;
  // Indices count half steps (see sampleTriangles' `scale`).
  const hs = s / 2;
  const plan = (i, j) => [i * hs * cos - j * hs * sin, i * hs * sin + j * hs * cos];
  // The floor drawn on inside or low under a flight (underStairs.js).
  const underStair = floorUnderStairs(stairParts, { up, h0, h1 });
  const turned = new Set(); // by the storey rule alone
  kept = kept.filter((n) => {
    const [x, y] = plan(samples.i[n], samples.j[n]);
    const h = samples.h[n];
    if (sectionFor(h).inside(x, y)) return false;
    // Standing headroom under roof shells (drops sealed attic/eave crawlspaces
    // whose roof sits below minHeadroom, e.g. KIT Dachboden-1/2). Searched from
    // just above the feet: from below them, the roof slab under a terrace's own
    // paving was taken for its ceiling and the terrace lost its floor.
    if (roofGrid && !samples.exempt[n]) {
      const ry = roofGrid.minHeightAbove(x, y, h + 0.05);
      if (Number.isFinite(ry) && ry - h < minHeadroom) return false;
    }
    if (underStair?.take(x, y, h)) return false;
    // Storey-level check: when declared storeys are present, non-landing /
    // non-ramp floor nodes must sit within a step height of a walkable storey
    // or on a walkable IfcSpace floor.
    if (walkableElevs.length && !samples.exempt[n]) {
      const nearStorey = walkableElevs.some((e) => Math.abs(h - e) <= storeyStep);
      if (!nearStorey && !(spaceGrid && spaceGrid.containsSpaceFloor(x, y, h))) turned.add(n);
    }
    return true;
  });
  // Floor the storey rule turned away comes back where a door opens onto it, a
  // stair ends on it or it runs on from kept floor (lostFloor.js): half a
  // storey sunk 0.5 m, a mezzanine, two floors under one declared storey.
  const leftOut = []; // parts of floor not on the graph, for `lost` below
  if (turned.size) {
    const patches = joinedFloor({
      turned: [...turned],
      kept: kept.filter((n) => !turned.has(n)),
      i: samples.i,
      j: samples.j,
      h: samples.h,
      key,
      plan,
      half: hs,
      crosses: (x0, y0, x1, y1, h) => sectionFor(h).crosses(x0, y0, x1, y1),
      maxEdgeRise,
      doors: doorPoints,
      ends: stairParts.patches.filter((_, k) => !walk.lower[k].length || !walk.higher[k].length),
      endRise: maxRise,
    });
    for (const p of patches) {
      if (p.joined) for (const n of p.nodes) turned.delete(n);
      else leftOut.push({ at: p.nodes.map((n) => [...plan(samples.i[n], samples.j[n]), samples.h[n]]), area: p.nodes.length * s * s, why: "height" });
    }
    kept = kept.filter((n) => !turned.has(n));
  }

  const finishCarried = levelFloor
    ? carryFinish(kept, samples, slabUnder, inRoom, {
        maxFinish: maxEdgeRise,
        crosses: (a, b, h) => sectionFor(h).crosses(...plan(samples.i[a], samples.j[a]), ...plan(samples.i[b], samples.j[b])),
      })
    : 0;

  const count = kept.length;
  const patches = stairParts.patches;
  // Room for up to four wall-face nodes per lattice node, one per door and one
  // per stair tread or landing (see the steps below), and for each core a
  // walking line or a stop per storey over the model's whole height.
  const coreStep = Math.min(s, 0.5);
  const modelRise = Number.isFinite(modelTop - floorLow) ? Math.max(modelTop - floorLow, 0) : 0;
  const perCore = Math.ceil(((modelRise + 4) * 2.2) / coreStep) + 16 * Math.ceil(modelRise / 2 + 2);
  const capacity = count * 5 + doorPoints.length + patches.length + stacks.length * perCore;
  const points = new Float32Array(capacity * 3);
  const kinds = new Uint8Array(capacity);
  const heights = new Float64Array(capacity);
  // 1 on wall-face nodes added by hugWalls (zero floor area weight in codeCheck / performanceCheck).
  const wallFace = new Uint8Array(capacity);
  // 1 on stair-landing nodes (walkable for linking flights, excluded from storey floor area and phantom storeys).
  const landing = new Uint8Array(capacity);
  // A stair node's real width, m (0: none): a tread's long side, an assumed stair's flight.
  // The stair is one file of nodes whatever its width; the crowd's flow reads this (crowd.js passageFlow).
  const widths = new Float32Array(capacity);
  // 1 on the nodes of an assumed stair: the model shows no treads there that join its floors (codeCheck.js).
  const assumed = new Uint8Array(capacity);
  const cells = new Map();
  kept.forEach((n, idx) => {
    const [x, y] = plan(samples.i[n], samples.j[n]);
    points[idx * 3 + h0] = x;
    points[idx * 3 + h1] = y;
    points[idx * 3 + up] = samples.h[n] + agentHeight;
    heights[idx] = samples.h[n];
    kinds[idx] = samples.kind[n];
    landing[idx] = samples.landing[n];
    const k = key(samples.i[n], samples.j[n]);
    let list = cells.get(k);
    if (!list) cells.set(k, (list = []));
    list.push(idx);
  });
  const lattice = kept.map((n) => [samples.i[n], samples.j[n]]);

  // A floor link may span maxEdgeRise.
  const reach = (a, b) => Math.abs(heights[a] - heights[b]) <= maxEdgeRise + 1e-6;
  const best = (from, di, dj, want) => {
    const [i, j] = lattice[from];
    const list = cells.get(key(i + di, j + dj));
    if (!list) return -1;
    let pick = -1, gap = Infinity;
    for (const m of list) {
      if (want !== undefined && kinds[m] !== want) continue;
      const dh = Math.abs(heights[m] - heights[from]);
      if (dh < gap && reach(from, m)) {
        pick = m;
        gap = dh;
      }
    }
    return pick;
  };

  // Floor nodes sit on even half-step indices and link a full step apart. Each
  // unordered pair is visited once: every node looks the same four directions.
  const edges = [];
  // Each floor diagonal with its two axis detours (a -> c -> b), checked once
  // the walls are known (below).
  const diagonals = [];
  const fullSteps = rectilinear ? [[2, 0], [0, 2]] : [[2, 0], [0, 2], [2, 2], [2, -2]];
  for (let a = 0; a < count; a += 1) {
    for (const [di, dj] of fullSteps) {
      const b = best(a, di, dj, KIND_FLOOR);
      if (b < 0) continue;
      // No corner cutting: both axis neighbours must be walkable too.
      if (di !== 0 && dj !== 0) {
        const c1 = best(a, di, 0, KIND_FLOOR);
        const c2 = best(a, 0, dj, KIND_FLOOR);
        if (c1 < 0 || c2 < 0) continue;
        diagonals.push([edges.length / 2, a, c1, c2, b]);
      }
      edges.push(a, b);
    }
  }

  // Hug the walls. Where a grid line stops short of a wall - the next lattice
  // point is inside the wall, or the link to it crosses one - extend it to the
  // wall face with a node there, as TopologicPy's trimmed-cell recipe does
  // (Shell.Rectangle cut by the walls with Topology.Difference, so boundary
  // cells are trimmed and their lines reach the wall; ForNeha.ipynb). Linked
  // along the grid line only, never along the wall, matching that recipe's
  // use of interior edges.
  let total = count;
  let hugged = 0;
  if (hugWalls) {
    const axes = [[2, 0], [-2, 0], [0, 2], [0, -2]];
    for (let a = 0; a < count; a += 1) {
      if (kinds[a] !== KIND_FLOOR) continue;
      const [i, j] = lattice[a];
      const [ax, ay] = plan(i, j);
      const index = sectionFor(heights[a]);
      for (const [di, dj] of axes) {
        const b = best(a, di, dj, KIND_FLOOR);
        if (b >= 0) {
          const bx = points[b * 3 + h0], by = points[b * 3 + h1];
          if (!index.crosses(ax, ay, bx, by)) continue; // an open link: nothing to hug
        }
        const [tx, ty] = plan(i + di, j + dj);
        const t = index.firstHit(ax, ay, tx, ty);
        if (!Number.isFinite(t)) continue; // the floor ends here, not a wall
        const reach = t * s - wallInset;
        if (reach < minHug) continue;
        const ux = (tx - ax) / s, uy = (ty - ay) / s;
        const n = total++;
        points[n * 3 + h0] = ax + ux * reach;
        points[n * 3 + h1] = ay + uy * reach;
        points[n * 3 + up] = heights[a] + agentHeight;
        heights[n] = heights[a];
        kinds[n] = KIND_FLOOR;
        wallFace[n] = 1;
        landing[n] = landing[a];
        edges.push(a, n);
        hugged += 1;
      }
    }
  }

  // Staircases (stairs.js): a node per tread or landing at its centroid, which
  // on a flight is its centre line, linked up the flight. Each end of a
  // staircase links once to the floor: to the floor node nearest the point
  // one going beyond the end along the walking line, on the outward side,
  // within one riser of it and not through a wall. These links, like the
  // treads', are not blocked
  // afterwards: each was checked against the walls when it was made.
  const stairEdge = new Set();
  const stairBase = total;
  patches.forEach((patch, k) => {
    const n = stairBase + k;
    points[n * 3 + h0] = patch.x;
    points[n * 3 + h1] = patch.y;
    points[n * 3 + up] = patch.h + agentHeight;
    heights[n] = patch.h;
    kinds[n] = KIND_STAIR;
    widths[n] = patch.width || 0;
  });
  total += patches.length;
  for (const [a, b] of walk.links) {
    stairEdge.add(edges.length / 2);
    edges.push(stairBase + a, stairBase + b);
  }
  const endReach = 1.5;
  const floorAt = (x, y, h, side, dir, going) => {
    // Lattice cells near (x, y): the inverse of plan().
    const ci = (x * cos + y * sin) / hs, cj = (-x * sin + y * cos) / hs;
    const r = Math.ceil(endReach / hs) + 1;
    let pick = -1, score = Infinity;
    for (let i = Math.floor(ci) - r; i <= Math.ceil(ci) + r; i += 1) {
      for (let j = Math.floor(cj) - r; j <= Math.ceil(cj) + r; j += 1) {
        const list = cells.get(key(i, j));
        if (!list) continue;
        for (const m of list) {
          if (kinds[m] !== KIND_FLOOR) continue;
          // Within one riser. A single step (no direction) joins the floor
          // below at its foot and the floor above at its head; a flight's
          // end may land a little proud of or below its floor (Wellness: a
          // top tread 12 cm above the slab), and its direction picks the side.
          const dh = heights[m] - h;
          if (Math.abs(dh) > maxRise || (!dir && ((side < 0 && dh > 0.05) || (side > 0 && dh < -0.05)))) continue;
          const mx = points[m * 3 + h0], my = points[m * 3 + h1];
          const d = Math.hypot(mx - x, my - y);
          if (d > endReach) continue;
          let rank = d;
          if (dir) {
            if ((mx - x) * dir[0] + (my - y) * dir[1] <= 0) continue;
            rank = Math.hypot(mx - (x + dir[0] * going), my - (y + dir[1] * going));
          }
          if (rank >= score) continue;
          const index = sectionFor(heights[m]);
          if (index.crosses(x, y, mx, my) || index.inside((x + mx) / 2, (y + my) / 2)) continue;
          pick = m;
          score = rank;
        }
      }
    }
    return pick;
  };
  let stairEnds = 0, stairEndsLinked = 0;
  const { runOf, passing } = passingTreads(patches, walk);
  const joinedAt = []; // [stair, height of a floor it joins]
  const linkEnd = (k, side, neighbours) => {
    const patch = patches[k];
    let dir = null, going = 0;
    if (neighbours.length) {
      let mx = 0, my = 0;
      for (const q of neighbours) {
        mx += patches[q].x / neighbours.length;
        my += patches[q].y / neighbours.length;
      }
      const dx = patch.x - mx, dy = patch.y - my, len = Math.hypot(dx, dy);
      if (len > 1e-6) {
        dir = [dx / len, dy / len];
        going = Math.max(0.25, Math.min(0.6, len));
      }
    }
    stairEnds += 1;
    // Failing a floor along the walking line (a wall or a void beyond the
    // end), the nearest floor at the end's level in any direction.
    let m = floorAt(patch.x, patch.y, patch.h, side, dir, going);
    if (m < 0 && dir) m = floorAt(patch.x, patch.y, patch.h, side, null, 0);
    if (m < 0) return;
    stairEndsLinked += 1;
    joinedAt.push([runOf[k], heights[m]]);
    stairEdge.add(edges.length / 2);
    edges.push(stairBase + k, m);
  };
  for (let k = 0; k < patches.length; k += 1) {
    if (!walk.lower[k].length) linkEnd(k, -1, walk.higher[k]);
    if (!walk.higher[k].length) linkEnd(k, 1, walk.lower[k]);
  }
  // A spiral runs past a floor without ending there. It joins a floor that
  // none of its ends has joined where a tread is level with it, once, if that
  // floor is one step away with no wall or rail between.
  const passes = [];
  for (const k of passing) {
    const { x, y, h } = patches[k];
    const i0 = Math.round((x * cos + y * sin) / hs), j0 = Math.round((-x * sin + y * cos) / hs), r = Math.ceil(endReach / hs) + 1;
    for (let i = i0 - r; i <= i0 + r; i += 1) {
      for (let j = j0 - r; j <= j0 + r; j += 1) {
        for (const m of cells.get(key(i, j)) || []) {
          if (kinds[m] !== KIND_FLOOR || Math.abs(heights[m] - h) > 0.05) continue;
          const d = distanceToTread(patches[k], points[m * 3 + h0], points[m * 3 + h1]);
          if (d <= 0.3 + 0.71 * s) passes.push([d, k, m]);
        }
      }
    }
  }
  passes.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  for (const [, k, m] of passes) {
    if (joinedAt.some(([run, h]) => run === runOf[k] && Math.abs(h - heights[m]) <= maxRise)) continue;
    const { x, y } = patches[k], mx = points[m * 3 + h0], my = points[m * 3 + h1], index = sectionFor(heights[m]);
    if (index.crosses(x, y, mx, my) || index.inside((x + mx) / 2, (y + my) / 2)) continue;
    joinedAt.push([runOf[k], heights[m]]);
    stairEdge.add(edges.length / 2);
    edges.push(stairBase + k, m);
  }

  // Doorways. Exporters often stop the slab at the wall face, so a doorway has
  // no floor under it and the lattice alone leaves the rooms either side apart
  // (on the Duplex, separate pieces at ground level). The old 2.25 m
  // nearest-neighbour links jumped such gaps - and party walls with them. Here
  // a lattice node standing in the opening becomes the door node; failing
  // that, a node is added in the opening and linked to the nearest floor nodes
  // on each side within a metre. Those links are not blocked by the wall the
  // door is in, only by one behind it. They
  // are the only links off the lattice, and each one is a real doorway.
  const doorEdge = new Set();
  const throughWall = [], shut = new Set();
  const doorReport = [];
  const pairKey = (a, b) => (a < b ? a * 4294967296 + b : b * 4294967296 + a);
  const linked = new Set();
  for (let e = 0; e < edges.length; e += 2) linked.add(pairKey(edges[e], edges[e + 1]));
  // The lattice's and the stairs' nodes by 2 m of plan, so a door asks those near it and not the whole building's.
  const byPlan = new Map();
  const planCell = (v) => Math.floor(v / 2);
  for (let n = 0; n < stairBase + patches.length; n += 1) {
    if (n === count) n = stairBase; // skip the wall-face nodes in between
    if (n >= stairBase + patches.length) break;
    const k = key(planCell(points[n * 3 + h0]), planCell(points[n * 3 + h1]));
    const list = byPlan.get(k);
    if (list) list.push(n);
    else byPlan.set(k, [n]);
  }
  const nodesNear = (x, y, reach) => {
    const out = [];
    for (let i = planCell(x - reach); i <= planCell(x + reach); i += 1) {
      for (let j = planCell(y - reach); j <= planCell(y + reach); j += 1) for (const n of byPlan.get(key(i, j)) || NONE) out.push(n);
    }
    return out.sort((a, b) => a - b);
  };
  for (const [dx, dy, dlow, ux, uy, width, itemId] of doorPoints) {
    const report = { x: dx, y: dy, sill: dlow, width, ux, uy, itemId: itemId ?? null, node: -1, added: false, sides: [0, 0] };
    doorReport.push(report);
    const nx = -uy, ny = ux;
    const half = Math.max(width / 2, s / 2) + 1e-6;
    const local = [];
    for (const n of nodesNear(dx, dy, Math.hypot(half, 1.0 + s) + 0.01)) {
      if (Math.abs(heights[n] - dlow) > maxEdgeRise + 0.05) continue;
      const rx = points[n * 3 + h0] - dx, ry = points[n * 3 + h1] - dy;
      const along = rx * ux + ry * uy, across = rx * nx + ry * ny;
      if (Math.abs(along) <= half && Math.abs(across) <= 1.0 + s) local.push([n, along, across]);
    }
    if (!local.length) continue;
    let door = -1, score = Infinity;
    // Not one beside a jamb, which on a coarse grid stands in the wall's own
    // edge: its link through the wall was blocked and the next one, two steps
    // long, ran through it. The door then gets a node of its own in the middle.
    const inOpening = Math.max(width / 2 - JAMB, 0.25) + 1e-6;
    for (const [n, along, across] of local) {
      if (Math.abs(across) <= s / 2 && Math.abs(along) <= inOpening && Math.abs(along) + Math.abs(across) < score) {
        door = n;
        score = Math.abs(along) + Math.abs(across);
      }
    }
    // Even when a lattice node stands in the opening, still bridge both sides:
    // the nodes inside the wall either side of it were removed, so on the
    // Duplex a reused door node sat on one side with no link to the other.
    if (door < 0) {
      door = total;
      total += 1;
      report.added = true;
      points[door * 3 + h0] = dx;
      points[door * 3 + h1] = dy;
      points[door * 3 + up] = dlow + agentHeight;
      heights[door] = dlow;
    }
    kinds[door] = KIND_DOOR;
    report.node = door;
    // Past the doorway's own wall a link must not meet another: behind a closet
    // or a WC the third nearest node stands in the next room, and routes ran
    // through its back wall. A side with no clear node keeps its nearest for
    // now (throughWall, settled once the other links are known).
    const pastDoorway = 0.35;
    const px = points[door * 3 + h0], py = points[door * 3 + h1];
    const doorAcross = (px - dx) * nx + (py - dy) * ny;
    const walled = ([n, along, across]) => {
      const qx = points[n * 3 + h0], qy = points[n * 3 + h1];
      const index = sectionFor(Math.min(heights[n], heights[door]));
      if (Math.abs(across) > pastDoorway) {
        const f = Math.max(0, (Math.sign(across) * pastDoorway - doorAcross) / (across - doorAcross));
        if (index.crosses(px + f * (qx - px), py + f * (qy - py), qx, qy)) return true;
      }
      if (Math.abs(along) <= width / 2) return false;
      // Beside the opening, where only a coarse grid looks: the next room's, unless one gets there out of the opening and round its jamb.
      const front = Math.sign(along) * inOpening;
      return ![0.2, 0.35, 0.5, 0.7].some((d) => {
        const out = Math.sign(across) * d, bx = dx + along * ux + out * nx, by = dy + along * uy + out * ny;
        return !index.crosses(dx + front * ux + out * nx, dy + front * uy + out * ny, bx, by) && !index.crosses(bx, by, qx, qy);
      });
    };
    for (const side of [1, -1]) {
      const sorted = local
        .filter(([n, , across]) => n !== door && side * across > 1e-6 && !linked.has(pairKey(door, n)))
        .sort((p, q) => Math.abs(p[2]) - Math.abs(q[2]) || Math.abs(p[1]) - Math.abs(q[1]));
      const clear = sorted.filter((q) => !walled(q));
      const near = (clear.length ? clear : sorted).slice(0, 3);
      // Floor left out under a stair is floor on that side all the same: a cupboard's door is not one to the open air.
      const inSide = (x, y) => Math.abs((x - dx) * ux + (y - dy) * uy) <= half && side * ((x - dx) * nx + (y - dy) * ny) > 1e-6 && Math.abs((x - dx) * nx + (y - dy) * ny) <= 1.0 + s;
      report.sides[side > 0 ? 0 : 1] = near.length || (underStair?.any(inSide, dlow, maxEdgeRise + 0.05) ? 1 : 0);
      // A door that stands in a shallow closet on the grid has its space there: what is behind the closet's back wall is not on its way.
      const inCloset =
        !clear.length &&
        nodesNear(px, py, 1.5 * s).some((n) => {
          const qx = points[n * 3 + h0], qy = points[n * 3 + h1];
          return linked.has(pairKey(door, n)) && side * ((qx - dx) * nx + (qy - dy) * ny) > 1e-6 && !sectionFor(Math.min(heights[n], heights[door])).crosses(px, py, qx, qy);
        });
      for (const [n] of near) {
        doorEdge.add(edges.length / 2);
        if (!clear.length) throughWall.push(edges.length / 2);
        if (inCloset) shut.add(edges.length / 2);
        linked.add(pairKey(door, n));
        edges.push(door, n);
      }
    }
  }

  // Vertical cores (cores.js). The floor levels beside a core are the heights
  // of floor nodes within a metre of its footprint (two for a lift, whose
  // landing lies outside the shaft), split where they jump by more than a
  // metre. A stair or escalator core serves the levels within its own height
  // range; a lift serves every level beside it, since exporters often draw
  // only the car. Between two consecutive levels 1 to 8 m apart:
  // - a stair core is skipped where a modelled tread or landing stands in its
  //   footprint between them (the treads already join them); otherwise it gets
  //   an assumed walking line (walkingLine), linked at its foot and head to
  //   the nearest floor node of each level in or beside the footprint, not
  //   through a wall, in the reflection of the line whose ends lie nearest
  //   those floor nodes;
  // - an escalator is walked the same way, when useLifts;
  // - a lift gets a stop at its footprint's centre on each level, linked to
  //   the nearest floor node there (through the shaft wall if it must, as a
  //   lift door is often not cut in it) and to the stops above and below,
  //   when useLifts. Lift links cost their length like any other, so a route
  //   using one counts the ride as a walk of the same rise: no waiting.
  // Core links, like stair links, are not blocked by walls afterwards.
  const coreReport = [];
  const lattice2uv = (n) => {
    const x = points[n * 3 + h0], y = points[n * 3 + h1];
    return [x * cos + y * sin, -x * sin + y * cos];
  };
  const fromUV = (u, v) => [u * cos - v * sin, u * sin + v * cos];
  const addNode = (u, v, h, kind) => {
    const n = total++;
    const [x, y] = fromUV(u, v);
    points[n * 3 + h0] = x;
    points[n * 3 + h1] = y;
    points[n * 3 + up] = h + agentHeight;
    heights[n] = h;
    kinds[n] = kind;
    return n;
  };
  const link = (a, b) => {
    stairEdge.add(edges.length / 2);
    edges.push(a, b);
  };
  for (const core of stacks) {
    const [midX, midY] = fromUV((core.u0 + core.u1) / 2, (core.v0 + core.v1) / 2);
    const report = {
      kind: CORE_NAMES[core.kind],
      names: core.names.slice(0, 4),
      sources: core.sources,
      itemIds: core.itemIds.slice(0, 16),
      // Its plan outline: centre, direction and half sizes, m (accessLinks.js).
      outline: { x: midX, y: midY, ux: cos, uy: sin, along: (core.u1 - core.u0) / 2, across: (core.v1 - core.v0) / 2 },
      levels: 0,
      linked: 0,
      modelled: 0,
      unjoinedTreads: 0,
      reason: null,
    };
    coreReport.push(report);
    const lift = core.kind === CORE_LIFT;
    const ring = lift ? 2.0 : 1.0;
    const within = (u, v, pad) => u >= core.u0 - pad && u <= core.u1 + pad && v >= core.v0 - pad && v <= core.v1 + pad;
    const beside = [];
    for (let n = 0; n < stairBase; n += 1) {
      if (kinds[n] !== KIND_FLOOR) continue;
      const [u, v] = lattice2uv(n);
      if (within(u, v, ring)) beside.push(n);
    }
    let levels = levelsOf(beside.map((n) => heights[n]));
    if (!lift) levels = levels.filter((h) => h >= core.lo - 0.6 && h <= core.hi + 0.6);
    report.levels = levels.length;
    const footprint = (core.u1 - core.u0) * (core.v1 - core.v0);
    if (core.kind !== CORE_STAIR && !useLifts) {
      report.reason = "lifts and escalators are off";
      continue;
    }
    if (footprint > 400) {
      report.reason = "footprint over 400 m2";
      continue;
    }
    if (levels.length < 2) {
      report.reason = "fewer than two floor levels beside it";
      continue;
    }
    // The nearest floor node at height h within `radius` of (u, v), not
    // through a wall; failing that, through one if `throughWall`. Returns
    // [node, plan distance], node -1 if none.
    const anchor = (u, v, h, radius, throughWall = false) => {
      const [x, y] = fromUV(u, v);
      let pick = -1, score = Infinity, crossPick = -1, crossScore = Infinity;
      for (const m of beside) {
        if (Math.abs(heights[m] - h) > maxRise) continue;
        const mx = points[m * 3 + h0], my = points[m * 3 + h1];
        const d = Math.hypot(mx - x, my - y);
        if (d > radius || d >= score) continue;
        if (sectionFor(heights[m]).crosses(x, y, mx, my)) {
          if (d < crossScore) {
            crossPick = m;
            crossScore = d;
          }
          continue;
        }
        pick = m;
        score = d;
      }
      if (pick >= 0) return [pick, score];
      return throughWall && crossPick >= 0 ? [crossPick, crossScore] : [-1, Infinity];
    };
    // Anywhere in the footprint or the ring around it (the nodes `beside`).
    const reachIn = Math.hypot(core.u1 - core.u0, core.v1 - core.v0) + ring;
    if (lift) {
      const uc = (core.u0 + core.u1) / 2, vc = (core.v0 + core.v1) / 2;
      const radius = Math.hypot(core.u1 - core.u0, core.v1 - core.v0) / 2 + ring;
      let below = -1, belowH = -Infinity;
      for (const h of levels) {
        const [m] = anchor(uc, vc, h, radius, true);
        if (m < 0 || total + 1 > capacity) continue;
        const stop = addNode(uc, vc, heights[m], KIND_LIFT);
        link(stop, m);
        if (below >= 0 && heights[m] - belowH <= 12) {
          link(below, stop);
          report.linked += 1;
        }
        below = stop;
        belowH = heights[m];
      }
      if (!report.linked) report.reason = "no landing beside it on two levels";
      continue;
    }
    // Whether two levels are already joined here: floor nodes of both in one
    // part of the floor and stair nodes within a metre of the ring, by the
    // links made so far. Treads standing in the core are not enough; they
    // must reach both floors.
    const local = new Map();
    for (let n = 0; n < total; n += 1) {
      if (kinds[n] !== KIND_FLOOR && kinds[n] !== KIND_STAIR) continue;
      const [u, v] = lattice2uv(n);
      if (within(u, v, ring + 1.0)) local.set(n, local.size);
    }
    const root = Int32Array.from({ length: local.size }, (_, i) => i);
    const find = (x) => {
      while (root[x] !== x) x = root[x] = root[root[x]];
      return x;
    };
    for (let e = 0; e < edges.length; e += 2) {
      const a = local.get(edges[e]), b = local.get(edges[e + 1]);
      if (a !== undefined && b !== undefined) root[find(a)] = find(b);
    }
    const joined = (ha, hb) => {
      const parts = new Set();
      for (const [n, i] of local) if (kinds[n] === KIND_FLOOR && Math.abs(heights[n] - ha) <= maxRise) parts.add(find(i));
      for (const [n, i] of local) if (kinds[n] === KIND_FLOOR && Math.abs(heights[n] - hb) <= maxRise && parts.has(find(i))) return true;
      return false;
    };
    for (let k = 0; k + 1 < levels.length; k += 1) {
      const ha = levels[k], hb = levels[k + 1];
      if (hb - ha < 1.0 || hb - ha > 8.0) continue;
      if (joined(ha, hb)) {
        report.modelled += 1;
        continue;
      }
      // Treads that stand here but do not join the two levels (Smiley West,
      // HITOS) leave the floors apart, so the assumed line is added anyway.
      for (let n = stairBase; n < stairBase + patches.length; n += 1) {
        const [u, v] = lattice2uv(n);
        if (within(u, v, 0.5) && heights[n] > ha + 0.3 && heights[n] < hb - 0.3) {
          report.unjoinedTreads += 1;
          break;
        }
      }
      // The line in whichever of its four reflections starts and ends nearest
      // the floors: in a double-height stair hall the upper floor is a
      // landing along one side, not under the line's end.
      let line = null, a = -1, b = -1, best = Infinity;
      for (const mirrorAlong of [false, true]) {
        for (const mirrorAcross of [false, true]) {
          const candidate = walkingLine(core, ha, hb, { step: coreStep, mirrorAlong, mirrorAcross });
          const first = candidate[0], last = candidate[candidate.length - 1];
          const [foot, df] = anchor(first[0], first[1], ha, reachIn);
          const [head, dh] = anchor(last[0], last[1], hb, reachIn);
          if (foot < 0 || head < 0 || df + dh >= best) continue;
          [line, a, b, best] = [candidate, foot, head, df + dh];
        }
      }
      if (!line) {
        report.reason ||= "no floor at the foot or head of the assumed stair";
        continue;
      }
      if (total + line.length > capacity) {
        report.reason ||= "node budget reached";
        break;
      }
      // The flight's width: the core's short side, or half of it where two flights run side by side (cores.js walkingLine).
      const across = Math.min(core.u1 - core.u0, core.v1 - core.v0);
      const lineKind = core.kind === CORE_ESCALATOR ? KIND_ESCALATOR : KIND_STAIR;
      let prev = a;
      for (const [u, v, h] of line) {
        const n = addNode(u, v, h, lineKind);
        widths[n] = across >= 1.2 ? across / 2 : across;
        if (lineKind === KIND_STAIR) assumed[n] = 1;
        link(prev, n);
        prev = n;
      }
      link(prev, b);
      report.linked += 1;
    }
    if (!report.linked && !report.reason) report.reason = report.modelled ? "modelled stair" : "no two levels 1 to 8 m apart";
  }

  const edgeCount = edges.length / 2;
  const blocked = new Uint8Array(edgeCount);
  // On a coarse grid a link can step over the low part of a flight, 1.2 m of it on a steep one.
  // It may where half a step to one side is free: people walk round there.
  const stepsOver = (index, ax, ay, bx, by, h) => {
    const mx = (ax + bx) / 2, my = (ay + by) / 2;
    return Boolean(underStair?.low(mx, my, h)) && ![0.5, -0.5].some((f) => {
      const x = mx - f * (by - ay), y = my + f * (bx - ax);
      return !underStair.low(x, y, h) && !index.crosses(mx, my, x, y) && !index.inside(x, y);
    });
  };
  for (let e = 0; e < edgeCount; e += 1) {
    if (doorEdge.has(e) || stairEdge.has(e)) continue;
    const a = edges[e * 2], b = edges[e * 2 + 1];
    const ax = points[a * 3 + h0], ay = points[a * 3 + h1];
    const bx = points[b * 3 + h0], by = points[b * 3 + h1];
    const index = sectionFor(Math.min(heights[a], heights[b]));
    // Blocked if it crosses an outline strictly, or if a sample at 1/4, 1/2 or
    // 3/4 lies in solid. The samples catch a link through an outline vertex
    // (where the strict test says no) only when one lands in the solid; a
    // short chord between two vertices can slip between them.
    if (
      index.crosses(ax, ay, bx, by) ||
      index.inside(ax + (bx - ax) * 0.25, ay + (by - ay) * 0.25) ||
      index.inside((ax + bx) / 2, (ay + by) / 2) ||
      index.inside(ax + (bx - ax) * 0.75, ay + (by - ay) * 0.75) ||
      (s > 1 && stepsOver(index, ax, ay, bx, by, Math.min(heights[a], heights[b])))
    ) {
      blocked[e] = 1;
    }
  }

  // A diagonal is kept only if one of its two axis detours is open, so it
  // never squeezes between two walls that block both. This makes the
  // no-corner-cutting rule hold with walls as well as missing floor
  // (formal/fireegress Lattice.lean, diagonal_detour); before, only the
  // axis neighbours' existence was checked.
  let cornerBlocked = 0;
  if (diagonals.length) {
    const edgeOf = new Map();
    for (let e = 0; e < edgeCount; e += 1) edgeOf.set(pairKey(edges[e * 2], edges[e * 2 + 1]), e);
    const open = (u, v) => {
      const e = edgeOf.get(pairKey(u, v));
      return e !== undefined && !blocked[e];
    };
    for (const [e, a, c1, c2, b] of diagonals) {
      if (blocked[e]) continue;
      if (!(open(a, c1) && open(c1, b)) && !(open(a, c2) && open(c2, b))) {
        blocked[e] = 1;
        cornerBlocked += 1;
      }
    }
  }

  // Door links that had to pass a second wall. Where the places they join are
  // joined without them, the wall is real (a closet with no grid point of its
  // own) and the link is blocked. Where they are not, the wall may only be
  // drawn without its opening, and the link stays rather than cut a room off.
  let crossing = null; // 1 on the links kept through a wall, for the routes that take one to say so
  if (throughWall.length) {
    const root = Int32Array.from({ length: total }, (_, i) => i);
    const find = (x) => {
      while (root[x] !== x) x = root[x] = root[root[x]];
      return x;
    };
    const doubtful = new Set(throughWall);
    for (let e = 0; e < edgeCount; e += 1) if (!blocked[e] && !doubtful.has(e)) root[find(edges[e * 2])] = find(edges[e * 2 + 1]);
    for (const e of throughWall) {
      if (shut.has(e) || find(edges[e * 2]) === find(edges[e * 2 + 1])) blocked[e] = 1;
      else (crossing ||= new Uint8Array(edgeCount))[e] = 1;
    }
  }

  // Fragments and inaccessible canopies/rooftops: pieces smaller than
  // minFragment nodes with no door or stair in them, plus (when the building
  // has doors, stairs or lifts) any doorless/stairless component that is open
  // to the sky or sits outside the building's walkable IfcSpace footprints
  // (e.g. KIT entrance canopy, NIBS rooftop penthouse, Vienna slab overhangs).
  let pruned = 0;
  let outEdges = edges;
  let outBlocked = blocked;
  let overheadGrid = null;
  if (minFragment > 1 && total > 0) {
    const parent = Int32Array.from({ length: total }, (_, i) => i);
    const find = (x) => {
      while (parent[x] !== x) x = parent[x] = parent[parent[x]];
      return x;
    };
    for (let e = 0; e < edgeCount; e += 1) {
      if (!blocked[e]) parent[find(edges[e * 2])] = find(edges[e * 2 + 1]);
    }
    const size = new Int32Array(total);
    const special = new Uint8Array(total);
    let hasAnyAccess = false;
    for (let n = 0; n < total; n += 1) {
      const r = find(n);
      size[r] += 1;
      if (kinds[n] !== KIND_FLOOR) {
        special[r] = 1;
        hasAnyAccess = true;
      }
    }
    const dropRoot = new Uint8Array(total);
    for (let r = 0; r < total; r += 1) {
      if (size[r] > 0 && size[r] < minFragment && !special[r]) dropRoot[r] = 1;
    }
    // The dead space under the high end of a flight, with no door to it: no one's way.
    // Cut-off floor with nothing over it stays, as floor that reaches no exit.
    if (underStair?.count()) {
      const cellsOf = new Int32Array(total), under = new Int32Array(total);
      for (let n = 0; n < count; n += 1) {
        const r = find(n);
        if (special[r] || dropRoot[r]) continue;
        cellsOf[r] += 1;
        if (underStair.over(points[n * 3 + h0], points[n * 3 + h1], heights[n])) under[r] += 1;
      }
      const crosses = (x0, y0, x1, y1, h) => sectionFor(h).crosses(x0, y0, x1, y1);
      const step = 1.45 * s, rise = maxEdgeRise + 1e-6; // a diagonal, and a floor link's rise
      for (let r = 0; r < total; r += 1) {
        if (!(under[r] * 2 > cellsOf[r]) || cellsOf[r] * s * s >= LOST_FLOOR_M2) continue;
        // Only where the stair cuts it off: a room walled all round, with no door in the model, was cut off without it.
        const pocket = [];
        for (let n = 0; n < count; n += 1) if (find(n) === r) pocket.push([points[n * 3 + h0], points[n * 3 + h1], heights[n]]);
        const other = (x, y, h) =>
          nodesNear(x, y, step).some((n) => {
            const nx = points[n * 3 + h0], ny = points[n * 3 + h1];
            return kinds[n] !== KIND_STAIR && find(n) !== r && Math.hypot(nx - x, ny - y) <= step && Math.abs(heights[n] - h) <= rise && !crosses(x, y, nx, ny, Math.min(h, heights[n]));
          });
        if (underStair.parts(pocket, step, rise, crosses, other)) dropRoot[r] = 1;
      }
    }
    if (hasAnyAccess) {
      const candidateRoots = new Set();
      for (let r = 0; r < total; r += 1) {
        if (size[r] >= minFragment && !special[r]) candidateRoots.add(r);
      }
      if (candidateRoots.size) {
        overheadGrid = new SurfaceHeightGrid([...walkableFloors, ...allRoofs, ...extraCeilings], { up, h0, h1 });
        const covered = new Map();
        const inSpace = new Map();
        for (const r of candidateRoots) {
          covered.set(r, 0);
          inSpace.set(r, 0);
        }
        for (let n = 0; n < total; n += 1) {
          const r = find(n);
          if (!candidateRoots.has(r)) continue;
          const pu = points[n * 3 + h0];
          const pv = points[n * 3 + h1];
          const fh = heights[n];
          if (Number.isFinite(overheadGrid.minHeightAbove(pu, pv, fh + 0.5))) {
            covered.set(r, covered.get(r) + 1);
          }
          if (spaceGrid && spaceGrid.containsSpaceFloor(pu, pv, fh)) {
            inSpace.set(r, inSpace.get(r) + 1);
          }
        }
        for (const r of candidateRoots) {
          const openSky = covered.get(r) / size[r] < 0.5;
          const outsideSpaces = Boolean(spaceGrid) && inSpace.get(r) / size[r] < 0.5;
          if (openSky || outsideSpaces) dropRoot[r] = 1;
        }
      }
    }
    const remap = new Int32Array(total).fill(-1);
    let next = 0;
    const dropped = new Map();
    for (let n = 0; n < total; n += 1) {
      const r = find(n);
      if (!dropRoot[r]) {
        remap[n] = next++;
        continue;
      }
      if (kinds[n] !== KIND_FLOOR || wallFace[n]) continue;
      let part = dropped.get(r);
      if (!part) dropped.set(r, (part = { at: [], area: 0, why: "access" }));
      part.at.push([points[n * 3 + h0], points[n * 3 + h1], heights[n]]);
      part.area += s * s;
    }
    leftOut.push(...dropped.values());
    pruned = total - next;
    if (pruned) {
      for (let n = 0; n < total; n += 1) {
        const m = remap[n];
        if (m < 0) continue;
        points[m * 3] = points[n * 3];
        points[m * 3 + 1] = points[n * 3 + 1];
        points[m * 3 + 2] = points[n * 3 + 2];
        kinds[m] = kinds[n];
        heights[m] = heights[n];
        widths[m] = widths[n];
        assumed[m] = assumed[n];
        wallFace[m] = wallFace[n];
        landing[m] = landing[n];
      }
      outEdges = [];
      const keptBlocked = [], keptCrossing = [];
      for (let e = 0; e < edgeCount; e += 1) {
        const a = remap[edges[e * 2]], b = remap[edges[e * 2 + 1]];
        if (a < 0 || b < 0) continue;
        outEdges.push(a, b);
        keptBlocked.push(blocked[e]);
        if (crossing) keptCrossing.push(crossing[e]);
      }
      if (crossing) crossing = Uint8Array.from(keptCrossing);
      outBlocked = Uint8Array.from(keptBlocked);
      for (const d of doorReport) d.node = d.node >= 0 ? remap[d.node] : -1;
      total = next;
    }
  }

  // What is left out and looks like a floor people stand on: the code check
  // names it rather than pass the building without it.
  let lost = [];
  if (leftOut.some((p) => p.area >= LOST_FLOOR_M2)) {
    if (!overheadGrid) overheadGrid = new SurfaceHeightGrid([...walkableFloors, ...allRoofs, ...extraCeilings], { up, h0, h1 });
    const cuts = new Map();
    ranges ||= heightRanges(solid, up);
    lost = lostFloor(leftOut, {
      wallsAt: (h) => {
        const k = Math.round(h * 10);
        if (!cuts.has(k)) cuts.set(k, new SegmentIndex(sectionAt(solid, k / 10, up, h0, h1, ranges)));
        return cuts.get(k);
      },
      overhead: (x, y, h) => overheadGrid.minHeightAbove(x, y, h + 0.5),
      inRoom: (x, y, h) => Boolean(spaceGrid?.containsSpaceFloor(x, y, h)),
      minHeadroom,
    });
  }

  // Exterior floor slabs (patios, entrance aprons, exterior overhangs):
  // when the model carries indoor IfcSpaces, floor nodes outside every kept
  // space footprint (allowing a 0.2 m wall-face margin) stay walkable for
  // routing, but are flagged so crowd simulations do not start occupants
  // outside the building (Dr Jabi, 2026-11-25, J2).
  const exterior = new Uint8Array(total);
  let exteriorNodes = 0;
  if (spaceGrid) {
    const margin = 0.2;
    for (let n = 0; n < total; n += 1) {
      if (kinds[n] !== KIND_FLOOR) continue;
      const pu = points[n * 3 + h0];
      const pv = points[n * 3 + h1];
      const fh = heights[n];
      const inside =
        spaceGrid.containsSpaceFloor(pu, pv, fh) ||
        spaceGrid.containsSpaceFloor(pu + margin, pv, fh) ||
        spaceGrid.containsSpaceFloor(pu - margin, pv, fh) ||
        spaceGrid.containsSpaceFloor(pu, pv + margin, fh) ||
        spaceGrid.containsSpaceFloor(pu, pv - margin, fh);
      if (!inside) {
        exterior[n] = 1;
        exteriorNodes += 1;
      }
    }
  }

  // The room on each side of a door, for the exit rules (exitEvidence.js).
  doorRooms(doorReport, doorPoints, spaceGrid);

  // "In no IfcSpace" is not proof of outdoors: a corridor whose space was
  // never drawn is the same. `openAir` is the firmer sign, for the exit rules
  // (openFloor.js): nothing overhead, on a level where most of the rooms'
  // floor (with no spaces, most of all floor) does have something overhead.
  // A model without its roof therefore says nothing; null when no node does
  // and the model has no spaces.
  let openAir = null;
  if (exteriorNodes || (!spaceGrid && total)) {
    if (!overheadGrid) overheadGrid = new SurfaceHeightGrid([...walkableFloors, ...allRoofs, ...extraCeilings], { up, h0, h1 });
    const uncovered = new Uint8Array(total);
    const bands = new Map(); // 0.25 m of height -> [rooms' floor nodes, of them covered]
    const bandOf = (h) => Math.round(h * 4);
    for (let n = 0; n < total; n += 1) {
      if (kinds[n] !== KIND_FLOOR) continue;
      const covered = Number.isFinite(overheadGrid.minHeightAbove(points[n * 3 + h0], points[n * 3 + h1], heights[n] + 0.5));
      if (!covered) uncovered[n] = 1;
      if (exterior[n]) continue;
      const b = bandOf(heights[n]);
      let rec = bands.get(b);
      if (!rec) bands.set(b, (rec = [0, 0]));
      rec[0] += 1;
      if (covered) rec[1] += 1;
    }
    const trusted = new Map();
    const trusts = (b) => {
      if (trusted.has(b)) return trusted.get(b);
      let all = 0, covered = 0;
      const add = (rec) => {
        if (!rec) return;
        all += rec[0];
        covered += rec[1];
      };
      for (let d = -3; d <= 3; d += 1) add(bands.get(b + d));
      // Ground below every room: read the lowest rooms above it.
      if (!all) add(bands.get(Math.min(...[...bands.keys()].filter((x) => x > b))));
      const yes = all > 0 && covered * 2 >= all;
      trusted.set(b, yes);
      return yes;
    };
    let any = false;
    const sky = new Uint8Array(total);
    for (let n = 0; n < total; n += 1) {
      if (!uncovered[n] || !(exterior[n] || !spaceGrid) || !trusts(bandOf(heights[n]))) continue;
      sky[n] = 1;
      any = true;
    }
    if (any || spaceGrid) openAir = sky;
  }

  const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
  let stairNodes = 0, doorNodes = 0, liftNodes = 0, escalatorNodes = 0, blockedCount = 0;
  for (let n = 0; n < total; n += 1) {
    if (kinds[n] === KIND_STAIR) stairNodes += 1;
    else if (kinds[n] === KIND_DOOR) doorNodes += 1;
    else if (kinds[n] === KIND_LIFT) liftNodes += 1;
    else if (kinds[n] === KIND_ESCALATOR) escalatorNodes += 1;
  }
  for (const b of outBlocked) blockedCount += b;
  return {
    points: points.slice(0, total * 3),
    edges: Uint32Array.from(outEdges),
    kinds: kinds.slice(0, total),
    // Each stair node's real width, m (0 elsewhere).
    widths: widths.slice(0, total),
    // 1 on the nodes of a stair the lattice assumed (cores.js walkingLine).
    assumed: assumed.slice(0, total),
    // 1 on wall-face nodes added by hugWalls (walkable, zero cell area weight).
    wallFace: wallFace.slice(0, total),
    // 1 on stair-landing nodes (IfcSlab LANDING or wide stair landings: walkable, excluded from storey floor area).
    landing: landing.slice(0, total),
    // 1 on exterior floor nodes (patios, entrance aprons) kept walkable as routes but excluded from crowd start places.
    exterior,
    // 1 where such floor is open to the sky (see above), or null; the exit rules read it.
    openAir,
    // Floor of 10 m² or more that is not on the graph, though it looks like a
    // floor people stand on: [{height, area, why}] (lostFloor.js).
    lost,
    blocked: outBlocked,
    // 1 on door links that pass a second wall, null for none: the grid has no
    // place between that door and the wall, so nothing better is known there.
    throughWall: crossing,
    walls: wallList,
    // The wall sections the links were blocked with, keyed by 10 cm of
    // section height, so routes can be straightened against the same walls.
    sections: [...sections].map(([key, index]) => ({ key, segs: index.segs, owners: index.owners })),
    sectionHeight,
    doorPoints,
    doorReport,
    // One entry per vertical core: kind, names, sources, levels beside it,
    // links made (storeys joined), storeys skipped for a modelled stair, and
    // why it was not linked.
    cores: coreReport,
    angle,
    spacing: s,
    stats: {
      nodes: total,
      edges: outEdges.length / 2,
      prunedNodes: pruned,
      exteriorNodes,
      wallFaceNodes: hugged,
      stairNodes,
      stairEnds,
      stairEndsLinked,
      doorNodes,
      liftNodes,
      escalatorNodes,
      cores: coreReport.length,
      coreStairsAssumed: coreReport.filter((c) => c.kind === "stair").reduce((sum, c) => sum + c.linked, 0),
      liftLinks: coreReport.filter((c) => c.kind !== "stair").reduce((sum, c) => sum + c.linked, 0),
      blockedEdges: blockedCount,
      cornerBlocked,
      doorsThroughWall: crossing ? new Set(outEdges.filter((_, k) => !(k % 2) && crossing[k / 2])).size : 0,
      walls: wallList.length,
      angleDeg: (angle * 180) / Math.PI,
      spacing: s,
      coarsened: s > spacing + 1e-9,
      // Paving more than 10 m from the building, left out of the grid, m².
      pavingLeftOut: paving?.area ?? 0,
      windingFallback: Boolean(windingFallback),
      finishCarried,
      samples: samples.i.length,
      ms: t1 - t0,
    },
  };
}

/**
 * Each door item as [x, y, bottom, ux, uy, width, itemId]: plan centre, sill
 * height, the unit direction across the opening, its width, and its IFC id
 * (null when the mesh carries none). Several meshes of one
 * door (frame, leaf, glazing) share an itemId and are pooled. The direction is
 * the principal axis of the door's plan vertices, as for walls.
 */
export function doorWaypoints(meshes, upAxis) {
  const up = axisIndex(upAxis);
  const [h0, h1] = horizontalAxes(upAxis);
  const byItem = new Map();
  for (const mesh of meshes) {
    const p = mesh.positions;
    if (!p || p.length < 9) continue;
    const k = mesh.itemId ?? `mesh:${byItem.size}`;
    let acc = byItem.get(k);
    if (!acc) byItem.set(k, (acc = { xs: [], ys: [], low: Infinity, itemId: mesh.itemId ?? null }));
    for (let i = 0; i + 2 < p.length; i += 3) {
      acc.xs.push(p[i + h0]);
      acc.ys.push(p[i + h1]);
      if (p[i + up] < acc.low) acc.low = p[i + up];
    }
  }
  const out = [];
  for (const { xs, ys, low, itemId } of byItem.values()) {
    const n = xs.length;
    if (!n) continue;
    let mx = 0, my = 0;
    for (let i = 0; i < n; i += 1) {
      mx += xs[i];
      my += ys[i];
    }
    mx /= n;
    my /= n;
    let sxx = 0, sxy = 0, syy = 0;
    for (let i = 0; i < n; i += 1) {
      sxx += (xs[i] - mx) ** 2;
      sxy += (xs[i] - mx) * (ys[i] - my);
      syy += (ys[i] - my) ** 2;
    }
    const a = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    const ux = Math.cos(a), uy = Math.sin(a);
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i += 1) {
      const t = (xs[i] - mx) * ux + (ys[i] - my) * uy;
      if (t < lo) lo = t;
      if (t > hi) hi = t;
    }
    // Centre on the opening, not the vertex mean, which a swing leaf skews.
    const shift = (lo + hi) / 2;
    // The IFC id last, so exits can be matched to the door's property sets.
    out.push([mx + ux * shift, my + uy * shift, low, ux, uy, hi - lo, itemId]);
  }
  return out;
}

/**
 * Padded plan and height boxes of stair cores from stair meshes, so floorLevels
 * can measure floor area outside stair cores. Nearby stair parts merge into one
 * core box, covering the space between flights of a dog-leg or U-stair.
 */
function stairCoreBoxes(stairs, up, h0, h1, pad = 0.5) {
  const raw = [];
  for (const m of stairs || []) {
    const p = m?.positions;
    if (!p || p.length < 9) continue;
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity, z0 = Infinity, z1 = -Infinity;
    for (let i = 0; i + 2 < p.length; i += 3) {
      const u = p[i + h0], v = p[i + h1], z = p[i + up];
      if (u < u0) u0 = u;
      if (u > u1) u1 = u;
      if (v < v0) v0 = v;
      if (v > v1) v1 = v;
      if (z < z0) z0 = z;
      if (z > z1) z1 = z;
    }
    if (Number.isFinite(u0)) raw.push({ u0, u1, v0, v1, z0, z1, itemId: m.itemId ?? null });
  }
  if (!raw.length) return [];
  const n = raw.length;
  const parent = Int32Array.from({ length: n }, (_, i) => i);
  const find = (x) => {
    while (parent[x] !== x) x = parent[x] = parent[parent[x]];
    return x;
  };
  const mergeGap = 1.5;
  for (let i = 0; i < n; i += 1) {
    const a = raw[i];
    for (let j = i + 1; j < n; j += 1) {
      const b = raw[j];
      const sameItem = a.itemId !== null && a.itemId === b.itemId;
      if (!sameItem) {
        if (a.u0 > b.u1 + mergeGap || b.u0 > a.u1 + mergeGap) continue;
        if (a.v0 > b.v1 + mergeGap || b.v0 > a.v1 + mergeGap) continue;
        if (a.z0 > b.z1 + 1.0 || b.z0 > a.z1 + 1.0) continue;
      }
      parent[find(i)] = find(j);
    }
  }
  const merged = new Map();
  for (let i = 0; i < n; i += 1) {
    const r = find(i);
    const a = raw[i];
    const b = merged.get(r);
    if (!b) merged.set(r, { ...a });
    else {
      if (a.u0 < b.u0) b.u0 = a.u0;
      if (a.u1 > b.u1) b.u1 = a.u1;
      if (a.v0 < b.v0) b.v0 = a.v0;
      if (a.v1 > b.v1) b.v1 = a.v1;
      if (a.z0 < b.z0) b.z0 = a.z0;
      if (a.z1 > b.z1) b.z1 = a.z1;
    }
  }
  const out = [];
  for (const b of merged.values()) {
    if ((b.u1 - b.u0) * (b.v1 - b.v0) > 120) continue;
    out.push({
      u0: b.u0 - pad,
      u1: b.u1 + pad,
      v0: b.v0 - pad,
      v1: b.v1 + pad,
      z0: b.z0,
      z1: b.z1,
    });
  }
  return out;
}

/**
 * Storey levels: heights of upward-facing floor surfaces. Surfaces are
 * grouped within `step` of each other and weighted by area; explicitly tagged
 * stair landings (`IfcSlab LANDING`), mid-flight landing slabs inside or
 * touching stair cores, and small intermediate landing groups that do not
 * match a declared `IfcBuildingStorey` elevation are dropped before groups
 * within `gap` are merged, so a landing half way up cannot create a phantom
 * storey or chain two storeys into one. Two floors the file declares as
 * storeys of their own, at least `apart` from each other, are never merged: a
 * split-level building's half storeys chained into one. Ascending.
 */
export function floorLevels(
  meshes,
  upAxis = "y",
  {
    gap = 1.5,
    step = 0.3,
    minArea = 4,
    stairs = null,
    stairPad = 0.5,
    storeys = null,
    storeyElevations = null,
    storeyTol = 0.5,
    apart = 1.0,
  } = {},
) {
  const up = axisIndex(upAxis);
  const [h0, h1] = horizontalAxes(upAxis);
  const cores = stairCoreBoxes(stairs, up, h0, h1, stairPad);
  const samples = [];
  // A ramp drawn as a slab (steeper than 1 in 20) stands at no level: its height, half way
  // between two storeys, used to melt them into one.
  const sloping = [];
  for (const mesh of meshes || []) {
    if (!mesh || mesh.landing) continue;
    const cls = classifyWalkableElement(mesh);
    if (!cls.walkable || cls.landing) continue;
    const p = mesh.positions, idx = mesh.indices;
    if (!p || !idx) continue;
    const meshTris = [];
    let meshArea = 0;
    let mu0 = Infinity, mu1 = -Infinity, mv0 = Infinity, mv1 = -Infinity;
    let mhSum = 0;
    for (let t = 0; t + 2 < idx.length; t += 3) {
      const a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
      const twice = Math.hypot(n[0], n[1], n[2]);
      if (!twice || n[up] / twice < 0.9) continue;
      const area = twice / 2;
      const h = (p[a + up] + p[b + up] + p[c + up]) / 3;
      const cu = (p[a + h0] + p[b + h0] + p[c + h0]) / 3;
      const cv = (p[a + h1] + p[b + h1] + p[c + h1]) / 3;
      meshArea += area;
      mhSum += h * area;
      for (const o of [a, b, c]) {
        const u = p[o + h0], v = p[o + h1];
        if (u < mu0) mu0 = u;
        if (u > mu1) mu1 = u;
        if (v < mv0) mv0 = v;
        if (v > mv1) mv1 = v;
      }
      meshTris.push([h, area, cu, cv, n[up] / twice < 0.99875]);
    }
    if (!meshTris.length) continue;
    const meshH = mhSum / meshArea;
    // A small slab (< 25 m2) touching a stair core strictly between the core's
    // bottom and top is an untagged mid-flight stair landing.
    let midFlightLanding = false;
    if (cores.length && meshArea < 25) {
      for (const box of cores) {
        if (
          mu0 <= box.u1 && mu1 >= box.u0 &&
          mv0 <= box.v1 && mv1 >= box.v0 &&
          meshH > box.z0 + 0.8 && meshH < box.z1 - 0.8
        ) {
          midFlightLanding = true;
          break;
        }
      }
    }
    for (const [h, area, cu, cv, slopes] of meshTris) {
      let inCore = midFlightLanding;
      if (!inCore && cores.length) {
        for (const box of cores) {
          if (cu >= box.u0 && cu <= box.u1 && cv >= box.v0 && cv <= box.v1 && h >= box.z0 - 0.5 && h <= box.z1 + 0.5) {
            inCore = true;
            break;
          }
        }
      }
      (slopes ? sloping : samples).push([h, area, inCore ? 0 : area]);
    }
  }
  if (!samples.length) samples.push(...sloping);
  samples.sort((x, y) => x[0] - y[0]);
  // Group by height, then keep the groups big enough to be floors.
  const group = (items, within, separate = null) => {
    const out = [];
    for (const [h, w, outW] of items) {
      const g = out[out.length - 1];
      if (g && h - g.top <= within && !separate?.(g.top, h)) {
        g.sum += h * w;
        g.area += w;
        g.outside += outW;
        g.top = h;
      } else {
        out.push({ sum: h * w, area: w, outside: outW, top: h });
      }
    }
    return out.map((g) => [g.sum / g.area, g.area, g.outside]);
  };
  const bands = group(samples, step);
  const declared = Array.isArray(storeyElevations) && storeyElevations.length
    ? storeyElevations.filter(Number.isFinite)
    : Array.isArray(storeys) && storeys.length
      ? walkableStoreyElevations(storeys)
      : [];
  const matchesDeclared = (h) => declared.some((e) => Math.abs(h - e) <= storeyTol);
  const anyDeclaredMatch = declared.length > 0 && bands.some(([h, area]) => area >= minArea && matchesDeclared(h));
  const maxOutside = bands.reduce((m, [, , outside]) => Math.max(m, outside), 0);
  const relThreshold = Math.max(minArea, Math.min(20, 0.2 * maxOutside));
  const floors = bands.filter(([h, area, outside]) => {
    if (area < minArea) return false;
    if (anyDeclaredMatch) {
      // Keep every level matching a declared walkable storey, plus large
      // undeclared floors outside stair cores (>= 25 m2).
      if (matchesDeclared(h)) return true;
      return outside >= Math.max(minArea, 25);
    }
    if (cores.length) {
      if (outside < minArea) return false;
      return outside >= relThreshold;
    }
    return area >= relThreshold;
  });
  const declaredAs = (h) => {
    let best = null;
    for (const e of declared) if (Math.abs(h - e) <= storeyTol && (best === null || Math.abs(h - e) < Math.abs(h - best))) best = e;
    return best;
  };
  const ownStoreys = (a, b) => {
    const p = declaredAs(a), q = declaredAs(b);
    return p !== null && q !== null && p !== q && b - a >= apart;
  };
  return group(floors, gap, declared.length > 1 ? ownStoreys : null).map(([h]) => h);
}
