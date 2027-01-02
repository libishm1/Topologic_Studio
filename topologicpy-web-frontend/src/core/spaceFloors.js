/**
 * Floor slabs for the fire grid from IfcSpace bottoms, for a model whose
 * floors are not modelled as slabs: the NIBS Office has two small plates and
 * walks on its spaces' bottoms, as the walking graph reads them (lattice.js).
 * Without a floor the fire grid has nowhere to stand the room contents, and
 * no fire starts (tools/sprinkler-check.mjs found 0 MJ released in every run
 * on that model).
 */

/**
 * A space named as a void ("open to below"): its bottom is no floor, in the
 * air over the atrium or stair it opens onto. The walkable graph leaves it
 * out (outdoorSpaces.js), the fire grid takes no slab from it, and the room
 * under it is open to its top (sprinklers.js openAtria).
 */
export const VOID_NAME = /\b(open to below|void|luftraum)\b/i;

const BOTTOM_BAND = 0.05;
const HORIZONTAL = 0.9;
/** A face steeper than this (cosine of 45 degrees) is a side of the space, not floor. */
const STEEPEST = Math.SQRT1_2;
/** The floor over the lowest 5 cm must be this much of the whole for the rest not to be read. */
const WHOLE = 0.98;

/**
 * The floor of a space that is not level: a stage, a sunken door niche, a
 * ramp. Its faces that lie lowest over their own place in plan, whichever way
 * the exporter wound them, so a step or a slope is read and a ceiling is not.
 * Null when the lowest 5 cm (`bandArea` m² of them) are the whole floor, as
 * in most rooms, and on a mesh that is not closed, where the lowest face may
 * be a ceiling: those keep the reading they have.
 *
 * @param {Array<{positions, indices}>} meshes  one space's meshes
 * @returns {{tris: number[], heights: number[], from: Array<{mesh, t: number}>, floor: number, area: number}|null}
 *   tris: plan triangles, six numbers each; heights: their three corners'
 *   heights; from: the mesh and first index of each; floor: the level most of the flat floor lies at
 */
export function unevenFloor(meshes, up, bandArea) {
  const [h0, h1] = [0, 1, 2].filter((c) => c !== up);
  const faces = [];
  let projected = 0;
  for (const m of meshes) {
    const p = m?.positions, ix = m?.indices;
    if (!p || !ix) continue;
    for (let t = 0; t + 2 < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      if (a + 2 >= p.length || b + 2 >= p.length || c + 2 >= p.length) continue;
      const T = [p[a + h0], p[a + h1], p[b + h0], p[b + h1], p[c + h0], p[c + h1]];
      const z = [p[a + up], p[b + up], p[c + up]];
      const area = Math.abs((T[2] - T[0]) * (T[5] - T[1]) - (T[4] - T[0]) * (T[3] - T[1])) / 2;
      if (area < 1e-9) continue;
      const e1 = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]];
      const e2 = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
      const whole = Math.hypot(e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]) / 2;
      projected += area;
      faces.push({ T, z, low: Math.min(...z), area, flat: area / whole, mesh: m, t });
    }
  }
  // A closed space shows each place twice, from below and from above.
  if (bandArea >= (WHOLE * projected) / 2) return null;
  const at = (f, x, y) => {
    const [ax, ay, bx, by, cx, cy] = f.T;
    const d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    const u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / d, v = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / d;
    return u < -1e-9 || v < -1e-9 || u + v > 1 + 1e-9 ? Infinity : u * f.z[0] + v * f.z[1] + (1 - u - v) * f.z[2];
  };
  const tris = [], heights = [], from = [], levels = new Map(), taken = new Set();
  let area = 0;
  // From the lowest up, so a face looks only at those that can lie under it.
  const rising = faces.slice().sort((f, g) => f.low - g.low);
  const covered = (f, x, y, z) => {
    for (const g of rising) {
      if (g.low >= z - 1e-3) return false;
      if (g !== f && at(g, x, y) < z - 1e-3) return true;
    }
    return false;
  };
  for (const f of faces) {
    if (f.flat < STEEPEST) continue;
    const x = (f.T[0] + f.T[2] + f.T[4]) / 3, y = (f.T[1] + f.T[3] + f.T[5]) / 3, z = (f.z[0] + f.z[1] + f.z[2]) / 3;
    if (covered(f, x, y, z)) continue;
    // A bottom drawn on both sides counts once.
    const key = [[0, 1, 0], [2, 3, 1], [4, 5, 2]].map(([i, j, k]) => `${Math.round(f.T[i] * 1000)},${Math.round(f.T[j] * 1000)},${Math.round(f.z[k] * 1000)}`).sort().join("|");
    if (taken.has(key)) continue;
    taken.add(key);
    tris.push(...f.T);
    heights.push(...f.z);
    from.push({ mesh: f.mesh, t: f.t });
    area += f.area;
    if (Math.max(...f.z) - Math.min(...f.z) > BOTTOM_BAND) continue;
    const k = Math.round(z / BOTTOM_BAND);
    const level = levels.get(k) || { area: 0, sum: 0 };
    level.area += f.area;
    level.sum += f.area * z;
    levels.set(k, level);
  }
  if (bandArea >= WHOLE * area || projected < 2 * WHOLE * area) return null;
  let main = null;
  for (const l of levels.values()) if (!main || l.area > main.area) main = l;
  return { tris, heights, from, area, floor: main ? main.sum / main.area : Math.min(...heights) };
}

/** The height at plan point (x, y) of floor triangles T (six numbers each; `heights`: three each), or null off them. */
export function floorHeightAt(T, heights, x, y) {
  for (let k = 0; k < T.length; k += 6) {
    const ax = T[k], ay = T[k + 1], bx = T[k + 2], by = T[k + 3], cx = T[k + 4], cy = T[k + 5];
    const d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    if (Math.abs(d) < 1e-12) continue;
    const u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / d, v = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / d;
    if (u < -1e-9 || v < -1e-9 || u + v > 1 + 1e-9) continue;
    return u * heights[k / 2] + v * heights[k / 2 + 1] + (1 - u - v) * heights[k / 2 + 2];
  }
  return null;
}

/** The horizontal faces at a space's bottom, one facing only (down, else up), as vertex offsets. */
function bottomFaces(p, ix, up) {
  let lo = Infinity;
  for (let o = up; o < p.length; o += 3) lo = Math.min(lo, p[o]);
  const down = [], upward = [];
  for (let t = 0; t + 2 < ix.length; t += 3) {
    const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
    if (Math.max(p[a + up], p[b + up], p[c + up]) > lo + BOTTOM_BAND) continue;
    const e1 = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]];
    const e2 = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
    const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    const mag = Math.hypot(n[0], n[1], n[2]);
    if (mag < 1e-12 || Math.abs(n[up] / mag) < HORIZONTAL) continue;
    (n[up] < 0 ? down : upward).push([a, b, c, mag / 2]);
  }
  const band = down.length ? down : upward;
  const uneven = unevenFloor([{ positions: p, indices: ix }], up, band.reduce((s, f) => s + f[3], 0));
  if (!uneven) return band;
  return uneven.from.map(({ t }) => {
    const [a, b, c] = [ix[t] * 3, ix[t + 1] * 3, ix[t + 2] * 3];
    const e1 = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]], e2 = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
    return [a, b, c, Math.hypot(e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]) / 2];
  });
}

/** Plan area of meshes' horizontal faces (m²), halved: a slab has a top and a bottom. */
function slabArea(meshes, up) {
  let area = 0;
  for (const m of meshes || []) {
    const p = m?.positions, ix = m?.indices;
    if (!p || !ix) continue;
    for (let t = 0; t + 2 < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      const e1 = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]];
      const e2 = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
      const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
      const mag = Math.hypot(n[0], n[1], n[2]);
      if (mag > 1e-12 && Math.abs(n[up] / mag) >= HORIZONTAL) area += mag / 2;
    }
  }
  return area / 2;
}

/**
 * Whether a model's slabs cover less than half the floor its spaces stand on:
 * then the fire grid takes the spaces' bottoms as its floor (floorsFromSpaces).
 */
export function slabsMissing(floors, spaces, { upAxis = "y" } = {}) {
  const up = "xyz".indexOf(upAxis);
  let spaceArea = 0;
  for (const m of spaces || []) if (m?.positions && m?.indices) for (const f of bottomFaces(m.positions, m.indices, up)) spaceArea += f[3];
  return spaceArea > 0 && slabArea(floors, up) < 0.5 * spaceArea;
}

/**
 * Each space's bottom faces extruded `thickness` m down, closed (top, bottom
 * and sides), one mesh per space, in the spaces' frame.
 */
export function floorsFromSpaces(spaces, { upAxis = "y", thickness = 0.3 } = {}) {
  const up = "xyz".indexOf(upAxis);
  const out = [];
  for (const mesh of spaces || []) {
    const p = mesh?.positions, ix = mesh?.indices;
    if (!p || !ix) continue;
    const positions = [], indices = [];
    for (const [a, b, c] of bottomFaces(p, ix, up)) {
      const base = positions.length / 3;
      for (const v of [a, b, c]) positions.push(p[v], p[v + 1], p[v + 2]);
      for (const v of [a, b, c]) {
        const q = [p[v], p[v + 1], p[v + 2]];
        q[up] -= thickness;
        positions.push(q[0], q[1], q[2]);
      }
      indices.push(base, base + 1, base + 2, base + 5, base + 4, base + 3);
      for (let e = 0; e < 3; e += 1) {
        const i = e, j = (e + 1) % 3;
        indices.push(base + i, base + 3 + i, base + 3 + j, base + i, base + 3 + j, base + j);
      }
    }
    if (indices.length) out.push({ itemId: mesh.itemId, positions: Float32Array.from(positions), indices: Uint32Array.from(indices) });
  }
  return out;
}
