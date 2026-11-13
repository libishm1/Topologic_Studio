/**
 * The IFC model as the Flamescapes solver's solid fuel grid (Wrede, Wagner
 * et al. 2026, section 4.2.1; transcription in
 * wiki/sources/papers/flamescapes-2026.md).
 *
 * The grid is a uniform Cartesian grid in the viewer's frame with the up axis
 * second: cell (i, j, k) spans [o + (i, j, k) h, o + (i + 1, j + 1, k + 1) h]
 * along (h0, up, h1), the two horizontal axes and the up axis of the graph
 * (lattice.js horizontalAxes). Index = i + nx (j + ny k).
 *
 * Volume fractions, paper Eq. 1. The paper casts N = 64 rays per voxel and
 * divides the length each ray spends inside material m by the total ray
 * length. Here the rays run along the up axis, S x S of them per column of
 * cells (S = 2 by default), and each mesh is closed (an IFC solid), so a ray
 * is inside between its 1st and 2nd crossing of the mesh, its 3rd and 4th, and
 * so on: phi_m = sum over rays of the length inside m within the cell, over
 * S^2 h. A ray with an odd number of crossings (an open mesh) drops its last
 * one, the paper's guard against back faces outside the voxel taken the
 * simple way. Walls, slabs and roofs are vertical extrusions or plates, so a
 * vertical ray meets them in two faces; their side faces project to nothing
 * and are skipped.
 *
 * Interior fuel, paper Eqs. 3 to 5. The paper does not model furniture: it
 * samples a fire load density q from a residential survey, takes the energy
 * E = q A over the floor area A, the mass M = E / Delta h_eff, and spreads M
 * over the building's interior cells as m_i ~ N(mu, sigma^2) with
 * mu = M / N. Here the interior cells are the gas cells resting on a floor
 * (the cell below is solid) with a solid within `ceiling` metres above (a
 * slab or roof): the room contents, `layers` cells deep. They are porous, as
 * the paper's vegetation: gas flows through them, slowed.
 */

import { axisIndex, horizontalAxes } from "./lattice.js";

/** Material classes, after the paper's Table 3 (supplement). */
export const MATERIAL = Object.freeze({ STONE: 0, GLASS: 1, METAL: 2, WOOD: 3, CONTENTS: 4 });
export const MATERIALS = 5;

/** The total volume fraction above which a cell is solid, and porous between. */
export const SOLID_FRACTION = 0.5;

/** A small seeded generator (mulberry32, as rl.js), so a seed reproduces a run. */
export function rng(seed = 1) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A standard normal draw from two uniforms (Box-Muller). */
export function normal(random) {
  const u = Math.max(random(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random());
}

/**
 * The grid that holds every mesh with `margin` cells of air round it, at
 * cell size `cell`, or coarser when that would exceed `maxCells`.
 */
export function gridFor(meshes, { upAxis = "y", cell = 0.3, margin = 2, headroom = 2, maxCells = 60000, bounds = null } = {}) {
  const up = axisIndex(upAxis);
  const [a0, a1] = horizontalAxes(upAxis);
  const axes = [a0, up, a1];
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (const mesh of meshes) {
    const p = mesh.positions;
    for (let v = 0; v < p.length; v += 3) {
      for (let d = 0; d < 3; d += 1) {
        const x = p[v + axes[d]];
        if (!Number.isFinite(x)) continue;
        if (x < lo[d]) lo[d] = x;
        if (x > hi[d]) hi[d] = x;
      }
    }
  }
  if (!(lo[0] <= hi[0])) throw new Error("The model has no geometry to build a fire grid from.");
  // Clipped to `bounds` (local frame): meshes that cross it keep their whole
  // triangles, but the grid ends at the box.
  if (bounds) {
    for (let d = 0; d < 3; d += 1) {
      lo[d] = Math.max(lo[d], bounds.lo[d]);
      hi[d] = Math.min(hi[d], bounds.hi[d]);
    }
  }
  const extent = (h, d) => hi[d] - lo[d] + 2 * margin * h + (d === 1 ? headroom * h : 0);
  let h = cell;
  // Coarsen until the grid fits: the cell count falls as 1 / h^3.
  for (let guard = 0; guard < 60; guard += 1) {
    const count = Math.ceil(extent(h, 0) / h) * Math.ceil(extent(h, 1) / h) * Math.ceil(extent(h, 2) / h);
    if (count <= maxCells) break;
    h *= 1.08;
  }
  const n = [0, 1, 2].map((d) => Math.max(3, Math.ceil(extent(h, d) / h)));
  const origin = [lo[0] - margin * h, lo[1] - margin * h, lo[2] - margin * h];
  return { nx: n[0], ny: n[1], nz: n[2], h, origin, axes, upAxis, cells: n[0] * n[1] * n[2] };
}

/** World point -> local (a, b, c) along the grid axes. */
export function toLocal(grid, x, y, z) {
  const p = [x, y, z];
  return [p[grid.axes[0]], p[grid.axes[1]], p[grid.axes[2]]];
}

/** Local (a, b, c) -> world [x, y, z]. */
export function toWorld(grid, a, b, c) {
  const out = [0, 0, 0];
  out[grid.axes[0]] = a;
  out[grid.axes[1]] = b;
  out[grid.axes[2]] = c;
  return out;
}

/**
 * Per-cell, per-material volume fractions (paper Eq. 1). `meshes` are
 * {positions, indices, material}; returns a Float32Array of cells x MATERIALS.
 */
export function volumeFractions(grid, meshes, { rays = 2 } = {}) {
  const { nx, ny, nz, h, origin, axes } = grid;
  const S = Math.max(1, Math.floor(rays));
  const fraction = new Float32Array(grid.cells * MATERIALS);
  const columns = nx * S;
  // Sub-ray offsets inside a cell, nudged off the cell's symmetric points so a
  // ray rarely runs exactly along a triangle edge of an axis-aligned model.
  const offset = (s) => (s + 0.5) / S + 0.0137 / S;
  const rayA = (I) => origin[0] + (Math.floor(I / S) + offset(I % S)) * h;
  const rayC = (K) => origin[2] + (Math.floor(K / S) + offset(K % S)) * h;
  const weight = 1 / (S * S * h);

  for (const mesh of meshes) {
    const P = mesh.positions;
    const ix = mesh.indices;
    const m = mesh.material;
    const hits = new Map();
    for (let t = 0; t < ix.length; t += 3) {
      const A = ix[t] * 3, B = ix[t + 1] * 3, C = ix[t + 2] * 3;
      const ax = P[A + axes[0]], ab = P[A + axes[1]], ac = P[A + axes[2]];
      const bx = P[B + axes[0]], bb = P[B + axes[1]], bc = P[B + axes[2]];
      const cx = P[C + axes[0]], cb = P[C + axes[1]], cc = P[C + axes[2]];
      const det = (bx - ax) * (cc - ac) - (cx - ax) * (bc - ac);
      if (!(Math.abs(det) > 1e-12)) continue; // vertical or degenerate in plan
      const I0 = Math.max(0, Math.ceil(((Math.min(ax, bx, cx) - origin[0]) / h) * S - 0.5 - 0.0137));
      const I1 = Math.min(columns - 1, Math.floor(((Math.max(ax, bx, cx) - origin[0]) / h) * S - 0.5 - 0.0137) + 1);
      const K0 = Math.max(0, Math.ceil(((Math.min(ac, bc, cc) - origin[2]) / h) * S - 0.5 - 0.0137));
      const K1 = Math.min(nz * S - 1, Math.floor(((Math.max(ac, bc, cc) - origin[2]) / h) * S - 0.5 - 0.0137) + 1);
      for (let I = I0; I <= I1; I += 1) {
        const pa = rayA(I);
        for (let K = K0; K <= K1; K += 1) {
          const pc = rayC(K);
          // Barycentric coordinates of the ray's foot in the triangle's plan.
          const u = ((pa - ax) * (cc - ac) - (cx - ax) * (pc - ac)) / det;
          const v = ((bx - ax) * (pc - ac) - (pa - ax) * (bc - ac)) / det;
          if (u < 0 || v < 0 || u + v > 1) continue;
          const height = ab + u * (bb - ab) + v * (cb - ab);
          const key = I + columns * K;
          const list = hits.get(key);
          if (list) list.push(height);
          else hits.set(key, [height]);
        }
      }
    }
    for (const [key, list] of hits) {
      list.sort((p, q) => p - q);
      // Two triangles sharing an edge the ray passes through give one crossing.
      const ys = [];
      for (const y of list) if (!ys.length || y - ys[ys.length - 1] > 1e-6) ys.push(y);
      const I = key % columns;
      const K = Math.floor(key / columns);
      const i = Math.floor(I / S);
      const k = Math.floor(K / S);
      for (let q = 0; q + 1 < ys.length; q += 2) {
        const y0 = (ys[q] - origin[1]) / h;
        const y1 = (ys[q + 1] - origin[1]) / h;
        const j0 = Math.max(0, Math.floor(y0));
        const j1 = Math.min(ny - 1, Math.floor(y1));
        for (let j = j0; j <= j1; j += 1) {
          const overlap = Math.min(y1, j + 1) - Math.max(y0, j);
          if (overlap <= 0) continue;
          fraction[(i + nx * (j + ny * k)) * MATERIALS + m] += overlap * h * weight;
        }
      }
    }
  }
  // Meshes that overlap (a slab running into a wall) cannot fill a cell twice.
  for (let c = 0; c < grid.cells; c += 1) {
    let total = 0;
    for (let m = 0; m < MATERIALS; m += 1) total += fraction[c * MATERIALS + m];
    if (total > 1) for (let m = 0; m < MATERIALS; m += 1) fraction[c * MATERIALS + m] /= total;
  }
  return fraction;
}

/** Sum of a cell's volume fractions. */
export function solidFraction(fraction, c) {
  let total = 0;
  for (let m = 0; m < MATERIALS; m += 1) total += fraction[c * MATERIALS + m];
  return total;
}

/** Below this fraction a cell holds too little of an element to be its wall. */
export const THIN_FRACTION = 0.08;

/**
 * Which cells block the flow. A cell at least half full is solid (the
 * paper's density threshold). On a grid coarser than the paper's, a wall or
 * slab thinner than a cell can straddle two cells and fill neither by half,
 * and the room would leak through it; so a cell is also solid where its
 * fraction is the largest along some axis among itself and its two
 * neighbours, and at least THIN_FRACTION: thin elements snap to the cell that
 * holds most of them, as obstructions snap to the grid in FDS. An element
 * thinner still can straddle two cells with less than THIN_FRACTION in each:
 * a 52 mm suspended ceiling on a 0.4 m grid split 6.5 % and 6.5 %, and the
 * plume rose through it. Where a cell and its larger neighbour along an axis
 * hold THIN_FRACTION between them, the larger of the two is solid (the lower
 * one of an equal pair).
 *
 * With `snap: "nearest"` and the meshes given, the solid cells are
 * snapNearest's instead (plan 13.21, item 9); the default, "seal", is the
 * rule above, unchanged.
 */
export function occupancy(grid, fraction, { snap = "seal", meshes = null } = {}) {
  if (snap === "nearest" && meshes) return snapNearest(grid, meshes, fraction).solid;
  const { nx, ny, nz } = grid;
  const total = new Float32Array(grid.cells);
  for (let c = 0; c < grid.cells; c += 1) total[c] = solidFraction(fraction, c);
  const solid = new Uint8Array(grid.cells);
  const f = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz ? 0 : total[i + nx * (j + ny * k)]);
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        const c = i + nx * (j + ny * k);
        const v = total[c];
        if (v >= SOLID_FRACTION) solid[c] = 1;
        else if (v >= THIN_FRACTION) {
          const peak =
            (v >= f(i - 1, j, k) && v >= f(i + 1, j, k)) ||
            (v >= f(i, j - 1, k) && v >= f(i, j + 1, k)) ||
            (v >= f(i, j, k - 1) && v >= f(i, j, k + 1));
          if (peak) solid[c] = 1;
        } else if (v > 0) {
          // Split between this cell and a neighbour across the element (the
          // other side holds less): the larger half seals.
          for (const [a, b] of [[f(i - 1, j, k), f(i + 1, j, k)], [f(i, j - 1, k), f(i, j + 1, k)], [f(i, j, k - 1), f(i, j, k + 1)]]) {
            const partner = Math.max(a, b);
            if (Math.min(a, b) < v && partner < THIN_FRACTION && v + partner >= THIN_FRACTION && (v > partner || b === partner)) {
              solid[c] = 1;
              break;
            }
          }
        }
      }
    }
  }
  return solid;
}

/** A cell's sample point lies this far (cells) from its centre toward the origin along every axis (plan 13.21, eta). */
export const SNAP_ETA = 1e-3;
/** A gap between two elements shorter than this (cells) is closed (plan 13.21, g). */
export const SNAP_GAP = 0.5;

// The two axes across each axis's lines, in order.
const ACROSS = [[1, 2], [0, 2], [0, 1]];

/** The first cell whose sample (p + 0.5 - SNAP_ETA) lies above a, along a line (cells). */
function firstSample(a) {
  let p = Math.floor(a - 0.5 + SNAP_ETA) + 1;
  while (p > 0 && p - 1 + 0.5 - SNAP_ETA > a) p -= 1;
  while (p + 0.5 - SNAP_ETA <= a) p += 1;
  return p;
}

/** The last cell whose sample lies at or below b. */
function lastSample(b) {
  let p = Math.floor(b - 0.5 + SNAP_ETA);
  while (p + 1 + 0.5 - SNAP_ETA <= b) p += 1;
  while (p + 0.5 - SNAP_ETA > b) p -= 1;
  return p;
}

/**
 * Crossings kept per line as linked lists in typed arrays (a line's head in
 * `heads`, each crossing's value and next), so a mesh's lines cost no
 * allocation. One store serves every mesh in turn.
 */
function crossingStore() {
  return { value: new Float64Array(4096), link: new Int32Array(4096), used: 0, xs: new Float64Array(64) };
}

function addCrossing(X, heads, key, x, touched) {
  if (X.used === X.value.length) {
    const value = new Float64Array(X.used * 2), link = new Int32Array(X.used * 2);
    value.set(X.value);
    link.set(X.link);
    X.value = value;
    X.link = link;
  }
  if (heads[key] < 0) touched.push(key);
  X.value[X.used] = x;
  X.link[X.used] = heads[key];
  heads[key] = X.used;
  X.used += 1;
}

/**
 * One line's crossings with one mesh, sorted, merged within 1e-6 m and
 * paired (an odd last one dropped), as intervals [a, b] in cells along the
 * line, clipped to [0, nd], pushed as (a, b, mesh) to `into`; clears the
 * line's list. Returns 1 when the count was odd.
 */
function lineIntervals(X, heads, key, o, h, nd, m, into) {
  let k = 0;
  for (let e = heads[key]; e >= 0; e = X.link[e]) {
    if (k === X.xs.length) {
      const xs = new Float64Array(k * 2);
      xs.set(X.xs);
      X.xs = xs;
    }
    X.xs[k++] = X.value[e];
  }
  heads[key] = -1;
  const xs = X.xs;
  for (let i = 1; i < k; i += 1) {
    const x = xs[i];
    let j = i - 1;
    for (; j >= 0 && xs[j] > x; j -= 1) xs[j + 1] = xs[j];
    xs[j + 1] = x;
  }
  let kept = 0;
  for (let i = 0; i < k; i += 1) if (!kept || xs[i] - xs[kept - 1] > 1e-6) xs[kept++] = xs[i];
  for (let q = 0; q + 1 < kept; q += 2) {
    const a = Math.max(0, (xs[q] - o) / h);
    const b = Math.min(nd, (xs[q + 1] - o) / h);
    if (b > a) into.push(a, b, m);
  }
  return kept % 2;
}

/** Step 3: a line's intervals of all meshes (flat triples a, b, mesh) merged where they overlap or touch (within `touch` cells). */
function unionOf(flat, touch) {
  const order = [];
  for (let q = 0; q < flat.length; q += 3) {
    let j = order.length - 1;
    order.push(q);
    for (; j >= 0 && flat[order[j]] > flat[q]; j -= 1) order[j + 1] = order[j];
    order[j + 1] = q;
  }
  const out = [];
  for (const q of order) {
    const a = flat[q], b = flat[q + 1];
    if (out.length && a <= out[out.length - 1] + touch) {
      if (b > out[out.length - 1]) out[out.length - 1] = b;
    } else out.push(a, b);
  }
  return out;
}

/**
 * Seal cell c (flag: 1 sample, 2 thin, 4 closed gap, 8 thin element's own
 * line), and for a cell that holds no fraction note the longest length of one
 * mesh inside it on this line, cell p along it (step 8).
 */
function sealCell(S, c, flag, flat, p) {
  S.solid[c] = 1;
  S.why[c] |= flag;
  const f = S.fraction;
  for (let m = 0; m < MATERIALS; m += 1) if (f[c * MATERIALS + m] !== 0) return;
  let len = 0, mesh = -1;
  for (let q = 0; q < flat.length; q += 3) {
    let l = 0;
    // One mesh's length in the cell: all its intervals on the line (they do not overlap).
    if (flat[q + 2] === mesh) continue;
    for (let r = q; r < flat.length; r += 3) if (flat[r + 2] === flat[q + 2]) l += Math.max(0, Math.min(flat[r + 1], p + 1) - Math.max(flat[r], p));
    if (l > len) (len = l), (mesh = flat[q + 2]);
  }
  const was = S.best.get(c);
  if (mesh >= 0 && (!was || len > was[0])) S.best.set(c, [len, S.meshes[mesh].material]);
  else if (!was) S.best.set(c, [0, -1]);
}

/** Steps 1 and 2 for one mesh: its crossings with every line along each axis whose foot its triangles cover. */
function crossMesh(P, ix, origin, h, n, heads, touched, X) {
  const eta = SNAP_ETA;
  for (let t = 0; t < ix.length; t += 3) {
    const A = ix[t] * 3, B = ix[t + 1] * 3, C = ix[t + 2] * 3;
    for (let d = 0; d < 3; d += 1) {
      const e1 = d === 0 ? 1 : 0, e2 = d === 2 ? 1 : 2;
      const a1 = P[A + e1], a2 = P[A + e2], b1 = P[B + e1], b2 = P[B + e2], c1 = P[C + e1], c2 = P[C + e2];
      const det = (b1 - a1) * (c2 - a2) - (c1 - a1) * (b2 - a2);
      if (!(Math.abs(det) > 1e-12)) continue; // parallel to the line or degenerate
      const o1 = origin[e1], o2 = origin[e2], n1 = n[e1];
      const q0 = Math.max(0, Math.ceil((Math.min(a1, b1, c1) - o1) / h - 0.5 + eta) - 1);
      const q1 = Math.min(n1 - 1, Math.floor((Math.max(a1, b1, c1) - o1) / h - 0.5 + eta) + 1);
      const r0 = Math.max(0, Math.ceil((Math.min(a2, b2, c2) - o2) / h - 0.5 + eta) - 1);
      const r1 = Math.min(n[e2] - 1, Math.floor((Math.max(a2, b2, c2) - o2) / h - 0.5 + eta) + 1);
      const ad = P[A + d], bd = P[B + d], cd = P[C + d];
      const hd = heads[d], td = touched[d];
      for (let q = q0; q <= q1; q += 1) {
        const p1 = o1 + (q + 0.5 - eta) * h;
        for (let r = r0; r <= r1; r += 1) {
          const p2 = o2 + (r + 0.5 - eta) * h;
          // Barycentric coordinates of the line's foot in the triangle's projection (volumeFractions' test).
          const u = ((p1 - a1) * (c2 - a2) - (c1 - a1) * (p2 - a2)) / det;
          const v = ((b1 - a1) * (p2 - a2) - (p1 - a1) * (b2 - a2)) / det;
          if (u < 0 || v < 0 || u + v > 1) continue;
          addCrossing(X, hd, q + n1 * r, ad + u * (bd - ad) + v * (cd - ad), td);
        }
      }
    }
  }
}

/** Steps 3 to 5 on one line along d; its thin intervals are pushed to `thin` as (d, q, r, midpoint). */
function snapLine(S, flat, d, q, r, base, nd, strideD, touch, thin) {
  const eta = SNAP_ETA;
  const merged = unionOf(flat, touch);
  // Step 4: intervals joined across gaps shorter than SNAP_GAP; the gaps closed are kept.
  const joined = [], gaps = [];
  for (let s = 0; s < merged.length; s += 2) {
    if (joined.length && merged[s] - joined[joined.length - 1] < SNAP_GAP) {
      gaps.push(joined[joined.length - 1], merged[s]);
      joined[joined.length - 1] = merged[s + 1];
    } else joined.push(merged[s], merged[s + 1]);
  }
  // Step 5.
  let g = 0;
  for (let s = 0; s < joined.length; s += 2) {
    const a = joined[s], b = joined[s + 1];
    const p0 = firstSample(a), p1 = lastSample(b);
    if (p0 <= p1) {
      for (let p = Math.max(0, p0); p <= Math.min(nd - 1, p1); p += 1) {
        const sp = p + 0.5 - eta;
        while (g < gaps.length && gaps[g + 1] < sp) g += 2;
        sealCell(S, base + p * strideD, g < gaps.length && gaps[g] < sp && sp <= gaps[g + 1] ? 4 : 1, flat, p);
      }
    } else {
      const mid = (a + b) / 2;
      const p = Math.min(nd - 1, Math.max(0, Math.floor(mid + eta)));
      sealCell(S, base + p * strideD, 2, flat, p);
      thin.push(d, q, r, mid);
    }
  }
}

/**
 * Step 6's crossings for one mesh: its triangles against the thin elements'
 * own lines of the families its box can reach.
 */
function crossThinLines(P, ix, origin, h, active, heads, touched, X) {
  const eta = SNAP_ETA;
  let lo0 = 0, lo1 = 0, lo2 = 0, hi0 = 0, hi1 = 0, hi2 = 0;
  for (let t = 0; t < ix.length; t += 3) {
    const A = ix[t] * 3, B = ix[t + 1] * 3, C = ix[t + 2] * 3;
    lo0 = (Math.min(P[A], P[B], P[C]) - origin[0]) / h;
    hi0 = (Math.max(P[A], P[B], P[C]) - origin[0]) / h;
    lo1 = (Math.min(P[A + 1], P[B + 1], P[C + 1]) - origin[1]) / h;
    hi1 = (Math.max(P[A + 1], P[B + 1], P[C + 1]) - origin[1]) / h;
    lo2 = (Math.min(P[A + 2], P[B + 2], P[C + 2]) - origin[2]) / h;
    hi2 = (Math.max(P[A + 2], P[B + 2], P[C + 2]) - origin[2]) / h;
    for (let f = 0; f < active.length; f += 1) {
      const F = active[f];
      const d = F.d, third = F.third, along = F.along;
      const loD = d === 0 ? lo0 : d === 1 ? lo1 : lo2, hiD = d === 0 ? hi0 : d === 1 ? hi1 : hi2;
      if (hiD + 1e-9 < F.midLo || loD - 1e-9 > F.midHi) continue;
      const loT = third === 0 ? lo0 : third === 1 ? lo1 : lo2, hiT = third === 0 ? hi0 : third === 1 ? hi1 : hi2;
      const i0 = Math.max(F.idxLo, Math.ceil(loT - 0.5 + eta) - 1);
      const i1 = Math.min(F.idxHi, Math.floor(hiT - 0.5 + eta) + 1);
      if (i0 > i1) continue;
      const e1 = along === 0 ? 1 : 0, e2 = along === 2 ? 1 : 2;
      const a1 = P[A + e1], a2 = P[A + e2], b1 = P[B + e1], b2 = P[B + e2], c1 = P[C + e1], c2 = P[C + e2];
      const det = (b1 - a1) * (c2 - a2) - (c1 - a1) * (b2 - a2);
      if (!(Math.abs(det) > 1e-12)) continue;
      const dLo = loD - 1e-9, dHi = hiD + 1e-9;
      const ad = P[A + along], bd = P[B + along], cd = P[C + along];
      for (let index = i0; index <= i1; index += 1) {
        const mids = F.mids[index];
        if (!mids) continue;
        const ids = F.ids[index];
        // The first midpoint at or above the triangle's lowest point along d.
        let s = 0, e = mids.length;
        while (s < e) {
          const k = (s + e) >> 1;
          if (mids[k] < dLo) s = k + 1;
          else e = k;
        }
        const pt = origin[third] + (index + 0.5 - eta) * h;
        for (; s < mids.length && mids[s] <= dHi; s += 1) {
          const pd = origin[d] + mids[s] * h;
          const p1 = e1 === d ? pd : pt, p2 = e1 === d ? pt : pd;
          const u = ((p1 - a1) * (c2 - a2) - (c1 - a1) * (p2 - a2)) / det;
          const v = ((b1 - a1) * (p2 - a2) - (p1 - a1) * (b2 - a2)) / det;
          if (u < 0 || v < 0 || u + v > 1) continue;
          addCrossing(X, heads, ids[s], ad + u * (bd - ad) + v * (cd - ad), touched);
        }
      }
    }
  }
}

/**
 * The solid cells when every face snaps to its nearest cell plane, as FDS
 * snaps an obstruction (FDS 6.11.1 read.f90 READ_OBST: NINT on each face,
 * and with THICKEN an element whose faces round to one plane takes the cell
 * holding its midpoint), for meshes of any shape. Plan 13.21 (item 9),
 * steps 1 to 9 (wiki/research/fire-calibration-plan-2026-11-11.md):
 *
 *   1. Lines along each axis through the cells' sample points: a cell's
 *      centre moved SNAP_ETA cells toward the origin on every axis.
 *   2. Each mesh's crossings with a line, found as volumeFractions finds a
 *      vertical ray's, sorted, merged within 1e-6 m and paired (an odd last
 *      crossing dropped and counted): intervals in cells, clipped to the grid.
 *   3. All meshes' intervals on a line merged where they overlap or touch.
 *   4. Gaps shorter than SNAP_GAP between two intervals joined; a gap open
 *      to an end of the line is never closed.
 *   5. Every cell whose sample lies in an interval is solid; an interval
 *      holding no sample is thin, and the cell holding its midpoint is solid
 *      (a midpoint on a plane takes the cell above it).
 *   6. Through a thin interval's midpoint, a line along each of the two
 *      other axes; a gap on it shorter than SNAP_GAP seals the cells whose
 *      samples it holds in the thin element's layer.
 *   7. The mask is the union of all of these.
 *   8. A solid cell whose total fraction is 0 (an element thinner than the
 *      sub-rays' spacing fell between them) takes the material of the mesh
 *      with the longest length l inside it on a line that sealed it, at
 *      fraction l / h, the largest l over its lines; written into `fraction`.
 *   9. Returns {solid, stats}: the cells solid by their sample, by the thin
 *      rule, by a closed gap (step 4) and by a thin element's own lines
 *      (step 6), those filled by step 8, odd lines by axis, and the time.
 */
export function snapNearest(grid, meshes, fraction) {
  const started = performance.now();
  const { nx, ny, nz, h, origin, axes } = grid;
  const n = [nx, ny, nz];
  const stride = [1, nx, nx * ny];
  const touch = 1e-6 / h; // the voxeliser's 1e-6 m (volumeFractions), in cells
  const S = { solid: new Uint8Array(grid.cells), why: new Uint8Array(grid.cells), fraction, best: new Map(), meshes };
  const stats = { bySample: 0, byThin: 0, byGap: 0, byThinLines: 0, filled: 0, unfilled: 0, odd: [0, 0, 0], oddThin: [0, 0, 0], lines: 0, thinLines: 0, ms: 0 };
  // The meshes in the grid's local axes, once.
  const local = meshes.map((mesh) => {
    const P = mesh.positions;
    const out = new Float64Array(P.length);
    for (let v = 0; v < P.length; v += 3) {
      out[v] = P[v + axes[0]];
      out[v + 1] = P[v + axes[1]];
      out[v + 2] = P[v + axes[2]];
    }
    return out;
  });
  const X = crossingStore();

  // Steps 1 and 2: each mesh's intervals on every line along each axis; a line's key is q + n[e1] r.
  const lines = ACROSS.map(([e1, e2]) => new Array(n[e1] * n[e2]));
  const heads = ACROSS.map(([e1, e2]) => new Int32Array(n[e1] * n[e2]).fill(-1));
  const touched = [[], [], []];
  for (let m = 0; m < meshes.length; m += 1) {
    X.used = 0;
    crossMesh(local[m], meshes[m].indices, origin, h, n, heads, touched, X);
    for (let d = 0; d < 3; d += 1) {
      for (const key of touched[d]) stats.odd[d] += lineIntervals(X, heads[d], key, origin[d], h, n[d], m, (lines[d][key] ||= []));
      touched[d].length = 0;
    }
  }

  // Steps 3 to 5 on each line.
  const thin = []; // (d, q, r, midpoint)
  for (let d = 0; d < 3; d += 1) {
    const [e1, e2] = ACROSS[d];
    for (let key = 0; key < lines[d].length; key += 1) {
      const flat = lines[d][key];
      if (!flat || !flat.length) continue;
      stats.lines += 1;
      const q = key % n[e1], r = Math.floor(key / n[e1]);
      snapLine(S, flat, d, q, r, q * stride[e1] + r * stride[e2], n[d], stride[d], touch, thin);
    }
  }

  // Step 6: through each thin interval's midpoint, a line along each other axis. The lines form families
  // (axis along, axis of the midpoint), each by its index on the third axis and sorted by midpoint.
  const families = new Map();
  for (let t = 0; t < thin.length; t += 4) {
    const d = thin[t], q = thin[t + 1], r = thin[t + 2], mid = thin[t + 3];
    const [e1, e2] = ACROSS[d];
    for (const along of [e1, e2]) {
      const third = along === e1 ? e2 : e1;
      const index = third === e1 ? q : r;
      const fam = along * 3 + d;
      let rows = families.get(fam);
      if (!rows) families.set(fam, (rows = new Map()));
      let row = rows.get(index);
      if (!row) rows.set(index, (row = new Set()));
      row.add(mid);
    }
  }
  const thinLines = []; // by id: {along, d, third, index, layer, flat}
  const sorted = [];
  for (const [fam, rows] of families) {
    const along = Math.floor(fam / 3), d = fam % 3, third = 3 - along - d;
    const F = { along, d, third, mids: new Array(n[third]), ids: new Array(n[third]), idxLo: Infinity, idxHi: -Infinity, midLo: Infinity, midHi: -Infinity };
    for (const [index, row] of rows) {
      const mids = Float64Array.from(row).sort();
      const ids = new Int32Array(mids.length);
      for (let s = 0; s < mids.length; s += 1) {
        ids[s] = thinLines.length;
        thinLines.push({ along, d, third, index, layer: Math.min(n[d] - 1, Math.max(0, Math.floor(mids[s] + SNAP_ETA))), flat: [] });
      }
      F.mids[index] = mids;
      F.ids[index] = ids;
      F.idxLo = Math.min(F.idxLo, index);
      F.idxHi = Math.max(F.idxHi, index);
      F.midLo = Math.min(F.midLo, mids[0]);
      F.midHi = Math.max(F.midHi, mids[mids.length - 1]);
    }
    sorted.push(F);
  }
  stats.thinLines = thinLines.length;
  if (thinLines.length) {
    const thinHeads = new Int32Array(thinLines.length).fill(-1);
    const thinTouched = [];
    for (let m = 0; m < meshes.length; m += 1) {
      const P = local[m];
      // The families whose lines this mesh's box can reach.
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (let v = 0; v < P.length; v += 3) {
        for (let e = 0; e < 3; e += 1) {
          const x = (P[v + e] - origin[e]) / h;
          if (x < lo[e]) lo[e] = x;
          if (x > hi[e]) hi[e] = x;
        }
      }
      const active = sorted.filter((F) => hi[F.d] >= F.midLo - 1e-9 && lo[F.d] <= F.midHi + 1e-9 && hi[F.third] >= F.idxLo && lo[F.third] <= F.idxHi + 1);
      if (!active.length) continue;
      X.used = 0;
      crossThinLines(P, meshes[m].indices, origin, h, active, thinHeads, thinTouched, X);
      for (const id of thinTouched) {
        const L = thinLines[id];
        stats.oddThin[L.along] += lineIntervals(X, thinHeads, id, origin[L.along], h, n[L.along], m, L.flat);
      }
      thinTouched.length = 0;
    }
    for (const L of thinLines) {
      if (L.flat.length < 6) continue;
      const merged = unionOf(L.flat, touch);
      const base = L.layer * stride[L.d] + L.index * stride[L.third];
      for (let s = 2; s < merged.length; s += 2) {
        const b1 = merged[s - 1], a2 = merged[s];
        if (!(a2 - b1 < SNAP_GAP)) continue;
        const p0 = firstSample(b1), p1 = lastSample(a2);
        for (let p = Math.max(0, p0); p <= Math.min(n[L.along] - 1, p1); p += 1) sealCell(S, base + p * stride[L.along], 8, L.flat, p);
      }
    }
  }

  // Step 8: a solid cell that holds no fraction takes the longest length of one mesh on a line that sealed it.
  for (const [c, [len, material]] of S.best) {
    if (len > 0 && material >= 0) {
      fraction[c * MATERIALS + material] = Math.min(1, len);
      stats.filled += 1;
    } else stats.unfilled += 1;
  }
  const why = S.why;
  for (let c = 0; c < grid.cells; c += 1) {
    const w = why[c];
    if (!w) continue;
    if (w & 1) stats.bySample += 1;
    if (w & 2) stats.byThin += 1;
    if (w & 4) stats.byGap += 1;
    if (w & 8) stats.byThinLines += 1;
  }
  stats.ms = performance.now() - started;
  return { solid: S.solid, stats };
}

/** Rays per cell side so that rays are at most `spacing` apart (thin walls are not missed). */
export function raysFor(grid, spacing = 0.05) {
  return Math.max(2, Math.ceil(grid.h / spacing));
}

/**
 * The room-contents cells (paper section 4.2.1, "Modeling of interior
 * fuel"): gas cells resting on a solid with a solid at most `ceiling` metres
 * above, and the `layers` - 1 gas cells over them.
 */
export function interiorCells(grid, fraction, { ceiling = 5, layers = 2, solidMask = occupancy(grid, fraction) } = {}) {
  const { nx, ny, nz, h } = grid;
  const solid = (i, j, k) => solidMask[i + nx * (j + ny * k)] === 1;
  const reach = Math.max(1, Math.round(ceiling / h));
  const cells = [];
  for (let k = 0; k < nz; k += 1) {
    for (let i = 0; i < nx; i += 1) {
      for (let j = 1; j < ny; j += 1) {
        if (solid(i, j, k) || !solid(i, j - 1, k)) continue;
        let covered = false;
        for (let up = j + 1; up < Math.min(ny, j + reach + 1); up += 1) {
          if (solid(i, up, k)) {
            covered = true;
            break;
          }
        }
        if (!covered) continue;
        for (let d = 0; d < layers && j + d < ny && !solid(i, j + d, k); d += 1) cells.push(i + nx * (j + d + ny * k));
      }
    }
  }
  return cells;
}

/**
 * Paper Eqs. 3 to 5: total contents mass M = q A / Delta h_eff over the floor
 * area A of the interior cells, spread as m_i ~ N(mu, sigma^2), mu = M / N,
 * cut at zero (a cell cannot hold negative fuel). Returns per-cell masses (kg)
 * and the totals.
 */
export function interiorFuel(grid, cells, { fireLoad = 780e6, heatOfCombustion = 17.5e6, spread = 0.3, layers = 2, seed = 1 } = {}) {
  const area = (cells.length / Math.max(1, layers)) * grid.h * grid.h;
  const energy = fireLoad * area;
  const mass = energy / heatOfCombustion;
  const mu = cells.length ? mass / cells.length : 0;
  const sigma = spread * mu;
  const random = rng(seed);
  const masses = new Float32Array(cells.length);
  let total = 0;
  for (let q = 0; q < cells.length; q += 1) {
    masses[q] = Math.max(0, mu + sigma * normal(random));
    total += masses[q];
  }
  // Cutting draws at zero raises the expected total above M; rescaled, the
  // contents hold exactly the paper's budget (Eq. 4).
  if (total > 0) {
    const scale = mass / total;
    for (let q = 0; q < cells.length; q += 1) masses[q] *= scale;
    total = mass;
  }
  return { masses, area, energy, mass, total, mu, sigma };
}
