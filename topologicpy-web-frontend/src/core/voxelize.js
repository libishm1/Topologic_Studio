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
 * cell size `cell`, or coarser when that would exceed `maxCells`. It reaches
 * `top` (local up axis, m) at least: with only a floor in the box it ended at
 * people's knees, and every head over it read clear air.
 */
export function gridFor(meshes, { upAxis = "y", cell = 0.3, margin = 2, headroom = 2, maxCells = 60000, bounds = null, top = -Infinity } = {}) {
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
  if (top > hi[1]) hi[1] = top;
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
  const columns = nx * S, rows = nz * S;
  // Sub-ray offsets inside a cell, nudged off the cell's symmetric points so a
  // ray rarely runs exactly along a triangle edge of an axis-aligned model.
  const offset = (s) => (s + 0.5) / S + 0.0137 / S;
  const rayA = Float64Array.from({ length: columns }, (_, I) => origin[0] + (Math.floor(I / S) + offset(I % S)) * h);
  const rayC = Float64Array.from({ length: rows }, (_, K) => origin[2] + (Math.floor(K / S) + offset(K % S)) * h);
  const weight = 1 / (S * S * h);
  // A mesh's crossings, one list a ray through the arrays: a crossing's height
  // and sign, and the next one of its ray (-1 at the end). `hit` holds the
  // rays in the order first crossed, the order their lengths are summed in.
  const first = new Int32Array(columns * rows).fill(-1), last = new Int32Array(columns * rows), hit = new Int32Array(columns * rows);
  let room = 1 << 14;
  let height = new Float64Array(room), sign = new Int8Array(room), next = new Int32Array(room);
  // The length of a ray inside a mesh of material m, from height a to height b, over the cells of its column.
  const fill = (i, k, m, a, b) => {
    const y0 = (a - origin[1]) / h;
    const y1 = (b - origin[1]) / h;
    const j0 = Math.max(0, Math.floor(y0));
    const j1 = Math.min(ny - 1, Math.floor(y1));
    for (let j = j0; j <= j1; j += 1) {
      const overlap = Math.min(y1, j + 1) - Math.max(y0, j);
      if (overlap <= 0) continue;
      fraction[(i + nx * (j + ny * k)) * MATERIALS + m] += overlap * h * weight;
    }
  };

  for (const mesh of meshes) {
    const P = mesh.positions;
    const ix = mesh.indices;
    const m = mesh.material;
    let crossings = 0, hits = 0;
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
      const K1 = Math.min(rows - 1, Math.floor(((Math.max(ac, bc, cc) - origin[2]) / h) * S - 0.5 - 0.0137) + 1);
      for (let I = I0; I <= I1; I += 1) {
        const pa = rayA[I];
        for (let K = K0; K <= K1; K += 1) {
          const pc = rayC[K];
          // Barycentric coordinates of the ray's foot in the triangle's plan.
          const u = ((pa - ax) * (cc - ac) - (cx - ax) * (pc - ac)) / det;
          const v = ((bx - ax) * (pc - ac) - (pa - ax) * (bc - ac)) / det;
          if (u < 0 || v < 0 || u + v > 1) continue;
          if (crossings === room) {
            room *= 2;
            const grown = [new Float64Array(room), new Int8Array(room), new Int32Array(room)];
            grown[0].set(height);
            grown[1].set(sign);
            grown[2].set(next);
            [height, sign, next] = grown;
          }
          height[crossings] = ab + u * (bb - ab) + v * (cb - ab);
          // With the crossing, its sign: the triangle's facing along the ray (det's sign).
          sign[crossings] = det > 0 ? 1 : -1;
          next[crossings] = -1;
          const key = I + columns * K;
          if (first[key] < 0) {
            first[key] = crossings;
            hit[hits] = key;
            hits += 1;
          } else next[last[key]] = crossings;
          last[key] = crossings;
          crossings += 1;
        }
      }
    }
    for (let r = 0; r < hits; r += 1) {
      const key = hit[r], one = first[key], two = next[one];
      first[key] = -1;
      if (two < 0) continue; // a single crossing encloses nothing
      const I = key % columns;
      const K = Math.floor(key / columns);
      const i = Math.floor(I / S);
      const k = Math.floor(K / S);
      // Into one face and out of another, as most rays go: the length between them.
      if (next[two] < 0 && sign[one] !== sign[two]) {
        fill(i, k, m, Math.min(height[one], height[two]), Math.max(height[one], height[two]));
        continue;
      }
      const list = [];
      for (let q = one; q >= 0; q = next[q]) list.push([height[q], sign[q]]);
      list.sort((p, q) => p[0] - q[0]);
      // Two triangles sharing an edge the ray passes through give one crossing:
      // merged only when they face the same way. Two closed solids stacked face
      // to face give two opposite crossings at one height, which cancel; plain
      // parity merged them into one and dropped the upper solid.
      const merged = [];
      for (const [y, sg] of list) {
        const before = merged[merged.length - 1];
        if (before && y - before[0] <= 1e-6 && before[1] === sg) continue;
        merged.push([y, sg]);
      }
      // Inside where the running sum of signs is not zero (either winding). A
      // column whose signs do not sum to zero (an open or mis-wound mesh) falls
      // back to parity over the crossings, as before.
      let ys = [];
      let sum = 0;
      for (const [, sg] of merged) sum += sg;
      if (sum === 0) {
        let run = 0;
        for (const [y, sg] of merged) {
          const was = run;
          run += sg;
          if (was === 0 && run !== 0) ys.push(y);
          else if (was !== 0 && run === 0) ys.push(y);
        }
      } else {
        for (const [y] of list) if (!ys.length || y - ys[ys.length - 1] > 1e-6) ys.push(y);
      }
      for (let q = 0; q + 1 < ys.length; q += 2) fill(i, k, m, ys[q], ys[q + 1]);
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
 * `strictSeal` (off by default, TASK-040): when true, a cell in
 * [THIN_FRACTION, SOLID_FRACTION) seals only on a true 1-D normal crest
 * (neither neighbour along that axis >= SOLID_FRACTION, and strictly larger
 * than both neighbours or the lower cell of an exact 2-cell equal split), so
 * a flat partial-wall overhang next to an already-solid thick wall does not
 * seal via in-plane tangent equality; a second pass closes any 1-cell corner
 * junction with fraction >= THIN_FRACTION that sits between two solid cells
 * on opposite sides of an axis (such as a thin front wall meeting a shifted
 * thick side wall).
 */
export function occupancy(grid, fraction, { strictSeal = false } = {}) {
  const { nx, ny, nz } = grid;
  const total = new Float32Array(grid.cells);
  for (let c = 0; c < grid.cells; c += 1) total[c] = solidFraction(fraction, c);
  const solid = new Uint8Array(grid.cells);
  const f = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz ? 0 : total[i + nx * (j + ny * k)]);
  const EPS = 1e-6;
  const crest1D = (v, a, b, b2) => {
    if (a >= SOLID_FRACTION || b >= SOLID_FRACTION) return false;
    if (v > a + EPS && v > b + EPS) return true;
    return Math.abs(v - b) <= EPS && a < v - EPS && b2 < v - EPS;
  };
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        const c = i + nx * (j + ny * k);
        const v = total[c];
        if (v >= SOLID_FRACTION) solid[c] = 1;
        else if (v >= THIN_FRACTION) {
          const peak = strictSeal
            ? crest1D(v, f(i - 1, j, k), f(i + 1, j, k), f(i + 2, j, k)) ||
              crest1D(v, f(i, j - 1, k), f(i, j + 1, k), f(i, j + 2, k)) ||
              crest1D(v, f(i, j, k - 1), f(i, j, k + 1), f(i, j, k + 2))
            : (v >= f(i - 1, j, k) && v >= f(i + 1, j, k)) ||
              (v >= f(i, j - 1, k) && v >= f(i, j + 1, k)) ||
              (v >= f(i, j, k - 1) && v >= f(i, j, k + 1));
          if (peak) solid[c] = 1;
        } else if (v > 0) {
          // Split between this cell and a neighbour across the element (the
          // other side holds less): the larger half seals.
          for (const [a, b, b2] of [
            [f(i - 1, j, k), f(i + 1, j, k), f(i + 2, j, k)],
            [f(i, j - 1, k), f(i, j + 1, k), f(i, j + 2, k)],
            [f(i, j, k - 1), f(i, j, k + 1), f(i, j, k + 2)],
          ]) {
            const partner = Math.max(a, b);
            if (strictSeal) {
              if (Math.min(a, b) < v - EPS && partner < THIN_FRACTION && v + partner >= THIN_FRACTION && (v > partner + EPS || (Math.abs(b - partner) <= EPS && b2 < v - EPS))) {
                solid[c] = 1;
                break;
              }
            } else if (Math.min(a, b) < v && partner < THIN_FRACTION && v + partner >= THIN_FRACTION && (v > partner || b === partner)) {
              solid[c] = 1;
              break;
            }
          }
        }
      }
    }
  }
  if (strictSeal) {
    const s = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz ? 0 : solid[i + nx * (j + ny * k)]);
    const bridge = [];
    for (let k = 0; k < nz; k += 1) {
      for (let j = 0; j < ny; j += 1) {
        for (let i = 0; i < nx; i += 1) {
          const c = i + nx * (j + ny * k);
          if (solid[c] || total[c] < THIN_FRACTION) continue;
          if ((s(i - 1, j, k) && s(i + 1, j, k)) || (s(i, j - 1, k) && s(i, j + 1, k)) || (s(i, j, k - 1) && s(i, j, k + 1))) {
            bridge.push(c);
          }
        }
      }
    }
    for (const c of bridge) solid[c] = 1;
  }
  return solid;
}

/**
 * Openings snapped as FDS snaps a HOLE (FDS work list, 2026-12-01; the hole
 * rule of plan 13.21, item 9, without its full re-voxelisation): after
 * occupancy, each opening box clears the solid cells it covers, its edges
 * rounded to the nearest cell plane across the opening (FDS read.f90: NINT on
 * each face), and every cell it touches through the wall's thickness (its
 * thinnest axis). The seal rule alone narrows an opening by a cell, or a cell
 * per side: Steckler's 0.74 m door is 0.40 m wide on 0.20 m cells.
 *
 * boxes: [lo0, hi0, lo1, hi1, lo2, hi2] in the grid's local axes, metres. A
 * box thicker than `maxThickness` through its thinnest axis (an opening in a
 * wall not aligned with the grid: its box spans a wedge of the wall) is
 * skipped. The thinnest axis is taken as the wall's, so a hole narrower than
 * its wall is thick opens across its narrow side (doors are wider than walls).
 * Cleared cells lose their fractions too. Changes `solid` and
 * `fraction` in place; returns {opened, cleared, narrow, skipped}: openings
 * that opened cells, cells cleared, openings narrower than half a cell (closed,
 * as in FDS), boxes skipped and boxes outside the grid (one clipped round
 * the fire).
 *
 * `keepJambs` (off by default, FDS's own rounding): the box is deeper than most
 * walls, so where a partition meets the wall at the jamb its end lies in the
 * box, and clearing it cut a slot into the room behind it. With it on, a solid
 * cell in an outer column of the opening stays when the cell beside it, just
 * outside the opening, was open before any hole was cut, and what it is part
 * of runs on past the box. The wall's own cells have wall beside them and are
 * cleared, so the door keeps its width in it.
 */
export function snapHoles(grid, solid, fraction, boxes, { maxThickness = 0.6, keepJambs = false } = {}) {
  const { nx, ny, nz, h, origin } = grid;
  const before = keepJambs ? solid.slice() : null;
  const n = [nx, ny, nz];
  const out = { opened: 0, cleared: 0, narrow: 0, skipped: 0, outside: 0 };
  for (const b of boxes) {
    const size = [b[1] - b[0], b[3] - b[2], b[5] - b[4]];
    // Through the wall: the thinner horizontal side (y is up), so a low
    // opening no longer counts as cut through the floor; through the floor
    // only for a hatch, thinner than it is wide both ways (each over 0.4 m).
    const flat = size[0] <= size[2] ? 0 : 2;
    const through = size[1] < size[flat] && size[0] > 0.4 && size[2] > 0.4 ? 1 : flat;
    if (size[through] > maxThickness) {
      out.skipped += 1;
      continue;
    }
    const lo = [0, 0, 0], hi = [0, 0, 0];
    for (let e = 0; e < 3; e += 1) {
      const a = (b[2 * e] - origin[e]) / h, z = (b[2 * e + 1] - origin[e]) / h;
      // Across the opening, the nearest plane; through the wall, every cell touched.
      [lo[e], hi[e]] = e === through ? [Math.floor(a + 1e-6), Math.ceil(z - 1e-6)] : [Math.round(a), Math.round(z)];
    }
    if (hi.some((x, e) => x <= 0 || lo[e] >= n[e])) {
      out.outside += 1;
      continue;
    }
    for (let e = 0; e < 3; e += 1) {
      lo[e] = Math.max(0, lo[e]);
      hi[e] = Math.min(n[e], hi[e]);
    }
    if (hi.some((x, e) => x <= lo[e])) {
      out.narrow += 1;
      continue;
    }
    // A door mesh sunk into the slab (some exporters do) must not cut the
    // slab: start at the first height where the cells either side of the wall,
    // at the opening's middle, are not both solid (the rooms' floor level).
    const across = through === 0 ? 2 : 0;
    const mid = through === 1 ? 0 : Math.min(n[across] - 1, Math.max(0, Math.floor((lo[across] + hi[across] - 1) / 2)));
    const side = (t, j) => {
      if (t < 0 || t >= n[through]) return false;
      const ii = through === 0 ? t : mid, kk = through === 0 ? mid : t;
      return solid[ii + nx * (j + ny * kk)] === 1;
    };
    // Never past the opening's middle: a slot whose through axis is wrong
    // (narrower than the wall is thick) has wall on both sides all the way up.
    const sinkTop = Math.floor((lo[1] + hi[1]) / 2);
    while (through !== 1 && lo[1] < sinkTop && side(lo[through] - 1, lo[1]) && side(hi[through], lo[1])) lo[1] += 1;
    const beside = across === 0 ? 1 : nx * ny, deep = across === 0 ? nx * ny : 1;
    const partition = (a, t, c) => {
      if (!before || through === 1) return false;
      const end = (a === lo[across] && a > 0 && !before[c - beside]) || (a === hi[across] - 1 && a < n[across] - 1 && !before[c + beside]);
      // It runs on past the box: a post between two doors does not.
      return end && ((lo[through] > 0 && before[c + (lo[through] - 1 - t) * deep]) || (hi[through] < n[through] && before[c + (hi[through] - t) * deep])) === 1;
    };
    let cleared = 0;
    for (let k = lo[2]; k < hi[2]; k += 1) {
      for (let j = lo[1]; j < hi[1]; j += 1) {
        for (let i = lo[0]; i < hi[0]; i += 1) {
          const c = i + nx * (j + ny * k);
          if (!solid[c] || partition(across === 0 ? i : k, across === 0 ? k : i, c)) continue;
          solid[c] = 0;
          fraction.fill(0, c * MATERIALS, (c + 1) * MATERIALS);
          cleared += 1;
        }
      }
    }
    out.cleared += cleared;
    out.opened += cleared > 0;
  }
  return out;
}

/** Rays per cell side so that rays are at most `spacing` apart (thin walls are not missed). */
export function raysFor(grid, spacing = 0.05) {
  return Math.max(2, Math.ceil(grid.h / spacing));
}

/**
 * The room-contents cells (paper section 4.2.1, "Modeling of interior
 * fuel"): gas cells resting on a solid with a solid at most `ceiling` metres
 * above and at least `headroom` (2 m) of gas between, and the `layers` - 1
 * gas cells over them. A floor and a ceiling each snap to a cell, so a room can
 * measure a cell less than it is: `snap` (0 by default) is how much the
 * measured height may lack, m. `inside`, if given, tells whether a cell is
 * indoors; contents stand in no other (fireSetup.js indoors).
 */
export function interiorCells(grid, fraction, { ceiling = 5, layers = 2, solidMask = occupancy(grid, fraction), headroom = 2.0, snap = 0, inside = null } = {}) {
  const { nx, ny, nz, h } = grid;
  const solid = (i, j, k) => solidMask[i + nx * (j + ny * k)] === 1;
  const reach = Math.max(1, Math.round(ceiling / h));
  const cells = [];
  for (let k = 0; k < nz; k += 1) {
    for (let i = 0; i < nx; i += 1) {
      for (let j = 1; j < ny; j += 1) {
        if (solid(i, j, k) || !solid(i, j - 1, k)) continue;
        // Covered, with at least `headroom` of gas over the floor: a plenum
        // over a suspended ceiling or a stair tread under the next is not a
        // room's floor (it doubled the floor area and fuel under ceilings).
        let covered = false;
        for (let up = j + 1; up < Math.min(ny, j + reach + 1); up += 1) {
          if (solid(i, up, k)) {
            covered = (up - j) * h >= headroom - snap - 1e-9;
            break;
          }
        }
        if (!covered || (inside && !inside(i + nx * (j + ny * k)))) continue;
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
