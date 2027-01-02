/**
 * How the app sets a fire run up from a building (flamescapesRun.js
 * buildScene, setup "app"): how far up the fire grid reaches, which cells shut
 * doors and windows close, where the first item stands, which floor is
 * indoors, and which cell a place beside a wall reads.
 *
 * None of it is used without setup "app": a published run keeps the set-up it
 * was made with.
 */
import { SegmentIndex, sectionAt } from "./lattice.js";
import { MATERIAL, MATERIALS, THIN_FRACTION, solidFraction, volumeFractions } from "./voxelize.js";

const median = (list) => (list.length ? list.sort((p, q) => p - q)[Math.floor(list.length / 2)] : null);

/**
 * What stands over a fire, read from the model's own triangles before the box
 * is cut: straight up from the fire's point and from points a metre and a half
 * apart round it, out to a third of `side`.
 *
 * @returns {{over: number|null, most: number|null, next: number|null}} heights in the grid's frame.
 *          over: the first cover more than a metre over the fire, its ceiling or roof (its neighbours' where at least
 *          half of the eight nearest points have one, as under a rooflight); null under the open sky.
 *          most: the first cover over most of the ground round it, a hall beside the fire's room.
 *          next: the cover over the storey above.
 */
export function coversOver(meshes, axes, f, side) {
  const [h0, up, h1] = axes;
  const m = Math.max(1, Math.floor(side / 3));
  // Off the fire's point by a hair, so that a ray seldom runs along an edge.
  const X = [f[0] + 1.3e-4], Z = [f[2] + 2.1e-4], near = [false];
  for (let a = -m; a <= m; a += 1) {
    for (let b = -m; b <= m; b += 1) {
      if (!a && !b) continue;
      X.push(X[0] + 1.5 * a);
      Z.push(Z[0] + 1.5 * b);
      near.push(Math.abs(a) <= 1 && Math.abs(b) <= 1);
    }
  }
  const hits = X.map(() => []);
  const reach = 1.5 * m + 0.01;
  for (const { positions: P, indices: ix } of meshes) {
    for (let t = 0; t + 2 < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      if (!(Math.max(P[a + up], P[b + up], P[c + up]) >= f[1] + 1)) continue;
      const ax = P[a + h0], az = P[a + h1], bx = P[b + h0], bz = P[b + h1], cx = P[c + h0], cz = P[c + h1];
      const x0 = Math.min(ax, bx, cx), x1 = Math.max(ax, bx, cx), z0 = Math.min(az, bz, cz), z1 = Math.max(az, bz, cz);
      if (x1 < X[0] - reach || x0 > X[0] + reach || z1 < Z[0] - reach || z0 > Z[0] + reach) continue;
      const det = (bx - ax) * (cz - az) - (cx - ax) * (bz - az);
      if (!(Math.abs(det) > 1e-12)) continue;
      for (let q = 0; q < X.length; q += 1) {
        const x = X[q], z = Z[q];
        if (x < x0 || x > x1 || z < z0 || z > z1) continue;
        const u = ((x - ax) * (cz - az) - (cx - ax) * (z - az)) / det, v = ((bx - ax) * (z - az) - (x - ax) * (bz - az)) / det;
        if (u < 0 || v < 0 || u + v > 1) continue;
        const y = P[a + up] + u * (P[b + up] - P[a + up]) + v * (P[c + up] - P[a + up]);
        if (y > f[1] + 1) hits[q].push(y);
      }
    }
  }
  const nexts = [];
  for (const list of hits) {
    list.sort((p, q) => p - q);
    // The storey over: the first gap of standing height above the first cover.
    for (let q = 0; q + 1 < list.length; q += 1) {
      if (list[q + 1] - list[q] >= 1.8) {
        nexts.push(list[q + 1]);
        break;
      }
    }
  }
  const firsts = hits.filter((l) => l.length).map((l) => l[0]);
  const round = hits.filter((l, q) => near[q] && l.length).map((l) => l[0]);
  return {
    over: hits[0][0] ?? (round.length >= 4 ? median(round) : null),
    most: firsts.length >= hits.length / 2 ? median(firsts) : null,
    next: median(nexts),
  };
}

/**
 * Whether an upright surface of the model (a wall, a pane or a shut door)
 * stands between two points in plan at one height: sight(y, a, c, a2, c2), in
 * the grid's axes, true when nothing does. The model's outline is cut once per
 * quarter metre of height and kept, as the walking graph does for its links.
 *
 * `shut` holds the shut doors, a door's meshes each. From a point inside a
 * shut leaf the leaves hide nothing: a place in the doorway has the air on
 * either side of it, and with its own door in the way it read none.
 */
export function sightThrough(meshes, axes, shut = []) {
  // Not one drawn open with its frame: that box reaches well into the rooms.
  const leaves = shut.map((g) => plateOf(g, axes)).filter((l) => l && l.thick <= 0.4);
  const outline = (list) => {
    const cuts = new Map();
    return (y, a, c, a2, c2) => {
      const key = Math.round(y * 4);
      let cut = cuts.get(key);
      if (!cut) cuts.set(key, (cut = new SegmentIndex(sectionAt(list, key / 4 + 0.0137, axes[1], axes[0], axes[2]), 1)));
      return !cut.crosses(a, c, a2, c2);
    };
  };
  const all = outline([...meshes, ...shut.flat()]), noDoors = leaves.length ? outline(meshes) : all;
  const within = (v, u, [lo, hi]) => v[0] * u[0] + v[1] * u[1] + v[2] * u[2] > lo - 0.05 && v[0] * u[0] + v[1] * u[1] + v[2] * u[2] < hi + 0.05;
  const inLeaf = (v) => leaves.some((l) => within(v, l.a, l.sa) && within(v, l.b, l.sb) && within(v, l.n, [l.mid - l.thick / 2, l.mid + l.thick / 2]));
  return (y, a, c, a2, c2) => all(y, a, c, a2, c2) || (leaves.length > 0 && inLeaf([a, y, c]) && noDoors(y, a, c, a2, c2));
}

/**
 * The open cell that stands for a point: its own, else the nearest open one in
 * its column (`rows`, in that order), else, the column being solid (a wall
 * drawn a cell thick swallows the 0.2 m of floor beside it), the nearest open
 * cell within two cells in plan that no wall of the model hides from the
 * point. Never one in the grid's outer layer, which the solver holds at clean
 * outside air. -1 when there is none.
 */
export function openCellAt(grid, isSolid, sight, [a, b, c], rows = [0, -1, 1, -2, 2]) {
  const { nx, ny, nz, h, origin: o } = grid;
  const i = Math.floor((a - o[0]) / h), j = Math.floor((b - o[1]) / h), k = Math.floor((c - o[2]) / h);
  const inside = (x, z) => x > 0 && z > 0 && x < nx - 1 && z < nz - 1;
  if (!inside(i, k)) return -1;
  for (const dj of rows) {
    if (j + dj < 0 || j + dj >= ny - 1) continue;
    const cell = i + nx * (j + dj + ny * k);
    if (!isSolid(cell)) return cell;
  }
  const near = [];
  for (let dk = -2; dk <= 2; dk += 1) {
    for (let di = -2; di <= 2; di += 1) {
      const x = i + di, z = k + dk;
      if ((!di && !dk) || !inside(x, z)) continue;
      const p = o[0] + (x + 0.5) * h, q = o[2] + (z + 0.5) * h;
      near.push([Math.hypot(p - a, q - c), x, z, p, q]);
    }
  }
  near.sort((p, q) => p[0] - q[0]);
  for (const [, x, z, p, q] of near) {
    for (const dj of rows.slice(0, 3)) {
      if (j + dj < 0 || j + dj >= ny - 1) continue;
      const cell = x + nx * (j + dj + ny * z);
      if (!isSolid(cell) && sight(b, a, c, p, q)) return cell;
    }
  }
  return -1;
}

/**
 * Where the first item stands: the contents cell, or without contents the
 * floor cell, nearest the place picked among the open cells joined to it
 * within 3 m, so never behind a wall, on the roof or on the storey below. It
 * stands on its floor, not on the contents it replaces. -1 when the place has
 * no floor on the grid: then the run says so.
 *
 * @param {number[]} f  the fire's point in the grid's axes, `lift` metres over its floor
 * @param {object} opts  reach: how far the item may stand from it (m); step: how far its floor may lie over or
 *                       under the fire's own (m), with half a cell for the snapping
 */
export function placeItem(grid, solid, contents, sight, f, { reach = 3, lift = 0.75, step = 0.35 } = {}) {
  const { nx, ny, nz, h, origin: o } = grid;
  const start = openCellAt(grid, (c) => solid[c] === 1, sight, f, [0, 1, 2, 3]);
  if (start < 0) return -1;
  const isContents = new Set(contents);
  const fi = (f[0] - o[0]) / h, fk = (f[2] - o[2]) / h;
  const clear = Math.max(1, Math.round(1.5 / h));
  const steps = Math.ceil(reach / h);
  const seen = new Map([[start, 0]]);
  let best = -1, bestD = Infinity, floor = -1, floorD = Infinity;
  for (const [cell, n] of seen) {
    const i = cell % nx, j = Math.floor(cell / nx) % ny, k = Math.floor(cell / (nx * ny));
    const base = o[1] + j * h;
    if (j > 0 && solid[cell - nx] && Math.abs(base - (f[1] - lift)) < step + 0.5 * h) {
      // A cell seen from the place comes before any round a corner or through a door.
      const hidden = !sight(f[1], f[0], f[2], o[0] + (i + 0.5) * h, o[2] + (k + 0.5) * h);
      const d = (i + 0.5 - fi) ** 2 + (k + 0.5 - fk) ** 2 + (hidden ? 1e6 : 0);
      let open = true;
      for (let up = 1; up <= clear && open; up += 1) if (j + up >= ny || solid[cell + up * nx]) open = false;
      if (open && isContents.has(cell) && d < bestD) [best, bestD] = [cell, d];
      if (j + 1 < ny && !solid[cell + nx] && d < floorD) [floor, floorD] = [cell, d];
    }
    if (n >= steps) continue;
    for (const [di, dj, dk] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
      const x = i + di, y = j + dj, z = k + dk;
      if (x < 1 || y < 0 || z < 1 || x >= nx - 1 || y >= ny - 1 || z >= nz - 1) continue;
      const c = x + nx * (y + ny * z);
      if (!solid[c] && !seen.has(c)) seen.set(c, n + 1);
    }
  }
  // Contents within three cells, else the nearest floor.
  return best >= 0 && bestD <= 9 ? best : floor;
}

/**
 * What the box cut off a clipped grid, for `indoors`: on which of its four
 * sides in plan the building goes on past it, and over which columns something
 * stands higher than its top. Neither is open sky.
 *
 * @param {Array} meshes  the whole model, before the clip
 * @param {{lo: number[], hi: number[]}} box  the box, in the grid's axes
 * @returns {{sides: boolean[], over: Uint8Array}}  sides: low and high on the first axis, then on the third; over: nx x nz
 */
export function cutOff(meshes, grid, box) {
  const { nx, ny, nz, h, origin: o, axes: [h0, up, h1] } = grid;
  const top = o[1] + ny * h;
  const sides = [false, false, false, false], over = new Uint8Array(nx * nz);
  for (const { positions: P, indices: ix } of meshes) {
    for (let v = 0; v + 2 < P.length; v += 3) {
      if (P[v + h0] < box.lo[0] - h) sides[0] = true;
      else if (P[v + h0] > box.hi[0] + h) sides[1] = true;
      if (P[v + h1] < box.lo[2] - h) sides[2] = true;
      else if (P[v + h1] > box.hi[2] + h) sides[3] = true;
    }
    for (let t = 0; t + 2 < ix.length; t += 3) {
      const a = ix[t] * 3, b = ix[t + 1] * 3, c = ix[t + 2] * 3;
      if (!(Math.max(P[a + up], P[b + up], P[c + up]) > top)) continue;
      // In cells, so that the middle of column i is at i.
      const [ax, bx, cx] = [a, b, c].map((q) => (P[q + h0] - o[0]) / h - 0.5), [az, bz, cz] = [a, b, c].map((q) => (P[q + h1] - o[2]) / h - 0.5);
      const det = (bx - ax) * (cz - az) - (cx - ax) * (bz - az);
      if (!(Math.abs(det) > 1e-9)) continue;
      const x1 = Math.min(nx - 1, Math.floor(Math.max(ax, bx, cx))), z1 = Math.min(nz - 1, Math.floor(Math.max(az, bz, cz)));
      for (let k = Math.max(0, Math.ceil(Math.min(az, bz, cz))); k <= z1; k += 1) {
        for (let i = Math.max(0, Math.ceil(Math.min(ax, bx, cx))); i <= x1; i += 1) {
          const u = ((i - ax) * (cz - az) - (cx - ax) * (k - az)) / det, v = ((bx - ax) * (k - az) - (i - ax) * (bz - az)) / det;
          if (u >= 0 && v >= 0 && u + v <= 1) over[i + nx * k] = 1;
        }
      }
    }
  }
  return { sides, over };
}

/**
 * Whether a floor cell is indoors, for the room contents: in one of the
 * model's rooms (its IfcSpace volumes, on the voxeliser's own rays), or not
 * joined to the open sky with every door and window shut. Covered ground under
 * the eaves is neither, and took a third of a house's fire load out of doors.
 * Where the grid's box cut the building (`cut`) no sky comes in: a corridor
 * that runs on past the box, or a stairwell up through its top, is not open.
 *
 * @param {Array<number[]>} shutBoxes  the doors' and windows' boxes, open or shut (flamescapesRun.js doorBox)
 * @param {object} cut  cutOff's, for a clipped grid
 * @returns {(cell: number) => boolean}
 */
export function indoors(grid, solid, rooms, shutBoxes, cut = null) {
  const { nx, ny, nz, h, origin: o } = grid;
  const n = [nx, ny, nz];
  const f = volumeFractions(grid, rooms.map((m) => ({ positions: m.positions, indices: m.indices, material: 0 })), { rays: 2 });
  // A room drawn from over its finishes can miss the cell its floor snapped to: the one above it counts too.
  const inRoom = (c) => f[c * MATERIALS] > 0 || f[(c + nx) * MATERIALS] > 0;
  // 1: shut (a solid cell, a room or a door), 2: joined to the sky, 3: past the side the box cut, where nothing is known.
  const mark = Uint8Array.from(solid, (s, c) => (s || f[c * MATERIALS] > 0 ? 1 : 0));
  for (const b of shutBoxes) {
    const lo = n.map((_, d) => Math.max(0, Math.floor((b[2 * d] - o[d]) / h))), hi = n.map((q, d) => Math.min(q - 1, Math.floor((b[2 * d + 1] - o[d]) / h)));
    for (let k = lo[2]; k <= hi[2]; k += 1) for (let j = lo[1]; j <= hi[1]; j += 1) for (let i = lo[0]; i <= hi[0]; i += 1) mark[i + nx * (j + ny * k)] = 1;
  }
  if (cut) {
    // The two cells of margin there (voxelize.js gridFor).
    const [x0, x1, z0, z1] = cut.sides;
    for (let c = 0; c < mark.length; c += 1) {
      const i = c % nx, k = Math.floor(c / (nx * ny));
      if ((x0 && i < 2) || (x1 && i >= nx - 2) || (z0 && k < 2) || (z1 && k >= nz - 2)) mark[c] = 3;
    }
  }
  const queue = [];
  const reach = (c) => {
    if (mark[c]) return;
    mark[c] = 2;
    queue.push(c);
  };
  // From every column with nothing over it, down to what stands there.
  for (let k = 0; k < nz; k += 1) for (let i = 0; i < nx; i += 1) if (!cut?.over[i + nx * k]) for (let j = ny - 1; j >= 0 && !solid[i + nx * (j + ny * k)]; j -= 1) reach(i + nx * (j + ny * k));
  for (let q = 0; q < queue.length; q += 1) {
    const c = queue[q], i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    if (i > 0) reach(c - 1);
    if (i < nx - 1) reach(c + 1);
    if (j > 0) reach(c - nx);
    if (j < ny - 1) reach(c + nx);
    if (k > 0) reach(c - nx * ny);
    if (k < nz - 1) reach(c + nx * ny);
  }
  // The outer half of an outside doorway is out of doors.
  const threshold = (c) => mark[c] === 1 && [1, -1, nx * ny, -nx * ny].some((d) => mark[c + d] === 2);
  return (c) => inRoom(c) || (mark[c] !== 2 && !threshold(c));
}

/**
 * The flat plate a door, window or pane is: its middle plane and its size, in
 * the grid's axes. The normal is the direction it is thinnest across, of those
 * its own largest faces look: a wall's, turned or not, straight up for a
 * rooflight, or a pitched roof's. Null for points with no size.
 */
function plateOf(meshes, axes) {
  const pts = [];
  const looks = new Map();
  for (const { positions: P, indices: ix } of meshes) {
    for (let v = 0; v + 2 < P.length; v += 3) if (Number.isFinite(P[v] + P[v + 1] + P[v + 2])) pts.push(P[v + axes[0]], P[v + axes[1]], P[v + axes[2]]);
    for (let t = 0; t + 2 < ix.length; t += 3) {
      const [p, q, r] = [ix[t] * 3, ix[t + 1] * 3, ix[t + 2] * 3];
      const e = axes.map((d) => P[q + d] - P[p + d]), g = axes.map((d) => P[r + d] - P[p + d]);
      let c = [e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]];
      const size = Math.hypot(...c);
      if (!(size > 1e-9)) continue;
      // Both sides of a leaf are one direction.
      const s = Math.sign(c.find((x) => Math.abs(x) > 1e-3 * size)) / size;
      c = c.map((x) => x * s);
      const key = c.map((x) => Math.round(x * 20)).join();
      const look = looks.get(key);
      if (!look) looks.set(key, { area: size, largest: size, n: c });
      else {
        look.area += size;
        if (size > look.largest) [look.largest, look.n] = [size, c];
      }
    }
  }
  const normals = [...looks.values()].sort((p, q) => q.area - p.area).slice(0, 8).map((l) => l.n);
  if (!pts.length || !normals.length) return null;
  const span = (u) => {
    let lo = Infinity, hi = -Infinity;
    for (let q = 0; q < pts.length; q += 3) {
      const d = pts[q] * u[0] + pts[q + 1] * u[1] + pts[q + 2] * u[2];
      if (d < lo) lo = d;
      if (d > hi) hi = d;
    }
    return [lo, hi];
  };
  let n = null, s = null;
  for (const u of normals) {
    const t = span(u);
    if (!s || t[1] - t[0] < s[1] - s[0] - 1e-6) [n, s] = [u, t];
  }
  // Along the plate: level, then up it.
  const flat = Math.hypot(n[0], n[2]);
  const a = flat > 1e-6 ? [-n[2] / flat, 0, n[0] / flat] : [1, 0, 0];
  let b = [a[1] * n[2] - a[2] * n[1], a[2] * n[0] - a[0] * n[2], a[0] * n[1] - a[1] * n[0]];
  if (b[1] < 0) b = b.map((x) => -x);
  return { n, a, b, thick: s[1] - s[0], mid: (s[0] + s[1]) / 2, sa: span(a), sb: span(b), upright: Math.abs(n[1]) < 0.02 };
}

/** Whether an element can touch the grid: plateOf reads each of its triangles, and most of a building's doors are far off. */
export function nearGrid({ nx, ny, nz, h, origin: o, axes }, meshes) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const { positions: P } of meshes) {
    for (let v = 0; v + 2 < P.length; v += 3) {
      for (let d = 0; d < 3; d += 1) {
        const x = P[v + axes[d]];
        if (x < lo[d]) lo[d] = x;
        if (x > hi[d]) hi[d] = x;
      }
    }
  }
  // Its plate, however turned, lies within twice the half diagonal of its middle.
  const mid = lo.map((x, d) => (x + hi[d]) / 2), reach = Math.hypot(...lo.map((x, d) => hi[d] - x)) + h;
  const gap = Math.hypot(...[nx, ny, nz].map((q, d) => Math.max(0, o[d] - mid[d], mid[d] - o[d] - q * h)));
  return gap <= reach;
}

/**
 * Shut doors, windows and glass plates made solid along their own plane. A
 * leaf of 40 mm or a pane of 6 mm falls between the voxeliser's rays, or fills
 * too little of its cells to seal (THIN_FRACTION), so it was open on the grid
 * wherever it happened to fall. Each group of meshes (one element) is taken as
 * the flat plate it is (plateOf), and every cell its middle plane passes
 * through is solid, half a cell past each edge so that it meets the wall.
 *
 * An element thicker than `maxThickness` has no one plane. Where its meshes
 * are plates of two or more directions (a frame and a leaf drawn open, the
 * panes of a corner window), each is closed, and one of them is the opening's.
 * Any other is left as it was voxelised, and counted.
 *
 * A pane beside an open door ends at it: a cell whose middle lies in the door's own width and height, in the same
 * plane, is left as it is. Otherwise the half cells past the panes' edges met across the door and shut it.
 *
 * @param {Array} groups  an element's meshes each; `pane: true` on a mesh marks a plate, which may also be a small
 *                        steel one: under `smallest` m2 it closes nothing and is left alone
 * @param {object} opts  open: the open doors, a door's meshes each
 * @returns {{sealed: number, cells: number, skipped: number}}  elements in the grid only
 */
export function sealLeaves(grid, solid, fraction, groups, { open = [], maxThickness = 0.7, smallest = 0.25, material = MATERIAL.STONE } = {}) {
  const { nx, ny, nz, h, origin: o, axes } = grid;
  const n = [nx, ny, nz];
  const out = { sealed: 0, cells: 0, skipped: 0 };
  // The cells a plate's middle plane passes through, over the grid (to within its half diagonal).
  const half = n.map((q) => (q * h) / 2), centre = half.map((q, d) => o[d] + q), radius = Math.hypot(...half);
  const along = (u) => centre[0] * u[0] + centre[1] * u[1] + centre[2] * u[2];
  const eachCell = ({ n: u, a, b, mid, sa, sb, upright }, fn) => {
    const ca = along(a), cb = along(b), pad = 0.5 * h, step = h / 4;
    // An upright leaf stands on its sill: no half cell under it.
    const x1 = Math.min(sa[1] + pad, ca + radius) + 1e-9, y0 = Math.max(sb[0] - (upright ? 0 : pad), cb - radius), y1 = Math.min(sb[1] + pad, cb + radius) + 1e-9;
    for (let x = Math.max(sa[0] - pad, ca - radius); x <= x1; x += step) {
      for (let y = y0; y <= y1; y += step) {
        const i = Math.floor((x * a[0] + y * b[0] + mid * u[0] - o[0]) / h);
        const j = Math.floor((x * a[1] + y * b[1] + mid * u[1] - o[1]) / h);
        const k = Math.floor((x * a[2] + y * b[2] + mid * u[2] - o[2]) / h);
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) continue;
        if (fn(i + nx * (j + ny * k)) === false) return;
      }
    }
  };
  const big = (p) => p && p.thick <= maxThickness && (p.sa[1] - p.sa[0]) * (p.sb[1] - p.sb[0]) >= smallest;
  // An open door's own plane; its frame's, when it is drawn with the leaf standing open.
  const ways = open.filter((g) => nearGrid(grid, g)).flatMap((meshes) => {
    const whole = plateOf(meshes, axes);
    return !whole || whole.thick <= maxThickness ? [whole] : meshes.map((m) => plateOf([m], axes));
  }).filter(big);
  const inWay = (c, near) => {
    const p = [c % nx, Math.floor(c / nx) % ny, Math.floor(c / (nx * ny))].map((q, d) => o[d] + (q + 0.5) * h);
    const on = (u) => p[0] * u[0] + p[1] * u[1] + p[2] * u[2];
    return near.some((w) => {
      const s = on(w.a), t = on(w.b);
      return s > w.sa[0] && s < w.sa[1] && t > w.sb[0] && t < w.sb[1] && Math.abs(on(w.n) - w.mid) < h + w.thick / 2;
    });
  };
  for (const meshes of groups) {
    if (!nearGrid(grid, meshes)) continue;
    const whole = plateOf(meshes, axes);
    if (!whole || (meshes[0].pane && !big(whole))) continue;
    let met = false;
    eachCell(whole, () => {
      met = true;
      return false;
    });
    if (!met) continue;
    let plates = [whole];
    if (whole.thick > maxThickness) {
      plates = meshes.map((m) => plateOf([m], axes)).filter(big);
      const turned = plates.some(({ n: u }) => Math.abs(u[0] * plates[0].n[0] + u[1] * plates[0].n[1] + u[2] * plates[0].n[2]) < 0.94);
      if (!turned) {
        out.skipped += 1;
        continue;
      }
    }
    for (const plate of plates) {
      const near = ways.filter((w) => Math.abs(w.n[0] * plate.n[0] + w.n[1] * plate.n[1] + w.n[2] * plate.n[2]) > 0.94);
      eachCell(plate, (c) => {
        if (solid[c] || (near.length && inWay(c, near))) return;
        solid[c] = 1;
        out.cells += 1;
        // As much of it as the thinnest element the seal rule takes for a wall.
        const lacks = THIN_FRACTION - solidFraction(fraction, c);
        if (lacks > 0) fraction[c * MATERIALS + material] += lacks;
      });
    }
    out.sealed += 1;
  }
  return out;
}
