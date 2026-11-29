/**
 * A smoke layer height in a study run (fire-calibration-plan-2026-11-11.md,
 * 16.9, feature (c)): at the points a study names, a vertical tree of cells
 * read over time and reduced with the harness's own layer function
 * (tools/calibration/lib/stats.mjs janssensTran, Janssens and Tran 1992 as
 * the FDS Validation Guide gives it), the trees cut as the harness cuts its
 * own (lib/fds.mjs column and treeCells, a pocket ending a tree).
 *
 * The harness's functions take its FDS-frame grid wrapper (lib/fds.mjs
 * gridFor's {grid, solid, at, toCell, bbox}); harnessView builds one over an
 * app grid, FDS (x, y, z up) being the grid's local (a, c, b).
 *
 * One rule of this file's own, before the reduction: a tree whose readings
 * span less than `minRise` (1 K by default) has no layer. Janssens and
 * Tran's integrals cancel exactly on a uniform profile (the denominator is
 * zero), and round-off would then give an arbitrary interface; such a frame
 * reports the interface at the tree's top (no depth) and `layer: false`.
 */
import { janssensTran } from "../../calibration/lib/stats.mjs";
import { column, treeCells } from "../../calibration/lib/fds.mjs";
import { toLocal } from "../../../topologicpy-web-frontend/src/core/voxelize.js";

/** The harness's grid wrapper (lib/fds.mjs gridFor's fields) over an app grid and its solid mask. */
export function harnessView(grid, solid) {
  const { nx, ny, nz, h, origin } = grid;
  const at = (i, j, k) => i + nx * (j + ny * k);
  const clamp = (v, n) => Math.min(n - 1, Math.max(0, v));
  const toCell = (x, y, z) => [clamp(Math.floor((x - origin[0]) / h), nx), clamp(Math.floor((z - origin[1]) / h), ny), clamp(Math.floor((y - origin[2]) / h), nz)];
  const centre = (i, j, k) => [origin[0] + (i + 0.5) * h, origin[2] + (k + 0.5) * h, origin[1] + (j + 0.5) * h];
  const bbox = [origin[0], origin[0] + nx * h, origin[2], origin[2] + nz * h, origin[1], origin[1] + ny * h];
  return { grid, solid, at, toCell, centre, bbox };
}

/**
 * A measuring tree over a point standing on a floor, [x, y, z] in the
 * viewer frame with y the floor's height: the open cells of its column from
 * that floor up to the first solid over it (lib/fds.mjs column), cut at the
 * first pocket (treeCells). Returns {id, cells, z (centres over the tree's
 * floor, m), H (the tree's height, m), floor (m), dropped} or {id, cells: []}
 * when the point is off the grid or its column has no open cell.
 */
export function layerTree(grid, solid, point, id = null) {
  const G = harnessView(grid, solid);
  const [a, b, c] = toLocal(grid, point[0], point[1], point[2]);
  const { nx, nz, h, origin } = grid;
  const i = Math.floor((a - origin[0]) / h), k = Math.floor((c - origin[2]) / h);
  if (i < 0 || k < 0 || i >= nx || k >= nz) return { id, cells: [], reason: "off the grid" };
  const col = column(G, a, c, b);
  if (!col.cells.length) return { id, cells: [], reason: "no open cell over the floor" };
  const tree = treeCells(G, a, c, col.top, b);
  if (!tree.cells.length) return { id, cells: [], reason: "the column's first cell is a pocket" };
  const floor = tree.cells[0].z - h / 2;
  const top = tree.cells[tree.cells.length - 1].z + h / 2;
  return { id, cells: tree.cells.map((q) => q.c), z: tree.cells.map((q) => q.z - floor), H: top - floor, floor, ceiling: col.top, dropped: tree.dropped.length };
}

/**
 * One frame's layer at a tree from the gas temperatures T (K, the solver's
 * sim.T): {height (interface over the tree's floor, m), upper, lower (K),
 * layer}. The reduction is the harness's janssensTran; see the file's head
 * for `minRise`.
 */
export function layerAt(tree, T, { minRise = 1 } = {}) {
  if (!tree.cells.length) return { height: null, upper: null, lower: null, layer: false };
  const temps = tree.cells.map((c) => T[c]);
  let lo = Infinity, hi = -Infinity;
  for (const t of temps) {
    lo = Math.min(lo, t);
    hi = Math.max(hi, t);
  }
  if (!(hi - lo >= minRise)) return { height: tree.H, upper: hi, lower: lo, layer: false };
  const jt = janssensTran(tree.z, temps, tree.H);
  return { ...jt, layer: jt.height != null };
}

/**
 * The layer series of a run at its trees, frame by frame: record(T, time)
 * after each frame, then summary(threshold) gives each tree's interface
 * height against time (with `minRise` as layerAt) and the first time it
 * falls below `threshold` (m over the tree's floor; 1.8 by default), null
 * when it never does. Because that time can hang on `minRise` (a weak early
 * profile reduces to a low interface), the summary gives it for each of
 * `rises` (K) too, and each frame's spread (the tree's hottest less its
 * coolest reading), so another criterion can be applied to the series.
 */
export function layerRecorder(trees, { minRise = 1, rises = [1, 2, 5, 10] } = {}) {
  const times = [];
  const series = trees.map(() => ({ jt: [], upper: [], spread: [] }));
  return {
    record(T, time) {
      times.push(time);
      trees.forEach((tree, q) => {
        const s = series[q];
        if (!tree.cells.length) {
          s.jt.push(null);
          s.upper.push(null);
          s.spread.push(null);
          return;
        }
        const temps = tree.cells.map((c) => T[c]);
        const spread = Math.max(...temps) - Math.min(...temps);
        // Below the smallest rise asked for, the reduction is never used: not run.
        const jt = spread >= Math.min(minRise, ...rises) ? janssensTran(tree.z, temps, tree.H) : { height: null, upper: Math.max(...temps) };
        s.jt.push(jt.height);
        s.upper.push(jt.upper == null ? null : +jt.upper.toFixed(2));
        s.spread.push(+spread.toFixed(3));
      });
    },
    summary(threshold = 1.8) {
      return trees.map((tree, q) => {
        const s = series[q];
        const layered = (n, rise) => s.spread[n] != null && s.spread[n] >= rise && s.jt[n] != null;
        const firstBelow = (rise) => {
          const n = s.jt.findIndex((z, m) => layered(m, rise) && z < threshold);
          return n >= 0 ? times[n] : null;
        };
        const height = s.jt.map((z, n) => (!tree.cells.length ? null : layered(n, minRise) ? +z.toFixed(4) : +tree.H.toFixed(4)));
        return {
          id: tree.id,
          cells: tree.cells.length,
          treeHeight: tree.H != null ? +tree.H.toFixed(3) : null,
          floor: tree.floor != null ? +tree.floor.toFixed(3) : null,
          dropped: tree.dropped ?? 0,
          ...(tree.reason ? { reason: tree.reason } : {}),
          threshold,
          minRise,
          timeBelow: firstBelow(minRise),
          timeBelowByMinRise: Object.fromEntries(rises.map((r) => [r, firstBelow(r)])),
          minHeight: height.reduce((m, z) => (z != null && z < m ? z : m), Infinity),
          times,
          height,
          layer: s.jt.map((z, n) => layered(n, minRise)),
          upperK: s.upper,
          spreadK: s.spread,
        };
      });
    },
  };
}
