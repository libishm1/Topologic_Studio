/**
 * A storey's floor inside its outer walls, estimated from the graph's floor.
 *
 * The codes divide the gross floor area, partitions included, by the area per
 * occupant. The graph's walkable area leaves the partitions out and can miss a
 * strip along the walls, so the load on it is a lower bound: it can prove that
 * a storey needs more exits, not that few enough people are on it. Against the
 * room outlines of eight real models, on the storeys whose rooms are drawn in
 * full, this estimate is up to 5 % above the floor inside the outer walls and
 * the walkable area up to 11 % below it.
 */
import { edt } from "./floorRaster.js";

/** Partitions, and other gaps up to twice this wide (m), are closed over. */
const REACH = 0.8;
/** How far past the last point the outer wall stands (m): past a point put at the wall, and past the last grid point on top of half a step. */
const PAST_WALL_POINT = 0.15;
const PAST_GRID_POINT = 0.1;

/**
 * How many times the walkable area the floor inside the outer walls is.
 *
 * @param {number[][]} floor   the storey's floor points in plan, [[a, b], ...], one per grid cell
 * @param {number[][]} atWalls the points the graph adds at the walls (graph.wallFace), with no area of their own
 * @param {number} spacing     the graph's grid step, m
 */
export function grossFactor(floor, atWalls, spacing) {
  if (!floor.length || !(spacing > 0)) return 1;
  const cell = Math.min(0.1, spacing / 5);
  const reach = Math.max(REACH, 1.2 * spacing);
  const past = atWalls.length ? PAST_WALL_POINT : spacing / 2 + PAST_GRID_POINT;
  const points = floor.concat(atWalls);
  let a0 = Infinity, a1 = -Infinity, b0 = Infinity, b1 = -Infinity;
  for (const [a, b] of points) {
    a0 = Math.min(a0, a);
    a1 = Math.max(a1, a);
    b0 = Math.min(b0, b);
    b1 = Math.max(b1, b);
  }
  const pad = reach + 2 * cell;
  const w = Math.ceil((a1 - a0 + 2 * pad) / cell), h = Math.ceil((b1 - b0 + 2 * pad) / cell);
  const empty = new Uint8Array(w * h).fill(1);
  for (const [a, b] of points) empty[Math.floor((b - b0 + pad) / cell) * w + Math.floor((a - a0 + pad) / cell)] = 0;
  // Everything within `reach` of the floor, less the outer part of it: the gaps between rooms stay filled.
  const near = edt(empty, w, h).map((d) => (d <= (reach / cell) ** 2 ? 1 : 0));
  const inner = edt(near, w, h);
  const cut = ((reach - past) / cell + 0.5) ** 2;
  let filled = 0;
  for (let k = 0; k < inner.length; k += 1) if (inner[k] > cut) filled += 1;
  return Math.max(1, (filled * cell * cell) / (floor.length * spacing * spacing));
}
