/**
 * The floor drawn on under a stair. A slab runs on below the flight that
 * stands on it, so the lattice had places there, inside the concrete of a
 * solid stair or under treads at knee height, and routes and people went
 * straight through the staircase. A place with a tread or a landing too close
 * above it is left out of the graph.
 *
 * Between STAIR_HEADROOM and standing height the model does not say whether
 * people pass (cellar halls of real houses are only reached under the high
 * half of a flight), so the floor stays there, as it was.
 */
import { SurfaceHeightGrid } from "./walkableFilter.js";

/** A tread no higher than this above a floor is stepped on from it, or over (m). */
export const STEP_OVER = 0.25;
/** Floor with a tread closer than this above it is inside the flight, or too low to walk under even stooping (m). */
export const STAIR_HEADROOM = 1.2;
/** A tread within this height above a floor belongs to the flight over it, not to one a storey up (m). */
const SAME_FLIGHT = 3;

/**
 * @param {object} parts  stairs.js stairPatches: the treads and the landings
 * @param {object} opts   up, h0, h1: axis indices
 * @returns {null | {low: (x, y, h) => boolean, take: (x, y, h) => boolean, over: (x, y, h) => boolean, count: () => number,
 *   any: (inside: (x, y) => boolean, h, rise) => boolean, parts: (pocket: number[][], step, rise, crosses, other) => boolean}}
 *   low: whether the floor at (x, y, h) has a tread too close above it; take: the same, and it is remembered as left out;
 *   over: whether a flight passes over it at any height; count: how many were left out;
 *   any: whether one left out at about h satisfies `inside`; parts: whether it is the stair that cuts a pocket of floor
 *   off: over places left out, step by step and through no wall (`crosses`), one comes from it to `other` floor. Null: no stairs.
 */
export function floorUnderStairs({ patches, landing }, { up, h0, h1 }) {
  if (!patches.length && !landing?.indices.length) return null;
  const meshes = patches.map((p, itemId) => {
    const positions = new Float32Array(p.tris.length * 9);
    p.tris.forEach((t, k) =>
      t.forEach(([x, y], c) => {
        const o = k * 9 + c * 3;
        positions[o + h0] = x;
        positions[o + h1] = y;
        positions[o + up] = p.h;
      }),
    );
    return { itemId, positions, indices: Uint32Array.from({ length: p.tris.length * 3 }, (_, k) => k) };
  });
  const treads = new SurfaceHeightGrid(landing?.indices.length ? [...meshes, landing] : meshes, { up, h0, h1 });
  const gap = (x, y, h) => treads.minHeightAbove(x, y, h + STEP_OVER) - h;
  const low = (x, y, h) => gap(x, y, h) < STAIR_HEADROOM;
  const left = []; // x, y, h of each place left out
  return {
    low,
    take(x, y, h) {
      if (!low(x, y, h)) return false;
      left.push([x, y, h]);
      return true;
    },
    over: (x, y, h) => gap(x, y, h) < SAME_FLIGHT,
    count: () => left.length,
    any: (inside, h, rise) => left.some((p) => Math.abs(p[2] - h) <= rise && inside(p[0], p[1])),
    parts(pocket, step, rise, crosses, other) {
      const queue = [...pocket];
      let rest = left;
      for (let k = 0; k < queue.length; k += 1) {
        const [x, y, h] = queue[k];
        if (k >= pocket.length && other(x, y, h)) return true;
        rest = rest.filter((p) => {
          if (Math.hypot(p[0] - x, p[1] - y) > step || Math.abs(p[2] - h) > rise || crosses(x, y, p[0], p[1], Math.min(h, p[2]))) return true;
          queue.push(p);
          return false;
        });
      }
      return false;
    },
  };
}
