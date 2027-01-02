/**
 * The ceiling over each sprinkler head of a room (sprinklers.js layoutRooms):
 * what a head hangs from, and whether the ceiling is level enough over the
 * floor it protects for the deflector rule to be judged. A room's one ceiling
 * height, the middle of five points, put heads above a sloping roof or well
 * below it.
 */

/** A head hangs from the ceiling most of the places this far (m) round it have, so a light or a small box does not move it. */
const ROUND_HEAD = 0.6;
/** A ceiling off its level over at most this share of what a head protects (a door niche, a light) is not judged as sloped or stepped. */
const MINOR_SHARE = 0.1;
/** Where a head's protection rectangle is looked at, as shares of its half sides. */
const LOOKS = [-0.9, -0.45, 0, 0.45, 0.9];
const EPS = 1e-6;

/**
 * The ceiling a head at plan point (a, b) hangs from: the middle one of its
 * own place and four round it, along the head's own axes so that a turned
 * building gives the same.
 *
 * @param {{ceilingAt: (a, b) => number}} room  roomsFromSpaces' record
 * @param {(a, b) => boolean} inside  whether a plan point lies in the room
 */
export function ceilingOverHead(room, inside, a, b, [ux, uy]) {
  const z = [];
  for (const [u, v] of [[0, 0], [ROUND_HEAD, 0], [-ROUND_HEAD, 0], [0, ROUND_HEAD], [0, -ROUND_HEAD]]) {
    const x = a + u * ux - v * uy, y = b + u * uy + v * ux;
    if ((u || v) && !inside(x, y)) continue;
    z.push(room.ceilingAt(x, y));
  }
  // Of an even number of places the lower of the middle two, so no head stands above a ceiling.
  return z.sort((p, q) => p - q)[Math.floor((z.length - 1) / 2)];
}

/**
 * Hang a room's heads under the ceiling over each of them, `drop` m below it,
 * and look at the ceiling over all each protects: it must lie `min` to `max` m
 * over the deflector, which is `below` m under the ceiling at the head.
 *
 * @param {object[]} heads  {position, footprint}; their positions are set
 * @param {{up: number, plan: number[], drop: number, below: number, min: number, max: number}} rule
 * @returns {{uneven: number, most: number}}  heads the ceiling slopes or steps over, and by how much at most (m)
 */
export function hangHeads(room, inside, heads, { up, plan: [h0, h1], drop, below, min, max }) {
  let uneven = 0, most = 0;
  for (const h of heads) {
    const { centre, axis: [ux, uy], half } = h.footprint;
    const c = ceilingOverHead(room, inside, h.position[h0], h.position[h1], [ux, uy]);
    h.position[up] = c - drop;
    let n = 0, off = 0, lo = c, hi = c;
    for (const s of LOOKS) {
      for (const t of LOOKS) {
        const u = s * half[0], v = t * half[1];
        const a = centre[0] + u * ux - v * uy, b = centre[1] + u * uy + v * ux;
        if (!inside(a, b)) continue;
        const z = room.ceilingAt(a, b), gap = z - c + below;
        n += 1;
        if (gap >= min - EPS && gap <= max + EPS) continue;
        off += 1;
        lo = Math.min(lo, z);
        hi = Math.max(hi, z);
      }
    }
    if (off <= MINOR_SHARE * n) continue;
    uneven += 1;
    most = Math.max(most, hi - lo);
  }
  return { uneven, most };
}
