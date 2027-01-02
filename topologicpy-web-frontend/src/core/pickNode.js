/** A ray flatter than this (its fall per metre, 10 degrees) is a side view: it meets a floor far behind the wall clicked. */
const FLAT = Math.sin((10 * Math.PI) / 180);
/** Places within this height of each other (m) are one floor to a click. */
const ONE_FLOOR = 0.3;

/**
 * The node of the floor a click lands on: the first floor down the pointer's
 * ray that has a place under it. Each place stands for the square of floor
 * round it, so a click between two places takes the nearer one and never
 * falls through to the storey below, as the pixel rule (pickNode) did once
 * the grid was drawn wider than its tolerance.
 *
 * Nodes stand `lift` over their floor, and the grid is drawn there. A click
 * on either plane counts for that floor; which one places the click on it is
 * what the user sees: the grid while it is drawn (`onGrid`), else the floor.
 *
 * @param {ArrayLike<number>} nodes  x, y, z each, y up
 * @param {{origin: number[], dir: number[]}} ray  from the camera through the pointer
 * @param {{step: number, lift?: number, onGrid?: boolean, hidden?: ((x: number, floor: number, z: number) => boolean)|null}} options
 *        step: the grid's spacing; hidden is given the floor's height, not the node's
 * @returns {number} the node's index, or -1 when the ray meets no floor (a side view, or past the building)
 */
export function pickFloor(nodes, { origin, dir }, { step, lift = 0, onGrid = false, hidden = null }) {
  if (!(step > 0) || !(-dir[1] >= FLAT * Math.hypot(...dir))) return -1;
  const reach = 0.75 * step; // half a square's diagonal, for a grid turned to the axes, and a little
  const n = nodes.length / 3;
  /** How far (the larger of x and z, m) the ray passes from node i at height y. */
  const off = (i, y) => {
    const t = (y - origin[1]) / dir[1];
    return t > 0 ? Math.max(Math.abs(origin[0] + dir[0] * t - nodes[i * 3]), Math.abs(origin[2] + dir[2] * t - nodes[i * 3 + 2])) : Infinity;
  };
  const near = [];
  let top = -Infinity;
  for (let i = 0; i < n; i += 1) {
    const y = nodes[i * 3 + 1], floor = y - lift;
    if (floor >= origin[1] || (hidden && hidden(nodes[i * 3], floor, nodes[i * 3 + 2]))) continue;
    const onFloor = off(i, floor), over = onGrid ? off(i, y) : Infinity;
    if (Math.min(onFloor, over) > reach) continue;
    near.push([i, floor, onFloor, over]);
    if (floor > top) top = floor;
  }
  let best = -1, least = Infinity;
  for (const [i, floor, onFloor, over] of near) {
    if (floor < top - ONE_FLOOR) continue;
    // A place met on the plane that is not looked at comes after every one met on the other.
    const d = !onGrid || over <= reach ? (onGrid ? over : onFloor) : reach + onFloor;
    if (d < least) [best, least] = [i, d];
  }
  return best;
}

/**
 * The node a click takes where it meets no floor (pickFloor), as in a side
 * view: among those within `tolerance` px of (px, py) on
 * screen, the one nearest the camera, which is the one you see. A node the
 * storey cut hides is not seen, so it is never taken: with a cut on, a click on
 * the visible floor used to take the hidden floor above, which is nearer.
 *
 * @param {ArrayLike<number>} nodes  x, y, z each
 * @param {(x: number, y: number, z: number) => number[]} project  [screen x, screen y, depth], depth -1 to 1 in view
 * @param {{tolerance?: number, hidden?: ((x: number, y: number, z: number) => boolean)|null}} options
 * @returns {number} the node's index, or -1
 */
export function pickNode(nodes, project, px, py, { tolerance = 12, hidden = null } = {}) {
  let best = -1;
  let bestDepth = Infinity;
  for (let i = 0; i < nodes.length / 3; i += 1) {
    const x = nodes[i * 3], y = nodes[i * 3 + 1], z = nodes[i * 3 + 2];
    if (hidden && hidden(x, y, z)) continue;
    const [sx, sy, depth] = project(x, y, z);
    if (depth < -1 || depth > 1) continue; // behind the camera or past the far plane
    if ((sx - px) ** 2 + (sy - py) ** 2 <= tolerance * tolerance && depth < bestDepth) {
      bestDepth = depth;
      best = i;
    }
  }
  return best;
}
