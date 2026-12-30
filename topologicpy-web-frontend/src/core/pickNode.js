/**
 * The node a click takes: among those within `tolerance` px of (px, py) on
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
