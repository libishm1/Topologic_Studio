/**
 * How strongly the grid and the building's outlines are drawn (0 to 1).
 *
 * After a run a route is always on screen, and at 0.16 beside it, under
 * outlines at 0.6, the grid could not be seen at all. The route is a wide line
 * drawn over everything, so the grid can stay readable beside it, and the
 * outlines step back while a ghosted building shows its grid. A layer that
 * colours the grid (heat, smoke, deadlines) keeps its own strength.
 */
export function gridStrength({ colouring = null, hasPath = false, visible = true, ghost = false } = {}) {
  return {
    graph: colouring ? colouring.opacity : hasPath ? 0.6 : 0.8,
    outlines: visible && ghost ? 0.15 : 0.6,
  };
}
