/**
 * The route line of the TopologicPy cross-check: the same two points on our
 * graph and on its own. When only one graph joins them there is no length to
 * compare, and that is the finding.
 */
export function crossCheckRoute(route) {
  if (!route.found) return "no route on its graph";
  const its = `its ${route.navigation_length.toFixed(1)} m`;
  if (route.studio_length == null) return `ours: no route · ${its}`;
  const ratio = route.ratio == null ? "" : ` (${route.ratio.toFixed(2)}x)`;
  return `ours ${route.studio_length.toFixed(1)} m · ${its}${ratio}`;
}
