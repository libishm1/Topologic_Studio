/**
 * Which places a fire run covered.
 *
 * A large model is cut to a box round the fire (flamescapesRun.js), and a
 * place outside it reads clear air at 20 °C for the whole run. The performance
 * check then passed whole storeys the fire never reached because it was never
 * simulated there.
 *
 * @param {Float32Array} nodes   x, y, z a node
 * @param {null | {origin: number[], size: number[], axes: number[]}} domain  the run's box, along its own axes
 * @param {object} opts   lift: metres from a node up to head height; slack: metres a head may lie over or under the box
 * @returns {Uint8Array|null} 1 where the place is outside the box; null when the box is not known
 */
export function outsideRun(nodes, domain, { lift = 1.05, slack = 0.6 } = {}) {
  if (!nodes || !domain?.origin || !domain?.size) return null;
  const [a, b, c] = domain.axes || [0, 1, 2];
  const { origin: o, size: s } = domain;
  const out = new Uint8Array(nodes.length / 3);
  for (let v = 0; v < out.length; v += 1) {
    const p = nodes[v * 3 + a], q = nodes[v * 3 + b] + lift, r = nodes[v * 3 + c];
    if (p < o[0] || p >= o[0] + s[0] || r < o[2] || r >= o[2] + s[2] || q < o[1] - slack || q >= o[1] + s[1] + slack) out[v] = 1;
  }
  return out;
}

/** The same from a run that says itself which places it read nothing at (flamescapesRun.js unreadNodes): exact. */
export function unreadPlaces(count, unread) {
  if (!unread) return null;
  const out = new Uint8Array(count);
  for (const v of unread) out[v] = 1;
  return out;
}

/** The share simulated, in words for the check and its report; null when the run covered every place. */
export function coverageText(coverage) {
  if (!coverage?.clipped) return null;
  const share = Number.isFinite(coverage.inGrid) ? `${Math.round(coverage.inGrid * 100)} % of the graph's places` : "part of the building";
  return `The fire run covered ${share}. Outside its box nothing was simulated, so a place there is "cannot tell" and never a pass: a run with a larger box, or a coarser grid, covers more`;
}
