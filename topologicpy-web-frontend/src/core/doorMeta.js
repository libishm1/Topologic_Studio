import { doorDoubt, doorReading } from "./doorWidths.js";

/**
 * The door widths the wheelchair audit reads, per graph node (floor nodes 0):
 * one leaf's clear width, that leaf's share of the frame, whether the clear
 * width is estimated, whether the file states the sizes it comes from, and for
 * a pair of leaves the clear width and the frame with both open. A door the file
 * gives no width takes the graph's measured opening, less 0.14 m. `doorDoubts`
 * holds, by node, the doors no width settles ({kind, text}, doorWidths.js).
 */
export function accessDoorWidthMeta(graph, semantics) {
  const n = graph.nodes.length / 3;
  const doorWidth = new Float32Array(n);
  const doorFrameWidth = new Float32Array(n);
  const doorEstimated = new Uint8Array(n);
  const doorSizesStated = new Uint8Array(n);
  const doorPairWidth = new Float32Array(n);
  const doorPairFrame = new Float32Array(n);
  const doorDoubts = {};
  const doorCentre = new Float32Array(n * 2).fill(NaN); // plan centre of each door, on its node
  const byId = new Map((semantics?.doors || []).map((d) => [d.id, d]));
  for (const d of graph.doors || []) {
    if (!(d.node >= 0)) continue;
    if (Number.isFinite(d.x) && Number.isFinite(d.y)) doorCentre.set([d.x, d.y], d.node * 2);
    const sem = byId.get(d.itemId);
    const clear = sem && (sem.leafM > 0 ? sem.leafM : sem.widthM > 0 ? sem.widthM : 0);
    if (clear > 0) {
      const leaves = sem.leaves > 1 ? sem.leaves : 1;
      doorWidth[d.node] = clear;
      if (sem.overallWidthM > 0) doorFrameWidth[d.node] = sem.overallWidthM * (sem.leafShare > 0 ? sem.leafShare : 1 / leaves);
      if (sem.widthEstimated) doorEstimated[d.node] = 1;
      if (sem.sizesStated) doorSizesStated[d.node] = 1;
      if (leaves > 1 && sem.widthM > clear) {
        doorPairWidth[d.node] = sem.widthM;
        doorPairFrame[d.node] = sem.overallWidthM > 0 ? sem.overallWidthM : sem.widthM;
      }
    } else if (d.width > 0) {
      doorFrameWidth[d.node] = d.width;
      doorWidth[d.node] = Math.max(0, d.width - 0.14);
      doorEstimated[d.node] = 1;
    }
    const read = sem ? doorReading(sem, d.width) : null;
    const doubt = read && doorDoubt(read);
    if (!doubt) continue;
    doorDoubts[d.node] = doubt;
    // What one leaf surely gives, in the whole frame: too little is then too close to call, not too narrow.
    if (read.clear !== null) doorWidth[d.node] = read.clear;
    if (read.most !== null) doorFrameWidth[d.node] = read.most;
  }
  return { doorWidth, doorFrameWidth, doorEstimated, doorSizesStated, doorPairWidth, doorPairFrame, doorDoubts, doorCentre };
}
