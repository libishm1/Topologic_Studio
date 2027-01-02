/**
 * What the walls leave open round a graph's places, for the people leaving
 * (crowd.js): how far a place stands from the wall beside it, so that a
 * corridor is as wide as its walls are apart, and which links go through a
 * doorway beside its door node, so that they wait for the door as well.
 */
import { SegmentIndex } from "./lattice.js";
import { csr } from "./route.js";

/**
 * The wall outlines a graph's links were checked against, by floor height: the
 * index of the section cut nearest above that floor, or null (a graph made by
 * hand, or by the server, carries none). Kept on the graph.
 */
export function wallsAt(graph, floor) {
  if (!graph.sections?.length) return null;
  graph._walls ||= new Map(graph.sections.map(({ key, segs, owners }) => [key, { segs, owners, index: null }]));
  const k = Math.round((floor + (graph.sectionHeight ?? 0.75)) * 10);
  // A ramp's end can fall either side of a step of 10 cm.
  for (const q of [k, k - 1, k + 1]) {
    const cut = graph._walls.get(q);
    if (cut) return (cut.index ||= new SegmentIndex(cut.segs, 1.0, cut.owners || null));
  }
  return null;
}

/**
 * Which door each link passes beside: a doorway is one door node, but the
 * floor often runs through the opening on the grid points next to it too, and
 * people who took those passed without waiting for the door. A link that goes
 * from one side of a door's line to the other within its opening passes that
 * door, whichever point it ends on; a point on the line counts with one side,
 * so nobody is counted twice. Links of the door node itself are left out: the
 * step on to it is what counts there. -1: no door. Kept on the graph.
 *
 * @param {object} graph  with `doors`: {node, x, y, ux, uy, width} (lattice.js doorReport)
 */
export function doorLinks(graph) {
  if (graph._doorLinks) return graph._doorLinks;
  const up = { x: 0, y: 1, z: 2 }[graph.upAxis || "y"] ?? 1;
  const [h1, h2] = [0, 1, 2].filter((c) => c !== up);
  const { indptr, neighbours, edgeIds, m } = csr(graph);
  const P = graph.nodes, spacing = graph.spacing || 0.5;
  const out = new Int32Array(m).fill(-1);
  for (const { node, x, y, ux, uy, width } of graph.doors || []) {
    if (!(node >= 0) || !Number.isFinite(ux) || !(width > 0)) continue;
    const along = (v) => (P[v * 3 + h1] - x) * ux + (P[v * 3 + h2] - y) * uy;
    const across = (v) => (P[v * 3 + h2] - y) * ux - (P[v * 3 + h1] - x) * uy;
    // The grid points about the opening, found from the door node outward.
    const near = [node], seen = new Set(near);
    for (let i = 0; i < near.length; i += 1) {
      for (let k = indptr[near[i]]; k < indptr[near[i] + 1]; k += 1) {
        const w = neighbours[k];
        if (seen.has(w) || Math.abs(along(w)) > width / 2 + spacing || Math.abs(across(w)) > 2 * spacing || Math.abs(P[w * 3 + up] - P[node * 3 + up]) > 0.5) continue;
        seen.add(w);
        near.push(w);
      }
    }
    for (const a of near) {
      for (let k = indptr[a]; k < indptr[a + 1]; k += 1) {
        const b = neighbours[k];
        if (a === node || b === node || a > b || out[edgeIds[k]] >= 0) continue;
        const ca = across(a), cb = across(b);
        if (ca > 1e-6 === cb > 1e-6) continue;
        const f = ca === cb ? 0 : ca / (ca - cb);
        if (Math.abs(along(a) + f * (along(b) - along(a))) <= width / 2 + 1e-6) out[edgeIds[k]] = node;
      }
    }
  }
  graph._doorLinks = out;
  return out;
}
