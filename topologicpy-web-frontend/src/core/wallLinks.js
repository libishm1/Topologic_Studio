/**
 * What the checks can say where a coarse grid kept a door's link although it
 * runs through a wall (lattice.js throughWall). Such a link may be a way or
 * may not: nothing may pass on it.
 */
import { Heap, csr, edgeLengths } from "./route.js";

/**
 * The floor and the walks out when those links are not taken.
 *
 * @param {object} opts  ways: the places people leave by; storeyOf: (place) => storey, a walk stays on one; blocked: links not to take
 * @returns {{travel: Float64Array, joined: Set<number>}} the walk to the nearest way out (m, Infinity: none), and the storeys
 *   where only such a link joins two parts that each have a way out
 */
export function withoutWallLinks(graph, { ways, storeyOf, blocked = null }) {
  const { indptr, neighbours, edgeIds, n } = csr(graph), lengths = edgeLengths(graph);
  const travel = new Float64Array(n).fill(Infinity), part = new Int32Array(n), heap = new Heap();
  const each = (v, fn) => {
    for (let k = indptr[v]; k < indptr[v + 1]; k += 1)
      if (storeyOf(neighbours[k]) === storeyOf(v) && !blocked?.[edgeIds[k]] && !graph.throughWall[edgeIds[k]]) fn(neighbours[k], lengths[edgeIds[k]]);
  };
  ways.forEach((way, i) => {
    travel[way] = 0;
    heap.push(0, way);
    if (part[way]) return;
    part[way] = i + 1;
    for (const queue = [way]; queue.length; )
      each(queue.pop(), (w) => {
        if (part[w]) return;
        part[w] = i + 1;
        queue.push(w);
      });
  });
  const done = new Uint8Array(n);
  while (heap.size) {
    const v = heap.pop();
    if (done[v]) continue;
    done[v] = 1;
    each(v, (w, d) => {
      if (travel[v] + d >= travel[w]) return;
      travel[w] = travel[v] + d;
      heap.push(travel[w], w);
    });
  }
  const joined = new Set();
  for (let e = 0; e < graph.throughWall.length; e += 1) {
    const a = graph.edges[e * 2], b = graph.edges[e * 2 + 1];
    if (graph.throughWall[e] && !blocked?.[e] && part[a] && part[b] && part[a] !== part[b]) joined.add(storeyOf(a)).add(storeyOf(b));
  }
  return { travel, joined };
}

/** 1 for each place whose walk out (performanceCheck.js walkTree) takes such a link. */
export function walksThroughWalls(graph, { time, next }) {
  const { indptr, neighbours, edgeIds, n } = csr(graph), by = new Uint8Array(n);
  // Nearest the exits first, so the next place's answer is known.
  for (const v of [...next.keys()].filter((u) => next[u] >= 0).sort((a, b) => time[a] - time[b])) {
    by[v] = by[next[v]];
    for (let k = indptr[v]; k < indptr[v + 1] && !by[v]; k += 1) if (neighbours[k] === next[v]) by[v] = graph.throughWall[edgeIds[k]];
  }
  return by;
}
