/**
 * Routing in the browser: A* over the lattice graph, the same rules as the
 * server's fast engine (topologicpy-web-backend/app/graphs/pathfinding.py),
 * so a route needs no network round trip. Measured on the Duplex graph in
 * Chrome, the server's own code took 7 ms under Pyodide against 3.5 ms
 * native; the round trip to Render was 310 ms on top of either.
 */

/** Adjacency in CSR form, both directions of every edge. Cached on the graph. */
export function csr(graph) {
  if (graph._csr) return graph._csr;
  const n = graph.nodes.length / 3;
  const m = graph.edges.length / 2;
  const degree = new Int32Array(n + 1);
  for (let e = 0; e < m; e += 1) {
    degree[graph.edges[e * 2] + 1] += 1;
    degree[graph.edges[e * 2 + 1] + 1] += 1;
  }
  for (let i = 0; i < n; i += 1) degree[i + 1] += degree[i];
  const indptr = degree;
  const fill = indptr.slice(0, n);
  const neighbours = new Int32Array(m * 2);
  const edgeIds = new Int32Array(m * 2);
  for (let e = 0; e < m; e += 1) {
    const a = graph.edges[e * 2], b = graph.edges[e * 2 + 1];
    neighbours[fill[a]] = b;
    edgeIds[fill[a]++] = e;
    neighbours[fill[b]] = a;
    edgeIds[fill[b]++] = e;
  }
  graph._csr = { indptr, neighbours, edgeIds, n, m };
  return graph._csr;
}

/** Component label per node (walls on), cached. */
export function componentLabels(graph) {
  if (graph._labels) return graph._labels;
  const { indptr, neighbours, edgeIds, n } = csr(graph);
  const labels = new Int32Array(n).fill(-1);
  const sizes = [];
  const stack = [];
  for (let s = 0; s < n; s += 1) {
    if (labels[s] >= 0) continue;
    const id = sizes.length;
    let size = 0;
    labels[s] = id;
    stack.push(s);
    while (stack.length) {
      const u = stack.pop();
      size += 1;
      for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
        if (graph.blocked?.[edgeIds[k]]) continue;
        const v = neighbours[k];
        if (labels[v] < 0) {
          labels[v] = id;
          stack.push(v);
        }
      }
    }
    sizes.push(size);
  }
  graph._labels = { labels, sizes };
  return graph._labels;
}

/**
 * A separate part of the graph with fewer places than this is sampling noise,
 * not a room: the builder's own limit (lattice.js minFragment), as what it
 * keeps is drawn and can be picked.
 */
export const MIN_PART = 8;
/** A point this near a node (m) is that node: the app picks nodes, not free points. */
const ON_NODE = 0.001;

/**
 * Nearest node to a picked point, among parts big enough to be real. Snapping
 * only into the largest part dragged a pick in the Duplex's second dwelling
 * into the first. The limit does not grow with the model: at 1 % of a large
 * one it was a whole room, so a pick in a room cut off from the rest was moved
 * through its wall and given a route from there. A point on a node is that
 * node, however small its part. The server uses the same
 * rule (topologicpy-web-backend/app/graphs/pathfinding.py, routable_mask).
 */
export function snap(graph, point) {
  const { labels, sizes } = componentLabels(graph);
  const n = graph.nodes.length / 3;
  let best = -1, bestD = Infinity, fallback = -1, fallbackD = Infinity;
  for (let i = 0; i < n; i += 1) {
    const dx = graph.nodes[i * 3] - point[0];
    const dy = graph.nodes[i * 3 + 1] - point[1];
    const dz = graph.nodes[i * 3 + 2] - point[2];
    const d = dx * dx + dy * dy + dz * dz;
    if (d < fallbackD) {
      fallbackD = d;
      fallback = i;
    }
    if (sizes[labels[i]] >= MIN_PART && d < bestD) {
      bestD = d;
      best = i;
    }
  }
  return best < 0 || fallbackD <= ON_NODE * ON_NODE ? fallback : best;
}

/**
 * A binary min-heap of [priority, node]. Entries are sifted by moving the
 * others into a hole and placing the moving entry once at the end, rather
 * than swapping at every level (destructuring swaps took four fifths of
 * pop's time in V8): the same comparisons, in the same order, leave the same
 * arrays, so every search pops in the same order as before
 * (tools/output-hash.mjs: byte-identical outputs on the benchmark corpus).
 */
export class Heap {
  constructor() {
    this.p = [];
    this.v = [];
  }
  get size() {
    return this.p.length;
  }
  push(priority, value) {
    const p = this.p, v = this.v;
    let i = p.length;
    p.push(priority);
    v.push(value);
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (p[parent] <= priority) break;
      p[i] = p[parent];
      v[i] = v[parent];
      i = parent;
    }
    p[i] = priority;
    v[i] = value;
  }
  pop() {
    const p = this.p, v = this.v;
    const top = v[0];
    const lastP = p.pop(), lastV = v.pop();
    const length = p.length;
    if (length) {
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i, least = lastP;
        if (l < length && p[l] < least) {
          m = l;
          least = p[l];
        }
        if (r < length && p[r] < least) m = r;
        if (m === i) break;
        p[i] = p[m];
        v[i] = v[m];
        i = m;
      }
      p[i] = lastP;
      v[i] = lastV;
    }
    return top;
  }
}

export function edgeLengths(graph) {
  if (graph._lengths) return graph._lengths;
  const m = graph.edges.length / 2;
  const out = new Float64Array(m);
  for (let e = 0; e < m; e += 1) {
    const a = graph.edges[e * 2] * 3, b = graph.edges[e * 2 + 1] * 3;
    out[e] = Math.hypot(
      graph.nodes[b] - graph.nodes[a],
      graph.nodes[b + 1] - graph.nodes[a + 1],
      graph.nodes[b + 2] - graph.nodes[a + 2],
    );
  }
  graph._lengths = out;
  return out;
}

/**
 * A* with a straight-line heuristic. Admissible and consistent because every
 * weight is at least the edge's length (hazard weighting only scales up), so
 * the route is optimal, not approximate.
 *
 * @param {object} opts  weights: Float64Array per edge (default lengths);
 *                       blocked: per-edge flags to avoid, null for none (left
 *                       out: graph.blocked when useWalls).
 */
export function astar(graph, start, end, { weights, useWalls = true, blocked } = {}) {
  const { indptr, neighbours, edgeIds, n } = csr(graph);
  const w = weights || edgeLengths(graph);
  const block = blocked === undefined ? (useWalls ? graph.blocked : null) : blocked;
  const P = graph.nodes;
  const gx = P[end * 3], gy = P[end * 3 + 1], gz = P[end * 3 + 2];
  const h = (i) => Math.hypot(P[i * 3] - gx, P[i * 3 + 1] - gy, P[i * 3 + 2] - gz);

  const dist = new Float64Array(n).fill(Infinity);
  const prev = new Int32Array(n).fill(-1);
  const closed = new Uint8Array(n);
  dist[start] = 0;
  const heap = new Heap();
  heap.push(h(start), start);
  while (heap.size) {
    const u = heap.pop();
    if (closed[u]) continue;
    if (u === end) break;
    closed[u] = 1;
    for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
      const e = edgeIds[k];
      if (block?.[e]) continue;
      const v = neighbours[k];
      if (closed[v]) continue;
      const nd = dist[u] + w[e];
      if (nd < dist[v]) {
        dist[v] = nd;
        prev[v] = u;
        heap.push(nd + h(v), v);
      }
    }
  }
  if (!Number.isFinite(dist[end])) return null;
  const nodes = [end];
  for (let c = end; c !== start; ) {
    c = prev[c];
    nodes.push(c);
  }
  nodes.reverse();
  return { nodes, cost: dist[end] };
}

/**
 * A* to whichever of several ends is cheapest to reach, as astar otherwise.
 * The heuristic is the straight-line distance to the nearest end; the least
 * of consistent heuristics is consistent, so the route is still optimal.
 * Kept apart from astar so the one-end search pays nothing for it.
 *
 * @returns {{nodes: number[], cost: number, end: number}|null}
 */
export function astarToAny(graph, start, ends, { weights, useWalls = true, blocked } = {}) {
  const { indptr, neighbours, edgeIds, n } = csr(graph);
  const w = weights || edgeLengths(graph);
  const block = blocked === undefined ? (useWalls ? graph.blocked : null) : blocked;
  const P = graph.nodes;
  const targets = ends.filter((e) => e >= 0);
  if (!targets.length) return null;
  const goal = new Uint8Array(n);
  for (const e of targets) goal[e] = 1;
  const G = Float64Array.from(targets.flatMap((e) => [P[e * 3], P[e * 3 + 1], P[e * 3 + 2]]));
  const h = (i) => {
    const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
    let best = Infinity;
    for (let k = 0; k < G.length; k += 3) {
      const d = Math.hypot(x - G[k], y - G[k + 1], z - G[k + 2]);
      if (d < best) best = d;
    }
    return best;
  };

  const dist = new Float64Array(n).fill(Infinity);
  const prev = new Int32Array(n).fill(-1);
  const closed = new Uint8Array(n);
  dist[start] = 0;
  const heap = new Heap();
  heap.push(h(start), start);
  let reached = -1;
  while (heap.size) {
    const u = heap.pop();
    if (closed[u]) continue;
    if (goal[u]) {
      reached = u;
      break;
    }
    closed[u] = 1;
    for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
      const e = edgeIds[k];
      if (block?.[e]) continue;
      const v = neighbours[k];
      if (closed[v]) continue;
      const nd = dist[u] + w[e];
      if (nd < dist[v]) {
        dist[v] = nd;
        prev[v] = u;
        heap.push(nd + h(v), v);
      }
    }
  }
  if (reached < 0) return null;
  const nodes = [reached];
  for (let c = reached; c !== start; ) {
    c = prev[c];
    nodes.push(c);
  }
  nodes.reverse();
  return { nodes, cost: dist[reached], end: reached };
}

/** Shortest distance from `source` to every node over open links (Dijkstra). */
export function distancesFrom(graph, source, { blocked = null } = {}) {
  const { indptr, neighbours, edgeIds, n } = csr(graph);
  const w = edgeLengths(graph);
  const dist = new Float64Array(n).fill(Infinity);
  dist[source] = 0;
  const heap = new Heap();
  heap.push(0, source);
  const done = new Uint8Array(n);
  while (heap.size) {
    const u = heap.pop();
    if (done[u]) continue;
    done[u] = 1;
    for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
      if (blocked?.[edgeIds[k]]) continue;
      const v = neighbours[k];
      const nd = dist[u] + w[edgeIds[k]];
      if (nd < dist[v]) {
        dist[v] = nd;
        heap.push(nd, v);
      }
    }
  }
  return dist;
}

/** What a route says when it takes a door link that was kept though it passes a second wall (lattice.js throughWall); null when it takes none. */
export function wallNote(graph, nodes) {
  if (!graph.throughWall) return null;
  const { indptr, neighbours, edgeIds } = csr(graph);
  for (let i = 1; i < nodes.length; i += 1) {
    for (let k = indptr[nodes[i - 1]]; k < indptr[nodes[i - 1] + 1]; k += 1)
      if (neighbours[k] === nodes[i] && graph.throughWall[edgeIds[k]])
        return "At a door on this route the grid is too coarse to see the space behind it, so the route runs through a wall there. Build the graph at a finer spacing to check it.";
  }
  return null;
}

/**
 * A route between two picked points, in the server's PathResponse shape so
 * the UI does not care which side computed it.
 */
export function findRoute(graph, startPoint, endPoint, { useWalls = true } = {}) {
  const t0 = performance.now();
  const start = snap(graph, startPoint);
  const end = snap(graph, endPoint);
  const base = { graph_id: graph.graphId ?? null, engine: "browser", fallback_from: null, node_ids: [], points: [], cost: 0, length: 0 };
  if (start < 0 || end < 0) return { ...base, found: false, note: "The graph is empty." };
  const { labels } = componentLabels(graph);
  if (useWalls && labels[start] !== labels[end]) {
    return {
      ...base,
      found: false,
      note:
        "The start and exit are in separate parts of the building (for example two dwellings, " +
        "or a room whose door is not in the model), so no route joins them.",
    };
  }
  const result = astar(graph, start, end, { useWalls });
  if (!result) return { ...base, found: false, note: "No route between the two points." };
  const points = result.nodes.map((i) => [graph.nodes[i * 3], graph.nodes[i * 3 + 1], graph.nodes[i * 3 + 2]]);
  let length = 0;
  for (let i = 1; i < points.length; i += 1) length += Math.hypot(...points[i].map((v, k) => v - points[i - 1][k]));
  return {
    ...base,
    found: true,
    note: useWalls ? wallNote(graph, result.nodes) : null,
    node_ids: result.nodes,
    points,
    cost: result.cost,
    length,
    ms: performance.now() - t0,
  };
}
