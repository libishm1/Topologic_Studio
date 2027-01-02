/**
 * Separate buildings in one model (codeCheck.js). A file may hold two houses
 * on a slope: each has its own street level, its own storeys and its own
 * height, and judging both from one of them cut the other's floors off.
 *
 * Buildings are told apart in plan, not by which floors link up: floor within
 * 2 m belongs together whether or not a door joins it. So a wing cut off by a
 * missing door stays part of its building and is still reported, and terraced
 * houses stay one building. A part counts as a building of its own only when
 * it has 10 m2 of floor and an exit door; anything else goes with the nearest.
 */

const KIND_FLOOR = 0;
/** Floor closer than about this, m, is one building. */
export const APART_M = 2;
const LEAST_AREA = 10;
/** A 1 m cell as one number, and its neighbours by adding di * WIDE + dj. */
const WIDE = 4194304;
const cellKey = (x, y) => (Math.floor(x) + WIDE / 2) * WIDE + Math.floor(y) + WIDE / 2;

/**
 * Which building each node belongs to, the largest first.
 *
 * @returns {{count: number, of: Int32Array, nearest: Function}|null}  null for one building
 */
export function separateBuildings(graph, { exits = [], h0, h1 }) {
  const P = graph.nodes, n = P.length / 3, kinds = graph.kinds;
  if (!n || exits.length < 2) return null;
  const outdoors = (v) => Boolean(graph.openAir?.[v]);
  // Floor on a 1 m grid in plan, whatever its height.
  const cellOf = (v) => cellKey(P[v * 3 + h0], P[v * 3 + h1]);
  const cells = new Map(); // cell -> part
  for (let v = 0; v < n; v += 1) if (!outdoors(v)) cells.set(cellOf(v), -1);
  let parts = 0;
  for (const start of cells.keys()) {
    if (cells.get(start) >= 0) continue;
    const queue = [start];
    cells.set(start, parts);
    for (let q = 0; q < queue.length; q += 1) {
      for (let di = -APART_M; di <= APART_M; di += 1) {
        for (let dj = -APART_M; dj <= APART_M; dj += 1) {
          const k = queue[q] + di * WIDE + dj;
          if (cells.get(k) !== -1) continue;
          cells.set(k, parts);
          queue.push(k);
        }
      }
    }
    parts += 1;
  }
  if (parts < 2) return null;
  const cellArea = (graph.spacing || 0.5) ** 2;
  const list = Array.from({ length: parts }, (_, id) => ({ id, area: 0, exit: false, box: [Infinity, -Infinity, Infinity, -Infinity] }));
  const partOf = new Int32Array(n).fill(-1);
  for (let v = 0; v < n; v += 1) {
    if (outdoors(v)) continue;
    const p = list[(partOf[v] = cells.get(cellOf(v)))];
    if (kinds?.[v] === KIND_FLOOR && !graph.wallFace?.[v]) p.area += cellArea;
    const x = P[v * 3 + h0], y = P[v * 3 + h1];
    p.box = [Math.min(p.box[0], x), Math.max(p.box[1], x), Math.min(p.box[2], y), Math.max(p.box[3], y)];
  }
  for (const v of exits) if (partOf[v] >= 0) list[partOf[v]].exit = true;
  const own = list.filter((p) => p.exit && p.area >= LEAST_AREA).sort((a, b) => b.area - a.area || a.id - b.id);
  if (own.length < 2) return null;
  const number = new Map(own.map((p, k) => [p.id, k]));
  const nearest = (x, y) => {
    let best = 0, d = Infinity;
    own.forEach(({ box }, k) => {
      const away = Math.hypot(Math.max(0, box[0] - x, x - box[1]), Math.max(0, box[2] - y, y - box[3]));
      if (away < d) [best, d] = [k, away];
    });
    return best;
  };
  const of = new Int32Array(n);
  for (let v = 0; v < n; v += 1) of[v] = number.get(partOf[v]) ?? nearest(P[v * 3 + h0], P[v * 3 + h1]);
  return { count: own.length, of, nearest };
}

/**
 * One building's own graph, its exits (sure and doubtful) and its levels. A level that all its
 * floor stands above or below by the same step is moved to that floor: with
 * two buildings half a storey apart the shared level lay between them.
 */
export function buildingGraph(graph, { of, nearest }, k, { exits = [], doubtfulExits = [], levels = [], storeyOf, up }) {
  const n = of.length, at = new Int32Array(n).fill(-1), nodes = [];
  for (let v = 0; v < n; v += 1) if (of[v] === k) at[v] = nodes.push(v) - 1;
  const pick = (a, wide = 1) => {
    if (!a) return a;
    const out = new a.constructor(nodes.length * wide);
    nodes.forEach((v, i) => {
      for (let d = 0; d < wide; d += 1) out[i * wide + d] = a[v * wide + d];
    });
    return out;
  };
  const edges = [], blocked = [], through = [];
  for (let e = 0; e < graph.edges.length / 2; e += 1) {
    const a = at[graph.edges[e * 2]], b = at[graph.edges[e * 2 + 1]];
    if (a < 0 || b < 0) continue;
    edges.push(a, b);
    if (graph.blocked) blocked.push(graph.blocked[e]);
    if (graph.throughWall) through.push(graph.throughWall[e]);
  }
  const heights = levels.map(() => []);
  for (const v of nodes) if (graph.kinds?.[v] === KIND_FLOOR && storeyOf[v] >= 0) heights[storeyOf[v]].push(graph.nodes[v * 3 + up] - (graph.agentHeight || 0));
  const own = levels.flatMap((level, s) => {
    const h = heights[s].sort((a, b) => a - b);
    return h.length ? [h[h.length - 1] - h[0] <= 0.6 ? h[h.length >> 1] : level] : [];
  });
  // Not what route.js keeps on a graph (_csr and the like): it is the whole model's.
  const per = Object.fromEntries(Object.entries(graph).filter(([key]) => !key.startsWith("_")));
  for (const key of ["kinds", "landing", "wallFace", "exterior", "openAir", "assumed", "areaWeight", "widths"]) if (graph[key]) per[key] = pick(graph[key]);
  return {
    places: nodes,
    graph: {
      ...per,
      nodes: pick(graph.nodes, 3),
      edges: Uint32Array.from(edges),
      blocked: graph.blocked ? Uint8Array.from(blocked) : graph.blocked,
      throughWall: graph.throughWall ? Uint8Array.from(through) : graph.throughWall,
      doors: (graph.doors || []).filter((d) => of[d.node] === k).map((d) => ({ ...d, node: at[d.node] })),
      lost: (graph.lost || []).filter((l) => !Number.isFinite(l.x) || nearest(l.x, l.y) === k),
    },
    exits: exits.filter((v) => of[v] === k).map((v) => at[v]),
    doubtfulExits: doubtfulExits.filter((d) => of[d.node] === k).map((d) => ({ ...d, node: at[d.node] })),
    levels: own,
  };
}
