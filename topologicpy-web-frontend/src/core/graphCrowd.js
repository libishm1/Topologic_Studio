/**
 * Navigation-graph egress core (REPORT-066 / TASK-086): a continuous-on-edge
 * microscopic link-queue and cell-transmission model running directly on a
 * general metric navigation graph G = (V, E), decoupled from any 2-D lattice
 * spacing.
 *
 * Three pure, API-neutral contracts (zero coupling to external agent APIs):
 *   1. GraphTopology  (createGraphTopology, topologyFromGraph)
 *   2. HazardField    (createHazardField)
 *   3. StepAdapter    (initNavCrowd, stepNavCrowd, finalizeNavCrowd, runNavCrowd)
 *
 * Physics references:
 *   - Gwynne & Rosenbaum (2016), SFPE Handbook 5th ed., ch. 59
 *     (doi:10.1007/978-1-4939-2565-0_59): hydraulic speed-density and specific flow.
 *   - Daganzo (1994), Transp. Res. B 28(4):269-287
 *     (doi:10.1016/0191-2615(94)90002-7): sending/receiving cell transmission.
 *   - Weidmann (1993), IVT ETH Zurich (optional empirical speed-density curve).
 *   - ISO 13571:2007 / Purser (2016) via tenability.js for Lagrangian FED.
 *
 * Off by default in crowd.js (`graphMovement: false`).
 */
import { Heap, csr, edgeLengths } from "./route.js";
import { KIND_DOOR, KIND_LIFT, KIND_STAIR } from "./lattice.js";
import { doorCapacity, lognormalFromPercentiles } from "./performanceCheck.js";
import { DOSE_ISO, FED_CRIT, MAX_VISIBILITY, SIGN_CONSTANT, asphyxiantRate, heatRate } from "./tenability.js";

/** Vertex semantic kinds for GraphTopology. */
export const VERTEX_KIND = Object.freeze({
  ROOM: 0,
  JUNCTION: 1,
  DOOR: 2,
  STAIR_LANDING: 3,
  EXIT: 4,
  LIFT: 5,
});

/** Edge semantic kinds for GraphTopology. */
export const EDGE_KIND = Object.freeze({
  ROOM: 0,
  CORRIDOR: 1,
  DOOR_THROAT: 2,
  STAIR: 3,
  RAMP: 4,
  LANDING: 5,
});

const VERTEX_KIND_NAMES = {
  room: VERTEX_KIND.ROOM,
  junction: VERTEX_KIND.JUNCTION,
  door: VERTEX_KIND.DOOR,
  stair_landing: VERTEX_KIND.STAIR_LANDING,
  exit: VERTEX_KIND.EXIT,
  lift: VERTEX_KIND.LIFT,
};

const EDGE_KIND_NAMES = {
  room: EDGE_KIND.ROOM,
  corridor: EDGE_KIND.CORRIDOR,
  door_throat: EDGE_KIND.DOOR_THROAT,
  stair: EDGE_KIND.STAIR,
  ramp: EDGE_KIND.RAMP,
  landing: EDGE_KIND.LANDING,
};

/** Hydraulic & behavioural constants mirroring crowd.js (acyclic copy). */
export const NAV_DEFAULTS = Object.freeze({
  k: 1.4,
  a: 0.266,
  kStair: 1.08,
  freeShare: 0.85,
  freeDensity: 0.54,
  queueDensity: 1.9,
  stairUp: 0.75,
  corridorBoundary: 0.2,
  stairBoundary: 0.15,
  doorBoundary: 0.15,
  passageMaxM: 3.0,
  doorQueueM: 2.0,
  binLength: 1.0,
  densityWindow: 4.0,
  counterflowGamma: 0.2,
  firePenalty: 1000,
  switchGain: 5,
  switchShare: 0.2,
  flowSeconds: 20,
  flowFloor: 0.1,
  vMin: 0.1,
  rhoJamSfpe: 4.0,
  rhoJamWeidmann: 5.4,
  gatherReach: 4.0,
  gatherArea: Math.PI * 0.45 ** 2,
  headHeight: 1.8,
});

const FREE_SPEED = NAV_DEFAULTS.freeShare * NAV_DEFAULTS.k;
const CORRIDOR_FLOW = (1 - NAV_DEFAULTS.a * NAV_DEFAULTS.queueDensity) * NAV_DEFAULTS.k * NAV_DEFAULTS.queueDensity;
const STAIR_FLOW = (1 - NAV_DEFAULTS.a * NAV_DEFAULTS.queueDensity) * NAV_DEFAULTS.kStair * NAV_DEFAULTS.queueDensity;
const PASSAGE_FLOW_CALIBRATED = { corridorFlow: 2.3, corridorBoundary: 0.1 };

const SMOKE_RELATIONS = Object.freeze({
  frantzichNilsson: { alpha: 0.706, beta: -0.057, floor: 0.1 },
  akizukiDark: { by: "K", points: [[0, 1], [0.5, 0.92], [1.0, 0.86], [1.5, 0.63]] },
  fridolf2019: { by: "visibility", points: [[3 - (FREE_SPEED - 0.2) / 0.34, 0.2 / FREE_SPEED], [3, 1]] },
});

const CLEAR_SAMPLE = Object.freeze({ T: 20, vis: MAX_VISIBILITY, co: 0, co2: 0, o2: 20.9, inDomain: 0 });

/** Mulberry32 deterministic PRNG (identical to crowd.js). */
function makeRng(seed = 1) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function drawSpeed(population, rand) {
  if (Array.isArray(population)) return population[0] + (population[1] - population[0]) * rand();
  const { mean, sd, min = mean - 3 * sd, max = mean + 3 * sd } = population;
  for (let tries = 0; tries < 200; tries += 1) {
    const x = mean + sd * Math.sqrt(-2 * Math.log(Math.max(1e-12, 1 - rand()))) * Math.cos(2 * Math.PI * rand());
    if (x >= min && x <= max) return x;
  }
  return Math.min(max, Math.max(min, mean));
}

function drawPreMovement(distribution, rand) {
  const d = distribution;
  if (Array.isArray(d)) return d[0] + (d[1] - d[0]) * rand();
  const gauss = () => Math.sqrt(-2 * Math.log(Math.max(1e-12, 1 - rand()))) * Math.cos(2 * Math.PI * rand());
  let draw, middle;
  if (d.scale !== undefined && d.shape !== undefined) {
    draw = () => d.scale * (-Math.log(Math.max(1e-12, 1 - rand()))) ** (1 / d.shape);
    middle = d.scale * Math.LN2 ** (1 / d.shape);
  } else if (d.sigma !== undefined || d.p1 !== undefined) {
    const { mu, sigma } = d.p1 !== undefined ? lognormalFromPercentiles(d.p1, d.p99) : { mu: d.mu ?? Math.log(d.median), sigma: d.sigma };
    draw = () => Math.exp(mu + sigma * gauss());
    middle = Math.exp(mu);
  } else if (d.mean !== undefined && d.sd !== undefined) {
    draw = () => d.mean + d.sd * gauss();
    middle = d.mean;
  } else {
    throw new Error("graphCrowd: invalid preMovement distribution");
  }
  const min = d.min ?? 0;
  const max = d.max ?? Infinity;
  if (!Number.isFinite(middle) || !(min <= max)) throw new Error("graphCrowd: unusable preMovement bounds");
  for (let tries = 0; tries < 200; tries += 1) {
    const x = draw();
    if (x >= min && x <= max) return x;
  }
  return Math.min(max, Math.max(min, middle));
}

function smokeFactor(relation, K) {
  if (!relation) return 1;
  if (relation.points) {
    const x = relation.by === "visibility" ? (K > 0 ? SIGN_CONSTANT / K : Infinity) : K;
    const pts = relation.points;
    if (x <= pts[0][0]) return Math.max(0, pts[0][1]);
    for (let k = 1; k < pts.length; k += 1) {
      if (x <= pts[k][0]) {
        const f = (x - pts[k - 1][0]) / (pts[k][0] - pts[k - 1][0]);
        return Math.max(0, pts[k - 1][1] + f * (pts[k][1] - pts[k - 1][1]));
      }
    }
    return Math.max(0, pts[pts.length - 1][1]);
  }
  return Math.min(1, Math.max(relation.floor ?? 0, 1 + (relation.beta / relation.alpha) * K));
}

/**
 * Fundamental speed-density relation v(rho) on a navigation-graph edge.
 * Supports SFPE hydraulic (default) and Weidmann/Kladek (empirical option).
 */
export function edgeSpeed(rho, { own, k0 = NAV_DEFAULTS.k, fd = "sfpe", vMin = NAV_DEFAULTS.vMin, counterflow = 1 } = {}) {
  let v;
  if (fd === "weidmann") {
    const d = Math.max(0, rho);
    if (d <= 1e-6) v = own;
    else if (d >= NAV_DEFAULTS.rhoJamWeidmann) v = Math.min(vMin, own);
    else v = own * (1 - Math.exp(-1.913 * (1 / d - 1 / NAV_DEFAULTS.rhoJamWeidmann)));
  } else {
    v = rho <= NAV_DEFAULTS.freeDensity ? own : Math.min(own, k0 * (1 - NAV_DEFAULTS.a * rho));
  }
  v *= counterflow;
  return Math.max(Math.min(vMin, own), v);
}

/**
 * Specific flow capacity (persons/s) for a doorway, corridor, or stair edge.
 */
export function elementCapacity(width, kind, opts = null) {
  const isStair = kind === EDGE_KIND.STAIR;
  const isDoor = kind === EDGE_KIND.DOOR_THROAT || kind === VERTEX_KIND.DOOR || kind === VERTEX_KIND.EXIT;
  if (isDoor) {
    const flow = opts?.doorFlow ?? CORRIDOR_FLOW;
    const b = opts?.doorBoundary ?? NAV_DEFAULTS.doorBoundary;
    return flow * Math.max(0.1, width - 2 * b);
  }
  const flow = isStair ? (opts?.stairFlow ?? STAIR_FLOW) : (opts?.corridorFlow ?? CORRIDOR_FLOW);
  const b = isStair ? (opts?.stairBoundary ?? NAV_DEFAULTS.stairBoundary) : (opts?.corridorBoundary ?? NAV_DEFAULTS.corridorBoundary);
  return flow * Math.max(0.1, width - 2 * b);
}

function parseVertexKind(v) {
  if (typeof v === "number") return v;
  return VERTEX_KIND_NAMES[String(v || "junction").toLowerCase()] ?? VERTEX_KIND.JUNCTION;
}

function parseEdgeKind(e) {
  if (typeof e === "number") return e;
  return EDGE_KIND_NAMES[String(e || "corridor").toLowerCase()] ?? EDGE_KIND.CORRIDOR;
}

// ------------------------------------------------------------------ 1. GraphTopology

/**
 * Build an immutable API-neutral GraphTopology with precomputed CSR adjacency
 * and 1-D longitudinal CTM bins / hazard stations.
 *
 * Accepts either typed-array struct form (REPORT-066 Sec. 4.1) or plain arrays
 * of `{ x, y, z, kind, doorWidth, area, roomId, isExit }` vertices and
 * `{ src, dst, length, width, area, kind, slope, blocked }` edges.
 */
export function createGraphTopology(spec) {
  if (spec && spec._isGraphTopology) return spec;
  const frame = {
    upAxis: spec?.frame?.upAxis ?? "y",
    agentHeight: spec?.frame?.agentHeight ?? 0,
    coordination: spec?.frame?.coordination ?? null,
  };
  const up = { x: 0, y: 1, z: 2 }[frame.upAxis] ?? 1;
  const binLength = Math.max(0.1, spec?.binLength ?? NAV_DEFAULTS.binLength);

  // Normalize vertices.
  let vCount, xyz, vKind, vArea, doorWidth, roomId, isExit;
  if (Array.isArray(spec.vertices)) {
    const list = spec.vertices;
    vCount = list.length;
    xyz = new Float32Array(vCount * 3);
    vKind = new Uint8Array(vCount);
    vArea = new Float32Array(vCount);
    doorWidth = new Float32Array(vCount);
    roomId = new Int32Array(vCount).fill(-1);
    isExit = new Uint8Array(vCount);
    for (let i = 0; i < vCount; i += 1) {
      const v = list[i];
      xyz[i * 3] = v.x ?? v.xyz?.[0] ?? 0;
      xyz[i * 3 + 1] = v.y ?? v.xyz?.[1] ?? 0;
      xyz[i * 3 + 2] = v.z ?? v.xyz?.[2] ?? 0;
      vKind[i] = parseVertexKind(v.kind ?? (v.isExit ? "exit" : "junction"));
      vArea[i] = v.area ?? 0;
      doorWidth[i] = v.doorWidth ?? 0;
      roomId[i] = v.roomId ?? -1;
      isExit[i] = v.isExit || vKind[i] === VERTEX_KIND.EXIT ? 1 : 0;
    }
  } else {
    const V = spec.vertices;
    vCount = V.count ?? V.xyz.length / 3;
    xyz = Float32Array.from(V.xyz);
    vKind = V.kind ? Uint8Array.from(V.kind) : new Uint8Array(vCount).fill(VERTEX_KIND.JUNCTION);
    vArea = V.area ? Float32Array.from(V.area) : new Float32Array(vCount);
    doorWidth = V.doorWidth ? Float32Array.from(V.doorWidth) : new Float32Array(vCount);
    roomId = V.roomId ? Int32Array.from(V.roomId) : new Int32Array(vCount).fill(-1);
    isExit = V.isExit ? Uint8Array.from(V.isExit) : new Uint8Array(vCount);
    for (let i = 0; i < vCount; i += 1) if (vKind[i] === VERTEX_KIND.EXIT) isExit[i] = 1;
  }

  // Normalize edges.
  let eCount, src, dst, length, width, eArea, eKind, slope, blocked, polyline;
  if (Array.isArray(spec.edges)) {
    const list = spec.edges;
    eCount = list.length;
    src = new Int32Array(eCount);
    dst = new Int32Array(eCount);
    length = new Float32Array(eCount);
    width = new Float32Array(eCount);
    eArea = new Float32Array(eCount);
    eKind = new Uint8Array(eCount);
    slope = new Float32Array(eCount);
    blocked = new Uint8Array(eCount);
    polyline = null;
    for (let e = 0; e < eCount; e += 1) {
      const ed = list[e];
      src[e] = ed.src;
      dst[e] = ed.dst;
      const a = src[e], b = dst[e];
      const dx = xyz[b * 3] - xyz[a * 3];
      const dy = xyz[b * 3 + 1] - xyz[a * 3 + 1];
      const dz = xyz[b * 3 + 2] - xyz[a * 3 + 2];
      const dist = Math.hypot(dx, dy, dz);
      length[e] = ed.length > 0 ? ed.length : Math.max(1e-6, dist);
      eKind[e] = parseEdgeKind(ed.kind ?? "corridor");
      width[e] = ed.width > 0 ? ed.width : 1.0;
      eArea[e] = ed.area > 0 ? ed.area : width[e] * length[e];
      slope[e] = ed.slope !== undefined ? ed.slope : xyz[b * 3 + up] - xyz[a * 3 + up];
      blocked[e] = ed.blocked ? 1 : 0;
      if (ed.polyline) {
        if (!polyline) polyline = new Array(eCount).fill(null);
        polyline[e] = Float32Array.from(ed.polyline);
      }
    }
  } else {
    const E = spec.edges;
    eCount = E.count ?? E.src.length;
    src = Int32Array.from(E.src);
    dst = Int32Array.from(E.dst);
    length = E.length ? Float32Array.from(E.length) : new Float32Array(eCount);
    width = E.width ? Float32Array.from(E.width) : new Float32Array(eCount).fill(1.0);
    eArea = E.area ? Float32Array.from(E.area) : new Float32Array(eCount);
    eKind = E.kind ? Uint8Array.from(E.kind) : new Uint8Array(eCount).fill(EDGE_KIND.CORRIDOR);
    slope = E.slope ? Float32Array.from(E.slope) : new Float32Array(eCount);
    blocked = E.blocked ? Uint8Array.from(E.blocked) : new Uint8Array(eCount);
    polyline = E.polyline ? E.polyline.slice() : null;
    for (let e = 0; e < eCount; e += 1) {
      const a = src[e], b = dst[e];
      if (!(length[e] > 0)) {
        length[e] = Math.max(1e-6, Math.hypot(xyz[b * 3] - xyz[a * 3], xyz[b * 3 + 1] - xyz[a * 3 + 1], xyz[b * 3 + 2] - xyz[a * 3 + 2]));
      }
      if (!(eArea[e] > 0)) eArea[e] = width[e] * length[e];
      if (!E.slope) slope[e] = xyz[b * 3 + up] - xyz[a * 3 + up];
    }
  }

  // CSR adjacency (undirected).
  const deg = new Int32Array(vCount);
  for (let e = 0; e < eCount; e += 1) {
    deg[src[e]] += 1;
    deg[dst[e]] += 1;
  }
  const indptr = new Int32Array(vCount + 1);
  for (let v = 0; v < vCount; v += 1) indptr[v + 1] = indptr[v] + deg[v];
  const neighbours = new Int32Array(eCount * 2);
  const edgeIds = new Int32Array(eCount * 2);
  const dirs = new Int8Array(eCount * 2);
  const cursor = Int32Array.from(indptr);
  for (let e = 0; e < eCount; e += 1) {
    const a = src[e], b = dst[e];
    const ka = cursor[a]++;
    neighbours[ka] = b;
    edgeIds[ka] = e;
    dirs[ka] = 1;
    const kb = cursor[b]++;
    neighbours[kb] = a;
    edgeIds[kb] = e;
    dirs[kb] = -1;
  }

  // Longitudinal 1-D bins and station coordinates along each edge.
  const binCount = new Int32Array(eCount);
  const binOffset = new Int32Array(eCount + 1);
  for (let e = 0; e < eCount; e += 1) {
    binCount[e] = Math.max(1, Math.ceil(length[e] / binLength));
    binOffset[e + 1] = binOffset[e] + binCount[e];
  }
  const totalBins = binOffset[eCount];
  const binArea = new Float32Array(totalBins);
  const binLengthArr = new Float32Array(totalBins);
  const binEdge = new Int32Array(totalBins);
  const stationXyz = new Float32Array(totalBins * 3);
  for (let e = 0; e < eCount; e += 1) {
    const M = binCount[e];
    const ds = length[e] / M;
    const ba = eArea[e] / M;
    const a = src[e], b = dst[e];
    const ax = xyz[a * 3], ay = xyz[a * 3 + 1], az = xyz[a * 3 + 2];
    const bx = xyz[b * 3], by = xyz[b * 3 + 1], bz = xyz[b * 3 + 2];
    for (let m = 0; m < M; m += 1) {
      const idx = binOffset[e] + m;
      const frac = (m + 0.5) / M;
      binArea[idx] = ba;
      binLengthArr[idx] = ds;
      binEdge[idx] = e;
      stationXyz[idx * 3] = ax + frac * (bx - ax);
      stationXyz[idx * 3 + 1] = ay + frac * (by - ay);
      stationXyz[idx * 3 + 2] = az + frac * (bz - az);
    }
  }

  return Object.freeze({
    _isGraphTopology: true,
    vertices: Object.freeze({ count: vCount, xyz, kind: vKind, area: vArea, doorWidth, roomId, isExit }),
    edges: Object.freeze({ count: eCount, src, dst, length, width, area: eArea, kind: eKind, slope, blocked, polyline }),
    frame: Object.freeze(frame),
    up,
    binLength,
    csr: Object.freeze({ indptr, neighbours, edgeIds, dirs }),
    bins: Object.freeze({ count: binCount, offset: binOffset, total: totalBins, area: binArea, length: binLengthArr, edge: binEdge, stationXyz }),
  });
}

/**
 * Wrap a legacy Studio lattice graph `{ nodes, edges, kinds, widths, spacing, agentHeight, upAxis }`
 * as an API-neutral GraphTopology without modifying the input graph.
 */
export function topologyFromGraph(graph, opts = {}) {
  if (graph && graph._isGraphTopology) return graph;
  const n = graph.nodes.length / 3;
  const upAxis = graph.upAxis || "y";
  const up = { x: 0, y: 1, z: 2 }[upAxis] ?? 1;
  const lift = graph.agentHeight || 0;
  const spacing = graph.spacing || 0.5;
  const kinds = graph.kinds || new Uint8Array(n);
  const widths = graph.widths || null;
  const exits = opts.exits || [];
  const doorWidthDefault = opts.doorWidth ?? 0.9;
  const doorWidths = opts.doorWidths || null;
  const blocked = opts.blocked || null;

  const xyz = new Float32Array(n * 3);
  const vKind = new Uint8Array(n);
  const vArea = new Float32Array(n).fill(spacing * spacing);
  const doorWidth = new Float32Array(n);
  const roomId = new Int32Array(n).fill(-1);
  const isExit = new Uint8Array(n);
  for (const e of exits) if (e >= 0 && e < n) isExit[e] = 1;
  for (let v = 0; v < n; v += 1) {
    xyz[v * 3] = graph.nodes[v * 3] - (up === 0 ? lift : 0);
    xyz[v * 3 + 1] = graph.nodes[v * 3 + 1] - (up === 1 ? lift : 0);
    xyz[v * 3 + 2] = graph.nodes[v * 3 + 2] - (up === 2 ? lift : 0);
    if (isExit[v]) {
      vKind[v] = VERTEX_KIND.EXIT;
      doorWidth[v] = doorWidths?.[v] > 0 ? doorWidths[v] : doorWidthDefault;
    } else if (kinds[v] === KIND_DOOR) {
      vKind[v] = VERTEX_KIND.DOOR;
      doorWidth[v] = doorWidths?.[v] > 0 ? doorWidths[v] : doorWidthDefault;
    } else if (kinds[v] === KIND_STAIR) {
      vKind[v] = VERTEX_KIND.STAIR_LANDING;
    } else if (kinds[v] === KIND_LIFT) {
      vKind[v] = VERTEX_KIND.LIFT;
    } else {
      vKind[v] = VERTEX_KIND.ROOM;
    }
  }

  const m = graph.edges.length / 2;
  const len = edgeLengths(graph);
  const src = new Int32Array(m);
  const dst = new Int32Array(m);
  const eLen = new Float32Array(m);
  const eWidth = new Float32Array(m);
  const eArea = new Float32Array(m);
  const eKind = new Uint8Array(m);
  const eSlope = new Float32Array(m);
  const eBlocked = new Uint8Array(m);
  const { indptr } = csr(graph);
  for (let e = 0; e < m; e += 1) {
    const a = graph.edges[e * 2], b = graph.edges[e * 2 + 1];
    src[e] = a;
    dst[e] = b;
    eLen[e] = Math.max(1e-6, len[e]);
    eSlope[e] = xyz[b * 3 + up] - xyz[a * 3 + up];
    eBlocked[e] = blocked?.[e] ? 1 : 0;
    const isStair = kinds[a] === KIND_STAIR || kinds[b] === KIND_STAIR;
    if (isStair) {
      eKind[e] = EDGE_KIND.STAIR;
      const w = (widths?.[a] > 0 ? widths[a] : 0) || (widths?.[b] > 0 ? widths[b] : 0) || (opts.stairWidth ?? 1.2);
      eWidth[e] = w;
      eArea[e] = w * eLen[e];
    } else if (opts.corridorWidth > 0 || opts.edgeWidths?.[e] > 0) {
      eKind[e] = EDGE_KIND.CORRIDOR;
      const w = opts.edgeWidths?.[e] > 0 ? opts.edgeWidths[e] : opts.corridorWidth;
      eWidth[e] = w;
      eArea[e] = w * eLen[e];
    } else {
      // Interior 2-D lattice edge: uncapped room flow, preserving exact total lattice floor area.
      eKind[e] = EDGE_KIND.ROOM;
      eWidth[e] = spacing;
      const degA = Math.max(1, indptr[a + 1] - indptr[a]);
      const degB = Math.max(1, indptr[b + 1] - indptr[b]);
      eArea[e] = spacing * spacing * (1 / degA + 1 / degB);
    }
  }

  return createGraphTopology({
    vertices: { count: n, xyz, kind: vKind, area: vArea, doorWidth, roomId, isExit },
    edges: { count: m, src, dst, length: eLen, width: eWidth, area: eArea, kind: eKind, slope: eSlope, blocked: eBlocked },
    frame: { upAxis, agentHeight: lift, coordination: null },
    binLength: opts.binLength ?? NAV_DEFAULTS.binLength,
  });
}

// ------------------------------------------------------------------ 2. HazardField

/**
 * Create a read-only HazardField adapter over a GraphTopology with 1-D edge
 * hazard stations co-located with longitudinal bins (REPORT-066 Sec. 3 & 4.1).
 */
export function createHazardField(topology, spec = null) {
  if (spec && spec._isHazardField) return spec;
  const vCount = topology.vertices.count;
  const eCount = topology.edges.count;
  const totalBins = topology.bins.total;
  const up = topology.up;
  const headHeight = spec?.headHeight ?? NAV_DEFAULTS.headHeight;

  if (!spec) {
    const coverage = Object.freeze({ clipped: false, stationsInside: totalBins, stationsTotal: totalBins, stationShare: 1, note: null });
    return Object.freeze({
      _isHazardField: true,
      closesVertex: () => Infinity,
      closesEdge: () => Infinity,
      closesStation: () => Infinity,
      sampleEdge: () => ({ T: 20, vis: MAX_VISIBILITY, co: 0, co2: 0, o2: 20.9, inDomain: 1 }),
      coverage,
    });
  }

  const closesV = new Float64Array(vCount).fill(Infinity);
  if (spec.closes) {
    for (let v = 0; v < Math.min(vCount, spec.closes.length); v += 1) closesV[v] = spec.closes[v];
  }
  const stationCloses = new Float64Array(totalBins).fill(Infinity);
  if (spec.stationCloses) {
    for (let b = 0; b < Math.min(totalBins, spec.stationCloses.length); b += 1) stationCloses[b] = spec.stationCloses[b];
  }
  const edgeCloses = new Float64Array(eCount).fill(Infinity);
  if (spec.edgeCloses) {
    for (let e = 0; e < Math.min(eCount, spec.edgeCloses.length); e += 1) edgeCloses[e] = spec.edgeCloses[e];
  }

  // Coverage mask per 1-D station.
  const stationInDomain = new Uint8Array(totalBins).fill(1);
  const sXyz = topology.bins.stationXyz;
  const domainBox = spec.domainBox || null;
  if (domainBox) {
    const { lo, hi } = domainBox;
    for (let b = 0; b < totalBins; b += 1) {
      const p = [sXyz[b * 3], sXyz[b * 3 + 1], sXyz[b * 3 + 2]];
      p[up] += headHeight;
      const inside = p[0] >= lo[0] - 1e-6 && p[0] <= hi[0] + 1e-6 && p[1] >= lo[1] - 1e-6 && p[1] <= hi[1] + 1e-6 && p[2] >= lo[2] - 1e-6 && p[2] <= hi[2] + 1e-6;
      stationInDomain[b] = inside ? 1 : 0;
    }
  } else if (spec.inDomain) {
    for (let b = 0; b < Math.min(totalBins, spec.inDomain.length); b += 1) stationInDomain[b] = spec.inDomain[b] ? 1 : 0;
  }

  // Optional station sampler (analytical callback or vertex smoke frames).
  const smoke = spec.smoke || null;
  const sampleFn = typeof spec.sample === "function" ? spec.sample : null;
  const untenableC = spec.untenableC ?? 60;
  const visibilityLimit = spec.visibilityLimit ?? 10;
  const useSmokeTenability = spec.useSmokeTenability ?? true;
  const fedCrit = spec.fedCrit ?? FED_CRIT;
  const doseForm = spec.doseForm ?? DOSE_ISO;
  const activity = spec.activity ?? "light";

  // Precompute station closing times from sampleFn if requested and not explicitly given.
  if (sampleFn && spec.scanHorizon > 0 && !spec.stationCloses) {
    const scanDt = spec.scanDt ?? 1.0;
    const fedGas = new Float64Array(totalBins);
    const fedHeat = new Float64Array(totalBins);
    for (let t = 0; t <= spec.scanHorizon + 1e-9; t += scanDt) {
      for (let b = 0; b < totalBins; b += 1) {
        if (!stationInDomain[b] || stationCloses[b] < Infinity) continue;
        const p = [sXyz[b * 3], sXyz[b * 3 + 1], sXyz[b * 3 + 2]];
        p[up] += headHeight;
        const sm = sampleFn(p[0], p[1], p[2], t) || CLEAR_SAMPLE;
        if (sm.inDomain === 0) continue;
        const T = sm.T ?? 20;
        const vis = sm.vis ?? MAX_VISIBILITY;
        const co = sm.co ?? 0;
        const co2 = sm.co2 ?? null;
        const o2 = sm.o2 ?? null;
        if (t > 0) {
          fedGas[b] += asphyxiantRate(co, co2, o2, doseForm, activity) * (scanDt / 60);
          fedHeat[b] += heatRate(T) * (scanDt / 60);
        }
        const badT = T >= untenableC;
        const badVis = useSmokeTenability && vis < visibilityLimit;
        const badFed = fedGas[b] >= fedCrit || fedHeat[b] >= fedCrit;
        if (badT || badVis || badFed) stationCloses[b] = t;
      }
    }
  }

  // Conservative edge closing time: minimum across all edge stations and endpoints.
  for (let e = 0; e < eCount; e += 1) {
    let c = Math.min(edgeCloses[e], closesV[topology.edges.src[e]], closesV[topology.edges.dst[e]]);
    const off = topology.bins.offset[e];
    const M = topology.bins.count[e];
    for (let m = 0; m < M; m += 1) {
      if (stationCloses[off + m] < c) c = stationCloses[off + m];
    }
    edgeCloses[e] = c;
  }

  let insideCount = 0;
  for (let b = 0; b < totalBins; b += 1) insideCount += stationInDomain[b];
  const clipped = insideCount < totalBins;
  const coverage = Object.freeze({
    clipped,
    stationsInside: insideCount,
    stationsTotal: totalBins,
    stationShare: totalBins > 0 ? insideCount / totalBins : 1,
    note: spec.note ?? (clipped ? `Clipped fire domain covers ${insideCount} of ${totalBins} edge stations; outside stations read clear air.` : null),
  });

  const sampleEdge = (e, sNorm, t) => {
    const M = topology.bins.count[e];
    const m = Math.min(M - 1, Math.max(0, Math.floor(Math.min(1 - 1e-9, Math.max(0, sNorm)) * M)));
    const b = topology.bins.offset[e] + m;
    if (!stationInDomain[b]) return CLEAR_SAMPLE;
    if (sampleFn) {
      const a = topology.edges.src[e], dst = topology.edges.dst[e];
      const vXyz = topology.vertices.xyz;
      const f = Math.min(1, Math.max(0, sNorm));
      const p = [
        vXyz[a * 3] + f * (vXyz[dst * 3] - vXyz[a * 3]),
        vXyz[a * 3 + 1] + f * (vXyz[dst * 3 + 1] - vXyz[a * 3 + 1]),
        vXyz[a * 3 + 2] + f * (vXyz[dst * 3 + 2] - vXyz[a * 3 + 2]),
      ];
      p[up] += headHeight;
      const sm = sampleFn(p[0], p[1], p[2], t);
      if (!sm || sm.inDomain === 0) return CLEAR_SAMPLE;
      return {
        T: sm.T ?? 20,
        vis: sm.vis ?? MAX_VISIBILITY,
        co: sm.co ?? 0,
        co2: sm.co2 ?? 0,
        o2: sm.o2 ?? 20.9,
        inDomain: 1,
      };
    }
    if (smoke && smoke.K > 0 && smoke.frameSeconds > 0) {
      const frame = Math.min(smoke.K - 1, Math.max(0, Math.floor(t / smoke.frameSeconds)));
      let vis = MAX_VISIBILITY;
      if (smoke.stationVis && smoke.stationVis.length === smoke.K * totalBins) {
        vis = smoke.stationVis[frame * totalBins + b];
      } else if (smoke.vis && smoke.vis.length === smoke.K * vCount) {
        const va = topology.edges.src[e], vb = topology.edges.dst[e];
        const vaVis = smoke.vis[frame * vCount + va];
        const vbVis = smoke.vis[frame * vCount + vb];
        const f = Math.min(1, Math.max(0, sNorm));
        vis = vaVis + f * (vbVis - vaVis);
      }
      return { T: 20, vis, co: 0, co2: 0, o2: 20.9, inDomain: 1 };
    }
    return { T: 20, vis: MAX_VISIBILITY, co: 0, co2: 0, o2: 20.9, inDomain: 1 };
  };

  return Object.freeze({
    _isHazardField: true,
    closesVertex: (v) => (v >= 0 && v < vCount ? closesV[v] : Infinity),
    closesEdge: (e) => (e >= 0 && e < eCount ? edgeCloses[e] : Infinity),
    closesStation: (e, m) => {
      const M = topology.bins.count[e];
      if (m < 0 || m >= M) return Infinity;
      return stationCloses[topology.bins.offset[e] + m];
    },
    sampleEdge,
    coverage,
  });
}

// ------------------------------------------------------------------ Routing

function topoWalkTree(topology, exits, { hazard = null, t = -Infinity, stairCapable = true, minClearWidth = 0 } = {}) {
  const n = topology.vertices.count;
  const { indptr, neighbours, edgeIds } = topology.csr;
  const { length, width, kind: eKind, blocked } = topology.edges;
  const { kind: vKind } = topology.vertices;
  const time = new Float64Array(n).fill(Infinity);
  const nextVertex = new Int32Array(n).fill(-1);
  const nextEdge = new Int32Array(n).fill(-1);
  const heap = new Heap();

  for (const ex of exits) {
    if (ex < 0 || ex >= n) continue;
    const pen = hazard && hazard.closesVertex(ex) <= t ? NAV_DEFAULTS.firePenalty : 0;
    if (pen < time[ex]) {
      time[ex] = pen;
      heap.push(pen, ex);
    }
  }
  const done = new Uint8Array(n);
  while (heap.size) {
    const a = heap.pop();
    if (done[a]) continue;
    done[a] = 1;
    for (let k = indptr[a]; k < indptr[a + 1]; k += 1) {
      const e = edgeIds[k];
      if (blocked[e]) continue;
      if (!stairCapable && eKind[e] === EDGE_KIND.STAIR) continue;
      if (minClearWidth > 0 && width[e] + 1e-9 < minClearWidth) continue;
      const b = neighbours[k];
      if (vKind[b] === VERTEX_KIND.LIFT) continue;
      const edgePen = hazard && (hazard.closesEdge(e) <= t || hazard.closesVertex(b) <= t) ? NAV_DEFAULTS.firePenalty : 0;
      const d = time[a] + length[e] + edgePen;
      if (d < time[b]) {
        time[b] = d;
        nextVertex[b] = a;
        nextEdge[b] = e;
        heap.push(d, b);
      }
    }
  }
  return { time, nextVertex, nextEdge };
}

// ------------------------------------------------------------------ 3. StepAdapter / NavCrowdEngine

/**
 * Initialize a pure navigation-graph crowd simulation state.
 * Can be stepped tick-by-tick via `stepNavCrowd(state, dt, hazard)` or run to
 * horizon via `runNavCrowd(topology, config, hazard)`.
 */
export function initNavCrowd(topologyIn, config = {}, hazardIn = null) {
  const topology = topologyIn._isGraphTopology ? topologyIn : topologyFromGraph(topologyIn, config);
  const hazard = hazardIn
    ? createHazardField(topology, hazardIn)
    : config.closes || config.smoke || config.hazard
      ? createHazardField(topology, config.hazard || { closes: config.closes, smoke: config.smoke })
      : createHazardField(topology, null);

  const {
    exits: exitsOpt = null,
    occupantArea = 9,
    maxPeople = 4000,
    speed = FREE_SPEED,
    spread = 0.25,
    start = [0, 10],
    doorWidth = 0.9,
    doorWidths = null,
    passageFlow = true,
    fd = "sfpe",
    vMin = NAV_DEFAULTS.vMin,
    rhoJam = null,
    densityWindow = NAV_DEFAULTS.densityWindow,
    counterflowGamma = NAV_DEFAULTS.counterflowGamma,
    dt = 0.1,
    horizon = 900,
    seed = 1,
    leaveAtExit = false,
    replan = 2,
    choice = "quickest",
    groups = null,
    preMovement = null,
    alarm = 0,
    smokeSpeed = null,
    doseForm = DOSE_ISO,
    activity = "light",
    fedCrit = FED_CRIT,
    mergeWeights = null,
    uniformPlacement = false,
    sampleInterval = 1.0,
  } = config;

  const vCount = topology.vertices.count;
  const eCount = topology.edges.count;
  const totalBins = topology.bins.total;
  const { xyz, kind: vKind, doorWidth: vDoorWidth, isExit: topoExit } = topology.vertices;
  const { src, dst, length, width, area: eArea, kind: eKind, slope, blocked } = topology.edges;
  const { indptr, neighbours, edgeIds, dirs } = topology.csr;

  // Exits list: explicit config.exits or topology vertices marked isExit.
  const exitList = [];
  const isExit = new Uint8Array(vCount);
  if (exitsOpt && exitsOpt.length) {
    for (const ex of exitsOpt) {
      if (ex >= 0 && ex < vCount && !isExit[ex]) {
        isExit[ex] = 1;
        exitList.push(ex);
      }
    }
  } else {
    for (let v = 0; v < vCount; v += 1) {
      if (topoExit[v]) {
        isExit[v] = 1;
        exitList.push(v);
      }
    }
  }
  const exitIndex = new Map(exitList.map((e, g) => [e, g]));

  // Passage flow parameters.
  const pf = passageFlow === "calibrated" ? PASSAGE_FLOW_CALIBRATED : typeof passageFlow === "object" && passageFlow ? passageFlow : {};
  const usePassageCap = Boolean(passageFlow);
  const corridorMaxW = pf.maxWidth ?? NAV_DEFAULTS.passageMaxM;

  // Portal throat capacities at doors/exits and edge entry capacities.
  const vertexCap = new Float64Array(vCount).fill(Infinity);
  for (let v = 0; v < vCount; v += 1) {
    if (isExit[v] || vKind[v] === VERTEX_KIND.DOOR) {
      const w = doorWidths?.[v] > 0 ? doorWidths[v] : vDoorWidth[v] > 0 ? vDoorWidth[v] : doorWidth;
      vertexCap[v] = elementCapacity(w, VERTEX_KIND.DOOR, pf);
    }
  }
  const edgeCapDir = new Float64Array(eCount * 2).fill(Infinity);
  for (let e = 0; e < eCount; e += 1) {
    if (!usePassageCap) continue;
    if (eKind[e] === EDGE_KIND.STAIR) {
      const downCap = elementCapacity(width[e], EDGE_KIND.STAIR, pf);
      const dzPos = slope[e];
      edgeCapDir[e * 2] = dzPos > 0.02 ? downCap * NAV_DEFAULTS.stairUp : downCap;
      edgeCapDir[e * 2 + 1] = -dzPos > 0.02 ? downCap * NAV_DEFAULTS.stairUp : downCap;
    } else if (eKind[e] === EDGE_KIND.CORRIDOR && width[e] <= corridorMaxW + 1e-9) {
      const cCap = elementCapacity(width[e], EDGE_KIND.CORRIDOR, pf);
      edgeCapDir[e * 2] = cCap;
      edgeCapDir[e * 2 + 1] = cCap;
    } else if (eKind[e] === EDGE_KIND.DOOR_THROAT) {
      const dCap = elementCapacity(width[e], EDGE_KIND.DOOR_THROAT, pf);
      edgeCapDir[e * 2] = dCap;
      edgeCapDir[e * 2 + 1] = dCap;
    }
  }

  // Distance to nearest throat/door/exit (for DOOR_QUEUE_M feeding rule).
  const toThroat = new Float64Array(vCount).fill(Infinity);
  {
    const heap = new Heap();
    for (let v = 0; v < vCount; v += 1) {
      if (vertexCap[v] < Infinity) {
        toThroat[v] = 0;
        heap.push(0, v);
      }
    }
    const done = new Uint8Array(vCount);
    while (heap.size) {
      const a = heap.pop();
      if (done[a]) continue;
      done[a] = 1;
      for (let k = indptr[a]; k < indptr[a + 1]; k += 1) {
        const e = edgeIds[k];
        if (blocked[e]) continue;
        const b = neighbours[k];
        const d = toThroat[a] + length[e];
        if (d < toThroat[b] && d <= NAV_DEFAULTS.doorQueueM) {
          toThroat[b] = d;
          heap.push(d, b);
        }
      }
    }
  }

  // Base routing tree and per-exit trees for quickest choice.
  const baseTree = topoWalkTree(topology, exitList, { hazard, t: 0 });
  const weighing = choice === "quickest" && exitList.length > 1;
  const anyAssigned = Boolean(groups && groups.some((g) => g.exit !== undefined && g.exit !== null));
  const trees = weighing || anyAssigned ? exitList.map((ex) => topoWalkTree(topology, [ex], { hazard, t: 0 })) : null;

  // Smoke relation validation.
  if (typeof smokeSpeed === "string" && !SMOKE_RELATIONS[smokeSpeed]) {
    throw new Error(`graphCrowd: unknown smokeSpeed relation ${smokeSpeed}`);
  }
  const smokeRelation = smokeSpeed ? (typeof smokeSpeed === "string" ? SMOKE_RELATIONS[smokeSpeed] : smokeSpeed) : null;

  // Longitudinal bin jam limits.
  const jamDensity = rhoJam ?? (fd === "weidmann" ? NAV_DEFAULTS.rhoJamWeidmann : NAV_DEFAULTS.rhoJamSfpe);
  const binJam = new Float64Array(totalBins);
  for (let b = 0; b < totalBins; b += 1) {
    binJam[b] = Math.max(1, Math.floor(jamDensity * topology.bins.area[b] + 1e-9));
  }
  const binOcc = new Float64Array(totalBins);
  const binOccPos = new Float64Array(totalBins);
  const binOccNeg = new Float64Array(totalBins);

  // Determine walkable placement edges and spawn agents (strictly invariant to subdivision).
  const rand = makeRng(seed);
  const preRand = makeRng((seed ^ 0x85ebca6b) >>> 0);
  const agents = [];
  let unreached = 0;
  for (let v = 0; v < vCount; v += 1) if (!isExit[v] && !Number.isFinite(baseTree.time[v])) unreached += 1;

  const placeAlongEdges = (edgeIndices, count, gMeta, groupIdx) => {
    const usable = edgeIndices.filter((e) => !blocked[e] && (Number.isFinite(baseTree.time[src[e]]) || Number.isFinite(baseTree.time[dst[e]])));
    if (!usable.length || count <= 0) return 0;
    const cumArea = new Float64Array(usable.length + 1);
    for (let k = 0; k < usable.length; k += 1) cumArea[k + 1] = cumArea[k] + eArea[usable[k]];
    const totalA = cumArea[usable.length];
    if (!(totalA > 0)) return 0;
    const draws = new Float64Array(count);
    for (let i = 0; i < count; i += 1) {
      draws[i] = uniformPlacement ? ((i + 0.5) / count) * totalA : rand() * totalA;
    }
    let placed = 0;
    for (let i = 0; i < count; i += 1) {
      let targetA = draws[i];
      // Binary search edge containing targetA.
      let lo = 0, hi = usable.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (cumArea[mid + 1] <= targetA) lo = mid + 1;
        else hi = mid;
      }
      let e = usable[lo];
      const frac = Math.min(1 - 1e-6, Math.max(1e-6, (targetA - cumArea[lo]) / Math.max(1e-9, eArea[e])));
      let sPos = frac * length[e];
      let M = topology.bins.count[e];
      let m = Math.min(M - 1, Math.max(0, Math.floor(frac * M)));
      let b = topology.bins.offset[e] + m;
      const beta = gMeta?.areaFootprint ?? 1.0;
      // If bin is at jam capacity, find nearest bin along same edge or other usable edges with room.
      if (binOcc[b] + beta > binJam[b] + 1e-9) {
        let found = -1;
        for (let shift = 1; shift < M && found < 0; shift += 1) {
          if (m - shift >= 0 && binOcc[topology.bins.offset[e] + m - shift] + beta <= binJam[topology.bins.offset[e] + m - shift] + 1e-9) found = m - shift;
          else if (m + shift < M && binOcc[topology.bins.offset[e] + m + shift] + beta <= binJam[topology.bins.offset[e] + m + shift] + 1e-9) found = m + shift;
        }
        if (found >= 0) {
          m = found;
          b = topology.bins.offset[e] + m;
        } else {
          // Search across all usable edges so jam capacity N_jam is never exceeded.
          let altFound = false;
          for (let shiftE = 1; shiftE < usable.length && !altFound; shiftE += 1) {
            for (const dirE of [-1, 1]) {
              const idxE = lo + dirE * shiftE;
              if (idxE < 0 || idxE >= usable.length) continue;
              const ue = usable[idxE];
              const uM = topology.bins.count[ue];
              const uOff = topology.bins.offset[ue];
              for (let um = 0; um < uM; um += 1) {
                if (binOcc[uOff + um] + beta <= binJam[uOff + um] + 1e-9) {
                  e = ue;
                  M = uM;
                  m = um;
                  b = uOff + um;
                  sPos = ((um + 0.5) / uM) * length[ue];
                  altFound = true;
                  break;
                }
              }
              if (altFound) break;
            }
          }
          if (!altFound) continue;
        }
      }
      const a = src[e], dVert = dst[e];
      const exitAssigned = gMeta?.exit !== undefined && gMeta?.exit !== null ? gMeta.exit : -1;
      const dTree = exitAssigned >= 0 && trees ? trees[exitIndex.get(exitAssigned)].time : baseTree.time;
      const dir = dTree[dVert] <= dTree[a] ? 1 : -1;
      const sFinal = foundBinS(sPos, m, M, length[e]);
      agents.push({
        edge: e,
        s: sFinal,
        dir,
        vert: dir > 0 ? dVert : a,
        bin: b,
        group: groupIdx,
        assigned: exitAssigned,
        meta: gMeta,
      });
      binOcc[b] += beta;
      if (dir > 0) binOccPos[b] += beta;
      else binOccNeg[b] += beta;
      placed += 1;
    }
    return placed;
  };

  let short = 0;
  let wanted = 0;
  if (groups && groups.length) {
    groups.forEach((g, gi) => {
      const count = g.count ?? (g.nodes ? g.nodes.length : 1);
      wanted += count;
      if (g.edges && g.edges.length) {
        const placed = placeAlongEdges(g.edges, count, g, gi);
        short += Math.max(0, count - placed);
      } else if (g.edge !== undefined && g.edge !== null) {
        const placed = placeAlongEdges([g.edge], count, g, gi);
        short += Math.max(0, count - placed);
      } else if (g.nodes && g.nodes.length) {
        const nodeSet = new Set(g.nodes);
        const induced = [];
        for (let e = 0; e < eCount; e += 1) {
          if (!blocked[e] && nodeSet.has(src[e]) && nodeSet.has(dst[e])) induced.push(e);
        }
        if (induced.length && !g.onVertices) {
          const placed = placeAlongEdges(induced, count, g, gi);
          short += Math.max(0, count - placed);
        } else {
          // Place directly at specified vertices (e.g., single-point start node).
          const validNodes = g.nodes.filter((v) => v >= 0 && v < vCount && !isExit[v] && Number.isFinite(baseTree.time[v]));
          if (!validNodes.length) {
            short += count;
          } else {
            for (let i = 0; i < count; i += 1) {
              const v = validNodes[count <= validNodes.length ? i : Math.floor(rand() * validNodes.length)];
              const exitAssigned = g.exit !== undefined && g.exit !== null ? g.exit : -1;
              agents.push({ edge: -1, s: 0, dir: 1, vert: v, bin: -1, group: gi, assigned: exitAssigned, meta: g });
            }
          }
        }
      }
    });
  } else {
    const walkableEdges = [];
    let totalA = 0;
    for (let e = 0; e < eCount; e += 1) {
      if (blocked[e] || eKind[e] === EDGE_KIND.STAIR || eKind[e] === EDGE_KIND.DOOR_THROAT) continue;
      if (Number.isFinite(baseTree.time[src[e]]) || Number.isFinite(baseTree.time[dst[e]])) {
        walkableEdges.push(e);
        totalA += eArea[e];
      }
    }
    wanted = Math.ceil(totalA / Math.max(0.1, occupantArea));
    const count = Math.min(wanted, maxPeople);
    placeAlongEdges(walkableEdges, count, null, -1);
  }

  const people = agents.length;
  const edge = new Int32Array(people);
  const s = new Float64Array(people);
  const dir = new Int8Array(people);
  const vert = new Int32Array(people);
  const bin = new Int32Array(people);
  const assigned = new Int32Array(people).fill(-1);
  const goal = new Int32Array(people).fill(-1);
  const groupOf = groups ? new Int32Array(people) : null;
  const vmax = new Float64Array(people);
  const ready = new Float64Array(people);
  const clock = new Float64Array(people);
  const alphaMob = new Float64Array(people).fill(1);
  const betaArea = new Float64Array(people).fill(1);
  const minClearWidth = new Float64Array(people);
  const stairCapable = new Uint8Array(people).fill(1);
  const fedHeat = new Float64Array(people);
  const fedGas = new Float64Array(people);
  const slowedBy = new Uint8Array(people);
  const exitOf = new Int32Array(people).fill(-1);
  const outAt = new Float32Array(people).fill(Infinity);
  const goneAt = new Float32Array(people).fill(Infinity);
  const switches = new Int32Array(people);
  const segs = Array.from({ length: people }, () => []);
  const extraPts = [];
  const lastPt = new Int32Array(people);
  const lastTime = new Float64Array(people);
  const waitAccum = new Float64Array(people);

  // Per-agent initialization & starting point registration.
  for (let i = 0; i < people; i += 1) {
    const ag = agents[i];
    const gm = ag.meta;
    edge[i] = ag.edge;
    s[i] = ag.s;
    dir[i] = ag.dir;
    vert[i] = ag.vert;
    bin[i] = ag.bin;
    if (groupOf) groupOf[i] = ag.group;
    if (ag.assigned >= 0) {
      if (!isExit[ag.assigned]) throw new Error("graphCrowd: a group's exit is not one of the exits");
      assigned[i] = ag.assigned;
      goal[i] = exitIndex.get(ag.assigned);
    }
    vmax[i] = gm?.speed ? drawSpeed(gm.speed, rand) : speed * (1 + spread * (2 * rand() - 1));
    const [early, late] = gm?.start ?? start;
    ready[i] = early + (late - early) * rand();
    const pre = gm?.preMovement ?? (gm?.start ? null : preMovement);
    if (pre) ready[i] = (gm?.alarm ?? alarm) + drawPreMovement(pre, preRand);
    clock[i] = ready[i];
    alphaMob[i] = gm?.headwayWeight ?? 1.0;
    betaArea[i] = gm?.areaFootprint ?? 1.0;
    minClearWidth[i] = gm?.minClearWidth ?? 0;
    stairCapable[i] = gm?.stairCapable === false ? 0 : 1;

    // Record initial coordinate point index (vertex index if at vertex, else extra point).
    if (edge[i] < 0) {
      lastPt[i] = vert[i];
    } else {
      const e = edge[i];
      const frac = s[i] / length[e];
      if (frac <= 1e-6) lastPt[i] = src[e];
      else if (frac >= 1 - 1e-6) lastPt[i] = dst[e];
      else {
        const pt = interpEdgePoint(topology, e, frac);
        extraPts.push(pt);
        lastPt[i] = vCount + extraPts.length - 1;
      }
    }
    lastTime[i] = ready[i];
  }
  const startAt = Float32Array.from(ready);

  // Exterior gathering place metadata (one per exit, using outward tangent).
  const ground = exitList.length ? Math.min(...exitList.map((ex) => xyz[ex * 3 + topology.up])) : 0;
  const gather = new Map();
  const [h1, h2] = [0, 1, 2].filter((c) => c !== topology.up);
  const gatherFor = (ex) => {
    if (gather.has(ex)) return gather.get(ex);
    const p = [xyz[ex * 3], xyz[ex * 3 + 1], xyz[ex * 3 + 2]];
    const d = [0, 0, 0];
    for (let k = indptr[ex]; k < indptr[ex + 1]; k += 1) {
      const nb = neighbours[k];
      for (let c = 0; c < 3; c += 1) if (c !== topology.up) d[c] += p[c] - xyz[nb * 3 + c];
    }
    let norm = Math.hypot(d[0], d[1], d[2]);
    if (norm < 1e-9) {
      d[h1] = 1;
      norm = 1;
    }
    const udir = d.map((x) => x / norm);
    const side = [0, 0, 0];
    side[h1] = -udir[h2];
    side[h2] = udir[h1];
    const centre = p.map((x, c) => (c === topology.up ? x : x + udir[c] * NAV_DEFAULTS.gatherReach));
    const g = { door: p, centre, dir: udir, side, above: p[topology.up] - ground, people: 0, last: 0 };
    gather.set(ex, g);
    return g;
  };

  // Exit choice flow trackers.
  const exitCap = Float64Array.from(exitList, (ex) => (vertexCap[ex] < Infinity ? vertexCap[ex] : doorCapacity(doorWidth)));
  const flow = Float64Array.from(exitCap);
  const passed = new Int32Array(exitList.length);
  const held = new Uint8Array(exitList.length);

  // Fair-queue deficit trackers per merge vertex: Map<mergeKey, Map<inEdge, number>>.
  const mergeDeficit = new Map();

  // Edge statistics for reporting/export.
  const edgePeakDensity = new Float64Array(eCount);
  const edgePassed = new Int32Array(eCount);
  const vertexPassed = new Int32Array(vCount);
  const vertexBranchPassed = new Map();

  const state = {
    topology,
    hazard,
    config: {
      dt,
      horizon,
      replan,
      choice,
      fd,
      vMin,
      densityWindow,
      counterflowGamma,
      leaveAtExit,
      smokeRelation,
      smokeSpeedName: smokeRelation ? (typeof smokeSpeed === "string" ? smokeSpeed : "custom") : null,
      doseForm,
      activity,
      fedCrit,
      mergeWeights,
      doorWidth,
      usePassageCap,
      occupantArea,
      sampleInterval,
    },
    time: 0,
    stepCount: 0,
    lastWeigh: 0,
    lastReplan: 0,
    people,
    left: people,
    wanted,
    short,
    unreached,
    released: 0,
    longestWait: 0,
    exitList,
    isExit,
    exitIndex,
    baseTree,
    trees,
    weighing,
    vertexCap,
    vertexFree: new Float64Array(vCount),
    edgeCapDir,
    edgeFreeIn: new Float64Array(eCount * 2),
    toThroat,
    binJam,
    binOcc,
    binOccPos,
    binOccNeg,
    edge,
    s,
    dir,
    vert,
    bin,
    assigned,
    goal,
    groupOf,
    vmax,
    ready,
    clock,
    alphaMob,
    betaArea,
    minClearWidth,
    stairCapable,
    fedHeat,
    fedGas,
    slowedBy,
    exitOf,
    outAt,
    goneAt,
    switches,
    startAt,
    segs,
    extraPts,
    lastPt,
    lastTime,
    waitAccum,
    gather,
    gatherFor,
    exitCap,
    flow,
    passed,
    held,
    mergeDeficit,
    edgePeakDensity,
    edgePassed,
    vertexPassed,
    vertexBranchPassed,
    // Auxiliary quick lookups from CSR.
    csrDirs: dirs,
  };

  // Initial exit weighing at t = 0 if quickest choice applies.
  if (trees && weighing) weighExits(state, 0);

  return state;
}

function foundBinS(sPos, m, M, L) {
  const ds = L / M;
  const lo = m * ds + 1e-6;
  const hi = (m + 1) * ds - 1e-6;
  return Math.min(hi, Math.max(lo, sPos));
}

function interpEdgePoint(topology, e, frac) {
  const vXyz = topology.vertices.xyz;
  const a = topology.edges.src[e], b = topology.edges.dst[e];
  const f = Math.min(1, Math.max(0, frac));
  return [
    vXyz[a * 3] + f * (vXyz[b * 3] - vXyz[a * 3]),
    vXyz[a * 3 + 1] + f * (vXyz[b * 3 + 1] - vXyz[a * 3 + 1]),
    vXyz[a * 3 + 2] + f * (vXyz[b * 3 + 2] - vXyz[a * 3 + 2]),
  ];
}

function remDistOf(state, i) {
  if (state.exitOf[i] >= 0) return -1;
  const tree = state.goal[i] >= 0 && state.trees ? state.trees[state.goal[i]] : state.baseTree;
  const e = state.edge[i];
  if (e < 0) return tree.time[state.vert[i]];
  const L = state.topology.edges.length[e];
  const remOnEdge = state.dir[i] > 0 ? L - state.s[i] : state.s[i];
  return remOnEdge + tree.time[state.vert[i]];
}

function treeForAgent(state, i) {
  return state.goal[i] >= 0 && state.trees ? state.trees[state.goal[i]] : state.baseTree;
}

function pathClear(state, g, v, t) {
  const tr = state.trees[g];
  if (!Number.isFinite(tr.time[v])) return false;
  let cur = v;
  let guard = 0;
  const limit = state.topology.vertices.count + 2;
  while (cur >= 0 && guard < limit) {
    if (state.hazard.closesVertex(cur) <= t) return false;
    const ne = tr.nextEdge[cur];
    if (ne < 0) break;
    if (state.hazard.closesEdge(ne) <= t) return false;
    cur = tr.nextVertex[cur];
    guard += 1;
  }
  return true;
}

function weighExits(state, t) {
  if (t > state.lastWeigh) {
    const span = t - state.lastWeigh;
    const a = 1 - Math.exp(-span / NAV_DEFAULTS.flowSeconds);
    for (let g = 0; g < state.flow.length; g += 1) {
      const target = state.held[g] ? state.passed[g] / span : state.exitCap[g];
      state.flow[g] += (target - state.flow[g]) * a;
    }
    state.passed.fill(0);
    state.held.fill(0);
    state.lastWeigh = t;
  }
  const active = [];
  for (let i = 0; i < state.people; i += 1) if (state.exitOf[i] < 0) active.push(i);
  active.sort((p, q) => remDistOf(state, p) - remDistOf(state, q) || p - q);

  const distsPerExit = state.trees.map(() => []);
  const distOfAgentTo = (i, g) => {
    const tr = state.trees[g];
    const e = state.edge[i];
    if (e < 0) return tr.time[state.vert[i]];
    const L = state.topology.edges.length[e];
    const a = state.topology.edges.src[e], b = state.topology.edges.dst[e];
    return Math.min(state.s[i] + tr.time[a], (L - state.s[i]) + tr.time[b]);
  };
  for (const i of active) {
    if (state.goal[i] >= 0) distsPerExit[state.goal[i]].push(distOfAgentTo(i, state.goal[i]));
  }
  for (const list of distsPerExit) list.sort((x, y) => x - y);

  const aheadCount = (g, d) => {
    const list = distsPerExit[g];
    let lo = 0, hi = list.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (list[mid] < d - 1e-6) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };
  const outBy = (i, g) => {
    const d = distOfAgentTo(i, g);
    const bef = aheadCount(g, d);
    const fl = Math.max(state.flow[g], NAV_DEFAULTS.flowFloor * state.exitCap[g]);
    return Math.max(d / state.vmax[i], bef > 0 ? bef / fl : 0);
  };

  for (const i of active) {
    const v = state.vert[i];
    const own = state.goal[i];
    if (state.assigned[i] >= 0) {
      if (pathClear(state, own, v, t)) continue;
      state.assigned[i] = -1;
      state.released += 1;
      if (!state.weighing) {
        state.goal[i] = -1;
        continue;
      }
    } else if (!state.weighing) continue;

    let keep = Infinity;
    if (own >= 0 && pathClear(state, own, v, t)) keep = outBy(i, own);
    let pick = keep < Infinity ? own : -1;
    let bar = keep < Infinity ? Math.min(keep - NAV_DEFAULTS.switchGain, keep * (1 - NAV_DEFAULTS.switchShare)) : Infinity;
    for (let g = 0; g < state.trees.length; g += 1) {
      if (g === own) continue;
      const d = distOfAgentTo(i, g);
      if (!Number.isFinite(d) || !pathClear(state, g, v, t)) continue;
      const est = outBy(i, g);
      if (est < bar) {
        pick = g;
        bar = est;
      }
    }
    if (t > 0 && pick !== own && pick >= 0) state.switches[i] += 1;
    state.goal[i] = pick;
    // Update on-edge direction if agent switched exit to reverse along current edge.
    if (pick >= 0 && state.edge[i] >= 0) {
      const e = state.edge[i];
      const tr = state.trees[pick];
      const a = state.topology.edges.src[e], b = state.topology.edges.dst[e];
      const L = state.topology.edges.length[e];
      const wantDir = (L - state.s[i]) + tr.time[b] <= state.s[i] + tr.time[a] ? 1 : -1;
      if (wantDir !== state.dir[i]) reverseOnEdge(state, i, t);
    }
    if (pick >= 0) {
      const list = distsPerExit[pick];
      const d = distOfAgentTo(i, pick);
      list.push(d);
      list.sort((x, y) => x - y);
    }
  }
}

function reverseOnEdge(state, i, t) {
  const e = state.edge[i];
  if (e < 0) return;
  const b = state.bin[i];
  const beta = state.betaArea[i];
  if (b >= 0) {
    if (state.dir[i] > 0) {
      state.binOccPos[b] = Math.max(0, state.binOccPos[b] - beta);
      state.binOccNeg[b] += beta;
    } else {
      state.binOccNeg[b] = Math.max(0, state.binOccNeg[b] - beta);
      state.binOccPos[b] += beta;
    }
  }
  // Emit waypoint segment at reversal point.
  const frac = state.s[i] / state.topology.edges.length[e];
  const pt = interpEdgePoint(state.topology, e, frac);
  state.extraPts.push(pt);
  const ptIdx = state.topology.vertices.count + state.extraPts.length - 1;
  if (t > state.lastTime[i] + 1e-9 || ptIdx !== state.lastPt[i]) {
    state.segs[i].push(state.lastTime[i], t, state.lastPt[i], ptIdx);
    state.lastPt[i] = ptIdx;
    state.lastTime[i] = t;
  }
  state.dir[i] = -state.dir[i];
  state.vert[i] = state.dir[i] > 0 ? state.topology.edges.dst[e] : state.topology.edges.src[e];
}

/**
 * Compute longitudinal 1-D density and counterflow factor over a physical
 * sliding window of length `densityWindow` (default 4 m) centred on agent `i`,
 * extending seamlessly across continuous corridor vertices so the reading is
 * invariant to edge subdivision.
 */
function localDensity(state, i) {
  const e0 = state.edge[i];
  if (e0 < 0) return { rho: 0, counterflow: 1 };
  const topo = state.topology;
  const half = state.config.densityWindow * 0.5;
  let occSum = 0, areaSum = 0, posSum = 0, negSum = 0;

  const accumulateEdgeSpan = (e, loS, hiS, alignSign) => {
    const L = topo.edges.length[e];
    const aLo = Math.max(0, loS);
    const aHi = Math.min(L, hiS);
    if (aHi <= aLo + 1e-9) return;
    const M = topo.bins.count[e];
    const ds = L / M;
    const off = topo.bins.offset[e];
    const m0 = Math.max(0, Math.floor(aLo / ds));
    const m1 = Math.min(M - 1, Math.floor((aHi - 1e-9) / ds));
    for (let m = m0; m <= m1; m += 1) {
      const bLo = m * ds;
      const bHi = (m + 1) * ds;
      const ov = Math.min(aHi, bHi) - Math.max(aLo, bLo);
      if (ov <= 1e-9) continue;
      const frac = ov / ds;
      const b = off + m;
      occSum += frac * state.binOcc[b];
      areaSum += frac * topo.bins.area[b];
      if (alignSign > 0) {
        posSum += frac * state.binOccPos[b];
        negSum += frac * state.binOccNeg[b];
      } else {
        posSum += frac * state.binOccNeg[b];
        negSum += frac * state.binOccPos[b];
      }
    }
  };

  // Current edge overlap.
  const L0 = topo.edges.length[e0];
  const s0 = state.s[i];
  accumulateEdgeSpan(e0, s0 - half, s0 + half, state.dir[i]);

  // Extend along degree-2 / same-kind corridor continuations beyond src/dst for subdivision invariance.
  const extendBeyond = (startVert, prevEdge, remDist, forwardDir) => {
    let curV = startVert;
    let prevE = prevEdge;
    let rem = remDist;
    let guard = 0;
    while (rem > 1e-6 && guard < 16) {
      if (state.isExit[curV] || topo.vertices.kind[curV] === VERTEX_KIND.DOOR) break;
      const k0 = topo.csr.indptr[curV], k1 = topo.csr.indptr[curV + 1];
      if (k1 - k0 !== 2) break; // stop at junctions/dead-ends
      const nextIdx = topo.csr.edgeIds[k0] === prevE ? k0 + 1 : k0;
      const ne = topo.csr.edgeIds[nextIdx];
      if (topo.edges.kind[ne] !== topo.edges.kind[e0] || Math.abs(topo.edges.width[ne] - topo.edges.width[e0]) > 0.25) break;
      const nDir = topo.csr.dirs[nextIdx]; // +1 means curV === src[ne], -1 means curV === dst[ne]
      const nL = topo.edges.length[ne];
      const take = Math.min(rem, nL);
      const align = forwardDir > 0 ? nDir : -nDir;
      if (nDir > 0) accumulateEdgeSpan(ne, 0, take, align);
      else accumulateEdgeSpan(ne, nL - take, nL, align);
      rem -= take;
      prevE = ne;
      curV = topo.csr.neighbours[nextIdx];
      guard += 1;
    }
  };

  if (s0 + half > L0) extendBeyond(topo.edges.dst[e0], e0, s0 + half - L0, state.dir[i] > 0 ? 1 : -1);
  if (s0 - half < 0) extendBeyond(topo.edges.src[e0], e0, half - s0, state.dir[i] > 0 ? -1 : 1);

  // Lone walker rule: if no other agents exist inside the window, density is 0.
  const others = occSum - state.betaArea[i];
  if (others <= 1e-6 || !(areaSum > 1e-9)) return { rho: 0, counterflow: 1 };
  const rho = occSum / areaSum;
  let counterflow = 1;
  if (posSum > 1e-6 && negSum > 1e-6 && state.config.counterflowGamma > 0) {
    counterflow = Math.max(0.2, 1 - state.config.counterflowGamma * (Math.min(posSum, negSum) / (posSum + negSum)));
  }
  return { rho, counterflow };
}

function exitAgent(state, i, exitV, tCross) {
  const e = state.edge[i];
  const b = state.bin[i];
  if (b >= 0) {
    const beta = state.betaArea[i];
    state.binOcc[b] = Math.max(0, state.binOcc[b] - beta);
    if (state.dir[i] > 0) state.binOccPos[b] = Math.max(0, state.binOccPos[b] - beta);
    else state.binOccNeg[b] = Math.max(0, state.binOccNeg[b] - beta);
    state.bin[i] = -1;
  }
  if (e >= 0) state.edgePassed[e] += 1;
  state.vertexPassed[exitV] += 1;
  if (tCross > state.lastTime[i] + 1e-9 || exitV !== state.lastPt[i]) {
    state.segs[i].push(state.lastTime[i], tCross, state.lastPt[i], exitV);
    state.lastPt[i] = exitV;
    state.lastTime[i] = tCross;
  }
  const g = state.gatherFor(exitV);
  const idx = g.people;
  g.people += 1;
  g.last = Math.max(g.last, tCross);
  if (state.config.leaveAtExit) {
    state.goneAt[i] = tCross;
  } else {
    const r = 0.45 * Math.sqrt(idx + 0.5);
    const ang = idx * 2.399963;
    const cand = g.centre.map((x, c) => x + r * (Math.cos(ang) * g.dir[c] + Math.sin(ang) * g.side[c]));
    state.extraPts.push(cand);
    const spotIdx = state.topology.vertices.count + state.extraPts.length - 1;
    const walk = Math.hypot(cand[0] - g.door[0], cand[1] - g.door[1], cand[2] - g.door[2]);
    state.segs[i].push(tCross, tCross + walk / Math.max(0.1, state.vmax[i]), exitV, spotIdx);
  }
  state.edge[i] = -1;
  state.vert[i] = exitV;
  state.exitOf[i] = exitV;
  state.outAt[i] = tCross;
  if (state.trees) {
    const gi = state.exitIndex.get(exitV);
    if (gi !== undefined) state.passed[gi] += 1;
  }
  state.left -= 1;
}

function enterEdge(state, i, v, nextE, tEnter) {
  const topo = state.topology;
  const oldE = state.edge[i];
  const oldB = state.bin[i];
  const beta = state.betaArea[i];
  const nextDir = topo.edges.src[nextE] === v ? 1 : -1;
  const M = topo.bins.count[nextE];
  const entryBin = topo.bins.offset[nextE] + (nextDir > 0 ? 0 : M - 1);

  if (oldB >= 0) {
    state.binOcc[oldB] = Math.max(0, state.binOcc[oldB] - beta);
    if (state.dir[i] > 0) state.binOccPos[oldB] = Math.max(0, state.binOccPos[oldB] - beta);
    else state.binOccNeg[oldB] = Math.max(0, state.binOccNeg[oldB] - beta);
  }
  if (oldE >= 0) state.edgePassed[oldE] += 1;
  state.vertexPassed[v] += 1;

  if (tEnter > state.lastTime[i] + 1e-9 || v !== state.lastPt[i]) {
    state.segs[i].push(state.lastTime[i], tEnter, state.lastPt[i], v);
    state.lastPt[i] = v;
    state.lastTime[i] = tEnter;
  }
  state.edge[i] = nextE;
  state.dir[i] = nextDir;
  state.s[i] = nextDir > 0 ? 0 : topo.edges.length[nextE];
  state.vert[i] = nextDir > 0 ? topo.edges.dst[nextE] : topo.edges.src[nextE];
  state.bin[i] = entryBin;
  state.binOcc[entryBin] += beta;
  if (nextDir > 0) state.binOccPos[entryBin] += beta;
  else state.binOccNeg[entryBin] += beta;
  state.clock[i] = tEnter;
}

function accumulateFed(state, i, sample, dtSpent) {
  if (!(dtSpent > 0) || !sample) return;
  if (sample.T > 20) state.fedHeat[i] += heatRate(sample.T) * (dtSpent / 60);
  if (sample.co > 0 || (sample.o2 != null && sample.o2 < 20.9)) {
    state.fedGas[i] += asphyxiantRate(sample.co, sample.co2, sample.o2, state.config.doseForm, state.config.activity) * (dtSpent / 60);
  }
}

function advanceOnEdge(state, i, tStart, tEnd) {
  const dtRem = tEnd - tStart;
  if (!(dtRem > 1e-9) || state.edge[i] < 0) return { reached: false, tArr: tEnd };
  const topo = state.topology;
  const e = state.edge[i];
  const L = topo.edges.length[e];
  const M = topo.bins.count[e];
  const ds = L / M;
  const off = topo.bins.offset[e];
  const d = state.dir[i];

  // Sample hazard at current edge position for smoke slowing + personal Lagrangian FED.
  const sNorm = state.s[i] / L;
  const sample = state.hazard.sampleEdge(e, sNorm, tStart);
  const K = sample.vis < MAX_VISIBILITY ? SIGN_CONSTANT / Math.max(1e-6, sample.vis) : 0;
  const smkShare = state.config.smokeRelation ? smokeFactor(state.config.smokeRelation, K) : 1;
  if (smkShare < 1) state.slowedBy[i] = 1;

  // Grade / stair speed scaling.
  const isStair = topo.edges.kind[e] === EDGE_KIND.STAIR;
  const rise = d > 0 ? topo.edges.slope[e] : -topo.edges.slope[e];
  const k0 = isStair ? NAV_DEFAULTS.kStair * (rise > 0.02 ? NAV_DEFAULTS.stairUp : 1) : NAV_DEFAULTS.k;
  const own = state.vmax[i] * (k0 / NAV_DEFAULTS.k) * smkShare;

  // Local 1-D longitudinal density (capped at QUEUE_DENSITY within DOOR_QUEUE_M of a throat).
  const { rho, counterflow } = localDensity(state, i);
  const remToEnd = d > 0 ? L - state.s[i] : state.s[i];
  const nearThroat = remToEnd + state.toThroat[state.vert[i]] <= NAV_DEFAULTS.doorQueueM;
  const effRho = nearThroat ? Math.min(rho, NAV_DEFAULTS.queueDensity) : rho;
  const vel = edgeSpeed(effRho, { own, k0, fd: state.config.fd, vMin: state.config.vMin, counterflow });

  // Track peak density on edge.
  if (rho > state.edgePeakDensity[e]) state.edgePeakDensity[e] = rho;

  // Mid-edge fire reversal check: if downstream bin is closed while current bin is tenable, turn back!
  const curM = state.bin[i] - off;
  const nextM = curM + d;
  const curClosed = state.hazard.closesStation(e, curM) <= tStart;
  if (!curClosed && nextM >= 0 && nextM < M && state.hazard.closesStation(e, nextM) <= tStart) {
    if (state.assigned[i] < 0) state.goal[i] = -1;
    reverseOnEdge(state, i, tStart);
    return advanceOnEdge(state, i, tStart, tEnd);
  }
  if (!curClosed && state.hazard.closesVertex(state.vert[i]) <= tStart) {
    const origV = d > 0 ? topo.edges.src[e] : topo.edges.dst[e];
    if (state.hazard.closesVertex(origV) > tStart) {
      if (state.assigned[i] < 0) state.goal[i] = -1;
      reverseOnEdge(state, i, tStart);
      return advanceOnEdge(state, i, tStart, tEnd);
    }
  }

  let sNew = state.s[i] + d * vel * dtRem;
  let reached = false;
  let tArr = tEnd;

  // Enforce inter-bin spillback (never let downstream bin exceed N_jam).
  const targetM = d > 0 ? Math.min(M - 1, Math.floor(Math.min(L - 1e-9, sNew) / ds)) : Math.max(0, Math.floor(Math.max(0, sNew) / ds));
  if (targetM !== curM) {
    let mWalk = curM;
    while (mWalk !== targetM) {
      const mTry = mWalk + d;
      const bTry = off + mTry;
      if (!curClosed && state.hazard.closesStation(e, mTry) <= tStart) {
        // Blocked by mid-edge fire bin; clamp at bin boundary and reverse next check.
        sNew = d > 0 ? (mWalk + 1) * ds - 1e-6 : mWalk * ds + 1e-6;
        break;
      }
      if (state.binOcc[bTry] + state.betaArea[i] > state.binJam[bTry] + 1e-9) {
        // Downstream bin full: stop cleanly at bin boundary.
        sNew = d > 0 ? (mWalk + 1) * ds - 1e-6 : mWalk * ds + 1e-6;
        break;
      }
      // Move occupancy to bTry.
      const bOld = off + mWalk;
      const beta = state.betaArea[i];
      state.binOcc[bOld] = Math.max(0, state.binOcc[bOld] - beta);
      state.binOcc[bTry] += beta;
      if (d > 0) {
        state.binOccPos[bOld] = Math.max(0, state.binOccPos[bOld] - beta);
        state.binOccPos[bTry] += beta;
      } else {
        state.binOccNeg[bOld] = Math.max(0, state.binOccNeg[bOld] - beta);
        state.binOccNeg[bTry] += beta;
      }
      state.bin[i] = bTry;
      mWalk = mTry;
    }
  }

  if (d > 0 && sNew >= L - 1e-9) {
    const distLeft = Math.max(0, L - state.s[i]);
    tArr = tStart + distLeft / vel;
    state.s[i] = L;
    reached = true;
  } else if (d < 0 && sNew <= 1e-9) {
    const distLeft = Math.max(0, state.s[i]);
    tArr = tStart + distLeft / vel;
    state.s[i] = 0;
    reached = true;
  } else {
    state.s[i] = sNew;
    // Emit periodic trajectory waypoint on long edges so time-resolved speed probes stay exact.
    if (state.config.sampleInterval > 0 && tEnd - state.lastTime[i] >= state.config.sampleInterval - 1e-9) {
      const pt = interpEdgePoint(topo, e, state.s[i] / L);
      state.extraPts.push(pt);
      const ptIdx = topo.vertices.count + state.extraPts.length - 1;
      state.segs[i].push(state.lastTime[i], tEnd, state.lastPt[i], ptIdx);
      state.lastPt[i] = ptIdx;
      state.lastTime[i] = tEnd;
    }
  }

  // Integrate Lagrangian FED over actual elapsed travel interval [tStart, tArr].
  const dtSpent = Math.max(0, tArr - tStart);
  accumulateFed(state, i, sample, dtSpent);
  state.clock[i] = tArr;
  return { reached, tArr };
}

/**
 * Advance the navigation-graph crowd simulation by one tick `dt`.
 * Returns lightweight StepMetrics (useful for external Agent API loops).
 */
export function stepNavCrowd(state, dtIn = state.config.dt, hazardOverride = null) {
  const dt = dtIn;
  if (hazardOverride) state.hazard = createHazardField(state.topology, hazardOverride);
  const t = state.time;
  const tEnd = t + dt;
  const topo = state.topology;

  // Periodic fire replanning and quickest-exit weighing.
  if (state.stepCount > 0 && t - state.lastReplan >= state.config.replan - 1e-9) {
    state.baseTree = topoWalkTree(topo, state.exitList, { hazard: state.hazard, t });
    if (state.trees) {
      state.trees = state.exitList.map((ex) => topoWalkTree(topo, [ex], { hazard: state.hazard, t }));
      weighExits(state, t);
    }
    state.lastReplan = t;
  }

  // Sort active agents closest to their exit first so queues clear front-to-back.
  const active = [];
  for (let i = 0; i < state.people; i += 1) {
    if (state.exitOf[i] < 0 && state.ready[i] <= tEnd + 1e-9) active.push(i);
  }
  active.sort((p, q) => remDistOf(state, p) - remDistOf(state, q) || state.clock[p] - state.clock[q] || p - q);

  // Phase 1: Advance on-edge agents up to their target vertex or tEnd; collect boundary arrivals.
  // Boundary map key: `${v}:${nextKey}` -> Map<inBranch, Array<{i, tArr, nextE, v}>>
  const boundary = new Map();
  const queueBoundary = (v, nextE, inBranch, i, tArr) => {
    const key = `${v}:${nextE}`;
    let byBranch = boundary.get(key);
    if (!byBranch) {
      byBranch = new Map();
      boundary.set(key, byBranch);
    }
    let list = byBranch.get(inBranch);
    if (!list) {
      list = [];
      byBranch.set(inBranch, list);
    }
    list.push({ i, tArr, nextE, v, inBranch });
  };

  const resolveNextEdge = (i, v) => {
    if (state.isExit[v]) return -1;
    // Check agent-specific accessibility if needed.
    if (!state.stairCapable[i] || state.minClearWidth[i] > 0) {
      const tr = topoWalkTree(topo, state.goal[i] >= 0 ? [state.exitList[state.goal[i]]] : state.exitList, {
        hazard: state.hazard,
        t,
        stairCapable: Boolean(state.stairCapable[i]),
        minClearWidth: state.minClearWidth[i],
      });
      return tr.nextEdge[v];
    }
    const tr = treeForAgent(state, i);
    let ne = tr.nextEdge[v];
    const nextClosed = ne >= 0 && (state.hazard.closesEdge(ne) <= t || state.hazard.closesVertex(topo.edges.src[ne] === v ? topo.edges.dst[ne] : topo.edges.src[ne]) <= t);
    if (nextClosed && state.hazard.closesVertex(v) > t) {
      // Refresh routing tree immediately when an active hazard blocks the planned next edge.
      state.baseTree = topoWalkTree(topo, state.exitList, { hazard: state.hazard, t });
      if (state.trees) {
        state.trees = state.exitList.map((ex) => topoWalkTree(topo, [ex], { hazard: state.hazard, t }));
      }
      state.lastReplan = t;
      ne = state.baseTree.nextEdge[v];
      if (ne >= 0 && state.hazard.closesEdge(ne) <= t) ne = -1;
    }
    return ne;
  };

  for (const i of active) {
    const t0 = Math.max(t, state.ready[i], state.clock[i]);
    if (t0 > tEnd + 1e-9) continue;
    if (state.edge[i] < 0) {
      // Agent starting/waiting at a vertex.
      const v = state.vert[i];
      if (state.isExit[v]) {
        queueBoundary(v, -1, -1, i, t0);
      } else {
        const ne = resolveNextEdge(i, v);
        if (ne >= 0) queueBoundary(v, ne, -1, i, t0);
        else state.clock[i] = tEnd;
      }
      continue;
    }
    const res = advanceOnEdge(state, i, t0, tEnd);
    if (res.reached) {
      const v = state.vert[i];
      const inEdge = state.edge[i];
      if (state.isExit[v]) {
        queueBoundary(v, -1, inEdge, i, res.tArr);
      } else {
        const ne = resolveNextEdge(i, v);
        if (ne >= 0) queueBoundary(v, ne, inEdge, i, res.tArr);
        else {
          // Cut off at vertex v: stay at edge end.
          state.clock[i] = tEnd;
        }
      }
    }
  }

  // Phase 2: Service boundary crossings with exact throat/edge capacity & deficit round-robin fair merge.
  let exitedThisStep = 0;
  for (const [mergeKey, byBranch] of boundary) {
    const branches = [...byBranch.keys()].sort((a, b) => a - b);
    for (const bKey of branches) byBranch.get(bKey).sort((x, y) => x.tArr - y.tArr || x.i - y.i);

    let defMap = state.mergeDeficit.get(mergeKey);
    if (!defMap) {
      defMap = new Map();
      state.mergeDeficit.set(mergeKey, defMap);
    }
    const multiBranch = branches.length >= 2;
    if (!multiBranch) defMap.clear();

    const mergeWeight = (v, bKey) => {
      const custom = state.config.mergeWeights?.[v]?.[bKey];
      return custom > 0 ? custom : 1.0;
    };

    const isContinuation = (v, inE, nextE) => {
      if (inE < 0 || nextE < 0 || state.isExit[v] || topo.vertices.kind[v] === VERTEX_KIND.DOOR) return false;
      if (topo.csr.indptr[v + 1] - topo.csr.indptr[v] !== 2) return false;
      return topo.edges.kind[inE] === topo.edges.kind[nextE] && topo.edges.width[nextE] >= topo.edges.width[inE] - 1e-6;
    };

    const accumulateWait = (it) => {
      const iWait = it.i;
      const dtWait = Math.max(0, tEnd - it.tArr);
      if (dtWait > 0) {
        state.waitAccum[iWait] += dtWait;
        if (state.waitAccum[iWait] > state.longestWait) state.longestWait = state.waitAccum[iWait];
        const eWait = state.edge[iWait];
        if (eWait >= 0) {
          const sm = state.hazard.sampleEdge(eWait, state.s[iWait] / topo.edges.length[eWait], it.tArr);
          accumulateFed(state, iWait, sm, dtWait);
        }
      }
      if (state.goal[iWait] >= 0) state.held[state.goal[iWait]] = 1;
      state.clock[iWait] = tEnd;
    };

    let progress = true;
    while (progress) {
      progress = false;
      const readyBranches = branches.filter((bk) => byBranch.get(bk).length > 0);
      if (!readyBranches.length) break;

      // Pick next branch using projected zero-sum weighted DRR (committed only when a slot opens).
      let chosenBranch = readyBranches[0];
      let wSum = 0;
      if (readyBranches.length >= 2) {
        let bestDef = -Infinity;
        for (const bk of readyBranches) {
          const w = mergeWeight(byBranch.get(bk)[0].v, bk);
          wSum += w;
          const proj = (defMap.get(bk) ?? 0) + w;
          if (proj > bestDef + 1e-12) {
            bestDef = proj;
            chosenBranch = bk;
          }
        }
      }

      const item = byBranch.get(chosenBranch)[0];
      const { i, tArr, nextE, v, inBranch } = item;

      // Check exit/door throat availability.
      const vCap = state.vertexCap[v];
      let tOpen = vCap < Infinity ? Math.max(tArr, state.vertexFree[v]) : tArr;
      let edgeDirSlot = -1;
      let entryBin = -1;

      if (nextE >= 0) {
        const nextDir = topo.edges.src[nextE] === v ? 1 : -1;
        if (!isContinuation(v, inBranch, nextE)) {
          edgeDirSlot = nextE * 2 + (nextDir > 0 ? 0 : 1);
          const eCap = state.edgeCapDir[edgeDirSlot];
          if (eCap < Infinity) tOpen = Math.max(tOpen, state.edgeFreeIn[edgeDirSlot]);
        }
        const M = topo.bins.count[nextE];
        entryBin = topo.bins.offset[nextE] + (nextDir > 0 ? 0 : M - 1);
        // Check downstream receiving capacity (spillback).
        if (state.binOcc[entryBin] + state.betaArea[i] > state.binJam[entryBin] + 1e-9) {
          // Receiving bin full: hold all waiting agents on this boundary for this tick.
          for (const bk of readyBranches) for (const it of byBranch.get(bk)) accumulateWait(it);
          break;
        }
      }

      // Check fire closure right before crossing.
      if (state.hazard.closesVertex(v) <= tOpen || (nextE >= 0 && state.hazard.closesEdge(nextE) <= tOpen)) {
        accumulateWait(item);
        byBranch.get(chosenBranch).shift();
        progress = true;
        continue;
      }

      if (tOpen > tEnd + 1e-9) {
        // Throat not free within this tick: accumulate wait for all queued arrivals and stop.
        for (const bk of readyBranches) for (const it of byBranch.get(bk)) accumulateWait(it);
        break;
      }

      // Grant passage at exact continuous time tOpen and commit zero-sum DRR deficit update.
      byBranch.get(chosenBranch).shift();
      if (readyBranches.length >= 2) {
        for (const bk of readyBranches) {
          const w = mergeWeight(v, bk);
          defMap.set(bk, (defMap.get(bk) ?? 0) + w - (bk === chosenBranch ? wSum : 0));
        }
        // Record branch merge provenance for verification diagnostics.
        const bStats = state.vertexBranchPassed.get(v) || new Map();
        bStats.set(inBranch, (bStats.get(inBranch) ?? 0) + 1);
        state.vertexBranchPassed.set(v, bStats);
      }

      const wait = Math.max(0, tOpen - tArr);
      if (wait > 0) {
        state.waitAccum[i] += wait;
        if (state.waitAccum[i] > state.longestWait) state.longestWait = state.waitAccum[i];
        const eWait = state.edge[i];
        if (eWait >= 0) {
          const sm = state.hazard.sampleEdge(eWait, state.s[i] / topo.edges.length[eWait], tArr);
          accumulateFed(state, i, sm, wait);
        }
      }

      if (vCap < Infinity) state.vertexFree[v] = tOpen + state.alphaMob[i] / vCap;
      if (edgeDirSlot >= 0 && state.edgeCapDir[edgeDirSlot] < Infinity) {
        state.edgeFreeIn[edgeDirSlot] = tOpen + state.alphaMob[i] / state.edgeCapDir[edgeDirSlot];
      }

      if (nextE < 0) {
        exitAgent(state, i, v, tOpen);
        exitedThisStep += 1;
      } else {
        enterEdge(state, i, v, nextE, tOpen);
        // Advance remaining sub-tick time on next edge (handles short subdivided edges seamlessly!).
        let subStart = tOpen;
        let hops = 0;
        while (subStart < tEnd - 1e-9 && state.edge[i] >= 0 && hops < 16) {
          const r2 = advanceOnEdge(state, i, subStart, tEnd);
          if (!r2.reached) break;
          const v2 = state.vert[i];
          if (state.isExit[v2]) {
            const v2Cap = state.vertexCap[v2];
            const t2Open = v2Cap < Infinity ? Math.max(r2.tArr, state.vertexFree[v2]) : r2.tArr;
            if (t2Open <= tEnd + 1e-9 && state.hazard.closesVertex(v2) > t2Open) {
              const w2 = Math.max(0, t2Open - r2.tArr);
              if (w2 > 0) {
                state.waitAccum[i] += w2;
                if (state.waitAccum[i] > state.longestWait) state.longestWait = state.waitAccum[i];
              }
              if (v2Cap < Infinity) state.vertexFree[v2] = t2Open + state.alphaMob[i] / v2Cap;
              exitAgent(state, i, v2, t2Open);
              exitedThisStep += 1;
            }
            break;
          }
          const ne2 = resolveNextEdge(i, v2);
          if (ne2 < 0) break;
          const v2Cap = state.vertexCap[v2];
          let t2Open = v2Cap < Infinity ? Math.max(r2.tArr, state.vertexFree[v2]) : r2.tArr;
          const nd2 = topo.edges.src[ne2] === v2 ? 1 : -1;
          const slot2 = isContinuation(v2, state.edge[i], ne2) ? -1 : ne2 * 2 + (nd2 > 0 ? 0 : 1);
          if (slot2 >= 0 && state.edgeCapDir[slot2] < Infinity) t2Open = Math.max(t2Open, state.edgeFreeIn[slot2]);
          const M2 = topo.bins.count[ne2];
          const eb2 = topo.bins.offset[ne2] + (nd2 > 0 ? 0 : M2 - 1);
          if (t2Open > tEnd + 1e-9 || state.binOcc[eb2] + state.betaArea[i] > state.binJam[eb2] + 1e-9) break;
          if (state.hazard.closesVertex(v2) <= t2Open || state.hazard.closesEdge(ne2) <= t2Open) break;
          const w2 = Math.max(0, t2Open - r2.tArr);
          if (w2 > 0) {
            state.waitAccum[i] += w2;
            if (state.waitAccum[i] > state.longestWait) state.longestWait = state.waitAccum[i];
          }
          if (v2Cap < Infinity) state.vertexFree[v2] = t2Open + state.alphaMob[i] / v2Cap;
          if (slot2 >= 0 && state.edgeCapDir[slot2] < Infinity) state.edgeFreeIn[slot2] = t2Open + state.alphaMob[i] / state.edgeCapDir[slot2];
          enterEdge(state, i, v2, ne2, t2Open);
          subStart = t2Open;
          hops += 1;
        }
      }
      progress = true;
    }
  }

  state.time = tEnd;
  state.stepCount += 1;
  return {
    time: state.time,
    inside: state.left,
    exited: state.people - state.left,
    exitedThisStep,
  };
}

/**
 * Pack a completed (or intermediate) NavCrowd state into the exact Studio
 * PlaybackResult layout consumed by src/viewer/crowd.js and verification tools.
 */
export function finalizeNavCrowd(state) {
  const topo = state.topology;
  const vCount = topo.vertices.count;
  const t = state.time;

  // Flush final standing segment for any agent who never moved or stayed inside.
  for (let i = 0; i < state.people; i += 1) {
    if (state.exitOf[i] < 0 && state.edge[i] >= 0) {
      const e = state.edge[i];
      const frac = state.s[i] / topo.edges.length[e];
      const pt = interpEdgePoint(topo, e, frac);
      state.extraPts.push(pt);
      const ptIdx = vCount + state.extraPts.length - 1;
      if (t > state.lastTime[i] + 1e-9 || ptIdx !== state.lastPt[i]) {
        state.segs[i].push(state.lastTime[i], t, state.lastPt[i], ptIdx);
        state.lastPt[i] = ptIdx;
        state.lastTime[i] = t;
      }
    }
    if (!state.segs[i].length) state.segs[i].push(t, t, state.lastPt[i], state.lastPt[i]);
  }

  const first = new Int32Array(state.people);
  const count = new Int32Array(state.people);
  let total = 0;
  for (let i = 0; i < state.people; i += 1) {
    first[i] = total;
    count[i] = state.segs[i].length / 4;
    total += count[i];
  }
  const segments = new Float32Array(total * 4);
  for (let i = 0; i < state.people; i += 1) segments.set(state.segs[i], first[i] * 4);

  const points = new Float32Array((vCount + state.extraPts.length) * 3);
  points.set(topo.vertices.xyz, 0);
  state.extraPts.forEach((p, idx) => points.set(p, (vCount + idx) * 3));

  let lastOut = 0;
  for (let i = 0; i < state.people; i += 1) {
    if (Number.isFinite(state.outAt[i])) lastOut = Math.max(lastOut, state.outAt[i]);
  }
  let cutOff = 0;
  for (let i = 0; i < state.people; i += 1) {
    if (state.exitOf[i] < 0 && state.baseTree.time[state.vert[i]] >= NAV_DEFAULTS.firePenalty) cutOff += 1;
  }

  const edgeStats = {
    peakDensity: Float32Array.from(state.edgePeakDensity),
    passed: Int32Array.from(state.edgePassed),
    vertexPassed: Int32Array.from(state.vertexPassed),
    mergeSplits: Object.fromEntries([...state.vertexBranchPassed.entries()].map(([v, m]) => [v, Object.fromEntries(m)])),
  };

  return {
    engine: "graph",
    people: state.people,
    points,
    segments,
    first,
    count,
    exitOf: state.exitOf,
    outAt: state.outAt,
    exits: [...state.gather.entries()].map(([node, g]) => ({ node, people: g.people, last: g.last, above: g.above })).sort((a, b) => b.people - a.people),
    unreached: state.unreached,
    trapped: 0,
    inside: state.left,
    lastOut,
    longestWait: state.longestWait,
    capped: state.wanted > state.people,
    doorCapacity: doorCapacity(state.config.doorWidth),
    goneAt: state.goneAt,
    shelter: Infinity,
    cutOff,
    choice: state.weighing ? "quickest" : "nearest",
    tooLarge: false,
    groupOf: state.groupOf,
    short: state.short,
    released: state.released,
    switches: state.switches,
    passages: state.config.usePassageCap ? { corridors: topo.edges.count, stairs: Array.from(topo.edges.kind).filter((k) => k === EDGE_KIND.STAIR).length } : null,
    startAt: state.startAt,
    smokeSpeed: state.config.smokeSpeedName,
    slowed: state.slowedBy.reduce((acc, x) => acc + x, 0),
    fedHeat: state.fedHeat,
    fedGas: state.fedGas,
    coverage: state.hazard.coverage,
    edgeStats,
  };
}

/**
 * Batch runner: initialize, advance to horizon or evacuation completion, and return PlaybackResult.
 */
export function runNavCrowd(topology, config = {}, hazard = null) {
  const state = initNavCrowd(topology, config, hazard);
  const dt = state.config.dt;
  const horizon = state.config.horizon;
  while (state.left > 0 && state.time < horizon - 1e-9) {
    stepNavCrowd(state, Math.min(dt, horizon - state.time));
  }
  return finalizeNavCrowd(state);
}

/**
 * Drop-in adapter invoked by `crowd.js:simulateCrowd(graph, { ...opts, graphMovement: true })`.
 */
export function simulateGraphCrowd(graph, opts = {}) {
  const topology = graph && graph._isGraphTopology ? graph : topologyFromGraph(graph, opts);
  const hazard = opts.hazard || (opts.closes || opts.smoke ? createHazardField(topology, { closes: opts.closes, smoke: opts.smoke }) : null);
  return runNavCrowd(topology, opts, hazard);
}
