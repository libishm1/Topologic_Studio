/**
 * An FDS replay file (tools/fds-replay.mjs) as a stored run, the shape that
 * App.jsx replays from the run cache (runCache.js): { info, frames, result }.
 * Each frame carries what runScene's onFrame gives: the readings at the graph
 * nodes (T, vis, co, soot, co2, o2), the frame's heat release, and the smoke
 * cloud to draw; FDS has no embers, sprinklers or detectors here.
 */

/** Base64 to bytes, in the browser and in node. */
function bytes(b64) {
  const bin = typeof atob === "function" ? atob(b64) : globalThis.Buffer.from(b64, "base64").toString("binary");
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) out[i] = bin.charCodeAt(i);
  return out;
}
const floats = (b64) => new Float32Array(bytes(b64).buffer);

/** Readings of a node that has no match in the replay: clear air (as readNodes outside the grid). */
const CLEAR = { T: 20, vis: 100, co: 0, soot: 0, co2: 0, o2: 20.9 };

/**
 * Decode a plain JSON or gzip-compressed (.json.gz) replay byte buffer using
 * the Web Streams DecompressionStream("gzip") API (browser and Node 18+).
 * Checks the gzip magic bytes (0x1f 0x8b) so responses already decompressed by
 * an HTTP proxy also parse cleanly.
 */
export async function parseReplayBytes(input) {
  const raw = input instanceof Uint8Array ? input : new Uint8Array(input);
  const isGzip = raw.length >= 2 && raw[0] === 0x1f && raw[1] === 0x8b;
  if (!isGzip) return JSON.parse(new TextDecoder().decode(raw));
  if (typeof DecompressionStream !== "function") {
    throw new Error("Cannot decompress gzipped FDS replay: DecompressionStream is not available.");
  }
  const stream = new Response(raw).body.pipeThrough(new DecompressionStream("gzip"));
  return JSON.parse(await new Response(stream).text());
}

/** Decode a Fetch Response holding either .fds-replay.json or .fds-replay.json.gz. */
export async function parseReplayResponse(res) {
  const buf = await res.arrayBuffer();
  return parseReplayBytes(buf);
}

const r2 = (x) => +Number(x).toFixed(2);
const r1 = (x) => +Number(x).toFixed(1);

/**
 * Domain box coverage metadata for an FDS replay: uses `replay.box` when stored
 * by tools/fds-replay.mjs, and derives origin/size/node share from `replay.grid`
 * and `replay.nodes` for legacy .json replays without an explicit `box` field.
 */
export function replayBox(replay) {
  if (replay?.box && Array.isArray(replay.box.origin) && Array.isArray(replay.box.size)) {
    const { origin, size, clipped, nodesInside, nodesTotal, nodeShare, role } = replay.box;
    return {
      origin,
      size,
      clipped: Boolean(clipped),
      nodesInside: Number.isFinite(nodesInside) ? nodesInside : null,
      nodesTotal: Number.isFinite(nodesTotal) ? nodesTotal : replay.n ?? null,
      nodeShare: Number.isFinite(nodeShare) ? nodeShare : null,
      ...(role ? { role } : {}),
    };
  }
  const g = replay?.grid;
  if (!g || !Array.isArray(g.origin)) return null;
  const [ox, oy, oz] = g.origin;
  const sx = g.nx * g.h, sy = g.ny * g.h, sz = g.nz * g.h;
  const axes = g.axes || [0, 1, 2];
  let nodesInside = null;
  const nodesTotal = replay.n ?? null;
  if (replay.nodes && nodesTotal > 0) {
    const pts = floats(replay.nodes);
    let inside = 0;
    for (let v = 0; v < pts.length / 3; v += 1) {
      const qx = pts[v * 3 + axes[0]], qy = pts[v * 3 + axes[1]], qz = pts[v * 3 + axes[2]];
      if (qx >= ox && qx <= ox + sx && qy >= oy && qy <= oy + sy && qz >= oz && qz <= oz + sz) inside += 1;
    }
    nodesInside = inside;
  }
  const nodeShare = nodesInside !== null && nodesTotal > 0 ? +(nodesInside / nodesTotal).toFixed(4) : null;
  return {
    origin: [r2(ox), r2(oy), r2(oz)],
    size: [r2(sx), r2(sy), r2(sz)],
    clipped: nodesInside !== null && nodesTotal !== null ? nodesInside < nodesTotal : false,
    nodesInside,
    nodesTotal,
    nodeShare,
  };
}

/** One-line user-facing scope note shown wherever an FDS replay is displayed. */
export function fdsBoxNote(box) {
  if (!box) return null;
  const dims = `${r1(box.size[0])} x ${r1(box.size[1])} x ${r1(box.size[2])} m`;
  const cov =
    box.nodesInside !== null && box.nodesTotal
      ? `; ${box.nodesInside.toLocaleString("en-US")} of ${box.nodesTotal.toLocaleString("en-US")} walkable nodes (${(box.nodeShare * 100).toFixed(1)}%)`
      : "";
  if (box.clipped) {
    return `FDS covers this box only (${dims}${cov}). Nodes outside the box read clear air.`;
  }
  return `FDS covers the whole model (${dims}${cov}).`;
}

/**
 * For each of the page's nodes (x, y, z flat), the replay node nearest it
 * within `reach` metres, or -1: the page's graph may order or sample its
 * nodes differently from the one the replay was read onto.
 */
export function matchNodes(replayNodes, nodes, reach = 0.5) {
  const cell = (v) => Math.floor(v / reach);
  const bins = new Map();
  for (let r = 0; r < replayNodes.length / 3; r += 1) {
    const key = `${cell(replayNodes[3 * r])},${cell(replayNodes[3 * r + 1])},${cell(replayNodes[3 * r + 2])}`;
    (bins.get(key) || bins.set(key, []).get(key)).push(r);
  }
  const out = new Int32Array(nodes.length / 3).fill(-1);
  for (let v = 0; v < out.length; v += 1) {
    const [x, y, z] = [nodes[3 * v], nodes[3 * v + 1], nodes[3 * v + 2]];
    let best = reach * reach;
    for (let a = -1; a <= 1; a += 1) for (let b = -1; b <= 1; b += 1) for (let c = -1; c <= 1; c += 1) {
      for (const r of bins.get(`${cell(x) + a},${cell(y) + b},${cell(z) + c}`) || []) {
        const d = (replayNodes[3 * r] - x) ** 2 + (replayNodes[3 * r + 1] - y) ** 2 + (replayNodes[3 * r + 2] - z) ** 2;
        if (d <= best) [best, out[v]] = [d, r];
      }
    }
  }
  return out;
}

/** The centre of a flat (x, y, z) list's bounding box, and its per-axis medians. */
function centre(points) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < points.length; i += 1) {
    lo[i % 3] = Math.min(lo[i % 3], points[i]);
    hi[i % 3] = Math.max(hi[i % 3], points[i]);
  }
  return lo.map((v, a) => (v + hi[a]) / 2);
}
function medians(points) {
  return [0, 1, 2].map((a) => {
    const v = points.filter((_, i) => i % 3 === a).sort((x, y) => x - y);
    return v[Math.floor(v.length / 2)];
  });
}

/**
 * The stored run. With the page's graph nodes, the readings are carried to
 * them by position (matchNodes) and `matched` gives the share that found a
 * replay node; without, the replay's own nodes are kept. The page may place
 * the model elsewhere (the viewer recentres it), so the replay's nodes and
 * smoke are first moved by `shift`: of none, the difference of the two node
 * sets' bounding-box centres and that of their medians, the one that matches
 * the most nodes.
 */
export function storedRunFromReplay(replay, nodes = null) {
  const { K, frameSeconds, grid } = replay;
  const fields = Object.fromEntries(Object.entries(replay.fields).map(([f, b64]) => [f, floats(b64)]));
  for (const [f, a] of Object.entries(fields)) if (a.length !== replay.n * K) throw new Error(`FDS replay: ${f} holds ${a.length} values, not ${replay.n} nodes x ${K} frames`);
  let shift = [0, 0, 0];
  let map = null;
  if (nodes && replay.nodes) {
    const own = floats(replay.nodes);
    const page = Array.from(nodes), mine = Array.from(own);
    const [c1, c2, m1, m2] = [centre(page), centre(mine), medians(page), medians(mine)];
    let best = -1;
    for (const s of [[0, 0, 0], c1.map((v, i) => v - c2[i]), m1.map((v, i) => v - m2[i])]) {
      const moved = own.map((v, i) => v + s[i % 3]);
      const m = matchNodes(moved, nodes);
      const hits = m.reduce((n, r) => n + (r >= 0), 0);
      if (hits > best) [best, map, shift] = [hits, m, s];
    }
  }
  const n = map ? map.length : replay.n;
  const matched = map ? map.reduce((s, r) => s + (r >= 0), 0) / Math.max(1, n) : 1;
  const frames = [];
  for (let k = 0; k < K; k += 1) {
    const at = (f) => {
      if (!map) return fields[f].slice(k * replay.n, (k + 1) * replay.n);
      const out = new Float32Array(n);
      for (let v = 0; v < n; v += 1) out[v] = map[v] >= 0 ? fields[f][k * replay.n + map[v]] : CLEAR[f];
      return out;
    };
    const T = at("T");
    const cloud = replay.smoke?.[k];
    frames.push({
      k, time: (k + 1) * frameSeconds, T, vis: at("vis"), co: at("co"), soot: at("soot"), co2: at("co2"), o2: at("o2"),
      detectors: null, sprinklers: null, hrr: replay.hrr[k] ?? 0, maxT: T.reduce((m, x) => Math.max(m, x), -Infinity),
      embers: 0, spots: 0, burnt: 0, particles: null,
      smoke: cloud ? { positions: floats(cloud.positions).map((v, i) => v + shift[i % 3]), opacity: bytes(cloud.opacity), size: cloud.size } : null,
    });
  }
  const cells = grid.nx * grid.ny * grid.nz;
  const box = replayBox(replay);
  let inGrid = Number.isFinite(box?.nodesInside) ? box.nodesInside : n;
  if (nodes && box && Array.isArray(box.origin) && Array.isArray(box.size)) {
    const axes = grid.axes || [0, 1, 2];
    const [ox, oy, oz] = box.origin;
    const [sx, sy, sz] = box.size;
    let inside = 0;
    for (let v = 0; v < n; v += 1) {
      const qx = nodes[v * 3 + axes[0]] - shift[axes[0]];
      const qy = nodes[v * 3 + axes[1]] - shift[axes[1]];
      const qz = nodes[v * 3 + axes[2]] - shift[axes[2]];
      if (qx >= ox && qx <= ox + sx && qy >= oy && qy <= oy + sy && qz >= oz && qz <= oz + sz) inside += 1;
    }
    inGrid = inside;
  }
  inGrid = Math.max(0, Math.min(n, Math.round(inGrid)));
  const boxAxes = grid.axes || [0, 1, 2];
  const domain = Array.isArray(box?.origin) && Array.isArray(box?.size) ? { origin: box.origin.map((o, k) => o + (shift?.[boxAxes[k]] ?? 0)), size: box.size, axes: boxAxes } : null;
  const info = {
    domain,
    backend: { kind: "fds", name: replay.source }, solver: "fds", policy: "imported", budget: cells,
    grid: [grid.nx, grid.ny, grid.nz], cell: grid.h, cells, clipped: Boolean(box?.clipped), box,
    contents: null, designFire: null,
    setupMs: 0, restarted: false, resized: false, openings: null, frames: K, imported: replay.source,
  };
  const result = { n, K, frameSeconds, horizon: K * frameSeconds, hrr: Float32Array.from(replay.hrr), stats: {}, health: { ok: true }, sprinklers: null, source: replay.source, inGrid };
  return { info, frames, result, savedAt: null, matched, shift };
}
