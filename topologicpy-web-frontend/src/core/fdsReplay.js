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

export function storedRunFromReplay(replay) {
  const { n, K, frameSeconds, grid } = replay;
  const fields = Object.fromEntries(Object.entries(replay.fields).map(([f, b64]) => [f, floats(b64)]));
  for (const [f, a] of Object.entries(fields)) if (a.length !== n * K) throw new Error(`FDS replay: ${f} holds ${a.length} values, not ${n} nodes x ${K} frames`);
  const frames = [];
  for (let k = 0; k < K; k += 1) {
    const at = (f) => fields[f].slice(k * n, (k + 1) * n);
    const T = at("T");
    const cloud = replay.smoke?.[k];
    frames.push({
      k, time: (k + 1) * frameSeconds, T, vis: at("vis"), co: at("co"), soot: at("soot"), co2: at("co2"), o2: at("o2"),
      detectors: null, sprinklers: null, hrr: replay.hrr[k] ?? 0, maxT: T.reduce((m, x) => Math.max(m, x), -Infinity),
      embers: 0, spots: 0, burnt: 0, particles: null,
      smoke: cloud ? { positions: floats(cloud.positions), opacity: bytes(cloud.opacity), size: cloud.size } : null,
    });
  }
  const cells = grid.nx * grid.ny * grid.nz;
  const info = {
    backend: { kind: "fds", name: replay.source }, solver: "fds", policy: "imported", budget: cells,
    grid: [grid.nx, grid.ny, grid.nz], cell: grid.h, cells, clipped: false, contents: null, designFire: null,
    setupMs: 0, restarted: false, resized: false, openings: null, frames: K, imported: replay.source,
  };
  const result = { n, K, frameSeconds, horizon: K * frameSeconds, hrr: Float32Array.from(replay.hrr), stats: {}, health: { ok: true }, sprinklers: null, source: replay.source };
  return { info, frames, result, savedAt: null };
}
