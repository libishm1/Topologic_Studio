/**
 * FDS results read back onto a scene (FDS work list items 4 and 5, 2026-12-01).
 *
 * fdsExport.js makes the FDS mesh the scene's own grid, so each scene cell
 * (i, j, k) is one FDS cell; its value is the mean of the PLOT3D values at its
 * 8 corners (PLOT3D holds them at the grid nodes). The PLOT3D quantities are
 * the exporter's: temperature (C), soot density (kg/m3), and the CO, CO2 and
 * O2 volume fractions.
 *
 * framesFromPlot3d gives runScene's shape (flamescapesRun.js): T (C), vis (m),
 * co (ppm), soot (mg/m3), co2 and o2 (%) at each graph node's head cell
 * (headCells), a frame every frameSeconds, read from the PLOT3D file nearest
 * each frame's end; visibility from the soot as readNodes does. So the app's
 * tenability, egress and renderer can take an FDS run as they take one of its
 * own.
 */
import { NS, SOLID, SPECIES } from "./flamescapes.js";
import { AIR_O2_PERCENT, MAX_VISIBILITY, headCells, smokeCloud, visibility } from "./flamescapesRun.js";

/**
 * One FDS PLOT3D (.q) file: Fortran unformatted records, the node counts
 * (I, J, K), four reals, then the values q(i, j, k, n), i fastest, five of
 * them. Returns { dims: [I, J, K], q: Float32Array } (n slowest).
 */
export function parsePlot3d(buffer) {
  const bytes = buffer instanceof ArrayBuffer ? buffer : buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength);
  const view = new DataView(bytes);
  const records = [];
  for (let at = 0; at < bytes.byteLength;) {
    const length = view.getInt32(at, true);
    records.push([at + 4, length]);
    at += 8 + length;
  }
  if (records.length < 3) throw new Error("parsePlot3d: not a PLOT3D file (fewer than three records)");
  const [p0] = records[0];
  const dims = [view.getInt32(p0, true), view.getInt32(p0 + 4, true), view.getInt32(p0 + 8, true)];
  const [p2, l2] = records[2];
  const q = new Float32Array(bytes.slice(p2, p2 + l2));
  if (q.length !== dims[0] * dims[1] * dims[2] * 5) throw new Error(`parsePlot3d: ${q.length} values, not ${dims.join(" x ")} x 5`);
  return { dims, q };
}

/** The five quantities of scene cell (i, j, k): the mean of its 8 corner nodes. FDS's J runs along -z. */
export function cellValues({ dims, q }, grid, i, j, k) {
  const [I, J] = dims;
  const nodes = I * J * dims[2];
  const out = [0, 0, 0, 0, 0];
  const fj = grid.nz - 1 - k;  // FDS cell index along Y (0-based)
  for (let a = 0; a < 2; a += 1) for (let b = 0; b < 2; b += 1) for (let c = 0; c < 2; c += 1) {
    const node = (i + a) + I * ((fj + b) + J * (j + c));
    for (let n = 0; n < 5; n += 1) out[n] += q[node + n * nodes] / 8;
  }
  return out;
}

/**
 * The smoke cloud of one PLOT3D file, as smokeCloud draws the solver's: each
 * open cell's soot density (rho Y_soot) handed over as rho 1 and Y_soot.
 */
export function smokeFromPlot3d({ grid, solid }, plot3d, options) {
  const cells = grid.nx * grid.ny * grid.nz;
  const kind = new Uint8Array(cells);
  const Y = new Float32Array(cells * NS);
  for (let k = 0; k < grid.nz; k += 1) for (let j = 0; j < grid.ny; j += 1) for (let i = 0; i < grid.nx; i += 1) {
    const c = i + grid.nx * (j + grid.ny * k);
    if (solid[c]) kind[c] = SOLID;
    else Y[c * NS + SPECIES.SOOT] = Math.max(0, cellValues(plot3d, grid, i, j, k)[1]);
  }
  return smokeCloud(grid, new Float32Array(cells).fill(1), Y, kind, options);
}

/**
 * The run's frames from PLOT3D files [{ t (s), plot3d: parsePlot3d(...) }].
 *   grid, solid: the scene's; nodes: the graph's (x, y, z) per node;
 *   horizon, frameSeconds as the run; hrr (kW) per frame, if known.
 */
export function framesFromPlot3d({ grid, solid }, nodes, files, { horizon = 300, frameSeconds = 5, ambientC = 20, hrr = null, agentHeight = 0.75, headHeight = 1.8, smoke = false } = {}) {
  const kind = new Uint8Array(solid.length);
  for (let c = 0; c < solid.length; c += 1) if (solid[c]) kind[c] = SOLID;
  const cells = headCells({ grid, kind }, nodes, { agentHeight, headHeight });
  const n = cells.length;
  const K = Math.round(horizon / frameSeconds);
  const sorted = [...files].sort((a, b) => a.t - b.t);
  const fields = ["T", "vis", "co", "soot", "co2", "o2"];
  const out = Object.fromEntries(fields.map((f) => [f, new Float32Array(K * n)]));
  const clouds = smoke ? [] : null;
  for (let k = 0; k < K; k += 1) {
    const end = (k + 1) * frameSeconds;
    const file = sorted.reduce((best, f) => (Math.abs(f.t - end) < Math.abs(best.t - end) ? f : best), sorted[0]);
    if (clouds) clouds.push(smokeFromPlot3d({ grid, solid }, file.plot3d));
    for (let v = 0; v < n; v += 1) {
      const at = k * n + v, c = cells[v];
      if (c < 0) {
        [out.T[at], out.vis[at], out.co[at], out.soot[at], out.co2[at], out.o2[at]] = [ambientC, MAX_VISIBILITY, 0, 0, 0, AIR_O2_PERCENT];
        continue;
      }
      const i = c % grid.nx, j = Math.floor(c / grid.nx) % grid.ny, kk = Math.floor(c / (grid.nx * grid.ny));
      const [T, rhoSoot, xCO, xCO2, xO2] = cellValues(file.plot3d, grid, i, j, kk);
      out.T[at] = T;
      out.vis[at] = visibility(Math.max(0, rhoSoot));
      out.soot[at] = Math.max(0, rhoSoot) * 1e6;
      out.co[at] = Math.max(0, xCO) * 1e6;
      out.co2[at] = Math.max(0, xCO2) * 100;
      out.o2[at] = Math.max(0, xO2) * 100;
    }
  }
  return { n, K, frameSeconds, horizon: K * frameSeconds, hrr: hrr ? Float32Array.from(hrr) : new Float32Array(K), source: "FDS", ...out, ...(clouds ? { smoke: clouds } : {}) };
}
