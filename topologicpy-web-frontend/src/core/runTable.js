/**
 * A Flamescapes run as one table, for machine learning and other analysis:
 * one row per graph node per frame, with the node's place and kind, the
 * solver's readings at head height and the measures and doses derived from
 * them (core/tenability.js). CSV with a header row; the doses and the
 * tenability index are worked out again from the stored frames, in order, so
 * the table needs nothing the run did not keep.
 *
 * Columns: node, x, y, z (the IFC's frame, metres, at floor level), kind
 * (floor, stair, door), time_s, gas_temperature_C, visibility_m, then, when
 * the run recorded them, soot_mg_m3, extinction_per_m, obscuration_pct_per_m,
 * optical_density_per_m, co2_pct, o2_pct; then co_ppm, fed_asphyxiant,
 * fed_heat, tenability_index, limiting (the criterion nearest its limit).
 */
import { extinction, limitingCriterion, obscuration, opticalDensity, tenabilityTracker } from "./tenability.js";

const KINDS = ["floor", "stair", "door"];
const TENS = [1, 10, 100, 1e3, 1e4, 1e5];
/** x to so many digits, without trailing zeros; "" for a value that is not there. */
const exact = (x, digits) => (Number.isFinite(x) ? Number(x.toFixed(digits)).toString() : "");
/**
 * The same text, faster: the nearest whole number over a power of ten is the
 * double that text reads as. Near a tie, where toFixed looks at the digits
 * behind it, and for large values, the exact way.
 */
const f = (x, digits) => {
  if (x === 0) return "0";
  const scaled = x * TENS[digits], whole = Math.round(scaled);
  if (!(Math.abs(scaled) < 1e9) || Math.abs(Math.abs(scaled - whole) - 0.5) < 1e-6) return exact(x, digits);
  return `${whole / TENS[digits]}`;
};

/**
 * The table's text in chunks (one per frame, header first), so a large run
 * can be written to a Blob without one huge string.
 *
 * @param {object} run  frames: [{time, T, vis, co, soot?, co2?, o2?}],
 *                      frameSeconds, n; points: Float32Array of xyz in the
 *                      IFC's frame (3 n); kinds: per node
 * @param {object} opts the tenability settings (core/tenability.js)
 */
export function* runTableChunks({ frames, frameSeconds, n, points, kinds }, opts = {}) {
  const extras = Boolean(frames[0]?.soot && frames[0]?.co2 && frames[0]?.o2);
  const columns = ["node", "x", "y", "z", "kind", "time_s", "gas_temperature_C", "visibility_m"];
  if (extras) columns.push("soot_mg_m3", "extinction_per_m", "obscuration_pct_per_m", "optical_density_per_m", "co2_pct", "o2_pct");
  columns.push("co_ppm", "fed_asphyxiant", "fed_heat", "tenability_index", "limiting");
  yield `${columns.join(",")}\n`;
  const tracker = tenabilityTracker(n, opts);
  const place = Array.from({ length: n }, (_, v) => `${v},${f(points[v * 3], 3)},${f(points[v * 3 + 1], 3)},${f(points[v * 3 + 2], 3)},${KINDS[kinds?.[v] ?? 0] ?? "floor"}`);
  const reading = { T: 0, vis: 0, fedGas: 0, fedHeat: 0 };
  for (let k = 0; k < frames.length; k += 1) {
    const frame = frames[k];
    const time = f(Number.isFinite(frame.time) ? frame.time : (k + 1) * frameSeconds, 2);
    const ti = tracker.step(frame, frameSeconds / 60);
    let rows = "";
    for (let v = 0; v < n; v += 1) {
      rows += `${place[v]},${time},${f(frame.T[v], 2)},${f(frame.vis[v], 2)}`;
      if (extras) {
        const soot = frame.soot[v];
        rows += `,${f(soot, 3)},${f(extinction(soot), 4)},${f(obscuration(soot), 2)},${f(opticalDensity(soot), 4)},${f(frame.co2[v], 3)},${f(frame.o2[v], 3)}`;
      }
      reading.T = frame.T[v];
      reading.vis = frame.vis[v];
      reading.fedGas = tracker.fedGas[v];
      reading.fedHeat = tracker.fedHeat[v];
      rows += `,${f(frame.co[v], 1)},${f(reading.fedGas, 5)},${f(reading.fedHeat, 5)},${f(ti[v], 4)},${limitingCriterion(reading, opts)}\n`;
    }
    yield rows;
  }
}

/** Lets the page draw and answer between two pieces of work. A message, as timers wait a second each in a hidden tab. */
function breather() {
  const { port1, port2 } = new MessageChannel();
  let go = null;
  port1.onmessage = () => go();
  return {
    rest: () => new Promise((resolve) => {
      go = resolve;
      port2.postMessage(0);
    }),
    close: () => port1.close(),
  };
}

/**
 * The table as a Blob, gzipped where the browser can (CompressionStream), with
 * its file extension. A frame's text at a time goes into the compressor and the
 * page gets a turn after each: held whole, a large run's table is hundreds of
 * megabytes and one long freeze.
 */
export async function runTableBlob(run, opts = {}) {
  const chunks = runTableChunks({ ...run, frames: run.frames.slice() }, opts);
  if (typeof CompressionStream === "undefined") return { blob: new Blob([...chunks], { type: "text/csv" }), extension: "csv" };
  const encoder = new TextEncoder(), pause = breather();
  const text = new ReadableStream({
    async pull(controller) {
      await pause.rest();
      const { value, done } = chunks.next();
      if (done) controller.close();
      else controller.enqueue(encoder.encode(value));
    },
  });
  try {
    return { blob: await new Response(text.pipeThrough(new CompressionStream("gzip"))).blob(), extension: "csv.gz" };
  } finally {
    pause.close();
  }
}
