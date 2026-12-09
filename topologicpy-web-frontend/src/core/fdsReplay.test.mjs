/**
 * fdsReplay.js: a replay file (.json or .json.gz) decodes into the stored-run
 * shape App.jsx replays, carrying box coverage metadata.
 * Run with npm test, or alone: node --test src/core/fdsReplay.test.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";
import { fdsBoxNote, parseReplayBytes, parseReplayResponse, replayBox, storedRunFromReplay } from "./fdsReplay.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPLAYS_DIR = path.resolve(HERE, "../../public/examples/replays");
const b64 = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString("base64");

test("a replay decodes into frames with the run's readings, heat release and smoke", () => {
  const n = 3, K = 2;
  const field = (base) => Float32Array.from({ length: n * K }, (_, i) => base + i);
  const replay = {
    source: "FDS 6.11.2 (imported)", n, K, frameSeconds: 5, grid: { nx: 4, ny: 3, nz: 2, h: 0.5 }, hrr: [10, 20],
    fields: Object.fromEntries(["T", "vis", "co", "soot", "co2", "o2"].map((f, q) => [f, b64(field(100 * q))])),
    smoke: [null, { positions: b64(Float32Array.from([1, 2, 3])), opacity: b64(Uint8Array.from([200])), size: 1 }],
  };
  const { info, frames, result } = storedRunFromReplay(replay);
  assert.equal(frames.length, 2);
  assert.deepEqual(Array.from(frames[1].T), [3, 4, 5]);
  assert.deepEqual(Array.from(frames[1].o2), [503, 504, 505]);
  assert.equal(frames[1].time, 10);
  assert.equal(frames[1].hrr, 20);
  assert.equal(frames[1].maxT, 5);
  assert.equal(frames[0].smoke, null);
  assert.deepEqual(Array.from(frames[1].smoke.positions), [1, 2, 3]);
  assert.deepEqual(Array.from(frames[1].smoke.opacity), [200]);
  assert.deepEqual(info.grid, [4, 3, 2]);
  assert.equal(info.backend.kind, "fds");
  assert.equal(result.horizon, 10);
});

test("a replay whose fields do not match its nodes and frames is refused", () => {
  const replay = { source: "x", n: 3, K: 2, frameSeconds: 5, grid: { nx: 1, ny: 1, nz: 1, h: 1 }, hrr: [0, 0], fields: { T: b64(new Float32Array(5)) } };
  assert.throws(() => storedRunFromReplay(replay), /holds 5 values, not 3 nodes x 2 frames/);
});

test("readings are carried to the page's nodes by position, whatever their order", () => {
  const replay = {
    source: "x", n: 3, K: 1, frameSeconds: 5, grid: { nx: 1, ny: 1, nz: 1, h: 1 }, hrr: [0],
    nodes: b64(Float32Array.from([0, 0, 0, 1, 0, 0, 2, 0, 0])),
    fields: Object.fromEntries(["T", "vis", "co", "soot", "co2", "o2"].map((f) => [f, b64(Float32Array.from([10, 11, 12]))])),
  };
  // The page's nodes: the replay's in another order, one nudged, and one far away.
  const page = Float32Array.from([2, 0, 0.1, 0, 0, 0, 1.2, 0, 0, 9, 9, 9]);
  const { frames, matched } = storedRunFromReplay(replay, page);
  assert.deepEqual(Array.from(frames[0].T), [12, 10, 11, 20]);
  assert.equal(matched, 0.75);
});

test("a model the page has moved: the replay's nodes and smoke are moved with it", () => {
  const replay = {
    source: "x", n: 3, K: 1, frameSeconds: 5, grid: { nx: 1, ny: 1, nz: 1, h: 1 }, hrr: [0],
    nodes: b64(Float32Array.from([0, 0, -10, 4, 0, -10, 4, 2, -2])),
    fields: Object.fromEntries(["T", "vis", "co", "soot", "co2", "o2"].map((f) => [f, b64(Float32Array.from([10, 11, 12]))])),
    smoke: [{ positions: b64(Float32Array.from([2, 1, -6])), opacity: b64(Uint8Array.from([9])), size: 1 }],
  };
  // The same nodes 5.5 m further along z, in another order.
  const page = Float32Array.from([4, 2, 3.5, 0, 0, -4.5, 4, 0, -4.5]);
  const { frames, matched, shift } = storedRunFromReplay(replay, page);
  assert.deepEqual(shift, [0, 0, 5.5]);
  assert.equal(matched, 1);
  assert.deepEqual(Array.from(frames[0].T), [12, 10, 11]);
  assert.deepEqual(Array.from(frames[0].smoke.positions), [2, 1, -0.5]);
});

test("parseReplayBytes and parseReplayResponse decode both plain JSON and gzipped .json.gz payloads", async () => {
  const sample = { source: "FDS 6.11.2 (imported)", n: 1, K: 1, frameSeconds: 5, grid: { nx: 2, ny: 2, nz: 2, h: 0.5 }, hrr: [100] };
  const plainBuf = Buffer.from(JSON.stringify(sample), "utf8");
  const gzBuf = gzipSync(plainBuf, { level: 9 });
  assert.deepEqual(await parseReplayBytes(plainBuf), sample);
  assert.deepEqual(await parseReplayBytes(gzBuf), sample);
  assert.deepEqual(await parseReplayResponse(new Response(gzBuf)), sample);
  assert.deepEqual(await parseReplayResponse(new Response(plainBuf)), sample);
});

test("loads a real gzipped example replay (.fds-replay.json.gz) with DecompressionStream and exposes box metadata", async () => {
  const gzBytes = await readFile(path.join(REPLAYS_DIR, "courtyard-ring.fds-replay.json.gz"));
  assert.equal(gzBytes[0], 0x1f);
  assert.equal(gzBytes[1], 0x8b);
  const json = await parseReplayResponse(new Response(gzBytes));
  const { info, frames, result } = storedRunFromReplay(json);
  assert.equal(frames.length, 60);
  assert.equal(result.n, 650);
  assert.equal(info.clipped, true);
  assert.equal(info.box.nodesInside, 232);
  assert.equal(info.box.nodesTotal, 650);
  assert.match(fdsBoxNote(info.box), /^FDS covers this box only/);
});

test("legacy .json replay without an explicit box derives box coverage and clipped notice", () => {
  const replay = {
    source: "FDS 6.11.2 (imported)",
    n: 2,
    K: 1,
    frameSeconds: 5,
    grid: { nx: 2, ny: 2, nz: 2, h: 1, origin: [0, 0, 0], axes: [0, 1, 2] },
    nodes: b64(Float32Array.from([0.5, 0.5, 0.5, 10, 0.5, 0.5])),
    hrr: [50],
    fields: Object.fromEntries(["T", "vis", "co", "soot", "co2", "o2"].map((f) => [f, b64(Float32Array.from([20, 20]))])),
  };
  const box = replayBox(replay);
  assert.equal(box.clipped, true);
  assert.equal(box.nodesInside, 1);
  assert.equal(box.nodesTotal, 2);
  assert.match(fdsBoxNote(box), /^FDS covers this box only/);
  const { info } = storedRunFromReplay(replay);
  assert.equal(info.clipped, true);
  assert.equal(info.box.nodesInside, 1);
});
