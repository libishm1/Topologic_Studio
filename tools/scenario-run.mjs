/**
 * What tools/scenario-screen.mjs runs for one scenario at one rung, in a
 * module of its own because it runs in two places from the same source: in
 * Node (the CPU backend, and the zone rung always) and in Chrome's page (the
 * WebGPU backend). It imports the site's core modules by relative path, which
 * resolves the same on disk and on the tool's static server.
 *
 *   setup(geo, options)        the graph, exits, levels, rooms and the pool
 *                              of arms, from tools/ifc-extract.mjs's output
 *   runArm(ctx, arm, rung, seed, gpu)
 *                              one run and its score (scenarioScreen.js
 *                              scenarioScore), with what the run was
 *   encode, decode             the geometry through JSON, typed arrays kept
 */
import { buildLatticeGraph, floorLevels, KIND_FLOOR } from "../topologicpy-web-frontend/src/core/lattice.js";
import { exitDoors } from "../topologicpy-web-frontend/src/core/ifcSemantics.js";
import { buildRoomGraph } from "../topologicpy-web-frontend/src/core/rooms.js";
import { buildZoneForecast } from "../topologicpy-web-frontend/src/core/zone.js";
import { ceilingDetection, forecastFromFrames, smokeDetection } from "../topologicpy-web-frontend/src/core/forecast.js";
import { buildScene, runScene } from "../topologicpy-web-frontend/src/core/flamescapesRun.js";
import { closedDoorIds } from "../topologicpy-web-frontend/src/core/doorStates.js";
import { fuelsFor } from "../topologicpy-web-frontend/src/core/fireClasses.js";
import { floorsFromSpaces, slabsMissing } from "../topologicpy-web-frontend/src/core/spaceFloors.js";
import { scenarioScore } from "../topologicpy-web-frontend/src/core/scenarioScreen.js";

const TYPED = { Float32Array, Float64Array, Uint32Array, Int32Array, Uint16Array, Uint8Array };

function toBase64(bytes) {
  if (typeof Buffer !== "undefined") return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString("base64");
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
function fromBase64(text) {
  if (typeof Buffer !== "undefined") return new Uint8Array(Buffer.from(text, "base64"));
  const s = atob(text);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i += 1) out[i] = s.charCodeAt(i);
  return out;
}

/** JSON text of a value, its typed arrays, Maps and Sets kept. */
export function encode(value) {
  return JSON.stringify(value, (key, v) => {
    if (ArrayBuffer.isView(v) && TYPED[v.constructor.name]) return { __typed: v.constructor.name, b64: toBase64(new Uint8Array(v.buffer, v.byteOffset, v.byteLength)) };
    if (v instanceof Map) return { __map: [...v] };
    if (v instanceof Set) return { __set: [...v] };
    return v;
  });
}
export function decode(text) {
  return JSON.parse(text, (key, v) => {
    if (v && v.__typed) {
      const bytes = fromBase64(v.b64);
      return new TYPED[v.__typed](bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
    }
    if (v && v.__map) return new Map(v.__map);
    if (v && v.__set) return new Set(v.__set);
    return v;
  });
}

/** The storey of a height: the highest floor level at or under it. */
function storeyOf(levels, y) {
  let s = 0;
  for (let i = 0; i < levels.length; i += 1) if (levels[i] <= y + 0.3) s = i;
  return s;
}

/** Fire origins: the floor node nearest the middle of each room's nodes; without rooms, nodes spread over the floors. */
function origins(graph, roomGraph, levels, fallback = 12) {
  const n = graph.nodes.length / 3;
  const at = (v) => [graph.nodes[v * 3], graph.nodes[v * 3 + 1], graph.nodes[v * 3 + 2]];
  const out = [];
  const rooms = roomGraph?.rooms?.length || 0;
  if (rooms) {
    const members = Array.from({ length: rooms }, () => []);
    for (let v = 0; v < n; v += 1) {
      const r = roomGraph.nodeRoom[v];
      if (r >= 0 && r < rooms && graph.kinds[v] === KIND_FLOOR) members[r].push(v);
    }
    members.forEach((list, r) => {
      if (list.length < 4) return;
      const c = [0, 0, 0];
      for (const v of list) for (let k = 0; k < 3; k += 1) c[k] += graph.nodes[v * 3 + k] / list.length;
      let best = list[0], bd = Infinity;
      for (const v of list) {
        const d = (graph.nodes[v * 3] - c[0]) ** 2 + (graph.nodes[v * 3 + 1] - c[1]) ** 2 + (graph.nodes[v * 3 + 2] - c[2]) ** 2;
        if (d < bd) { bd = d; best = v; }
      }
      out.push({ place: `room${String(r).padStart(2, "0")}`, node: best, nodes: list.length });
    });
  }
  if (!out.length) {
    // Farthest-point sampling over the floor nodes.
    const floor = [];
    for (let v = 0; v < n; v += 1) if (graph.kinds[v] === KIND_FLOOR) floor.push(v);
    if (!floor.length) return [];
    const dist = new Float64Array(floor.length).fill(Infinity);
    let pick = 0;
    for (let k = 0; k < Math.min(fallback, floor.length); k += 1) {
      const v = floor[pick];
      out.push({ place: `spot${String(k).padStart(2, "0")}`, node: v, nodes: 0 });
      let far = 0;
      for (let i = 0; i < floor.length; i += 1) {
        const w = floor[i];
        const d = (graph.nodes[w * 3] - graph.nodes[v * 3]) ** 2 + (graph.nodes[w * 3 + 1] - graph.nodes[v * 3 + 1]) ** 2 * 9 + (graph.nodes[w * 3 + 2] - graph.nodes[v * 3 + 2]) ** 2;
        if (d < dist[i]) dist[i] = d;
        if (dist[i] > dist[far]) far = i;
      }
      pick = far;
    }
  }
  return out.map((o) => ({ ...o, fire: at(o.node), stratum: `storey${storeyOf(levels, graph.nodes[o.node * 3 + 1])}` }));
}

/**
 * @param {object} geo      tools/ifc-extract.mjs extract(file, {withDoorFlags: true})
 * @param {object} options  doors: the door modes to cross with the origins (doorStates.js);
 *                          fireClass; score: scenarioScore's options
 */
export function setup(geo, { doors = ["open", "closed"], fireClass = "A", score = {} } = {}) {
  const built = buildLatticeGraph({ ...geo, upAxis: "y", spacing: 0.5, agentHeight: 0.75 });
  const graph = { nodes: built.points, edges: built.edges, blocked: built.blocked, kinds: built.kinds, doors: built.doorReport, spacing: 0.5, upAxis: "y" };
  const exits = exitDoors(built.doorReport, geo.semantics, graph);
  const exitNodes = exits.final?.length ? exits.final : exits.nodes;
  const levels = floorLevels(geo.floors, "y");
  let roomGraph = null;
  if (geo.spaces?.length) {
    const graphDoors = built.doorReport.map((d, i) => ({ ...d, ux: built.doorPoints[i][3], uy: built.doorPoints[i][4] }));
    roomGraph = buildRoomGraph(graph, { spaces: geo.spaces, doors: graphDoors, declaredDoors: geo.semantics?.doors || [], upAxis: "y", agentHeight: 0.75 });
    if (!roomGraph.rooms.length) roomGraph = null;
  }
  const arms = [];
  for (const o of origins(graph, roomGraph, levels)) {
    for (const mode of doors) arms.push({ id: `${o.place}-${mode}`, place: o.place, node: o.node, fire: o.fire, doors: mode, stratum: o.stratum });
  }
  const leaves = (geo.doors || []).filter((m) => m.kind !== "opening");
  const selfClosing = new Set((geo.semantics?.doors || []).filter((d) => d.selfClosing).map((d) => d.id));
  const floors = slabsMissing(geo.floors, geo.spaces) ? [...geo.floors, ...floorsFromSpaces(geo.spaces)] : geo.floors;
  return {
    geo: { walls: geo.walls, floors, roofs: geo.roofs || [], stairs: geo.stairs, obstacles: geo.obstacles || [] },
    leaves,
    selfClosing,
    graph,
    exits: exitNodes,
    levels,
    roomGraph,
    arms,
    fuels: fuelsFor(fireClass),
    score: { exits: exitNodes, levels, ...score },
  };
}

/**
 * One scenario at one rung.
 *
 * @param {object} ctx   setup's
 * @param {object} arm   {node, fire, doors}
 * @param {object} rung  {model: "zone" | "flamescapes", horizon, cells}
 * @param {number} seed  the replicate: the contents' layout, the solver's seed and (random doors) which doors close
 * @param {object} gpu   flamescapesGpu.js createGpuRunner's, or null for the CPU
 */
export async function runArm(ctx, arm, rung, seed = 0, gpu = null) {
  const t0 = performance.now();
  const { graph } = ctx;
  if (rung.model === "zone") {
    if (!ctx.roomGraph) return { score: NaN, error: "the model has no rooms for the zone model" };
    const forecast = buildZoneForecast(graph, ctx.roomGraph, { seed: arm.node, growth: "medium", peak: 5000, untenableC: 60, smoke: true, horizon: rung.horizon, frameSeconds: 5 });
    return { ...scenarioScore(graph, forecast, ctx.score), ms: performance.now() - t0, backend: "cpu" };
  }
  const shut = closedDoorIds(ctx.leaves.map((m) => m.itemId), arm.doors, { selfClosing: ctx.selfClosing, seed: seed + 1, share: 0.5 });
  const closed = ctx.leaves.filter((m) => shut.has(m.itemId));
  const scene = buildScene({ ...ctx.geo, ...(closed.length ? { doors: closed } : {}) }, {
    upAxis: "y",
    fire: arm.fire,
    maxCells: rung.cells,
    contentsFuel: ctx.fuels.contentsFuel,
    ignitionFuel: ctx.fuels.ignitionFuel,
    item: ctx.fuels.item,
    seed: seed + 1,
  });
  if (!scene.ignition) return { score: NaN, error: "no place for the first item at the fire origin" };
  const options = { nodes: graph.nodes, upAxis: "y", horizon: rung.horizon, frameSeconds: 5, particles: 0, smoke: false, solverOptions: { seed: seed + 1 } };
  const t1 = performance.now();
  const frames = gpu ? await gpu.runScene(scene, options) : runScene(scene, options);
  const runMs = performance.now() - t1;
  const forecast = forecastFromFrames(frames, { threshold: 60, smoke: true, visibilityLimit: 10 });
  const ceiling = ceilingDetection({ ...frames, detectors: frames.detectorVis, detectorCount: frames.detectorDistance?.length || 0 });
  let peak = 0;
  for (const q of frames.hrr) if (q > peak) peak = q;
  const g = scene.grid;
  return {
    ...scenarioScore(graph, forecast, ctx.score),
    ms: performance.now() - t0,
    runMs,
    backend: gpu ? "gpu" : "cpu",
    grid: [g.nx, g.ny, g.nz],
    cells: g.cells,
    cell: g.h,
    clipped: scene.clipped,
    inGrid: frames.inGrid,
    doorsClosed: shut.size,
    peakHrrKw: peak,
    releasedMJ: frames.stats.released / 1e6,
    // What the run itself would detect at, beside the given time the score uses.
    detected: ceiling?.first ?? smokeDetection(frames),
  };
}
