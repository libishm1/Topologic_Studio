/**
 * Stage M1 (bottlenecks and corridors) lattice geometries for core/crowd.js
 * matching the four Forschungszentrum Julich datasets reduced in
 * tools/validation/data/m1-juelich-bands.json:
 *   - Caserne 2006 (calibration, doi:10.34735/ped.2006.2):
 *       7.0 m wide holding room (4.0 m deep) -> bottleneck of width w (0.9 to 2.5 m)
 *       and length L (4.0 m for b090..b250; 0.06, 2.0, 4.0 m for l0, l2, l4) -> discharge exit.
 *   - HERMES 2009 wide bottleneck (held out, doi:10.34735/ped.2009.6):
 *       8.0 m wide holding area (7.5 m deep) -> 1.0 m long bottleneck of width w
 *       (2.4, 3.0, 3.6, 4.4, 5.0 m) -> discharge exit.
 *   - Unidirectional corridor 2009 (held out, doi:10.34735/ped.2009.13 & .14):
 *       straight corridor of width w (1.0, 1.4, 1.8, 2.4, 3.0 m) and length 14.0 m
 *       with central 4.0 m measurement zone away from entry and exit ends.
 *
 * Uses the exact lattice graph conventions of tools/validation/crowd-validation.mjs
 * (0.5 m spacing, 8-neighbour without corner cutting, agentHeight 0.75 m, upAxis "y")
 * and attaches `passageWidths` (Float32Array of real metres per bottleneck/corridor node)
 * plus `startNodes` and `measurementPlaneX` so Day 2 runs simulateCrowd directly without
 * modifying any solver default.
 */
import { KIND_DOOR, KIND_FLOOR } from "../../topologicpy-web-frontend/src/core/lattice.js";

export const SPACING = 0.5;
export const AGENT_HEIGHT = 0.75;

/** Build an 8-neighbour lattice graph without corner cutting (matching crowd-validation.mjs). */
export function buildLattice(cells, { spacing = SPACING, agentHeight = AGENT_HEIGHT } = {}) {
  const index = new Map();
  const nodes = [], kinds = [], edges = [], pw = [];
  for (const [i, j, kind = KIND_FLOOR, passageWidth = 0] of cells) {
    const key = `${i},${j}`;
    if (index.has(key)) continue;
    index.set(key, nodes.length / 3);
    nodes.push(i * spacing, agentHeight, j * spacing);
    kinds.push(kind);
    pw.push(passageWidth);
  }
  for (const [key, a] of index) {
    const [i, j] = key.split(",").map(Number);
    for (const [di, dj] of [[1, 0], [0, 1], [1, 1], [1, -1]]) {
      const b = index.get(`${i + di},${j + dj}`);
      if (b === undefined) continue;
      if (di && dj && (!index.has(`${i + di},${j}`) || !index.has(`${i},${j + dj}`))) continue;
      edges.push(a, b);
    }
  }
  const graph = {
    nodes: Float32Array.from(nodes),
    edges: Int32Array.from(edges),
    kinds: Uint8Array.from(kinds),
    spacing,
    agentHeight,
    upAxis: "y",
  };
  return { graph, passageWidths: Float32Array.from(pw), at: (i, j) => index.get(`${i},${j}`), index };
}

/**
 * Bottleneck geometry along +x (flow from holding room x < 0, through bottleneck
 * x in [0, lengthM], into discharge apron x > lengthM and exit door row at far end).
 * Lateral width runs along z centred at j = 0.
 */
export function bottleneckGeometry({
  id,
  dataset,
  role,
  widthM,
  lengthM,
  holdingWidthM,
  holdingDepthM,
  dischargeDepthM = 2.0,
  people = 175,
}) {
  const s = SPACING;
  const holdCols = Math.max(4, Math.round(holdingDepthM / s));
  const holdRows = Math.max(4, Math.round(holdingWidthM / s));
  const bnCols = Math.max(1, Math.round(lengthM / s));
  const bnRows = Math.max(1, Math.round(widthM / s));
  const outCols = Math.max(2, Math.round(dischargeDepthM / s));

  const halfHold = Math.floor(holdRows / 2);
  const jHold0 = -halfHold, jHold1 = jHold0 + holdRows - 1;
  const jBn0 = -Math.floor(bnRows / 2), jBn1 = jBn0 + bnRows - 1;

  const cells = [];
  // Holding room: i = -holdCols .. -1
  for (let i = -holdCols; i <= -1; i += 1) {
    for (let j = jHold0; j <= jHold1; j += 1) cells.push([i, j, KIND_FLOOR, 0]);
  }
  // Bottleneck throat: i = 0 .. bnCols - 1 (tagged with exact physical widthM in passageWidths)
  for (let i = 0; i < bnCols; i += 1) {
    for (let j = jBn0; j <= jBn1; j += 1) cells.push([i, j, KIND_FLOOR, widthM]);
  }
  // Discharge apron past bottleneck: i = bnCols .. bnCols + outCols - 1
  for (let i = bnCols; i < bnCols + outCols; i += 1) {
    for (let j = jHold0; j <= jHold1; j += 1) cells.push([i, j, KIND_FLOOR, 0]);
  }
  // Wide non-constricting exit line at i = bnCols + outCols across the discharge apron
  const exitCol = bnCols + outCols;
  for (let j = jHold0; j <= jHold1; j += 1) cells.push([exitCol, j, KIND_DOOR, 0]);

  const { graph, passageWidths, at } = buildLattice(cells);
  const exits = [];
  for (let j = jHold0; j <= jHold1; j += 1) exits.push(at(exitCol, j));
  const startNodes = [];
  for (let i = -holdCols; i <= -1; i += 1) {
    for (let j = jHold0; j <= jHold1; j += 1) startNodes.push(at(i, j));
  }
  const throatNodes = [];
  for (let i = 0; i < bnCols; i += 1) {
    for (let j = jBn0; j <= jBn1; j += 1) throatNodes.push(at(i, j));
  }
  // Exit door widths set generously wide so only the bottleneck throat restricts flow.
  const doorWidths = new Float32Array(graph.nodes.length / 3);
  for (const e of exits) doorWidths[e] = 2.0;

  return {
    id,
    dataset,
    role,
    widthM,
    lengthM,
    latticeWidthM: +(bnRows * s).toFixed(2),
    latticeLengthM: +(bnCols * s).toFixed(2),
    people,
    measurementPlaneX: 0,
    graph,
    exits,
    startNodes,
    throatNodes,
    passageWidths,
    doorWidths,
  };
}

/**
 * Unidirectional corridor geometry along +x (lengthM long, widthM wide), with
 * central 4.0 m measurement zone away from entry and exit ends.
 */
export function corridorGeometry({ id, dataset = "corridor-2009", role = "held-out", widthM, lengthM = 14.0, measureSpanM = 4.0 }) {
  const s = SPACING;
  const cols = Math.max(10, Math.round(lengthM / s));
  const rows = Math.max(2, Math.round(widthM / s));
  const j0 = -Math.floor(rows / 2), j1 = j0 + rows - 1;
  const cells = [];
  for (let i = 0; i < cols; i += 1) {
    for (let j = j0; j <= j1; j += 1) cells.push([i, j, KIND_FLOOR, widthM]);
  }
  for (let j = j0; j <= j1; j += 1) cells.push([cols, j, KIND_DOOR, 0]);
  const { graph, passageWidths, at } = buildLattice(cells);
  const exits = [];
  for (const j of Array.from({ length: rows }, (_, q) => j0 + q)) exits.push(at(cols, j));
  const doorWidths = new Float32Array(graph.nodes.length / 3);
  for (const e of exits) doorWidths[e] = 2.0;
  const xMid = (cols * s) / 2;
  return {
    id,
    dataset,
    role,
    widthM,
    lengthM,
    latticeWidthM: +(rows * s).toFixed(2),
    measurementZoneX: [+(xMid - measureSpanM / 2).toFixed(2), +(xMid + measureSpanM / 2).toFixed(2)],
    measurementAreaM2: +(widthM * measureSpanM).toFixed(3),
    graph,
    exits,
    passageWidths,
    doorWidths,
  };
}

/** Build the complete Stage M1 geometry suite (Caserne 2006 calibration + HERMES 2009 + Corridor 2009 held out). */
export function buildM1Suite() {
  const caserneWidths = [
    ["b090", 0.9, 4.0, 170], ["b100", 1.0, 4.0, 178], ["b110", 1.1, 4.0, 179],
    ["b120", 1.2, 4.0, 178], ["b140", 1.4, 4.0, 176], ["b160", 1.6, 4.0, 178],
    ["b180", 1.8, 4.0, 176], ["b200", 2.0, 4.0, 178], ["b220", 2.2, 4.0, 177],
    ["b250", 2.5, 4.0, 176], ["l0", 1.2, 0.06, 178], ["l2", 1.2, 2.0, 178], ["l4", 1.2, 4.0, 178],
  ];
  const hermesWidths = [
    ["ao-240-400", 2.4, 1.0, 350], ["ao-300-400", 3.0, 1.0, 348], ["ao-360-400", 3.6, 1.0, 349],
    ["ao-440-400", 4.4, 1.0, 348], ["ao-500-400", 5.0, 1.0, 348],
  ];
  const corridorWidths = [1.0, 1.4, 1.8, 2.4, 3.0];

  return {
    caserne2006: caserneWidths.map(([id, widthM, lengthM, people]) =>
      bottleneckGeometry({ id, dataset: "caserne-2006", role: "calibration", widthM, lengthM, holdingWidthM: 7.0, holdingDepthM: 7.0, people })
    ),
    hermes2009: hermesWidths.map(([id, widthM, lengthM, people]) =>
      bottleneckGeometry({ id, dataset: "hermes-2009", role: "held-out", widthM, lengthM, holdingWidthM: 8.0, holdingDepthM: 12.0, people })
    ),
    corridor2009: corridorWidths.map((widthM) =>
      corridorGeometry({ id: `corridor-${Math.round(widthM * 100)}`, widthM, lengthM: 14.0, measureSpanM: 4.0 })
    ),
  };
}
