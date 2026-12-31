/**
 * Walkable indoor floor that lies in no room, a storey, for the sprinkler
 * layout: rooms are laid out one by one, so a storey whose rooms were never
 * drawn, or the hall between the rooms, got no heads and nothing said so.
 */
import { nodeAreaWeight, storeysOf } from "./codeCheck.js";
import { LOST_FLOOR_M2 } from "./lostFloor.js";

const KIND_FLOOR = 0;

/**
 * @param {object} graph      nodes, kinds, exterior (1: in no room), spacing
 * @param {number[]} levels   storey floor heights
 * @param {Uint8Array|null} outdoor  floor settled as outdoors (codeCheck.js exitEntrances), left out
 * @returns {{bare: Array<{index: number, area: number}>, partly: Array<{index: number, area: number, of: number}>}}
 *   bare: storeys with no room at all; partly: storeys with some, and the m² in none (of the storey's indoor m²)
 */
export function roomlessFloor(graph, levels, outdoor = null) {
  const n = graph.nodes.length / 3;
  const storeyOf = storeysOf(graph, levels);
  const cell = (graph.spacing || 0.5) ** 2;
  const per = new Map();
  for (let v = 0; v < n; v += 1) {
    const s = storeyOf[v];
    if (s < 0 || outdoor?.[v] || (graph.kinds && graph.kinds[v] !== KIND_FLOOR)) continue;
    const e = per.get(s) || { inRooms: 0, none: 0 };
    const a = nodeAreaWeight(graph, v) * cell;
    if (graph.exterior?.[v]) e.none += a;
    else e.inRooms += a;
    per.set(s, e);
  }
  const bare = [], partly = [];
  for (const [index, { inRooms, none }] of [...per].sort((a, b) => a[0] - b[0])) {
    if (none < LOST_FLOOR_M2) continue;
    if (inRooms < 1) bare.push({ index, area: none });
    else partly.push({ index, area: none, of: none + inRooms });
  }
  return { bare, partly };
}
