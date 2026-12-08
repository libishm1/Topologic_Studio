/**
 * An example IFC's walkable graph and Flamescapes scene, built as the app's
 * Simulate step builds them (App.jsx), for the FDS tools (fds-export-example,
 * fds-replay, fds-vs-solver): the lattice graph at the app's defaults, a
 * class A design fire, and the doors as the app's "Doors" setting gives them,
 * open by default (a closed door joins the solids; an open one does not).
 */
import { extract } from "../ifc-extract.mjs";
import { buildLatticeGraph } from "../../topologicpy-web-frontend/src/core/lattice.js";
import { buildScene } from "../../topologicpy-web-frontend/src/core/flamescapesRun.js";
import { designFireFor, fuelsFor } from "../../topologicpy-web-frontend/src/core/fireClasses.js";
import { floorsFromSpaces, slabsMissing } from "../../topologicpy-web-frontend/src/core/spaceFloors.js";

/** The ground-floor node nearest the middle (tools/fire-bench.mjs). */
export function seedNode(nodes) {
  const n = nodes.length / 3;
  let lo = Infinity;
  for (let v = 0; v < n; v += 1) lo = Math.min(lo, nodes[v * 3 + 1]);
  let sx = 0, sz = 0, c = 0;
  for (let v = 0; v < n; v += 1) if (nodes[v * 3 + 1] < lo + 0.5) { sx += nodes[v * 3]; sz += nodes[v * 3 + 2]; c += 1; }
  let best = 0, bd = Infinity;
  for (let v = 0; v < n; v += 1) {
    const d = (nodes[v * 3] - sx / c) ** 2 + (nodes[v * 3 + 2] - sz / c) ** 2 + 100 * Math.abs(nodes[v * 3 + 1] - lo);
    if (d < bd) [bd, best] = [d, v];
  }
  return best;
}

/**
 * { geo, nodes, fire, scene } for an IFC file. fire: [x, y, z] or null (the
 * seed node); doors: "open" (the app's default) or "closed" (every leaf);
 * contents: buildScene's (null, the statistical fire load as the app; {mode: "none"}, the burner alone);
 * snapDoors: open doors snapped to the nearest cell plane (the app's "Door widths as FDS").
 */
export async function exampleScene(file, { fire = null, doors = "open", maxCells = 30000, contents = null, snapDoors = false } = {}) {
  const geo = await extract(file, { withDoorFlags: true });
  const nodes = buildLatticeGraph({ ...geo, upAxis: "y", spacing: 0.5, agentHeight: 0.75 }).points;
  const origin = fire || (() => { const s = seedNode(nodes); return [nodes[s * 3], nodes[s * 3 + 1], nodes[s * 3 + 2]]; })();
  const { contentsFuel, ignitionFuel, item } = fuelsFor("A");
  const leaves = (geo.doors || []).filter((m) => m.kind !== "opening");
  // snapDoors: the open doors as the app's "Door widths as FDS" setting gives them (voxelize.js snapHoles).
  const base = { ...geo, doors: doors === "closed" ? leaves : [], ...(snapDoors && doors !== "closed" ? { openings: geo.doors || [] } : {}) };
  const withFloors = slabsMissing(geo.floors, geo.spaces) ? { ...base, floors: [...geo.floors, ...floorsFromSpaces(geo.spaces)] } : base;
  const scene = buildScene(withFloors, { upAxis: "y", fire: origin, maxCells, contentsFuel, ignitionFuel, item, designFire: designFireFor("A", "class"), contents });
  return { geo, nodes, fire: origin, scene };
}
