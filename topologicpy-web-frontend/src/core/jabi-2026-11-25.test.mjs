// Regression tests for Wassim Jabi's bug list (meeting 2026-11-25).
// Run with: npm test (ci/test-gate).
//
// J1: "a graph on top of the canopy on top of the entrance of the KIT
// Institute. Like, nobody's walking there." (User, 2026-12-07: the roof too.)
// Fix principle: walkable places come from the building's spaces and storey
// floors, stairs and ramps, not every upward face; drop IfcRoof, roof slabs,
// non-flooring coverings, canopies and inaccessible low-headroom roof voids;
// work offline without Navigation.ByIFC; keep windingFallback.

import assert from "node:assert/strict";
import path from "node:path";
import { describe, test } from "node:test";
import { fileURLToPath } from "node:url";

import { KIND_FLOOR, KIND_STAIR, buildLatticeGraph } from "./lattice.js";
import { outdoorSpaces } from "./outdoorSpaces.js";
import { exitDoors } from "./ifcSemantics.js";
import { componentLabels, distancesFrom } from "./route.js";
import { extract } from "../../../tools/ifc-extract.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const EXAMPLES = path.resolve(HERE, "../../public/examples");

/** Horizontal rectangle at height y in [x0, x1] x [z0, z1] (y-up, upward normal). */
function rectY(x0, z0, x1, z1, y, extra = {}) {
  return {
    positions: Float32Array.from([x0, y, z0, x0, y, z1, x1, y, z1, x1, y, z0]),
    indices: Uint32Array.from([0, 1, 2, 0, 2, 3]),
    ...extra,
  };
}

/** Axis-aligned solid box in y-up coordinates: [x0, y0, z0] to [x1, y1, z1]. */
function boxY(x0, y0, z0, x1, y1, z1, extra = {}) {
  const p = [
    x0, y0, z0, x1, y0, z0, x1, y0, z1, x0, y0, z1,
    x0, y1, z0, x1, y1, z0, x1, y1, z1, x0, y1, z1,
  ];
  const ix = [
    0, 1, 2, 0, 2, 3, // bottom (-y)
    4, 7, 6, 4, 6, 5, // top (+y)
    0, 4, 5, 0, 5, 1, // -z
    2, 6, 7, 2, 7, 3, // +z
    0, 3, 7, 0, 7, 4, // -x
    1, 5, 6, 1, 6, 2, // +x
  ];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(ix), ...extra };
}

/** Extract an example IFC offline and run the full walkable-graph pipeline. */
async function buildExample(filename) {
  const ifcPath = path.join(EXAMPLES, filename);
  const g = await extract(ifcPath, { withDoorFlags: true });
  const names = new Map((g.semantics?.spaces || []).map((s) => [s.id, [s.name, s.longName].filter(Boolean).join(" ") || s.name]));
  const out = outdoorSpaces(g.spaces, {
    names,
    overhead: [...(g.floors || []), ...(g.roofs || [])],
    ceilings: g.ceilings || [],
    walls: g.walls,
    doors: g.doors,
    upAxis: "y",
  });
  const leftOut = new Set(out.map((s) => s.id));
  const spaces = (g.spaces || []).filter((m) => !leftOut.has(m.itemId));
  const shiftY = g.coordShiftY ?? 0;
  const storeys = (g.semantics?.storeys || []).map((s) => ({
    name: s.name || "",
    elevation: s.elevation + shiftY,
  }));
  const graph = buildLatticeGraph({
    floors: g.floors,
    stairs: g.stairs,
    doors: g.doors,
    walls: g.walls,
    spaces,
    obstacles: g.obstacles,
    cores: g.cores,
    coreMeshes: g.coreMeshes,
    roofMeshes: g.roofHeadroom || g.roofs || [],
    ceilings: g.ceilings || [],
    storeys,
  });
  const gr = { nodes: graph.points, edges: graph.edges, blocked: graph.blocked, upAxis: "y" };
  const exits = exitDoors(graph.doorReport, g.semantics, gr);
  const { labels, sizes } = componentLabels(gr);
  const n = graph.points.length / 3;
  const dist = new Float64Array(n).fill(Infinity);
  for (const exitNode of exits.final) {
    const d = distancesFrom(gr, exitNode, { blocked: gr.blocked });
    for (let i = 0; i < n; i += 1) if (d[i] < dist[i]) dist[i] = d[i];
  }
  let reachable = 0;
  for (let i = 0; i < n; i += 1) if (Number.isFinite(dist[i])) reachable += 1;
  return { g, graph, storeys, exits, labels, sizes, reachable, n };
}

describe("jabi-2026-11-25", () => {
  test("J1 synthetic: drop IfcRoof, roof slabs, non-flooring coverings, canopies, off-storey ledges and low-headroom roof voids; keep windingFallback", () => {
    // Two-storey building: ground floor at y=0 (with a front door onto a porch),
    // first floor at y=3 (with a projecting entrance canopy at z=4..8, no door/space),
    // an off-storey ledge at y=1.6, an IfcRoof + IfcSlab(ROOF) at y=6, a CEILING
    // covering at y=2.7, and a low-headroom roof void slab at y=5.0 under y=6.0 roof.
    const walls = [
      // Ground floor perimeter x=[0,8], z=[0,4], door opening at x=[3.5,4.5] on z=4
      boxY(0, 0, -0.2, 8, 6.2, 0),
      boxY(-0.2, 0, 0, 0, 6.2, 4),
      boxY(8, 0, 0, 8.2, 6.2, 4),
      boxY(0, 0, 4, 3.5, 6.2, 4.2),
      boxY(4.5, 0, 4, 8, 6.2, 4.2),
      boxY(3.5, 2.2, 4, 4.5, 6.2, 4.2),
    ];
    const doors = [boxY(3.55, 0, 3.9, 4.45, 2.1, 4.3, { itemId: 901 })];
    const spaces = [
      boxY(0.1, 0, 0.1, 7.9, 2.8, 3.9, { itemId: 101 }),
      boxY(0.1, 3, 0.1, 7.9, 5.8, 3.9, { itemId: 102 }),
    ];
    const floors = [
      // Ground floor + entrance porch (reached by door #901)
      rectY(0, 0, 8, 6, 0, { itemId: 1, type: "IFCSLAB", predefinedType: "FLOOR", name: "Decke-EG" }),
      // First floor + projecting entrance canopy z=[4,8] (no space, no door, open sky)
      rectY(0, 0, 8, 8, 3, { itemId: 2, type: "IFCSLAB", predefinedType: "FLOOR", name: "Decke-1OG" }),
      // Explicit roof slab, IfcRoof, named canopy slab, ceiling covering, off-storey ledge
      rectY(0, 0, 8, 4, 6, { itemId: 3, type: "IFCSLAB", predefinedType: "ROOF", name: "Dach-001" }),
      rectY(0, 0, 8, 4, 6.2, { itemId: 4, type: "IFCROOF", predefinedType: "FLAT_ROOF", name: "Roof" }),
      rectY(0, 4.5, 8, 7.5, 4.5, { itemId: 5, type: "IFCSLAB", predefinedType: "NOTDEFINED", name: "Entrance Canopy" }),
      rectY(0, 0, 8, 4, 2.7, { itemId: 6, type: "IFCCOVERING", predefinedType: "CEILING", name: "Ceiling" }),
      rectY(9, 0, 11, 3, 1.6, { itemId: 7, type: "IFCSLAB", predefinedType: "FLOOR", name: "Mid-Ledge" }),
    ];
    const roofMeshes = [rectY(0, 0, 8, 4, 6, { itemId: 3, type: "IFCSLAB", predefinedType: "ROOF" })];
    const storeys = [
      { name: "Ground", elevation: 0 },
      { name: "First", elevation: 3 },
      { name: "Roof", elevation: 6 },
    ];

    const g = buildLatticeGraph({
      floors,
      doors,
      walls,
      spaces,
      roofMeshes,
      storeys,
      upAxis: "y",
      spacing: 0.5,
      agentHeight: 0.75,
    });

    const n = g.points.length / 3;
    let canopyNodes = 0;
    let roofOrCeilingNodes = 0;
    let ledgeNodes = 0;
    let groundNodes = 0;
    let porchNodes = 0;
    for (let i = 0; i < n; i += 1) {
      const x = g.points[i * 3];
      const h = g.points[i * 3 + 1] - 0.75;
      const z = g.points[i * 3 + 2];
      if (Math.abs(h - 3) < 0.3 && z > 4.25) canopyNodes += 1;
      if (h > 4.0 || (Math.abs(h - 2.7) < 0.15)) roofOrCeilingNodes += 1;
      if (x > 8.5) ledgeNodes += 1;
      if (Math.abs(h) < 0.25 && z < 4.0) groundNodes += 1;
      if (Math.abs(h) < 0.25 && z > 4.25) porchNodes += 1;
    }
    assert.ok(groundNodes > 20, `ground floor stayed walkable (${groundNodes} nodes)`);
    assert.ok(porchNodes > 0, `entrance porch with door stayed walkable (${porchNodes} nodes)`);
    assert.equal(canopyNodes, 0, `entrance canopy above door must have 0 nodes, got ${canopyNodes}`);
    assert.equal(roofOrCeilingNodes, 0, `IfcRoof, roof slabs, canopy slabs and ceilings must have 0 nodes, got ${roofOrCeilingNodes}`);
    assert.equal(ledgeNodes, 0, `off-storey exterior ledge must have 0 nodes, got ${ledgeNodes}`);

    // Preserve windingFallback (wiki/issues/open-risks.md): downward-wound floor slab still builds a graph.
    const flipped = rectY(0, 0, 6, 6, 0, { itemId: 50, type: "IFCSLAB", predefinedType: "FLOOR" });
    flipped.indices = Uint32Array.from([0, 2, 1, 0, 3, 2]);
    const wf = buildLatticeGraph({ floors: [flipped], upAxis: "y", spacing: 0.5, agentHeight: 0.75 });
    assert.equal(wf.stats.windingFallback, true, "windingFallback must stay active on inverted slabs");
    assert.ok(wf.stats.nodes > 20, `inverted slab still produces walkable nodes (${wf.stats.nodes})`);
  });

  test("J1 KIT Institute: zero graph nodes on the entrance canopy, roof slabs, or low-headroom attic roof voids", async () => {
    const { graph, storeys, reachable, n } = await buildExample("kit-ac20-institute.ifc");
    const walkableElevs = storeys.map((s) => s.elevation);

    let canopyNodes = 0;
    let roofOrAtticVoidNodes = 0;
    let offStoreyFloorNodes = 0;
    let aboveRoofSlabNodes = 0;
    for (let i = 0; i < n; i += 1) {
      const x = graph.points[i * 3];
      const h = graph.points[i * 3 + 1] - 0.75;
      const z = graph.points[i * 3 + 2];
      // Entrance canopy: 1. Obergeschoss slab #125284 projecting past front facade (z > 0.0) at y ~ 6.0 m.
      if (Math.abs(h - 6.0) < 0.5 && z > 0.0 && x >= 17.0 && x <= 25.0) canopyNodes += 1;
      // Roof slabs (Dach-001, y > 12.1) and sealed low-headroom attic voids (402 Dachboden-1 x > 24, 403 Dachboden-2 x < 18, y ~ 12.0).
      if (h > 12.15) aboveRoofSlabNodes += 1;
      if (h >= 11.5 && (x < 18.0 || x > 24.0)) roofOrAtticVoidNodes += 1;
      // Every non-stair floor node must lie within a step height (0.45 m) of a declared storey elevation
      // (wide mid-flight stair landings in the stairwell x[18,24] z[-14,-9.5] are sampled as KIND_FLOOR).
      if (graph.kinds[i] === KIND_FLOOR) {
        const inStairwell = x >= 18.0 && x <= 24.0 && z >= -14.0 && z <= -9.5;
        const near = walkableElevs.some((e) => Math.abs(h - e) <= 0.45);
        if (!near && !inStairwell) offStoreyFloorNodes += 1;
      }
    }

    assert.equal(canopyNodes, 0, `KIT entrance canopy must have 0 nodes, got ${canopyNodes}`);
    assert.equal(aboveRoofSlabNodes, 0, `KIT roof slabs (Dach-001) must have 0 nodes, got ${aboveRoofSlabNodes}`);
    assert.equal(roofOrAtticVoidNodes, 0, `KIT low-headroom attic roof voids (Dachboden-1/2) must have 0 nodes, got ${roofOrAtticVoidNodes}`);
    assert.equal(offStoreyFloorNodes, 0, `KIT floor nodes must lie within a step height of a storey, got ${offStoreyFloorNodes} off-storey`);
    assert.ok(n >= 9000, `KIT occupied storeys stayed walkable (${n} nodes)`);
    assert.ok(reachable / n >= 0.99, `KIT graph must be nearly 100% reachable after removing canopy and roof voids, got ${((100 * reachable) / n).toFixed(1)}%`);
  });

  test("J1 Duplex and NIBS clinic: zero roof or canopy nodes and intact walkable floors", async () => {
    // Duplex: zero nodes on Roof storey (y > 4.0); both dwellings intact and 100% reachable.
    {
      const { graph, reachable, n } = await buildExample("duplex-apartment.ifc");
      let roofNodes = 0;
      for (let i = 0; i < n; i += 1) {
        if (graph.points[i * 3 + 1] - 0.75 > 4.0) roofNodes += 1;
      }
      assert.equal(roofNodes, 0, `Duplex roof must have 0 nodes, got ${roofNodes}`);
      assert.ok(n >= 1400, `Duplex walkable floors preserved (${n} nodes)`);
      assert.equal(reachable, n, `Duplex must remain 100% reachable (${reachable}/${n})`);
    }

    // NIBS clinic: zero nodes on Roof - Main (y >= 9.0 m) or open-air doorless ledges; landings preserved.
    {
      const { graph, reachable, n } = await buildExample("nibs-clinic.ifc");
      let roofMainNodes = 0;
      let landingNodes = 0;
      for (let i = 0; i < n; i += 1) {
        const h = graph.points[i * 3 + 1] - 0.75;
        if (h >= 8.5) roofMainNodes += 1;
        if (h >= 1.8 && h <= 2.4 && (graph.kinds[i] === KIND_FLOOR || graph.kinds[i] === KIND_STAIR)) landingNodes += 1;
      }
      assert.equal(roofMainNodes, 0, `NIBS clinic Roof - Main must have 0 nodes, got ${roofMainNodes}`);
      assert.ok(landingNodes > 0, `NIBS clinic mid-flight stair landings preserved (${landingNodes} nodes)`);
      assert.ok(reachable / n >= 0.99, `NIBS clinic reachability improved (${((100 * reachable) / n).toFixed(2)}%)`);
    }
  });

  test("J1 Vienna: zero roof slab (Dach-001), roof plate (Dach-002/003), or off-storey canopy nodes", async () => {
    const { graph, n } = await buildExample("vienna-escape-route-model.ifc");
    let roofSlab133734Nodes = 0;
    let roofSlab93509Nodes = 0;
    let canopy130362Nodes = 0;
    let roofPlateNodes = 0;
    for (let i = 0; i < n; i += 1) {
      const x = graph.points[i * 3];
      const h = graph.points[i * 3 + 1] - 0.75;
      const z = graph.points[i * 3 + 2];
      // IfcSlab#133734 ("Dach-001", y=-0.23, exterior flat roof)
      if (Math.abs(h - -0.23) < 0.2 && x >= 2.0 && z >= -7.0 && z <= 5.5) roofSlab133734Nodes += 1;
      // IfcSlab#93509 ("Dach-001", y=0.60, x[12.8,18.0], z[-14.5,-9.5])
      if (Math.abs(h - 0.6) < 0.15 && x >= 12.8 && x <= 18.0 && z >= -14.5 && z <= -9.5) roofSlab93509Nodes += 1;
      // IfcSlab#130362 (off-storey canopy/ledge at y=1.80, x[-12.1,-10.1], z[-15.2,-13.3])
      if (Math.abs(h - 1.8) < 0.25 && x >= -12.3 && x <= -10.0 && z >= -15.3 && z <= -13.1) canopy130362Nodes += 1;
      // IfcPlate#436617/436707 ("Dach-002/003", y=13.26)
      if (h > 11.5) roofPlateNodes += 1;
    }
    assert.equal(roofSlab133734Nodes, 0, `Vienna Dach-001 (#133734) must have 0 nodes, got ${roofSlab133734Nodes}`);
    assert.equal(roofSlab93509Nodes, 0, `Vienna Dach-001 (#93509) must have 0 nodes, got ${roofSlab93509Nodes}`);
    assert.equal(canopy130362Nodes, 0, `Vienna off-storey canopy ledge (#130362) must have 0 nodes, got ${canopy130362Nodes}`);
    assert.equal(roofPlateNodes, 0, `Vienna roof plates (Dach-002/003) must have 0 nodes, got ${roofPlateNodes}`);
    assert.ok(n >= 6500, `Vienna walkable floors preserved (${n} nodes)`);
  });
});
