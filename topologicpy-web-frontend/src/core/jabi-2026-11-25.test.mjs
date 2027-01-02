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
import fs from "node:fs";
import path from "node:path";
import { describe, test } from "node:test";
import { fileURLToPath } from "node:url";

import { KIND_FLOOR, KIND_STAIR, buildLatticeGraph } from "./lattice.js";
import { outdoorSpaces } from "./outdoorSpaces.js";
import { exitDoors } from "./ifcSemantics.js";
import { componentLabels, distancesFrom } from "./route.js";
import { simulateCrowd } from "./crowd.js";
import { SurfaceHeightGrid } from "./walkableFilter.js";
import { summarizeResults } from "./workflowMode.js";
import { heatMapSVG, storeysOf } from "../viewer/heatFigure.js";
import { extract } from "../../../tools/ifc-extract.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(HERE, "..");
const EXAMPLES = path.resolve(HERE, "../../public/examples");
const EXAMPLE_CACHE = new Map();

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

/** Extract an example IFC offline and run the full walkable-graph pipeline (cached per filename). */
async function buildExample(filename) {
  if (EXAMPLE_CACHE.has(filename)) return EXAMPLE_CACHE.get(filename);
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
  const gr = {
    nodes: graph.points,
    edges: graph.edges,
    kinds: graph.kinds,
    widths: graph.widths,
    exterior: graph.exterior,
    blocked: graph.blocked,
    spacing: graph.spacing,
    agentHeight: 0.75,
    upAxis: "y",
    levelShift: shiftY,
  };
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
  const result = { g, out, names, spaces, graph, gr, storeys, exits, labels, sizes, reachable, n };
  EXAMPLE_CACHE.set(filename, result);
  return result;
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

  test('J2 ("the evacuation of the people... half the circle goes inside the building again, which is wrong"): no exterior starters, agents leave at exits, and no post-exit re-entry', async () => {
    const checkModel = async (filename, { minExterior = 0 } = {}) => {
      const { names, spaces, graph, gr, exits, reachable, n } = await buildExample(filename);
      const sg = new SurfaceHeightGrid(spaces, { up: 1, h0: 0, h1: 2 });
      const inIndoorSpace = (x, z, h) =>
        sg.containsSpaceFloor(x, z, h) ||
        sg.containsSpaceFloor(x + 0.2, z, h) ||
        sg.containsSpaceFloor(x - 0.2, z, h) ||
        sg.containsSpaceFloor(x, z + 0.2, h) ||
        sg.containsSpaceFloor(x, z - 0.2, h);
      // Vienna's garage ramp climbs to the top of its own space, too near it for the 0.5 m of
      // headroom the exterior flag asks for, so its upper part is flagged. It is still the ramp.
      const outside = (v) => graph.exterior[v] && !sg.containsSpaceFloor(graph.points[v * 3], graph.points[v * 3 + 2], graph.points[v * 3 + 1] - 0.75, { topClear: 0 });

      // Exterior slabs stay in the walkable graph for routing, but are flagged so crowd does not start there.
      assert.ok(graph.exterior instanceof Uint8Array && graph.exterior.length === n, `${filename}: graph.exterior must be a Uint8Array(${n})`);
      let exteriorFlagged = 0;
      for (let i = 0; i < n; i += 1) if (graph.exterior[i]) exteriorFlagged += 1;
      assert.ok(exteriorFlagged >= minExterior, `${filename}: expected >= ${minExterior} exterior slab nodes flagged, got ${exteriorFlagged}`);
      if (filename === "duplex-apartment.ifc") {
        assert.equal(reachable, n, "Duplex exterior patios must stay walkable as routes (100% reachable)");
      }

      // 1) App default (leaveAtExit: true): agents leave cleanly at exits with no exterior circle or re-entry.
      const leaving = simulateCrowd(gr, {
        exits: exits.final,
        occupantArea: 9,
        blocked: graph.blocked,
        passageFlow: true,
        leaveAtExit: true,
      });
      assert.ok(leaving.people > 0, `${filename}: crowd must have occupants`);
      assert.equal(leaving.inside, 0, `${filename}: all occupants must evacuate`);
      assert.equal(leaving.points.length, n * 3, `${filename}: leaveAtExit must not append exterior gathering ring points`);
      const crossingTotal = leaving.exits.reduce((sum, e) => sum + e.people, 0);
      assert.equal(crossingTotal, leaving.people - leaving.inside, `${filename}: count crossing exits must equal count out`);

      let startOutside = 0;
      let reEntered = 0;
      let notGoneAtExit = 0;
      for (let i = 0; i < leaving.people; i += 1) {
        const f = leaving.first[i];
        const c = leaving.count[i];
        const v0 = Math.round(leaving.segments[f * 4 + 2]);
        if (v0 < n && graph.kinds[v0] === KIND_FLOOR) {
          const x0 = graph.points[v0 * 3];
          const h0 = graph.points[v0 * 3 + 1] - 0.75;
          const z0 = graph.points[v0 * 3 + 2];
          if (!inIndoorSpace(x0, z0, h0)) startOutside += 1;
        }
        if (!(Math.abs(leaving.goneAt[i] - leaving.outAt[i]) < 1e-4)) notGoneAtExit += 1;
        let exited = false;
        let steppedExterior = false;
        for (let k = 0; k < c; k += 1) {
          const b = Math.round(leaving.segments[(f + k) * 4 + 3]);
          if (exited) {
            reEntered += 1;
            break;
          }
          if (b === leaving.exitOf[i]) {
            exited = true;
          } else if (b < n && outside(b)) {
            steppedExterior = true;
          } else if (steppedExterior && b < n && graph.kinds[b] === KIND_FLOOR && !graph.exterior[b]) {
            reEntered += 1;
            break;
          }
        }
      }
      assert.equal(startOutside, 0, `${filename}: 0 agents may start outside indoor spaces, got ${startOutside}`);
      assert.equal(notGoneAtExit, 0, `${filename}: every exited agent must leave at its exit (goneAt === outAt), got ${notGoneAtExit} lingering`);
      assert.equal(reEntered, 0, `${filename}: 0 agents may cross back inside after passing an exit or exterior slab, got ${reEntered}`);

      // 2) Gathering mode (leaveAtExit: false): no gathering spot inside spaces and no exit-to-gather chord through indoor spaces
      //    (for perimeter exits that have at least one unobstructed outward ray past the doorway threshold).
      const gathering = simulateCrowd(gr, {
        exits: exits.final,
        occupantArea: 9,
        blocked: graph.blocked,
        passageFlow: true,
        leaveAtExit: false,
      });
      const hasOpenRay = (ux, uy, uz) => {
        for (let k = 0; k < 16; k += 1) {
          const a = (k * Math.PI) / 8;
          let clear = true;
          for (let r = 0.5; r <= 8.0; r += 0.5) {
            if (sg.containsSpaceFloor(ux + Math.cos(a) * r, uz + Math.sin(a) * r, uy)) {
              clear = false;
              break;
            }
          }
          if (clear) return true;
        }
        return false;
      };
      // A door onto a terrace: the way out crosses the terrace, which is not going back inside.
      const roofed = new SurfaceHeightGrid(spaces.filter((m) => !/terrasse|balkon|loggia|terrace|balcony/i.test(names.get(m.itemId) || "")), { up: 1, h0: 0, h1: 2 });
      let gatherInside = 0;
      let gatherCrossesIndoor = 0;
      for (let i = 0; i < gathering.people; i += 1) {
        const f = gathering.first[i];
        const c = gathering.count[i];
        const last = f + c - 1;
        const u = Math.round(gathering.segments[last * 4 + 2]);
        const p = Math.round(gathering.segments[last * 4 + 3]);
        if (p < n) continue;
        const ux = gathering.points[u * 3];
        const uy = gathering.points[u * 3 + 1];
        const uz = gathering.points[u * 3 + 2];
        const px = gathering.points[p * 3];
        const py = gathering.points[p * 3 + 1];
        const pz = gathering.points[p * 3 + 2];
        if (sg.containsSpaceFloor(px, pz, py)) gatherInside += 1;
        if (!hasOpenRay(ux, uy, uz)) continue;
        const len = Math.hypot(px - ux, pz - uz);
        const steps = Math.max(4, Math.ceil(len / 0.35));
        const minClearR = filename === "duplex-apartment.ifc" || filename === "kit-ac20-institute.ifc" ? 1.0 : 2.0;
        for (let s = 1; s < steps; s += 1) {
          const frac = s / steps;
          if (len * frac < minClearR) continue;
          const mx = ux + (px - ux) * frac;
          const mz = uz + (pz - uz) * frac;
          if (roofed.containsSpaceFloor(mx, mz, uy)) {
            gatherCrossesIndoor += 1;
            break;
          }
        }
      }
      assert.equal(gatherInside, 0, `${filename}: 0 gathering spots may sit inside an indoor space, got ${gatherInside}`);
      assert.equal(gatherCrossesIndoor, 0, `${filename}: 0 perimeter exit-to-gather segments may cross through indoor spaces, got ${gatherCrossesIndoor}`);
    };

    await checkModel("duplex-apartment.ifc", { minExterior: 200 });
    await checkModel("kit-ac20-institute.ifc", { minExterior: 40 });
    await checkModel("nibs-clinic.ifc", { minExterior: 0 });
    await checkModel("vienna-escape-route-model.ifc", { minExterior: 100 });

    const studioSrc = fs.readFileSync(path.join(SRC, "state/useStudio.js"), "utf8");
    const appSrc = fs.readFileSync(path.join(SRC, "App.jsx"), "utf8");
    assert.match(studioSrc, /crowdLeaveAtExit:\s*true/, "Default app setting must let exited agents leave at exits");
    assert.match(appSrc, /leaveAtExit:/, "App crowd simulation must wire leaveAtExit to simulateCrowd");
  });

  test('J3 ("that grid with the X\'s, it just looked disjointed"): drawn edges omit diagonals while routing keeps them', async () => {
    const vmSrc = fs.readFileSync(path.join(SRC, "viewer/ViewerManager.js"), "utf8");
    const fnMatch = vmSrc.match(/export function diagonalLinks\(nodes, edges, kinds, spacing = null\) \{[\s\S]*?\r?\n\}/);
    assert.ok(fnMatch, "ViewerManager.js must export diagonalLinks");
    assert.match(vmSrc, /const hidden = diagonalLinks\(nodes, edges, kinds, spacing\);/, "ViewerManager.setGraph must call diagonalLinks");
    assert.match(vmSrc, /hidden\[e\]\s*\?\s*a\s*:\s*edges\[e \* 2 \+ 1\]/, "ViewerManager.setGraph must collapse hidden diagonal links to zero length when drawing");
    const diagonalLinks = new Function(`${fnMatch[0].replace(/^export /, "")}\nreturn diagonalLinks;`)();

    // Synthetic 5 m x 5 m square lattice (8-connected): routing uses diagonals, drawn set has zero diagonals.
    const floor = rectY(0, 0, 5, 5, 0, { itemId: 1, type: "IFCSLAB", predefinedType: "FLOOR" });
    const g = buildLatticeGraph({ floors: [floor], upAxis: "y", spacing: 0.5, agentHeight: 0.75 });
    const hidden = diagonalLinks(g.points, g.edges, g.kinds, g.spacing);
    const m = g.edges.length / 2;
    let drawnDiagonals = 0;
    let hiddenDiagonals = 0;
    const axisOnlyEdges = [];
    for (let e = 0; e < m; e += 1) {
      const a = g.edges[e * 2];
      const b = g.edges[e * 2 + 1];
      const d = Math.hypot(g.points[a * 3] - g.points[b * 3], g.points[a * 3 + 2] - g.points[b * 3 + 2]);
      if (hidden[e]) {
        hiddenDiagonals += 1;
      } else {
        axisOnlyEdges.push(a, b);
        if (d > 0.6) drawnDiagonals += 1;
      }
    }
    assert.ok(hiddenDiagonals > 0, "8-connected grid must have diagonal links hidden from drawing");
    assert.equal(drawnDiagonals, 0, `Drawn edge set must have 0 diagonals, got ${drawnDiagonals}`);

    // Corner-to-corner routing distance with diagonals must be shorter than Manhattan axis-only routing.
    const n = g.points.length / 3;
    let lo = 0;
    let hi = 0;
    for (let i = 0; i < n; i += 1) {
      if (g.points[i * 3] + g.points[i * 3 + 2] < g.points[lo * 3] + g.points[lo * 3 + 2]) lo = i;
      if (g.points[i * 3] + g.points[i * 3 + 2] > g.points[hi * 3] + g.points[hi * 3 + 2]) hi = i;
    }
    const dFull = distancesFrom({ nodes: g.points, edges: g.edges, upAxis: "y" }, lo)[hi];
    const dAxis = distancesFrom({ nodes: g.points, edges: Uint32Array.from(axisOnlyEdges), upAxis: "y" }, lo)[hi];
    assert.ok(dFull < dAxis - 1.5, `Routing with diagonals (${dFull.toFixed(2)} m) must stay shorter than axis-only (${dAxis.toFixed(2)} m)`);

    // Real Duplex model: zero diagonal floor links remain in the drawn set.
    const { graph: dup } = await buildExample("duplex-apartment.ifc");
    const dupHidden = diagonalLinks(dup.points, dup.edges, dup.kinds, dup.spacing);
    let dupHiddenCount = 0;
    let dupDrawnDiag = 0;
    const step = dup.spacing;
    for (let e = 0; e < dup.edges.length / 2; e += 1) {
      const a = dup.edges[e * 2];
      const b = dup.edges[e * 2 + 1];
      if (dup.kinds[a] !== KIND_FLOOR || dup.kinds[b] !== KIND_FLOOR) continue;
      const planLen = Math.hypot(dup.points[a * 3] - dup.points[b * 3], dup.points[a * 3 + 2] - dup.points[b * 3 + 2]);
      if (dupHidden[e]) dupHiddenCount += 1;
      else if (planLen > 1.2 * step) dupDrawnDiag += 1;
    }
    assert.ok(dupHiddenCount > 500, `Duplex must hide diagonal floor links (hid ${dupHiddenCount})`);
    assert.equal(dupDrawnDiag, 0, `Duplex drawn graph must contain 0 diagonal floor links, got ${dupDrawnDiag}`);
  });

  test('J4 ("the paths are too thick"): route width is in fixed screen pixels and does not scale with zoom', () => {
    const vmSrc = fs.readFileSync(path.join(SRC, "viewer/ViewerManager.js"), "utf8");
    const pxMatch = vmSrc.match(/const ROUTE_PX = (\d+(?:\.\d+)?);/);
    assert.ok(pxMatch, "ViewerManager.js must define ROUTE_PX in screen pixels");
    const routePx = Number(pxMatch[1]);
    assert.ok(routePx > 0 && routePx <= 4, `ROUTE_PX must be thin (<= 4 px), got ${routePx}`);

    const setPathMatch = vmSrc.match(/setPath\(points[\s\S]*?\n  \}/);
    assert.ok(setPathMatch, "ViewerManager.js must define setPath");
    const body = setPathMatch[0];
    assert.match(body, /width = ROUTE_PX/, "setPath default width must use ROUTE_PX");
    assert.match(body, /new LineGeometry\(\)/, "setPath must use three.js LineGeometry");
    assert.match(body, /new LineMaterial\(\{[^}]*linewidth:\s*w/, "setPath must set screen-space LineMaterial linewidth");
    assert.match(body, /new Line2\(geometry,\s*material\)/, "setPath must render screen-space Line2");
    assert.doesNotMatch(body, /worldUnits:\s*true/, "Route LineMaterial must stay in screen pixels (not worldUnits)");
    assert.doesNotMatch(body, /TubeGeometry/, "setPath must not use world-space TubeGeometry that scales with model extent/zoom");
  });

  test('J5 ("your interface is really heavy... lots of text... just three buttons"): Explain off hides static hints and each workflow step has at most one lead sentence', () => {
    const css = fs.readFileSync(path.join(SRC, "styles/app.css"), "utf8");
    const appSrc = fs.readFileSync(path.join(SRC, "App.jsx"), "utf8");
    const primSrc = fs.readFileSync(path.join(SRC, "ui/primitives.jsx"), "utf8");
    const wfSrc = fs.readFileSync(path.join(SRC, "ui/WorkflowPanels.jsx"), "utf8");

    assert.match(css, /\.app\[data-explain="off"\]\s+\.field__hint--about\s*\{\s*display:\s*none;/, "CSS must hide static hints when Explain is off");
    assert.match(appSrc, /data-explain=\{explain \? "on" : "off"\}/, "App root must bind data-explain attribute");
    assert.match(appSrc, /localStorage\.getItem\("studio\.explain"\)\s*===\s*"on"/, "Explain must default to off");
    assert.match(primSrc, /export function Hint\(\{[^}]*about = true/, "Hint must default to about=true so static copy hides when Explain is off");

    const leads = [...wfSrc.matchAll(/<StepHeading[\s\S]*?lead="([^"]+)"/g)].map((m) => m[1]);
    assert.equal(leads.length, 3, `Three-step workflow must have 3 StepHeadings (Load, Run, Results), got ${leads.length}`);
    for (const lead of leads) {
      const sentences = lead
        .split(/[.!?]+/)
        .map((s) => s.trim())
        .filter(Boolean);
      assert.ok(sentences.length <= 1, `Step lead must be at most one sentence, got ${sentences.length}: "${lead}"`);
    }
  });

  test('J6 ("I just want the heat map, like as a scientific figure"): isolated figure without one-storey clipping and no stale heat map across model switches', () => {
    // 1) Multi-storey separation and clean SVG output.
    const twoStoreyNodes = [0, 0, 0, 10, 0, 0, 10, 0, -4, 0, 3, 0, 10, 3, 0];
    const twoStoreyEdges = [0, 1, 1, 2, 3, 4, 0, 3];
    assert.deepEqual(storeysOf(twoStoreyNodes), [{ min: 0, max: 0 }, { min: 3, max: 3 }]);
    const multi = heatMapSVG({
      nodes: twoStoreyNodes,
      edges: twoStoreyEdges,
      temperatures: new Map([[1, 100], [2, 100]]),
      ambient: 20,
      peak: 120,
      caption: "test",
    });
    assert.equal(multi.storeys, 2);
    assert.ok(!/NaN|undefined|Infinity/.test(multi.svg));
    assert.equal(heatMapSVG({ nodes: twoStoreyNodes, edges: twoStoreyEdges, temperatures: new Map() }), null);

    // 2) Single-storey building: wide enough that legend and custom measureLabel never clip, and peak <= ambient does not hang.
    const oneNodes = [0, 0, 0, 10, 0, 0, 10, 0, -4];
    const oneEdges = [0, 1, 1, 2];
    const one = heatMapSVG({
      nodes: oneNodes,
      edges: oneEdges,
      temperatures: new Map([[1, 80]]),
      ambient: 20,
      peak: 120,
      measureLabel: "Model temperature index (not physical °C)",
    });
    assert.equal(one.storeys, 1);
    assert.ok(one.width >= 460, `Single-storey figure width (${one.width}) must stay >= 460 to avoid legend clipping`);
    assert.match(one.svg, /Model temperature index \(not physical °C\)/);
    const flat = heatMapSVG({ nodes: oneNodes, edges: oneEdges, temperatures: new Map([[1, 20]]), ambient: 20, peak: 20 });
    assert.ok(flat && flat.svg.length > 0 && !/NaN|undefined|Infinity/.test(flat.svg));

    // 3) Model switch and graph rebuild clear stale heat state so no previous model's heat map can be exported.
    const vmSrc = fs.readFileSync(path.join(SRC, "viewer/ViewerManager.js"), "utf8").replace(/\r\n/g, "\n");
    const clearOverlays = vmSrc.match(/clearOverlays\(\)\s*\{[\s\S]*?\n  \}/);
    assert.ok(clearOverlays && /this\._lastHeat = null;/.test(clearOverlays[0]), "clearOverlays() must clear this._lastHeat on model switch");
    const setGraph = vmSrc.match(/setGraph\([\s\S]*?\n  \}\n\n  \/\*\* The heat ramp/);
    assert.ok(setGraph && (setGraph[0].match(/this\._lastHeat = null;/g) || []).length >= 2, "setGraph() must clear this._lastHeat on graph clear and rebuild");
    const heatFigFn = vmSrc.match(/heatFigure\([\s\S]*?\n  \}/);
    assert.ok(heatFigFn && /if \(!source/.test(heatFigFn[0]) && /this\._lastHeat/.test(heatFigFn[0]), "heatFigure() must return null when neither the run's heat nor a drawn heat map exists");
    // The run's heat is used only when the run belongs to the graph on screen (no old model's heat after a switch).
    const appSrc = fs.readFileSync(path.join(SRC, "App.jsx"), "utf8").replace(/\r\n/g, "\n");
    const build = appSrc.match(/const buildHeatFigure = useCallback\([\s\S]*?\n  \}, \[/);
    assert.ok(build && /runShown\(fire, playingRunRef\.current, graph\?\.nodes\)/.test(build[0]), "buildHeatFigure must use the run's heat only on the current graph");
  });

  test('J7 ("you have to put a disclaimer on your app... I would always put a disclaimer"): standing disclaimer on welcome screen, every step, and Topology JSON mode', () => {
    const viewportSrc = fs.readFileSync(path.join(SRC, "ui/Viewport.jsx"), "utf8");
    const appSrc = fs.readFileSync(path.join(SRC, "App.jsx"), "utf8");
    const css = fs.readFileSync(path.join(SRC, "styles/app.css"), "utf8");

    // 1) Viewport.jsx renders the standing disclaimer outside modelInfo branches (welcome + all IFC steps).
    const vpMatch = viewportSrc.match(/<p className="disclaimer"[^>]*>([\s\S]*?)<\/p>\s*<\/main>/);
    assert.ok(vpMatch, "Viewport.jsx must render <p className=\"disclaimer\"> unconditionally at the bottom of <main>");
    assert.match(vpMatch[1], /Experimental research tool/i);
    assert.match(vpMatch[1], /life-safety/i);

    // 2) App.jsx renders the standing disclaimer inside the Topology JSON mode viewport branch.
    const topoStart = appSrc.indexOf("Topology JSON viewer");
    assert.ok(topoStart > 0, "App.jsx must include the Topology JSON mode branch");
    const topoTail = appSrc.slice(topoStart, topoStart + 1200);
    const topoDisc = topoTail.match(/<p className="disclaimer"[^>]*>([\s\S]*?)<\/p>/);
    assert.ok(topoDisc, "App.jsx must render <p className=\"disclaimer\"> in Topology JSON mode");
    assert.match(topoDisc[1], /Experimental research tool/i);
    assert.match(topoDisc[1], /life-safety/i);

    // 3) CSS positions .disclaimer over .viewport.
    assert.match(css, /\.viewport\s*\{[^}]*position:\s*relative;/);
    assert.match(css, /\.disclaimer\s*\{[^}]*position:\s*absolute;/);
  });

  test("J1/J7 excluded-spaces notice (Claude 17:50 check): KIT 402/403 Dachboden and Vienna shafts report attic/low-headroom/shaft reasons instead of outside the building", async () => {
    const { out: kitOut } = await buildExample("kit-ac20-institute.ifc");
    const { out: viennaOut } = await buildExample("vienna-escape-route-model.ifc");
    const { out: nibsOut } = await buildExample("nibs-clinic.ifc");

    // 1) Results summary (workflowMode.js) must not label KIT Dachboden attic voids as "exterior/roof".
    const kitSummary = summarizeResults({ graph: { outdoorSpaces: kitOut }, settings: {} });
    const kitLine = kitSummary.notSimulated.find((s) => /Dachboden/i.test(s));
    assert.ok(kitLine, `KIT notSimulated must list 402/403 Dachboden, got: ${JSON.stringify(kitSummary.notSimulated)}`);
    assert.doesNotMatch(kitLine, /exterior\/roof|outside the building/i, `KIT Dachboden must not be called exterior/roof: "${kitLine}"`);
    assert.match(kitLine, /attic|low-headroom/i, `KIT Dachboden must give the attic/low-headroom reason: "${kitLine}"`);

    const viennaSummary = summarizeResults({ graph: { outdoorSpaces: viennaOut }, settings: {} });
    const viennaLine = viennaSummary.notSimulated.join(" | ");
    assert.doesNotMatch(viennaLine, /exterior\/roof|outside the building/i, `Vienna shafts/low-headroom voids must not be called exterior/roof: "${viennaLine}"`);

    const nibsSummary = summarizeResults({ graph: { outdoorSpaces: nibsOut }, settings: {} });
    const nibsLine = nibsSummary.notSimulated.join(" | ");
    assert.match(nibsLine, /outside|exterior|roof/i, `NIBS 3R01..3R04 ROOF spaces must still report exterior/roof reason: "${nibsLine}"`);

    // 2) Graph panel OutdoorNotice (Panels.jsx) must distinguish attic/low-headroom voids and service shafts from spaces outside the building.
    const panelsSrc = fs.readFileSync(path.join(SRC, "ui/Panels.jsx"), "utf8").replace(/\r\n/g, "\n");
    const noticeMatch = panelsSrc.match(/export function OutdoorNotice[\s\S]*?\n\}/);
    assert.ok(noticeMatch, "Panels.jsx must export OutdoorNotice");
    assert.doesNotMatch(
      noticeMatch[0],
      /const roofs = spaces\.filter\(\(s\) => !s\.why\.startsWith\("named as a void"\)\)/,
      "OutdoorNotice must not lump attic/low-headroom/shaft spaces into 'spaces outside the building'",
    );
    assert.match(
      noticeMatch[0],
      /describeExcludedSpaces|attic|low-headroom/i,
      "OutdoorNotice must surface accurate attic/low-headroom categories",
    );
  });
});
