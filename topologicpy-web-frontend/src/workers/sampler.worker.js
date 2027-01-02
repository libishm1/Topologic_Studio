/**
 * Navigation-graph worker.
 *
 * The browser already holds the geometry in memory to draw it, so the whole
 * graph is built here, off the main thread: one lattice for the building,
 * aligned to its walls, linked to lattice neighbours only (src/core/lattice.js).
 *
 * This replaced per-triangle sampling plus a server-side k-nearest-neighbour
 * linker, whose edges ran at every angle ("the grid has diagonals"; see
 * wiki/roadmap/browser-core-2026-10-27.md). The server no longer builds the
 * graph; when one is reachable the finished graph is uploaded so its features
 * can use it.
 *
 * Input geometry arrives as transferable typed arrays, and the graph goes back
 * the same way, so neither crossing is a copy.
 */
import { buildLatticeGraph } from "../core/lattice.js";
import { memoryKind } from "../core/memoryNotice.js";

self.onmessage = (event) => {
  const { id, payload } = event.data || {};
  try {
    const graph = buildLatticeGraph({
      floors: payload.floors || [],
      stairs: payload.stairs || [],
      doors: payload.doors || [],
      walls: payload.walls || [],
      spaces: payload.spaces || [],
      obstacles: payload.obstacles || [],
      cores: payload.cores || [],
      coreMeshes: payload.coreMeshes || [],
      roofMeshes: payload.roofMeshes || [],
      ceilings: payload.ceilings || [],
      storeys: payload.storeys || [],
      useLifts: Boolean(payload.useLifts),
      upAxis: payload.upAxis ?? "y",
      spacing: payload.floorSpacing ?? 0.5,
      agentHeight: payload.agentHeight ?? 0.75,
      maxEdgeRise: payload.maxEdgeRise ?? 0.35,
      columnGap: payload.columnGap ?? 0.9,
      rectilinear: Boolean(payload.rectilinear),
      maxPoints: payload.maxPoints ?? 40000,
    });
    const result = {
      points: graph.points,
      edges: graph.edges,
      kinds: graph.kinds,
      // Each stair node's real width, m (0 elsewhere): the crowd's stair capacity reads it.
      widths: graph.widths,
      // 1 on wall-face nodes added by hugWalls (walkable, zero cell area weight).
      wallFace: graph.wallFace,
      // 1 on stair-landing nodes (IfcSlab LANDING or wide stair landings: walkable, excluded from storey floor area).
      landing: graph.landing,
      // 1 on the nodes of a stair the model does not show with treads: the code check says so where it matters.
      assumed: graph.assumed,
      // 1 on exterior floor nodes (patios, entrance aprons): walkable as routes, excluded from crowd start places.
      exterior: graph.exterior,
      // 1 where that floor is open to the sky, or null (core/openFloor.js).
      openAir: graph.openAir,
      // Floor the model has and the graph lacks (core/lostFloor.js), for the code check and the notices.
      lost: graph.lost,
      blocked: graph.blocked,
      // 1 on door links that pass a second wall, or null.
      throughWall: graph.throughWall,
      angle: graph.angle,
      spacing: graph.spacing,
      sections: graph.sections,
      sectionHeight: graph.sectionHeight,
      stats: { ...graph.stats, walls: graph.walls.length },
      // Vertical cores and what became of each (src/core/cores.js).
      cores: graph.cores,
      // Doors as the graph sees them, to join with the IFC's exit flags. The
      // plan centre, direction across the opening (doorPoints, in the same
      // order) and measured width tell the two-zone fire model which room
      // lies on each side (src/core/rooms.js).
      doors: graph.doorReport.map((d, i) => ({
        itemId: d.itemId,
        node: d.node,
        sides: d.sides,
        // The room on each side, null where there is none (core/exitEvidence.js).
        rooms: d.rooms ?? null,
        x: d.x,
        y: d.y,
        sill: d.sill,
        width: d.width,
        ux: graph.doorPoints[i]?.[3] ?? null,
        uy: graph.doorPoints[i]?.[4] ?? null,
      })),
    };
    self.postMessage({ id, ok: true, result }, [
      result.points.buffer,
      result.edges.buffer,
      result.kinds.buffer,
      result.wallFace.buffer,
      result.landing.buffer,
      result.assumed.buffer,
      result.exterior.buffer,
      ...(result.openAir ? [result.openAir.buffer] : []),
      result.blocked.buffer,
      ...(result.throughWall ? [result.throughWall.buffer] : []),
      ...result.sections.flatMap((section) => [section.segs.buffer, section.owners.buffer]),
    ]);
  } catch (error) {
    // Typed when it is running out of memory (core/memoryNotice.js), so the page can offer to clear its caches.
    self.postMessage({ id, ok: false, error: error?.message || String(error), kind: memoryKind(error) });
  }
};
