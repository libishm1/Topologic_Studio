// Run with: node --test src/core/wallMaterials.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { INERT, createSolver } from "./flamescapes.js";
import { buildScene, runScene } from "./flamescapesRun.js";
import { FIRE_CLASSES } from "./fireClasses.js";
import { ifcSemantics } from "./ifcSemantics.js";
import { KEYED_SWITCHES, switchesKey } from "./runCache.js";
import { MATERIALS } from "./voxelize.js";
import {
  WALL_MATERIALS,
  buildLayeredMaterial,
  layeredWallsSummaryLine,
  layeredWallsUnmatchedLine,
  mapIfcMaterial,
  resolveWallMaterials,
  wallMaterialForName,
} from "./wallMaterials.js";
import {
  RESEARCH_ONLY_SETTINGS,
  classifyRunConfig,
  solverOptionsWithRun,
} from "./workflowMode.js";

/** Closed axis-aligned box mesh (triangles, outward normals) for voxelization tests. */
function boxMesh(x0, y0, z0, x1, y1, z1, itemId = null) {
  const positions = Float32Array.from([
    x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0,
    x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1,
  ]);
  const indices = Uint32Array.from([
    0, 2, 1, 0, 3, 2,
    4, 5, 6, 4, 6, 7,
    0, 1, 5, 0, 5, 4,
    2, 3, 7, 2, 7, 6,
    0, 4, 7, 0, 7, 3,
    1, 2, 6, 1, 6, 5,
  ]);
  return itemId == null ? { positions, indices } : { positions, indices, itemId };
}

/** Small 3 m x 2.4 m x 3 m room made of 4 walls, a floor slab, and a ceiling slab. */
function roomGeometry(withIds = true) {
  const t = 0.25;
  return {
    walls: [
      boxMesh(-t, 0, 0, 0, 2.4, 3, withIds ? 101 : null),
      boxMesh(3, 0, 0, 3 + t, 2.4, 3, withIds ? 102 : null),
      boxMesh(0, 0, -t, 3, 2.4, 0, withIds ? 103 : null),
      boxMesh(0, 0, 3, 3, 2.4, 3 + t, withIds ? 104 : null),
    ],
    floors: [boxMesh(-t, -t, -t, 3 + t, 0, 3 + t, withIds ? 201 : null)],
    roofs: [boxMesh(-t, 2.4, -t, 3 + t, 2.4 + t, 3 + t, withIds ? 301 : null)],
    ceilings: [],
    stairs: [],
    obstacles: [],
  };
}

test("wallMaterials table matches materials-study properties and maps every supported material name", () => {
  assert.deepEqual(
    Object.keys(WALL_MATERIALS).sort(),
    ["brick", "concrete", "glass", "gypsum", "mineralWool", "softwood", "steel", "stone"],
  );
  // Spot-check exact cited values against tools/studies/lib/linings.mjs and INERT[0].
  assert.equal(WALL_MATERIALS.stone.rho, INERT[0].rho);
  assert.equal(WALL_MATERIALS.gypsum.rho, 790);
  assert.equal(WALL_MATERIALS.gypsum.k, 0.16);
  assert.equal(WALL_MATERIALS.concrete.rho, 2280);
  assert.equal(WALL_MATERIALS.concrete.k, 1.8);
  assert.equal(WALL_MATERIALS.brick.eps, 0.93);
  assert.equal(WALL_MATERIALS.glass.eps, 0.837);
  assert.equal(WALL_MATERIALS.steel.k, 53.3);
  assert.equal(WALL_MATERIALS.softwood.c, 1630);
  assert.equal(WALL_MATERIALS.mineralWool.k, 0.036);

  assert.equal(wallMaterialForName("Plasterboard"), "gypsum");
  assert.equal(wallMaterialForName("Gipskarton 12.5mm"), "gypsum");
  assert.equal(wallMaterialForName("Masonry - Brick"), "brick");
  assert.equal(wallMaterialForName("Concrete - Cast In Situ"), "concrete");
  assert.equal(wallMaterialForName("Double Glazing"), "glass");
  assert.equal(wallMaterialForName("Glass wool batt"), "mineralWool", "mineral wool precedes glass");
  assert.equal(wallMaterialForName("Insulation / Thermal Barriers - Rigid insulation"), "mineralWool");
  assert.equal(wallMaterialForName("Structural Steel S355"), "steel");
  assert.equal(wallMaterialForName("Wood - Sheathing - plywood"), "softwood");
  assert.equal(wallMaterialForName("Metal - Stud Layer"), null, "stud cavity is left unmatched");
  assert.equal(wallMaterialForName("Misc. Air Layers - Air Space"), null);
  assert.equal(wallMaterialForName("Ceramic Tile"), null);
  assert.equal(wallMaterialForName(""), null);
});

test("buildLayeredMaterial computes thickness-weighted rho and mass-weighted c", () => {
  const m = buildLayeredMaterial([
    { key: "gypsum", thickness: 0.016 },
    { key: "mineralWool", thickness: 0.1 },
  ]);
  const totalT = 0.116;
  const mass = 790 * 0.016 + 130 * 0.1;
  const heat = 790 * 900 * 0.016 + 130 * 900 * 0.1;
  assert.ok(Math.abs(m.rho - mass / totalT) < 1e-9);
  assert.ok(Math.abs(m.c - heat / mass) < 1e-9);
  assert.equal(m.k, 0.16);
  assert.equal(m.eps, 0.9);
  assert.equal(m.layers.length, 2);
});

test("ifcSemantics reads IfcMaterialLayerSetUsage, IfcMaterialLayerSet, type fallback, and aggregates in metres", () => {
  const W = {
    IFCRELDEFINESBYPROPERTIES: 1,
    IFCRELDEFINESBYTYPE: 2,
    IFCRELSPACEBOUNDARY: 3,
    IFCDOOR: 4,
    IFCSLAB: 5,
    IFCUNITASSIGNMENT: 6,
    IFCBUILDINGSTOREY: 7,
    IFCWALL: 8,
    IFCWALLSTANDARDCASE: 9,
    IFCROOF: 10,
    IFCCOVERING: 11,
    IFCRELASSOCIATESMATERIAL: 12,
    IFCRELAGGREGATES: 13,
    IFCMATERIAL: 14,
    IFCMATERIALLAYERSETUSAGE: 15,
    IFCMATERIALLAYERSET: 16,
    IFCBUILDINGELEMENTPART: 17,
  };
  const ref = (id) => ({ type: 5, value: id });
  const E = (v) => ({ type: 3, value: v });
  const lines = {
    // Project units in mm -> scale = 0.001 m.
    1: { Units: [ref(2)] },
    2: { UnitType: E("LENGTHUNIT"), Name: E("METRE"), Prefix: E("MILLI") },
    // Wall 100 has IfcMaterialLayerSetUsage -> IfcMaterialLayerSet (gypsum 16 mm / stud 92 mm).
    100: { type: W.IFCWALLSTANDARDCASE, Name: { value: "W1" } },
    101: { type: W.IFCWALL, Name: { value: "W2" } },
    102: { type: W.IFCBUILDINGELEMENTPART, Name: { value: "W2-Part" } },
    200: { type: W.IFCMATERIALLAYERSETUSAGE, ForLayerSet: ref(201), DirectionSense: E("POSITIVE") },
    201: { type: W.IFCMATERIALLAYERSET, LayerSetName: { value: "Partition 92" }, MaterialLayers: [ref(202), ref(203)] },
    202: { Material: ref(204), LayerThickness: { value: 16 } },
    203: { Material: ref(205), LayerThickness: { value: 92 } },
    204: { type: W.IFCMATERIAL, Name: { value: "Plasterboard" } },
    205: { type: W.IFCMATERIAL, Name: { value: "Metal - Stud Layer" } },
    // Wall 101 inherits single IfcMaterial Concrete from its type 300; part 102 inherits from parent 101.
    300: { Name: { value: "ConcreteWallType" } },
    301: { type: W.IFCMATERIAL, Name: { value: "Concrete - Cast In Situ" } },
    400: { RelatedObjects: [ref(100)], RelatingMaterial: ref(200) },
    401: { RelatedObjects: [ref(300)], RelatingMaterial: ref(301) },
    402: { RelatedObjects: [ref(101)], RelatingType: ref(300) },
    403: { RelatingObject: ref(101), RelatedObjects: [ref(102)] },
  };
  const api = {
    GetLineIDsWithType: (_m, t) => {
      const a =
        {
          [W.IFCUNITASSIGNMENT]: [1],
          [W.IFCWALLSTANDARDCASE]: [100],
          [W.IFCWALL]: [101],
          [W.IFCBUILDINGELEMENTPART]: [102],
          [W.IFCRELASSOCIATESMATERIAL]: [400, 401],
          [W.IFCRELDEFINESBYTYPE]: [402],
          [W.IFCRELAGGREGATES]: [403],
        }[t] || [];
      return { size: () => a.length, get: (i) => a[i] };
    },
    GetLine: (_m, id) => lines[id],
    GetModelSchema: () => "IFC4",
  };

  const s = ifcSemantics(api, 0, W);
  assert.equal(s.materials[100].kind, "layerSet");
  assert.equal(s.materials[100].name, "Partition 92");
  assert.equal(s.materials[100].directionSense, "POSITIVE");
  assert.equal(s.materials[100].layers.length, 2);
  assert.equal(s.materials[100].layers[0].name, "Plasterboard");
  assert.ok(Math.abs(s.materials[100].layers[0].thickness - 0.016) < 1e-12);
  assert.ok(Math.abs(s.materials[100].layers[1].thickness - 0.092) < 1e-12);
  assert.equal(s.materials[101].from, "type");
  assert.equal(s.materials[101].materials[0], "Concrete - Cast In Situ");
  assert.equal(s.materials[102].from, "parent");
  assert.equal(s.materials[102].materials[0], "Concrete - Cast In Situ");
});

test("resolveWallMaterials records unmatched names, deduplicates multi-mesh walls, and stays within MATERIALS slots", () => {
  // 8 walls with 6 distinct build-ups across 4 thermal families + 1 unmatched wall + 1 multi-mesh wall.
  const geometry = {
    walls: [
      { itemId: 1 },
      { itemId: 1 }, // duplicate mesh for same wall
      { itemId: 2 },
      { itemId: 3 },
      { itemId: 4 },
      { itemId: 5 },
      { itemId: 6 },
      { itemId: 7 },
    ],
    floors: [{ itemId: 20 }],
    roofMeshes: [{ itemId: 30 }],
    ceilings: [{ itemId: 40 }],
  };
  const layer = (name, thickness) => ({ name, thickness });
  const semanticsMaterials = {
    1: { kind: "layerSet", name: "Gypsum 92", layers: [layer("Plasterboard", 0.016), layer("Metal - Stud Layer", 0.092), layer("Plasterboard", 0.016)] },
    2: { kind: "layerSet", name: "Gypsum 152", layers: [layer("Plasterboard", 0.016), layer("Metal - Stud Layer", 0.152), layer("Plasterboard", 0.016)] },
    3: { kind: "layerSet", name: "Brick Cavity", layers: [layer("Masonry - Brick", 0.1), layer("Misc. Air Layers - Air Space", 0.025), layer("Plasterboard", 0.016)] },
    4: { kind: "layerSet", name: "Concrete 250", layers: [layer("Concrete - Cast In Situ", 0.25)] },
    5: { kind: "layerSet", name: "Concrete 300", layers: [layer("Concrete - Cast In Situ", 0.3)] },
    6: { kind: "layerSet", name: "Timber Wall", layers: [layer("Wood - Sheathing - plywood", 0.019), layer("Wood - Dimensional Lumber", 0.14)] },
    7: { kind: "layerSet", name: "Mystery Wall", layers: [layer("Ceramic Tile", 0.02)] },
    20: { kind: "layerSet", name: "Wood Floor", layers: [layer("Wood - Flooring", 0.016), layer("Rigid insulation", 0.02)] },
    30: { kind: "layerSet", name: "Green Roof", layers: [layer("Site - Grass", 0.06), layer("Rigid insulation", 0.08)] },
    40: { kind: "layerSet", name: "Gypsum Ceiling", layers: [layer("Metal - Stud Layer", 0.045), layer("Plasterboard", 0.012)] },
  };

  const resolved = resolveWallMaterials(geometry, semanticsMaterials);
  assert.ok(resolved.inert.length <= MATERIALS, `slots (${resolved.inert.length}) must not exceed MATERIALS (${MATERIALS})`);
  assert.equal(resolved.inert[0].name, "stone", "slot 0 is always stone fallback");
  assert.equal(resolved.summary.wallsTotal, 7, "multi-mesh wall 1 counted once");
  assert.equal(resolved.summary.wallsMatched, 6, "wall 7 is unmatched");
  assert.equal(resolved.summary.wallsUnmatched, 1);
  assert.equal(resolved.slotByItemId[7], 0, "unmatched wall falls back to stone slot 0");
  assert.ok(resolved.slotByItemId[1] > 0);
  assert.equal(resolved.slotByItemId[1], resolved.slotByItemId[2], "same gypsum family coalesces cleanly");
  assert.deepEqual(resolved.summary.unmatchedNames, [
    "Ceramic Tile",
    "Metal - Stud Layer",
    "Misc. Air Layers - Air Space",
    "Site - Grass",
  ]);
  assert.equal(layeredWallsSummaryLine(resolved.summary), "layered walls: 6 of 7 walls matched, CPU");
  assert.match(layeredWallsUnmatchedLine(resolved.summary), /1 wall with no recognised material, read as stone/);
  assert.match(layeredWallsUnmatchedLine(resolved.summary), /4 IFC material names not recognised, those layers read as stone/);

  // Direct single-entry check: all-unmatched layer set stays unmatched.
  const bad = mapIfcMaterial(semanticsMaterials[7]);
  assert.equal(bad.matched, false);
  assert.deepEqual(bad.unmatchedNames, ["Ceramic Tile"]);
});

test("off-is-bit-identical: toggle OFF produces bit-identical scene and solver frames; toggle ON activates thick 1D walls", () => {
  const fuel = FIRE_CLASSES.A;
  const nodes = Float32Array.from([1.5, 0.1, 1.5, 0.5, 0.1, 1.5, 2.5, 0.1, 2.5]);
  const commonSceneOpts = {
    upAxis: "y",
    fire: [1.5, 0.1, 1.5],
    maxCells: 2500,
    contentsFuel: fuel.fuel,
    ignitionFuel: fuel.ignition || fuel.fuel,
    item: fuel.item,
    seed: 1,
  };
  const commonRunOpts = {
    nodes,
    horizon: 4,
    frameSeconds: 2,
    particles: 0,
    smoke: false,
    keep: true,
  };

  // Baseline (pre-feature): no itemId, no materialOf, no inert, no thickWalls.
  const baseGeo = roomGeometry(false);
  const baseScene = buildScene(baseGeo, commonSceneOpts);
  const baseOpts = solverOptionsWithRun({ flamescapesSolver: "validated", flamescapesVapourBurner: true });
  const baseRun = runScene(baseScene, { ...commonRunOpts, solverOptions: baseOpts });

  // Toggle OFF: flamescapesLayeredWalls: false must be 100% bit-identical.
  const offGeo = roomGeometry(false);
  const offScene = buildScene(offGeo, commonSceneOpts);
  const offOpts = solverOptionsWithRun({
    flamescapesSolver: "validated",
    flamescapesVapourBurner: true,
    flamescapesLayeredWalls: false,
  });
  assert.equal(offOpts.thickWalls, undefined);
  assert.equal(offOpts.inert, undefined);
  const offRun = runScene(offScene, { ...commonRunOpts, solverOptions: offOpts });

  assert.deepEqual(offScene.fraction, baseScene.fraction);
  assert.ok(baseRun.K >= 2, "ran multiple frames");
  assert.equal(offRun.K, baseRun.K, "frame count bit-identical");
  assert.deepEqual(offRun.T, baseRun.T, "temperatures bit-identical");
  assert.deepEqual(offRun.vis, baseRun.vis, "visibility bit-identical");
  assert.deepEqual(offRun.co, baseRun.co, "CO bit-identical");
  assert.deepEqual(offRun.soot, baseRun.soot, "soot bit-identical");
  assert.deepEqual(offRun.hrr, baseRun.hrr, "HRR bit-identical");

  // Toggle ON: layered gypsum walls activate sim.wall with thickWalls: 1.
  const onGeo = roomGeometry(true);
  const semMats = {
    101: { kind: "layerSet", name: "Gypsum Wall", layers: [{ name: "Plasterboard", thickness: 0.016 }, { name: "Mineral wool", thickness: 0.092 }, { name: "Plasterboard", thickness: 0.016 }] },
    102: { kind: "layerSet", name: "Gypsum Wall", layers: [{ name: "Plasterboard", thickness: 0.016 }, { name: "Mineral wool", thickness: 0.092 }, { name: "Plasterboard", thickness: 0.016 }] },
    103: { kind: "layerSet", name: "Gypsum Wall", layers: [{ name: "Plasterboard", thickness: 0.016 }, { name: "Mineral wool", thickness: 0.092 }, { name: "Plasterboard", thickness: 0.016 }] },
    104: { kind: "layerSet", name: "Gypsum Wall", layers: [{ name: "Plasterboard", thickness: 0.016 }, { name: "Mineral wool", thickness: 0.092 }, { name: "Plasterboard", thickness: 0.016 }] },
    201: { kind: "layerSet", name: "Concrete Slab", layers: [{ name: "Concrete", thickness: 0.2 }] },
    301: { kind: "layerSet", name: "Gypsum Ceiling", layers: [{ name: "Plasterboard", thickness: 0.016 }, { name: "Mineral wool", thickness: 0.1 }] },
  };
  const lw = resolveWallMaterials(onGeo, semMats);
  const materialOf = (mesh, group) =>
    group === "walls" || group === "floors" || group === "roofs" || group === "ceilings"
      ? (lw.slotByItemId[mesh.itemId] ?? 0)
      : 0;
  const onScene = buildScene(onGeo, { ...commonSceneOpts, materialOf });
  const onOpts = {
    ...solverOptionsWithRun({
      flamescapesSolver: "validated",
      flamescapesVapourBurner: true,
      flamescapesLayeredWalls: true,
    }),
    inert: lw.inert,
  };
  assert.equal(onOpts.thickWalls, 1);
  const simOn = createSolver(onScene, {
    contentsFuel: onScene.fuels.contentsFuel,
    ignitionFuel: onScene.fuels.ignitionFuel,
    ...onOpts,
  });
  assert.ok(simOn.wall && simOn.wall.cells.length > 0, "layered walls activate 1D wall conduction cells");
  const simOff = createSolver(offScene, {
    contentsFuel: offScene.fuels.contentsFuel,
    ignitionFuel: offScene.fuels.ignitionFuel,
    ...offOpts,
  });
  assert.equal(simOff.wall, null, "default stone walls keep sim.wall null");
});

test("run key, settings lists, and validated badge handle flamescapesLayeredWalls correctly", () => {
  const studioSrc = readFileSync(new URL("../state/useStudio.js", import.meta.url), "utf8");
  assert.match(studioSrc, /flamescapesLayeredWalls:\s*false/, "off by default in DEFAULT_SETTINGS");
  const runList = studioSrc.match(/export const RUN_SETTINGS = \[([\s\S]*?)\];/)?.[1] || "";
  const planList = studioSrc.match(/export const PLAN_SETTINGS = \[([\s\S]*?)\];/)?.[1] || "";
  assert.match(runList, /"flamescapesLayeredWalls"/, "in RUN_SETTINGS");
  assert.match(planList, /"flamescapesLayeredWalls"/, "in PLAN_SETTINGS");
  assert.equal(RESEARCH_ONLY_SETTINGS.includes("flamescapesLayeredWalls"), false, "Advanced, not Research");

  // Run cache key (version 14): every option off its default is keyed, so OFF runs keep one key
  // and a switch such as burnerVapour can no longer reuse a run made without it.
  assert.ok(KEYED_SWITCHES.includes("thickWalls"));
  assert.deepEqual(switchesKey({}), []);
  assert.deepEqual(switchesKey({ thickWalls: 0 }), []);
  assert.deepEqual(switchesKey({ burnerVapour: 1 }), [["burnerVapour", 1]]);
  assert.deepEqual(switchesKey({ burnerVapour: 1, thickWalls: 1 }), [["burnerVapour", 1], ["thickWalls", 1]]);

  // Validated badge stays validated when layered walls is on, and shows matched + unmatched counts.
  const base = {
    flamescapesSolver: "validated",
    flamescapesSnapDoors: true,
    flamescapesVapourBurner: true,
    flamescapesSource: "solver",
    flamescapesLayeredWalls: true,
  };
  const summary = {
    wallsMatched: 57,
    wallsTotal: 57,
    wallsUnmatched: 0,
    unmatchedNames: ["Metal - Stud Layer", "Ceramic Tile"],
  };
  const cfg = classifyRunConfig({
    fireModel: "flamescapes",
    settings: base,
    preview: false,
    combustionInfo: { snapDoors: true, burnerVapour: true, layeredWalls: summary },
  });
  assert.equal(cfg.kind, "validated");
  assert.equal(cfg.isValidated, true);
  assert.equal(cfg.badge, "Same solver settings as the measured-fire tests");
  assert.match(cfg.detail, /layered walls: 57 of 57 walls matched, CPU/);
  assert.match(cfg.detail, /2 IFC material names not recognised/);
});
