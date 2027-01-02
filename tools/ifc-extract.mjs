/**
 * IFC geometry for the Node tools, grouped as the site groups it
 * (src/viewer/categories.js), from web-ifc's Node build.
 */
import { coreItems } from "../topologicpy-web-frontend/src/core/cores.js";
import { ifcSemantics, predefinedByType } from "../topologicpy-web-frontend/src/core/ifcSemantics.js";
import { nameSchema, wholeFile } from "../topologicpy-web-frontend/src/core/stepFile.js";
import { fillStars } from "../topologicpy-web-frontend/src/core/stepStars.js";
import { classifyWalkableElement } from "../topologicpy-web-frontend/src/core/walkableFilter.js";
import { CATEGORY_PATTERNS } from "../topologicpy-web-frontend/src/viewer/categories.js";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const WebIFC = require(path.join(HERE, "../topologicpy-web-frontend/node_modules/web-ifc/web-ifc-api-node.js"));

// Coverings are floors only when typed FLOORING: Office A's ceilings, typed
// CEILING, were otherwise the only "floors" at 2.55 m above each storey.
const GROUPS = {
  floors: ["IFCSLAB", "IFCPLATE", "IFCCOVERING"],
  stairs: ["IFCSTAIR", "IFCSTAIRFLIGHT", "IFCRAMP", "IFCRAMPFLIGHT"],
  doors: ["IFCDOOR"],
  walls: ["IFCWALL", "IFCWALLSTANDARDCASE"],
  spaces: ["IFCSPACE"],
  // Solid at walking height besides walls: cut with them (see lattice.js).
  obstacles: ["IFCWINDOW", "IFCRAILING", "IFCCOLUMN", "IFCCURTAINWALL", "IFCMEMBER", "IFCPLATE"],
};
// And every other class the page puts in the group (IfcSlabStandardCase,
// IfcWallElementedCase, ...): the tools saw no floor in a file of those.
for (const [group, names] of Object.entries(GROUPS)) {
  names.push(...Object.keys(WebIFC).filter((k) => typeof WebIFC[k] === "number" && CATEGORY_PATTERNS[group].test(k) && !names.includes(k)));
}

/**
 * Exit flags per door, from Pset_DoorCommon (IsExternal, FireExit), on the
 * door or its type. Exporters fill these inconsistently, so both are read and
 * a missing value stays undefined. Pset_DoorCommon is PSET_TYPEDRIVENOVERRIDE:
 * a value on the door itself overrides its type's (FM_ARC types 8 doors FALSE
 * and sets them TRUE on the door), so the type is read only for what the door
 * leaves unset. The browser reads the same rule (src/core/ifcSemantics.js).
 */
async function doorFlags(api, model) {
  const flags = new Map();
  const yes = (v) => v === true || v === "T" || v === ".T." || v === "TRUE" || v === 1;
  const read = (sets, entry) => {
    const own = {};
    for (const set of sets || []) {
      for (const prop of set?.HasProperties || []) {
        const name = prop?.Name?.value;
        const value = prop?.NominalValue?.value;
        // An unset value ($) says nothing: it must not hide the type's.
        if (value === undefined || value === null) continue;
        // Pset_DoorCommon's IsExternal and FireExit, and Revit's own IsFireExit.
        if (name === "IsExternal" && /DoorCommon/i.test(set.Name?.value || "")) own.IsExternal = (own.IsExternal ?? false) || yes(value);
        if (name === "FireExit" || name === "IsFireExit") own.FireExit = (own.FireExit ?? false) || yes(value);
      }
    }
    for (const key of ["IsExternal", "FireExit"]) if (entry[key] === undefined && own[key] !== undefined) entry[key] = own[key];
  };
  const ids = api.GetLineIDsWithType(model, WebIFC.IFCDOOR);
  for (let i = 0; i < ids.size(); i += 1) {
    const id = ids.get(i);
    const entry = {};
    try {
      // Instance sets. (Passing includeTypeProperties here makes web-ifc
      // 0.0.77 return the type objects instead, so types are read apart.)
      read(await api.properties.getPropertySets(model, id, true), entry);
      for (const type of (await api.properties.getTypeProperties(model, id, true)) || []) read(type?.HasPropertySets, entry);
    } catch {
      // A malformed property set leaves the door unflagged.
    }
    flags.set(id, entry);
  }
  return flags;
}

const value = (attr) => (attr && typeof attr === "object" && "value" in attr ? attr.value : attr);

/** Ids of every line of the given types. */
function idsOf(api, model, names) {
  const out = [];
  for (const name of names) {
    if (typeof WebIFC[name] !== "number") continue;
    const v = api.GetLineIDsWithType(model, WebIFC[name], true);
    for (let i = 0; i < v.size(); i += 1) out.push(v.get(i));
  }
  return out;
}

/** Map id -> ids aggregated into it (IfcRelAggregates), two levels down, as the site reads them. */
function aggregatedParts(api, model, ids) {
  const children = new Map();
  for (const r of idsOf(api, model, ["IFCRELAGGREGATES"])) {
    const line = api.GetLine(model, r);
    // Several relations may name one element (a stair's flight in one, its railings in others).
    const of = value(line.RelatingObject);
    children.set(of, [...(children.get(of) || []), ...(line.RelatedObjects || []).map(value)]);
  }
  const parts = new Map();
  for (const id of ids) {
    const first = children.get(id) || [];
    const all = [...new Set([...first, ...first.flatMap((c) => children.get(c) || [])])].filter((c) => c !== id);
    if (all.length) parts.set(id, all);
  }
  return parts;
}

/** IFC classes that are furniture by type (identify.js CLASS_LABELS). */
const FURNITURE_CLASSES = ["IFCFURNITURE", "IFCFURNISHINGELEMENT", "IFCSYSTEMFURNITUREELEMENT"];

/**
 * An element's material for the materials study (tools/studies): what its
 * IfcRelAssociatesMaterial names, or its type's when it has none of its own.
 * Returns Map(element id -> {kind, name, layers: [{name, thickness (m)}] | null,
 * materials: [names], from: "element" | "type"}). A layer set (or its usage)
 * lists its layers in the file's order; a constituent set, a profile set and
 * a list give their materials' names, and no thicknesses. Lengths are in the
 * file's units, scaled to metres by `scale`.
 */
function materialsOf(api, model, scale = 1) {
  const typeName = (id) => String(api.GetNameFromTypeCode(api.GetLineType(model, id)) || "").toUpperCase();
  const nameOf = (id) => {
    if (!id) return null;
    const line = api.GetLine(model, id);
    return value(line?.Name) ?? null;
  };
  const describe = (id, depth = 0) => {
    if (!id || depth > 3) return null;
    const type = typeName(id);
    const line = api.GetLine(model, id);
    if (type === "IFCMATERIAL") return { kind: "material", name: value(line.Name) ?? null, layers: null, materials: [value(line.Name) ?? null] };
    if (type === "IFCMATERIALLAYERSETUSAGE") return describe(value(line.ForLayerSet), depth + 1);
    if (type === "IFCMATERIALLAYERSET") {
      const layers = (line.MaterialLayers || []).map((ref) => {
        const layer = api.GetLine(model, value(ref));
        return { name: nameOf(value(layer.Material)) ?? value(layer.Name) ?? null, thickness: Number(value(layer.LayerThickness)) * scale };
      });
      return { kind: "layerSet", name: value(line.LayerSetName) ?? null, layers, materials: layers.map((l) => l.name) };
    }
    if (type === "IFCMATERIALLIST") {
      const materials = (line.Materials || []).map((ref) => nameOf(value(ref)));
      return { kind: "list", name: materials.filter(Boolean).join(", ") || null, layers: null, materials };
    }
    if (type === "IFCMATERIALCONSTITUENTSET") {
      const materials = (line.MaterialConstituents || []).map((ref) => nameOf(value(api.GetLine(model, value(ref))?.Material)));
      return { kind: "constituents", name: value(line.Name) ?? null, layers: null, materials };
    }
    if (type === "IFCMATERIALPROFILESETUSAGE") return describe(value(line.ForProfileSet), depth + 1);
    if (type === "IFCMATERIALPROFILESET") {
      const materials = (line.MaterialProfiles || []).map((ref) => nameOf(value(api.GetLine(model, value(ref))?.Material)));
      return { kind: "profiles", name: value(line.Name) ?? null, layers: null, materials };
    }
    return null;
  };
  const own = new Map();
  for (const r of idsOf(api, model, ["IFCRELASSOCIATESMATERIAL"])) {
    const rel = api.GetLine(model, r);
    let material = null;
    try {
      material = describe(value(rel.RelatingMaterial));
    } catch {
      // An unreadable material leaves its elements without one.
    }
    if (!material) continue;
    for (const obj of rel.RelatedObjects || []) own.set(value(obj), material);
  }
  const out = new Map();
  for (const [id, m] of own) out.set(id, { ...m, from: "element" });
  // An element without its own material takes its type's.
  for (const r of idsOf(api, model, ["IFCRELDEFINESBYTYPE"])) {
    const rel = api.GetLine(model, r);
    const m = own.get(value(rel.RelatingType));
    if (!m) continue;
    for (const obj of rel.RelatedObjects || []) if (!out.has(value(obj))) out.set(value(obj), { ...m, from: "type" });
  }
  return out;
}

/** The file's length unit in metres (IfcSIUnit LENGTHUNIT with its prefix; 1 when none is stated). */
function lengthScale(api, model) {
  const prefixes = { MILLI: 1e-3, CENTI: 1e-2, DECI: 1e-1, KILO: 1e3 };
  for (const id of idsOf(api, model, ["IFCSIUNIT"])) {
    const line = api.GetLine(model, id);
    if (value(line.UnitType) !== "LENGTHUNIT") continue;
    return prefixes[value(line.Prefix)] ?? 1;
  }
  return 1;
}

/**
 * extract(ifcPath, options). Options:
 *   withDoorFlags  exit flags per door and the site's semantics (spaces, doors);
 *   withMaterials  (tools/studies, 2026-11-15) out.materials, Map(element id ->
 *                  material, materialsOf), and each element's class and names
 *                  in out.elements, Map(id -> {type, name, objectType, predefined});
 *   withFurniture  (tools/studies, 2026-11-15) out.furniture: the meshes of
 *                  IfcFurniture, IfcFurnishingElement, IfcSystemFurnitureElement
 *                  and of the proxies `isFurniture` (a record {type, name,
 *                  objectType, predefined} -> boolean) accepts, each with its
 *                  itemId, type, name, objectType and predefined.
 * Without the last two the output is as before, field for field.
 */
export async function extract(ifcPath, { withDoorFlags = false, withMaterials = false, withFurniture = false, isFurniture = null } = {}) {
  const api = new WebIFC.IfcAPI();
  api.SetWasmPath(path.join(HERE, "../topologicpy-web-frontend/node_modules/web-ifc/"), true);
  await api.Init();
  const bytes = new Uint8Array(readFileSync(ifcPath));
  wholeFile(bytes, path.basename(ifcPath));
  fillStars(bytes);
  nameSchema(bytes);
  const model = api.OpenModel(bytes, { COORDINATE_TO_ORIGIN: true });
  const typed = predefinedByType(api, model, WebIFC);
  const out = {};

  // Parts aggregated into stairs and ramps are stair geometry, unless they
  // belong to another group (as the site does, ViewerManager.js).
  const stairIds = idsOf(api, model, GROUPS.stairs);
  const partsOf = aggregatedParts(api, model, stairIds);
  const own = new Set(idsOf(api, model, [...GROUPS.floors, ...GROUPS.walls, ...GROUPS.doors, ...GROUPS.stairs]));
  const rails = new Set(idsOf(api, model, ["IFCRAILING"]));
  const stairPartIds = [...new Set([...partsOf.values()].flat())].filter((id) => !own.has(id) && !rails.has(id));

  // Vertical cores (src/core/cores.js): stairs, lifts and escalators by type,
  // rooms and proxies by name.
  const records = [];
  for (const name of ["IFCSTAIR", "IFCSTAIRFLIGHT", "IFCSPACE", "IFCTRANSPORTELEMENT", "IFCBUILDINGELEMENTPROXY"]) {
    for (const id of idsOf(api, model, [name])) {
      const line = api.GetLine(model, id);
      records.push({
        itemId: id,
        type: name,
        name: [value(line.Name), value(line.LongName), value(line.ObjectType)].filter(Boolean).join(" "),
        predefined: typed[id] || value(line.PredefinedType) || value(line.OperationType) || "",
        parts: partsOf.get(id) || [],
      });
    }
  }
  out.cores = coreItems(records);
  const extracted = new Set([...stairIds, ...stairPartIds, ...idsOf(api, model, GROUPS.spaces)]);
  const coreMeshIds = out.cores.map((core) => core.itemId).filter((id) => !extracted.has(id));

  const meshesOf = (mesh, meshes, extra = null) => {
    const placed = mesh.geometries;
    for (let g = 0; g < placed.size(); g += 1) {
      const pg = placed.get(g);
      const geom = api.GetGeometry(model, pg.geometryExpressID);
      const verts = api.GetVertexArray(geom.GetVertexData(), geom.GetVertexDataSize());
      const index = api.GetIndexArray(geom.GetIndexData(), geom.GetIndexDataSize());
      const m = pg.flatTransformation;
      const n = verts.length / 6;
      const positions = new Float32Array(n * 3);
      for (let v = 0; v < n; v += 1) {
        const x = verts[v * 6], y = verts[v * 6 + 1], z = verts[v * 6 + 2];
        positions[v * 3] = m[0] * x + m[4] * y + m[8] * z + m[12];
        positions[v * 3 + 1] = m[1] * x + m[5] * y + m[9] * z + m[13];
        positions[v * 3 + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];
      }
      const type = api.GetNameFromTypeCode(api.GetLineType(model, mesh.expressID));
      meshes.push({ positions, indices: Uint32Array.from(index), itemId: mesh.expressID, type, ...(extra || {}) });
      geom.delete?.();
    }
  };

  const predefinedOf = (id) => typed[id] ?? value(api.GetLine(model, id)?.PredefinedType) ?? "";
  const classifyId = (id) => {
    const line = api.GetLine(model, id);
    const type = api.GetNameFromTypeCode(api.GetLineType(model, id));
    return classifyWalkableElement({
      type,
      predefinedType: predefinedOf(id),
      name: value(line?.Name) ?? "",
      objectType: value(line?.ObjectType) ?? "",
    });
  };
  const roofNamedIds = new Set();

  for (const [group, names] of Object.entries(GROUPS)) {
    const types = names.map((n) => WebIFC[n]).filter((t) => typeof t === "number");
    const meshes = [];
    api.StreamAllMeshesWithTypes(model, types, (mesh) => {
      if (group === "floors") {
        const cls = classifyId(mesh.expressID);
        if (!cls.walkable) {
          if (cls.bucket === "roof") {
            roofNamedIds.add(mesh.expressID);
            meshesOf(mesh, (out.roofs ||= []), { trueRoof: cls.trueRoof });
          } else if (cls.bucket === "ceiling") {
            meshesOf(mesh, (out.ceilings ||= []));
          }
          return;
        }
        // The lattice classes a mesh again by its type: a covering is floor by its PredefinedType alone.
        const covering = api.GetLineType(model, mesh.expressID) === WebIFC.IFCCOVERING;
        meshesOf(mesh, meshes, { ...(cls.landing ? { landing: true } : {}), ...(covering ? { predefinedType: predefinedOf(mesh.expressID) } : {}) });
        return;
      }
      meshesOf(mesh, meshes);
    });
    if (group === "stairs" && stairPartIds.length) api.StreamMeshes(model, stairPartIds, (mesh) => meshesOf(mesh, meshes));
    out[group] = meshes;
  }
  // Layered elements, as the site reads them (ViewerManager.extractEgressGeometry):
  // walls and roofs (slabs typed ROOF, roof-named slabs and IfcRoof elements)
  // take their IfcRelAggregates parts; a slab takes its parts only when it has
  // no geometry of its own.
  const skipParts = new Set([...own, ...idsOf(api, model, [...GROUPS.obstacles, ...GROUPS.spaces])]);
  const layersOf = (parents) => [...new Set([...aggregatedParts(api, model, parents).values()].flat())].filter((id) => !skipParts.has(id));
  const roofSlabs = idsOf(api, model, ["IFCSLAB"]).filter((id) => !classifyId(id).walkable);
  const trueRoofSlabs = roofSlabs.filter((id) => classifyId(id).trueRoof);
  const roofElements = idsOf(api, model, ["IFCROOF"]);
  const wallParts = layersOf(idsOf(api, model, GROUPS.walls));
  if (wallParts.length) api.StreamMeshes(model, wallParts, (mesh) => meshesOf(mesh, out.walls));
  const roofParts = layersOf([...roofSlabs, ...roofElements]);
  const trueRoofParts = new Set(layersOf([...trueRoofSlabs, ...roofElements]));
  const roofOwn = roofElements.filter((id) => !skipParts.has(id));
  const trueRoofSet = new Set([...roofOwn, ...trueRoofParts]);
  if (roofOwn.length || roofParts.length) {
    api.StreamMeshes(model, [...roofOwn, ...roofParts], (mesh) =>
      meshesOf(mesh, (out.roofs ||= []), { trueRoof: trueRoofSet.has(mesh.expressID) }),
    );
  }
  const slabsWithMeshes = new Set((out.floors || []).map((m) => m.itemId));
  const bareSlabs = idsOf(api, model, ["IFCSLAB"]).filter((id) => !slabsWithMeshes.has(id) && !roofSlabs.includes(id) && !roofNamedIds.has(id));
  const floorParts = layersOf(bareSlabs);
  if (floorParts.length) api.StreamMeshes(model, floorParts, (mesh) => meshesOf(mesh, out.floors));
  out.roofHeadroom = (out.roofs || []).filter((m) => m.trueRoof !== false);
  const coordMat = api.GetCoordinationMatrix(model);
  out.coordShiftY = Array.isArray(coordMat) && Number.isFinite(coordMat[13]) ? coordMat[13] : 0;
  out.layers = { wallParts: wallParts.length, roofParts: roofParts.length, roofElements: roofOwn.length, floorParts: floorParts.length };
  out.coreMeshes = [];
  if (coreMeshIds.length) api.StreamMeshes(model, coreMeshIds, (mesh) => meshesOf(mesh, out.coreMeshes));
  if (withDoorFlags) {
    out.doorFlags = await doorFlags(api, model);
    // Exit doors as the site reads them, space boundaries included.
    out.semantics = ifcSemantics(api, model, WebIFC);
  }
  // The materials study's extras (tools/studies): only when asked.
  if (withMaterials || withFurniture) {
    const recordOf = (id) => {
      const line = api.GetLine(model, id);
      return { type: api.GetNameFromTypeCode(api.GetLineType(model, id)), name: value(line?.Name) ?? "", objectType: value(line?.ObjectType) ?? "", predefined: value(line?.PredefinedType) ?? "" };
    };
    if (withMaterials) {
      out.materials = materialsOf(api, model, lengthScale(api, model));
      out.elements = new Map();
      for (const list of Object.values(out)) {
        if (!Array.isArray(list)) continue;
        for (const m of list) if (m?.itemId != null && !out.elements.has(m.itemId)) out.elements.set(m.itemId, recordOf(m.itemId));
      }
    }
    if (withFurniture) {
      const typed = idsOf(api, model, FURNITURE_CLASSES);
      const proxies = isFurniture ? idsOf(api, model, ["IFCBUILDINGELEMENTPROXY"]).filter((id) => isFurniture(recordOf(id))) : [];
      const ids = [...new Set([...typed, ...proxies])];
      out.furniture = [];
      if (ids.length) {
        api.StreamMeshes(model, ids, (mesh) => meshesOf(mesh, out.furniture));
        for (const m of out.furniture) Object.assign(m, recordOf(m.itemId));
        if (out.elements) for (const id of ids) if (!out.elements.has(id)) out.elements.set(id, recordOf(id));
      }
    }
  }
  api.CloseModel(model);
  return out;
}

