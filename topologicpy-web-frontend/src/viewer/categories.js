/**
 * IFC category extraction, straight from the fragments model.
 *
 * Classic called `ifcLoader.readIfcFile(bytes)` a second time after the model
 * was already on screen, purely to enumerate IFCSLAB/IFCSTAIR/IFCDOOR/IFCWALL
 * express IDs - a second full parse of the same file, every session.
 *
 * `FragmentsModel.getItemsOfCategories()` answers the same question from the
 * fragments already in memory, so the second parse is gone entirely.
 */

import { IGNITION_CLASSES } from "../core/ignitionClasses.js";

export const CATEGORY_PATTERNS = {
  floors: /^IFC(SLAB|SLABSTANDARDCASE|SLABELEMENTEDCASE|PLATE|PLATESTANDARDCASE)$/i,
  // Floors only when typed FLOORING; ceilings are coverings too (Office A's
  // were the only "floors" at 2.55 m above each storey). Filtered on extraction.
  coverings: /^IFCCOVERING$/i,
  stairs: /^IFC(STAIR|STAIRFLIGHT|RAMP|RAMPFLIGHT)$/i,
  doors: /^IFC(DOOR|DOORSTANDARDCASE)$/i,
  walls: /^IFC(WALL|WALLSTANDARDCASE|WALLELEMENTEDCASE)$/i,
  // Room volumes: their bottoms are the floor inside the walls.
  spaces: /^IFCSPACE$/i,
  // Solid at walking height besides walls, cut with them (src/core/lattice.js).
  // Plates appear here and in floors: horizontal plates are floor, vertical
  // ones (curtain-wall glass) are obstacles, and each use ignores the other.
  obstacles: /^IFC(WINDOW|WINDOWSTANDARDCASE|RAILING|COLUMN|COLUMNSTANDARDCASE|CURTAINWALL|MEMBER|MEMBERSTANDARDCASE|PLATE|PLATESTANDARDCASE)$/i,
  // Also in obstacles. Part of a stair in many files, and never walked on.
  railings: /^IFCRAILING$/i,
  storeys: /^IFCBUILDINGSTOREY$/i,
  // Lifts and escalators, and generic objects that may be one by name
  // (src/core/cores.js): "Aufzug-Kabine", "M_Electric Lift-4 person".
  transport: /^IFCTRANSPORTELEMENT$/i,
  proxies: /^IFCBUILDINGELEMENTPROXY$/i,
  // What a fire most often starts at: every occurrence class the ignition
  // catalogue names (src/core/ignitionClasses.js, generated with it).
  ignition: new RegExp(`^(${IGNITION_CLASSES.filter((c) => c !== "IFCBUILDINGELEMENTPROXY" && c !== "IFCDOOR").join("|")})$`, "i"),
  // Roofs modelled as IfcRoof with their own geometry: the top storey's ceiling.
  roofElements: /^IFCROOF$/i,
  // Windows (also in obstacles): left out of the fire grid when the run opens them.
  windows: /^IFC(WINDOW|WINDOWSTANDARDCASE)$/i,
  // Glass plates of curtain walls (also in obstacles and floors): airtight on the fire grid.
  plates: /^IFCPLATE$/i,
  // Air terminals: where the ventilation's ducts meet the rooms (the fire
  // solver's ducts, flamescapes.js). IFC2x3 writes them as flow terminals,
  // told apart by name (AIR_TERMINAL_NAME).
  airTerminals: /^IFCAIRTERMINAL$/i,
  flowTerminals: /^IFCFLOWTERMINAL$/i,
  // What hangs below a ceiling, for the sprinklers' obstruction rules
  // (core/sprinklers.js) and, when asked, the fire grid: beams, and in an
  // MEP model ducts and cable trays (IFC2x3 writes them as flow segments
  // and fittings, told apart by name in ViewerManager.overheadMeshes).
  beams: /^IFC(BEAM|BEAMSTANDARDCASE)$/i,
  ducts: /^IFC(DUCTSEGMENT|DUCTFITTING)$/i,
  cableCarriers: /^IFC(CABLECARRIERSEGMENT|CABLECARRIERFITTING)$/i,
  flowSegments: /^IFC(FLOWSEGMENT|FLOWFITTING)$/i,
  // IFC4's class for extinguishers, hose reels and sprinkler heads (core/extinguishers.js tells them by name).
  suppression: /^IFCFIRESUPPRESSIONTERMINAL$/i,
};

/** An IFC2x3 flow terminal named as an air terminal (Revit and ArchiCAD family names). */
export const AIR_TERMINAL_NAME = /air ?terminal|diffuser|grille|supply ?air|return ?air|exhaust|extract|register|louvre|louver|zuluft|abluft|luftauslass|ventil/i;

/**
 * Resolve the local ids for every category we care about, in one round trip
 * to the fragments worker.
 */
export async function collectCategoryIds(model) {
  if (!model?.getItemsOfCategories) {
    throw new Error("This fragments model does not expose category queries.");
  }

  const keys = Object.keys(CATEGORY_PATTERNS);
  const found = await model.getItemsOfCategories(keys.map((k) => CATEGORY_PATTERNS[k]));

  const result = {};
  for (const key of keys) result[key] = [];

  // The result is keyed by the concrete IFC category name, so map each one
  // back to every bucket whose pattern matches it (IfcPlate is in two).
  for (const [category, ids] of Object.entries(found || {})) {
    for (const key of keys) {
      if (CATEGORY_PATTERNS[key].test(category)) result[key].push(...(ids || []));
    }
  }

  for (const key of keys) {
    result[key] = Array.from(new Set(result[key]));
  }
  return result;
}

/**
 * Pull raw triangle data for a set of local ids and flatten it into plain
 * transferable buffers the sampling worker can consume.
 *
 * The per-mesh transform is baked in here because it is cheap in bulk and
 * means the worker never needs a matrix library.
 */
export async function extractMeshes(model, localIds, worldMatrix = null) {
  if (!localIds?.length || !model?.getItemsGeometry) return [];

  const geometrySets = await model.getItemsGeometry(localIds);
  const meshes = [];

  for (let index = 0; index < (geometrySets || []).length; index += 1) {
    const set = geometrySets[index] || [];
    // One IFC item can be several meshes (a door is a frame plus panels).
    // Carrying the item id lets consumers aggregate per element rather than
    // per mesh - otherwise one door yields several navigation waypoints.
    // Each mesh says its own item: ids with no geometry are left out of the
    // answer, so it can be shorter than the list asked for.
    const itemId = set[0]?.localId ?? localIds[index];
    for (const mesh of set) {
      if (!mesh?.positions?.length || !mesh?.indices?.length) continue;

      const source = mesh.positions;
      const positions = new Float32Array(source.length);
      const m = mesh.transform?.elements || null;

      if (m) {
        for (let i = 0; i < source.length; i += 3) {
          const x = source[i];
          const y = source[i + 1];
          const z = source[i + 2];
          positions[i] = m[0] * x + m[4] * y + m[8] * z + m[12];
          positions[i + 1] = m[1] * x + m[5] * y + m[9] * z + m[13];
          positions[i + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];
        }
      } else {
        positions.set(source);
      }

      if (worldMatrix) {
        const w = worldMatrix.elements;
        for (let i = 0; i < positions.length; i += 3) {
          const x = positions[i];
          const y = positions[i + 1];
          const z = positions[i + 2];
          positions[i] = w[0] * x + w[4] * y + w[8] * z + w[12];
          positions[i + 1] = w[1] * x + w[5] * y + w[9] * z + w[13];
          positions[i + 2] = w[2] * x + w[6] * y + w[10] * z + w[14];
        }
      }

      meshes.push({
        itemId,
        positions,
        indices:
          mesh.indices instanceof Uint32Array
            ? mesh.indices
            : new Uint32Array(mesh.indices),
      });
    }
  }

  return meshes;
}

/** An item's PredefinedType: its own, or its type's (`typed`, semantics.predefined) where it states none. */
const predefinedOf = (own, typed, id) => (own && !/^NOTDEFINED$/i.test(String(own)) ? own : typed?.[id] ?? own ?? "");

/** The ids among `localIds` whose IFC PredefinedType is `wanted`. */
export async function withPredefinedType(model, localIds, wanted, typed = null) {
  if (!localIds?.length || !model?.getItemsData) return [];
  const data = await model.getItemsData(localIds, {
    attributesDefault: false,
    attributes: ["PredefinedType"],
  });
  return localIds.filter((_, i) => {
    const attr = data?.[i]?.PredefinedType;
    const value = attr && typeof attr === "object" && "value" in attr ? attr.value : attr;
    return String(predefinedOf(value, typed, localIds[i])).toUpperCase() === wanted;
  });
}

/**
 * The parts aggregated into each item (IfcRelAggregates), two levels down:
 * IfcStair, its IfcStairFlights, and their parts. S_Office's stairs have no
 * geometry of their own; their flights and landings are proxies aggregated
 * into them. Returns Map id -> part ids.
 */
export async function aggregatedParts(model, localIds) {
  const parts = new Map();
  if (!localIds?.length || !model?.getItemsChildren) return parts;
  await Promise.all(
    localIds.map(async (id) => {
      const children = (await model.getItemsChildren([id]).catch(() => [])) || [];
      const grandchildren = children.length ? (await model.getItemsChildren(children).catch(() => [])) || [] : [];
      const all = [...new Set([...children, ...grandchildren])].filter((c) => c !== id);
      if (all.length) parts.set(id, all);
    }),
  );
  return parts;
}

/**
 * Element records for core detection (src/core/cores.js): {itemId, type,
 * name, predefined}, the name joining Name, LongName and ObjectType.
 * getItemsData with no ids answers with every item, so none are asked for.
 */
export async function elementRecords(model, localIds, typed = null) {
  if (!localIds?.length || !model?.getItemsData) return [];
  const data = await model.getItemsData(localIds, {
    attributesDefault: false,
    attributes: ["Name", "LongName", "ObjectType", "PredefinedType", "OperationType"],
  });
  const value = (attr) => (attr && typeof attr === "object" && "value" in attr ? attr.value : attr);
  return localIds.map((itemId, i) => {
    const d = data?.[i] || {};
    return {
      itemId,
      type: value(d._category) || "",
      name: [value(d.Name), value(d.LongName), value(d.ObjectType)].filter(Boolean).join(" "),
      predefined: predefinedOf(value(d.PredefinedType) || value(d.OperationType), typed, itemId),
    };
  });
}

/** Buffers to hand to `postMessage` as transferables. */
export function transferablesOf(groups) {
  const list = [];
  for (const meshes of groups) {
    for (const mesh of meshes) {
      list.push(mesh.positions.buffer, mesh.indices.buffer);
    }
  }
  return list;
}
