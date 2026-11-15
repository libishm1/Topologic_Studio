/**
 * Furniture as contents for the materials study (fire-calibration-plan-2026-11-11.md,
 * 16.9, feature (b)): the elements identify.js labels furniture (IfcFurniture,
 * IfcFurnishingElement, IfcSystemFurnitureElement, and proxies named as
 * furniture) become contents cells over their voxels (flamescapesRun.js
 * furnitureContents), each at the fuel load of its class.
 *
 * A load is a mass of the contents fuel (fireClasses.js class A, 18 MJ/kg),
 * so an item's fire load is its mass times that heat of combustion: EN
 * 1991-1-2's fire load, M times H_u, with the published item's mass. The
 * NBS tests below measured effective heats of combustion of 18.1 (F21) and
 * 18.9 MJ/kg (F32) for their upholstered items (NBSIR 82-2604, Table 2A).
 */
import { identify } from "../../../topologicpy-web-frontend/src/core/identify.js";

/**
 * Loads per class: `mass` (kg) an item, or `perArea` (kg per m^2 of the
 * item's plan box) where no item test was found. Sources, read 2026-11-15:
 *
 *   sofa       51.5 kg: NBSIR 82-2604 (Babrauskas, Lawson, Walton and Twilley
 *              1982, Upholstered furniture heat release rates measured with a
 *              furniture calorimeter), Table 1, F32: a sofa, wood frame,
 *              California foam, polyolefin fabric (peak 3120 kW, 714 MJ, Table 2A).
 *   armchair   28.3 kg: the same, Table 1, F21: an easy chair, wood frame,
 *              California foam, polyolefin fabric (peak 1970 kW, 440 MJ, test T19).
 *   chair      11.2 kg: NBSIR 83-2787 (Lawson, Walton and Twilley 1984, Fire
 *              performance of furnishings as measured in the NBS furniture
 *              calorimeter, Part 1), Table 5, test 56: a chair, wood frame,
 *              latex foam cushion (11.20 kg).
 *   bed        104.6 kg: Regan (2021), Heat release rate characterization of
 *              NFPA 1403 compliant training fuels, Fire Technology,
 *              doi:10.1007/s10694-021-01092-3, Table 3: bed sets B-1 and B-2
 *              (metal stand, box spring, mattress, foam pad, comforter,
 *              pillows), 104.1 and 105.1 kg, their mean.
 *   wardrobe   68.4 kg: NBSIR 83-2787, Table 7, plywood wardrobe (12.7 mm),
 *              tests 39 and 40, 68.50 and 68.32 kg, their mean.
 *   bookcase   30.4 kg: NBSIR 83-2787, Table 7, plywood bookcase (12.7 mm),
 *              test 62, 30.39 kg.
 *   table      10.5 kg/m^2 of plan: no furniture calorimeter test of a table was
 *              found. An assumption, stated as one: a 25 mm solid softwood top
 *              at 420 kg/m^3 (EN 338:2016 C24 mean density) over the table's
 *              plan, legs and rails left out.
 *   other      as table (an assumption).
 */
export const FURNITURE_LOADS = Object.freeze({
  sofa: Object.freeze({ mass: 51.5, source: "NBSIR 82-2604 Table 1, F32" }),
  armchair: Object.freeze({ mass: 28.3, source: "NBSIR 82-2604 Table 1, F21" }),
  chair: Object.freeze({ mass: 11.2, source: "NBSIR 83-2787 Table 5, test 56" }),
  bed: Object.freeze({ mass: 104.6, source: "Regan 2021 Table 3, B-1 and B-2 mean" }),
  wardrobe: Object.freeze({ mass: 68.4, source: "NBSIR 83-2787 Table 7, tests 39 and 40 mean" }),
  bookcase: Object.freeze({ mass: 30.4, source: "NBSIR 83-2787 Table 7, test 62" }),
  table: Object.freeze({ perArea: 10.5, source: "assumed: 25 mm softwood top at 420 kg/m3 (EN 338 C24) over the plan" }),
  other: Object.freeze({ perArea: 10.5, source: "assumed, as table" }),
});

/** Classes by name, first match wins (sofa before chair: "sofa chair" is a sofa). */
const CLASS_RULES = [
  ["sofa", /(?:^|[^a-z])(sofas?|couch|settee|love ?seat|chaise|divan)(?![a-z])|kanapee|sessel ?bank/i],
  ["armchair", /(?:^|[^a-z])(arm ?chairs?|easy ?chairs?|lounge ?chairs?|recliners?|club ?chairs?|fauteuil)(?![a-z])|sessel|lenestol/i],
  ["bed", /(?:^|[^a-z])(beds?|bunk|crib|cot|mattress)(?![a-z])|bett(?![a-z])|seng(?![a-z])/i],
  ["wardrobe", /(?:^|[^a-z])(wardrobes?|closets?|cabinets?|cupboards?|lockers?|armoire|dresser|sideboard|credenza|chest)(?![a-z])|schrank|skap|kast(?![a-z])/i],
  ["bookcase", /(?:^|[^a-z])(bookcases?|book ?shel(?:f|ves)|shel(?:f|ves|ving)|racks?|étagère)(?![a-z])|regal|hylle|reol/i],
  ["table", /(?:^|[^a-z])(tables?|desks?|workstations?|counters?|worktops?|benches?|tafel|bureau|mesa|tavolo)(?![a-z])|tisch|bord(?![a-z])/i],
  ["chair", /(?:^|[^a-z])(chairs?|stools?|seats?|seating|stoel|silla|sedia)(?![a-z])|stuhl|stol(?![a-z])/i],
];

const PREDEFINED = { SOFA: "sofa", CHAIR: "chair", BED: "bed", TABLE: "table", DESK: "table", FILECABINET: "wardrobe", TECHNICALCABINET: "wardrobe", SHELF: "bookcase" };

/** The load class of a furniture record {name, objectType, predefined}: by name, then PredefinedType, else "other". */
export function furnitureClass(record) {
  const text = [record.name, record.objectType].filter(Boolean).join(" ");
  for (const [cls, re] of CLASS_RULES) if (re.test(text)) return cls;
  return PREDEFINED[String(record.predefined || "").toUpperCase()] || "other";
}

/** Whether identify.js labels an element (a proxy, typically) furniture. */
export function isFurniture(record) {
  return identify({ type: record.type, name: record.name, objectType: record.objectType, predefined: record.predefined }).label === "furniture";
}

/** The plan area (m^2) of meshes' box, the up axis second (the viewer frame). */
function planArea(meshes) {
  const lo = [Infinity, Infinity], hi = [-Infinity, -Infinity];
  for (const m of meshes) {
    const p = m.positions;
    for (let v = 0; v + 2 < p.length; v += 3) {
      lo[0] = Math.min(lo[0], p[v]);
      hi[0] = Math.max(hi[0], p[v]);
      lo[1] = Math.min(lo[1], p[v + 2]);
      hi[1] = Math.max(hi[1], p[v + 2]);
    }
  }
  return hi[0] > lo[0] && hi[1] > lo[1] ? (hi[0] - lo[0]) * (hi[1] - lo[1]) : 0;
}

/**
 * The furniture items of a model as buildScene's contents items: its
 * furniture meshes (ifc-extract.mjs out.furniture) grouped by element, each
 * with its class and mass (kg). `loads` overrides FURNITURE_LOADS by class
 * ({sofa: {mass: 40}}); `scale` multiplies every mass (a study's fire load
 * factor, 1 by default).
 */
export function furnitureItems(meshes, { loads = {}, scale = 1 } = {}) {
  const byItem = new Map();
  for (const m of meshes || []) {
    const id = m.itemId ?? `mesh:${byItem.size}`;
    if (!byItem.has(id)) byItem.set(id, { id, record: m, meshes: [] });
    byItem.get(id).meshes.push(m);
  }
  const table = { ...FURNITURE_LOADS, ...loads };
  return [...byItem.values()].map(({ id, record, meshes: list }) => {
    const cls = furnitureClass(record);
    const load = table[cls] || table.other;
    const area = planArea(list);
    const mass = (load.mass ?? (load.perArea || 0) * area) * scale;
    return { id, name: record.name || "", type: record.type || "", class: cls, mass, area: +area.toFixed(3), source: load.source || null, meshes: list };
  });
}
