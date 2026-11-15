/**
 * Lining materials for the materials study (fire-calibration-plan-2026-11-11.md,
 * 16.9, "What follows for the results paper", feature (a)): an IFC element's
 * material (IfcMaterial, or an IfcMaterialLayerSet's layers by name) mapped to
 * an inert material of the solver (flamescapes.js createSolver's `inert` list:
 * rho kg/m^3, c J/(kg K), k W/(m K), eps, and `layers` from the exposed face).
 *
 * Thermal only. A timber lining here stores and conducts heat; it never
 * pyrolyses, ignites or adds fuel (that is plan item 13, drafted apart).
 *
 * The solver holds MATERIALS (5) volume-fraction slots a cell, so a run maps
 * its elements to at most five distinct materials (resolveLinings). With no
 * linings asked, nothing here runs and every element is the solver's stone.
 *
 * Properties at ambient temperature, the harness's rule (lib/fds.mjs
 * surfaceMaterial takes the first point of any ramp). A layered element is
 * passed as the harness passes a test's wall (validation-suite.mjs, the
 * `inert` slots): the exposed layer's k and eps, c the areal heat capacity
 * over the areal mass, and its layers (thickness, rho, c, k), first layer
 * first. One difference, stated: the harness's rho is the areal mass over a
 * cell (its FDS walls fill whole cells), while the app's voxeliser keeps an
 * element's own thickness in its volume fractions, so here rho is the areal
 * mass over the element's layers' total thickness.
 */
import { INERT } from "../../../topologicpy-web-frontend/src/core/flamescapes.js";
import { MATERIALS } from "../../../topologicpy-web-frontend/src/core/voxelize.js";

/**
 * The lining materials. Sources (each value as stated there; the
 * standards' values were transcribed from memory of the cited clauses and
 * should be checked against the documents before publication; gypsum and
 * concrete are the FDS validation inputs this repository's harness reads):
 *
 *   stone      the solver's own default (flamescapes.js INERT[0]: the
 *              Flamescapes paper's Table 4 class, emissivity the solver's).
 *   gypsum     FDS validation inputs, MATL 'GYPSUM' of the WTC and UL FSRI
 *              cases (firemodels/fds Validation; tools/calibration/data/wtc.json,
 *              fsri.json): rho 790, c 0.90 kJ/(kg K), k 0.16, eps 0.9.
 *   concrete   FDS validation inputs, MATL 'CONCRETE' of the ATF Corridors,
 *              UL FSRI and UL/NIST cases (tools/calibration/data/atf.json,
 *              fsri.json, ulnist.json): rho 2280, c 1.04, k 1.8, eps 0.9.
 *   brick      Drysdale, An Introduction to Fire Dynamics, 3rd ed. (2011),
 *              Table 2.1, "brick (common)": k 0.69, rho 1600, c 840. Table 2.1
 *              gives no emissivity: 0.9, as the solver's stone and the FDS
 *              inputs' non-metallic surfaces (an assumption).
 *   glass      EN 572-1:2012, Table 1, soda lime silicate glass: rho 2500,
 *              c 720, k 1.0, corrected emissivity 0.837.
 *   steel      EN 1993-1-2:2005, carbon steel at 20 C: rho 7850 (3.2.2),
 *              c 425 + 0.773 T - 1.69e-3 T^2 + 2.22e-6 T^3 = 440 (3.4.1.2),
 *              k 54 - 0.0333 T = 53.3 (3.4.1.3), eps 0.7 (2.2 (2)).
 *   softwood   EN 1995-1-2:2004, Annex B, at 20 C: c 1530 (Table B.1), k 0.12
 *              (Table B.2); rho 420, the mean density of strength class C24
 *              (EN 338:2016, Table 1); eps 0.8, EN 1991-1-2:2002 3.1 (6)'s
 *              value where a material part gives none.
 *   mineralWool EN ISO 10456:2007, Table 3: mineral wool, c 1030, density 10 to
 *              200 (here 100, a stone wool slab); k 0.04, a declared value
 *              typical of EN 13162 products (0.030 to 0.045; a product declares
 *              its own); eps 0.9 (an assumption, as brick).
 */
export const LININGS = Object.freeze({
  stone: Object.freeze({ ...INERT[0], name: "stone", label: "stone (the solver's default)" }),
  gypsum: Object.freeze({ name: "gypsum", label: "gypsum board", rho: 790, c: 900, k: 0.16, eps: 0.9 }),
  concrete: Object.freeze({ name: "concrete", label: "concrete", rho: 2280, c: 1040, k: 1.8, eps: 0.9 }),
  brick: Object.freeze({ name: "brick", label: "brick", rho: 1600, c: 840, k: 0.69, eps: 0.9 }),
  glass: Object.freeze({ name: "glass", label: "glass", rho: 2500, c: 720, k: 1.0, eps: 0.837 }),
  steel: Object.freeze({ name: "steel", label: "carbon steel", rho: 7850, c: 440, k: 53.3, eps: 0.7 }),
  softwood: Object.freeze({ name: "softwood", label: "softwood timber (thermal only)", rho: 420, c: 1530, k: 0.12, eps: 0.8 }),
  mineralWool: Object.freeze({ name: "mineralWool", label: "mineral wool", rho: 100, c: 1030, k: 0.04, eps: 0.9 }),
});

/**
 * IFC material names to LININGS keys, first match wins: insulation before
 * glass ("glass wool"), gypsum before concrete ("gypsum plaster"), brick
 * before concrete ("concrete brick" is a brick). English, German, Norwegian,
 * Dutch and French words, as identify.js reads names.
 */
export const NAME_RULES = [
  ["mineralWool", /mineral ?wool|rock ?wool|stone ?wool|glass ?wool|insulation|mineralwolle|steinwolle|glaswolle|d[äa]mmung|isolasjon|isolatie|laine (de )?(roche|verre)/i],
  ["gypsum", /gyps|plaster ?board|drywall|wall ?board|sheetrock|gips|plâtre|platre|placo|gyproc/i],
  ["brick", /brick|masonry|ziegel|mauerwerk|tegl|baksteen|brique/i],
  ["concrete", /concrete|beton|béton|screed|estrich|cement|c\d\d\/\d\d/i],
  ["glass", /glass|glazing|glas(?![a-z]*wol)|verre/i],
  ["steel", /steel|stahl|stål|staal|acier|iron/i],
  ["softwood", /timber|wood|softwood|pine|spruce|(?:^|[^a-z])fir(?![a-z])|holz|(?:^|[^a-z])tre(?![a-z])|hout|bois|lumber|plywood|osb|clt|glulam|lvl/i],
];

/** The LININGS key for a material name, or null. */
export function liningForName(name) {
  const s = String(name || "");
  if (!s.trim()) return null;
  for (const [key, re] of NAME_RULES) if (re.test(s)) return key;
  return null;
}

/**
 * One inert material from layers [{key, thickness (m)}], first layer the
 * exposed one: the harness's lumping with rho over the layers' thickness
 * (see the file's head). A single layer gives that material, with its layer.
 */
export function layered(layers, label = null) {
  const parts = layers.map((l) => {
    const m = LININGS[l.key];
    if (!m) throw new Error(`Unknown lining material: ${l.key} (known: ${Object.keys(LININGS).join(", ")})`);
    if (!(l.thickness > 0)) throw new Error(`A layer of ${l.key} needs a positive thickness (m)`);
    return { ...m, thickness: l.thickness };
  });
  const thickness = parts.reduce((a, l) => a + l.thickness, 0);
  const arealMass = parts.reduce((a, l) => a + l.rho * l.thickness, 0);
  const arealHeat = parts.reduce((a, l) => a + l.rho * l.c * l.thickness, 0);
  return {
    name: label || parts.map((l) => `${l.name} ${+(l.thickness * 1000).toFixed(1)} mm`).join(" / "),
    rho: arealMass / thickness,
    c: arealHeat / arealMass,
    k: parts[0].k,
    eps: parts[0].eps,
    layers: parts.map((l) => ({ thickness: l.thickness, rho: l.rho, c: l.c, k: l.k })),
  };
}

/** A lining spec (a key, {key}, {layers: [[key, thickness], ...]}) as an inert material. */
export function materialFromSpec(spec) {
  if (typeof spec === "string") {
    const m = LININGS[spec];
    if (!m) throw new Error(`Unknown lining material: ${spec} (known: ${Object.keys(LININGS).join(", ")})`);
    return { name: m.name, rho: m.rho, c: m.c, k: m.k, eps: m.eps };
  }
  if (spec?.layers) return layered(spec.layers.map((l) => (Array.isArray(l) ? { key: l[0], thickness: l[1] } : l)), spec.name || null);
  if (spec?.key) return materialFromSpec(spec.key);
  throw new Error(`A lining is a material name or {layers: [[name, thickness m], ...]}: ${JSON.stringify(spec)}`);
}

/**
 * An element's own material (ifc-extract.mjs materialsOf) as an inert
 * material, or null when its name maps to nothing. A layer set gives its
 * layers by name; a layer whose name maps to nothing is stone, and said.
 */
export function materialFromIfc(m, notes = null) {
  if (!m) return null;
  if (m.kind === "layerSet" && m.layers?.length) {
    const layers = m.layers.filter((l) => l.thickness > 0).map((l) => {
      const key = liningForName(l.name);
      if (!key) notes?.add(`layer "${l.name}" of "${m.name}": no lining matches its name, taken as stone`);
      return { key: key || "stone", thickness: l.thickness };
    });
    if (layers.length) return layered(layers, m.name ? `${m.name} (IFC layer set)` : null);
  }
  for (const name of [m.name, ...(m.materials || [])]) {
    const key = liningForName(name);
    if (key) return { ...materialFromSpec(key), name: `${key} (IFC "${name}")` };
  }
  notes?.add(`material "${m.name ?? m.materials?.join(", ")}": no lining matches its name, left stone`);
  return null;
}

const GROUPS = ["walls", "floors", "roofs", "ceilings", "stairs", "obstacles", "doors"];

/**
 * A run's linings. `spec`: "ifc" (every element its IFC material), or
 * {group or "*": "ifc" | "stone" | material spec}; groups not named, and
 * elements the IFC gives no mappable material, stay stone. `materials`:
 * ifc-extract.mjs's Map(element id -> material).
 *
 * Returns {materialOf(mesh, group) -> slot, inert: [materials by slot],
 * slots: [{slot, name, elements}], notes: [...]}, or null when `spec` is
 * empty (the run then passes neither, and every element is stone as before).
 */
export function resolveLinings(spec, materials = new Map()) {
  if (spec == null || spec === false) return null;
  const bySpec = typeof spec === "string" ? { "*": spec } : spec;
  for (const key of Object.keys(bySpec)) if (key !== "*" && !GROUPS.includes(key)) throw new Error(`Unknown element group in linings: ${key} (groups: ${GROUPS.join(", ")}, or "*")`);
  const notes = new Set();
  const inert = [];
  const slotOf = new Map(); // signature -> slot
  const counts = [];
  const slotFor = (mat) => {
    const signature = JSON.stringify([mat.rho, mat.c, mat.k, mat.eps, mat.layers || null]);
    if (!slotOf.has(signature)) {
      if (inert.length >= MATERIALS) throw new Error(`A run can hold at most ${MATERIALS} lining materials (the solver's volume-fraction slots); this one asks for more`);
      slotOf.set(signature, inert.length);
      inert.push(mat);
      counts.push(new Set());
    }
    return slotOf.get(signature);
  };
  const stone = () => materialFromSpec("stone");
  const fixed = new Map(); // group -> material for a group given a material
  const resolveFor = (group, itemId) => {
    const rule = bySpec[group] ?? bySpec["*"] ?? "stone";
    if (rule === "ifc") return materialFromIfc(materials.get(itemId), notes) || stone();
    if (!fixed.has(group)) fixed.set(group, materialFromSpec(rule));
    return fixed.get(group);
  };
  const cache = new Map();
  const materialOf = (mesh, group) => {
    const key = `${group}:${mesh.itemId ?? ""}`;
    if (!cache.has(key)) {
      const slot = slotFor(resolveFor(group, mesh.itemId));
      cache.set(key, slot);
    }
    const slot = cache.get(key);
    if (mesh.itemId != null) counts[slot].add(mesh.itemId);
    return slot;
  };
  return {
    materialOf,
    inert,
    slots: () => inert.map((m, slot) => ({ slot, name: m.name, rho: +m.rho.toFixed(3), c: +m.c.toFixed(3), k: m.k, eps: m.eps, layers: m.layers || null, elements: counts[slot].size })),
    notes: () => [...notes],
  };
}
