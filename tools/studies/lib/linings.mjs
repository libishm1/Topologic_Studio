/**
 * Lining materials for the materials study (fire-calibration-plan-2026-11-11.md,
 * 16.9, "What follows for the results paper", feature (a)): an IFC element's
 * material (IfcMaterial, or an IfcMaterialLayerSet's layers by name) mapped to
 * an inert material of the solver (flamescapes.js createSolver's `inert` list:
 * rho kg/m^3, c J/(kg K), k W/(m K), eps, and `layers` from the exposed face).
 *
 * Thermal only by default. A timber lining here stores and conducts heat; it
 * never pyrolyses, ignites or adds fuel. With resolveLinings's `timber`
 * option (plan item 13, 16.11 and 16.12), each softwood layer becomes item
 * 13's reference timber (flamescapes.js TIMBER_SOUTHERN_PINE: southern pine,
 * every constant from Tran and White 1992, its timber record and grading),
 * and a material holding one goes to MATERIAL.WOOD's slot, 3 (16.12,
 * decision 9); the run then sets the solver's timberLinings.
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
import { INERT, TIMBER_MAX_THICKNESS, TIMBER_SOUTHERN_PINE, timberLayer } from "../../../topologicpy-web-frontend/src/core/flamescapes.js";
import { MATERIAL, MATERIALS } from "../../../topologicpy-web-frontend/src/core/voxelize.js";

/**
 * The lining materials at about 20 C: rho kg/m^3, c J/(kg K), k W/(m K), eps.
 * Each value was checked against the source named for it (plan 17.5,
 * 2026-11-15). Where the sources read disagree, the entry gives their range
 * and why its value was taken. A value whose source could not be read was
 * replaced by one from a source that was read. Sources:
 *
 *   [G85] Gross, D. (1985). Data sources for parameters used in predictive
 *         modeling of fire growth and smoke spread. NBSIR 85-3223, National
 *         Bureau of Standards. doi:10.6028/NBS.IR.85-3223. Table 2 (each
 *         material from 20 C, pp. 9 to 16), Table 3 (room temperature, p. 21),
 *         Table 4 (total normal emissivity, p. 22).
 *   [P88] Peacock, R. D., Davis, S. and Lee, B. T. (1988). An experimental
 *         data set for the accuracy assessment of room fire models. NBSIR
 *         88-3752. doi:10.6028/NBS.IR.88-3752. Table 2, p. 98.
 *   [C92] Portier, R. W., Reneke, P. A., Jones, W. W. and Peacock, R. D.
 *         (1992). A user's guide for CFAST version 1.6. NISTIR 4985.
 *         doi:10.6028/NIST.IR.4985. Appendix C, the thermal database
 *         THERMAL.DF, pp. 97 and 98.
 *   [FDS] McGrattan, K. et al. Fire Dynamics Simulator User's Guide. NIST SP
 *         1019, 6th ed. (FDS 6.9.1). doi:10.6028/NIST.SP.1019. Table 23.15,
 *         p. 413: MATL EMISSIVITY defaults to 0.9.
 *   [N10] Phan, L. T., McAllister, T. P., Gross, J. L. and Hurley, M. J.
 *         (eds) (2010). Best practice guidelines for structural fire
 *         resistance design of concrete and steel buildings. NIST TN 1681.
 *         doi:10.6028/NIST.TN.1681. Section 5.2.1, pp. 122 to 127 (EN
 *         1993-1-2's steel properties).
 *   [J14] Vassart, O., Zhao, B., Cajot, L.-G., Robert, F., Meyer, U. and
 *         Frangi, A. (2014). Eurocodes: Background & Applications. Structural
 *         fire design. Worked examples. JRC, EUR 26698 EN. doi:10.2788/85432
 *         (a DOI of the EU Publications Office, not Crossref).
 *   [I08] ISO 16293-1:2008, Glass in building, basic soda lime silicate
 *         glass products, Part 1, Table 1 (read in the publisher's open
 *         preview).
 *   [R85] Rubin, M. (1985). Optical properties of soda lime silica glasses.
 *         Solar Energy Materials 12(4), 275-288.
 *         doi:10.1016/0165-1633(85)90052-8. Its abstract (LBL-13572): the
 *         hemispherical total emissivity is 0.837 at 20 C.
 *
 *   stone      the solver's own default (flamescapes.js INERT[0]: the
 *              Flamescapes paper's Table 4 class, emissivity the solver's).
 *              Not part of this check.
 *   gypsum     790, 900, 0.16, 0.9: [C92] p. 98, THERMAL.DF's GYPSUM entry
 *              "[0.16 900. 790. 0.016 0.90]". The FDS validation inputs' MATL
 *              'GYPSUM' of the WTC and NIST FSE 2008 cases (no FYI given;
 *              tools/calibration/data/wtc.json, fse.json; the FSRI walls take
 *              it from WTC) carry the same values. Ranges read: rho 770 to 930
 *              ([G85] p. 11: standard board 790, type X 770; [P88] 930), c 900
 *              to 1090 ([G85] 900; [P88] 1090), k 0.16 to 0.18 ([G85] type X
 *              0.16, standard 0.18; [P88] 0.17), eps 0.90 ([G85] p. 22). Kept:
 *              inside every range, and the harness's own gypsum.
 *   concrete   2280, 1040, 1.8, 0.9: [P88] Table 2, concrete floor (its
 *              reference 13: Khoudja 1988, NBS-GCR 88-544). It is the FDS ATF
 *              Corridors input's MATL 'CONCRETE' (FYI 'NBSIR 88-3752'), which
 *              the harness's ATF, FSRI and UL/NIST floors use. [P88] gives no
 *              emissivity, so FDS gave it its default, 0.9 ([FDS]). Ranges
 *              read: rho 2200 to 2300 ([G85] p. 10 and [C92] 2200; [J14] p. 9,
 *              Table 1.3.1, 2300), c 900 to 1040 ([J14] 900, EN 1992-1-2's dry
 *              value; [G85] and [C92] 1000), k 1.75 to 2.0 ([G85] and [C92]
 *              1.75; [J14] 2.0), eps 0.7 to 0.94 ([J14] p. 183, EN 1992-1-2
 *              Section 2, 0.7; [G85] p. 22 and [C92] 0.94). Kept: inside every
 *              range, and the harness's own concrete.
 *   brick      1900, 750, 0.72, 0.93: [G85] p. 9, clay brick (common) at
 *              20 C, and p. 22, clay brick at 20 C. Changed from 1600, 840,
 *              0.69, 0.9: Drysdale, An Introduction to Fire Dynamics, 3rd ed.,
 *              Table 2.1, could not be read to check them, and the same three
 *              numbers appear in [FDS] (section 8.1, p. 73) only as an
 *              illustrative input without a source.
 *   glass      2500, 750, 1.0, 0.837: rho and k [I08] Table 1 (2500 at 18 C,
 *              1 W/(m K)); c [G85] p. 21, glass (soda-lime) at room
 *              temperature; eps [R85], hemispherical. Ranges read: rho 2500
 *              ([G85], [C92] too), c 750 to 850 ([G85] 750; [C92] p. 97, 760;
 *              [I08] 850, at 50 C), k 1.0 to 1.4 ([G85] 1.2; [C92] 1.4), eps
 *              0.837 to 0.95 ([G85] p. 22, total normal; [C92] 0.95). c changed
 *              from 720 (EN 572-1:2012, Table 1, which could not be read to
 *              check) to the one room-temperature value read; c rises with
 *              temperature, so [I08]'s 850 at 50 C is the larger. eps kept: a
 *              surface radiating into a half space takes the hemispherical
 *              value, which for glass is below the normal one.
 *   steel      7850, 440, 53.3, 0.7: EN 1993-1-2:2005, carbon steel at 20 C,
 *              read in [N10]: rho 7850 (p. 122), c 425 + 0.773 T - 1.69e-3 T^2
 *              + 2.22e-6 T^3 = 439.8 (eq. 5.6a, p. 125), k 54 - 0.0333 T = 53.3
 *              (eq. 5.7a, p. 127); and in [J14]: rho_a 7850 and surface
 *              emissivity eps_m 0.7 (p. 55). Ranges read: c 440 to 480 and k
 *              53.3 to 62 ([G85] p. 16: 480, 62), eps 0.7 to 0.95 ([G85] p. 22,
 *              steel rough, oxidised). Kept: the whole row from one source, the
 *              one structural fire design uses.
 *   softwood   400, 1630, 0.12, 0.9: [G85] p. 14, wood of dry density 400
 *              (pine, spruce, hemlock, redwood) at 10 % moisture: k 0.12, c
 *              1630. The table's own k rho c (78e3) is 0.12 x 400 x 1630, so
 *              its c is per kg of dry wood and goes with the dry density. eps
 *              [G85] p. 22, wood (many species). Ranges read: rho 400 to 540
 *              ([C92] p. 97, PINEWOOD 540), c 1210 to 2500 ([G85] 1210 dry,
 *              2050 at 20 %; [C92] 2500), k 0.11 to 0.14 ([G85]; [C92] 0.12),
 *              eps 0.8 to 0.9 ([C92] 0.8). Changed from 420, 1530, 0.12, 0.8
 *              (EN 338:2016 Table 1, EN 1995-1-2:2004 Annex B, EN 1991-1-2:2002
 *              3.1 (6)): those could not be read to check. rho c moves by 1.5 %
 *              (652 against 643 kJ/(m^3 K)); eps takes [G85]'s measured value
 *              over [C92]'s, which gives no basis.
 *   mineralWool 130, 900, 0.036, 0.9: [G85] p. 15, mineral fiber
 *              (Thermafiber) at 20 C; eps [C92] p. 97, GLASFIBR (glass fibre
 *              insulation). Ranges read: rho 32 to 130 ([C92] GLASFIBR 32;
 *              [G85] p. 21, rock or glass fiber insulation 50), c 720 to 900
 *              ([C92] 720; [G85] p. 21, 800), k 0.036 to 0.040 ([C92] 0.036;
 *              [G85] p. 21, 0.040), eps 0.9 to 0.97 ([P88] and [C92] KAOWOOL,
 *              ceramic fibre, 0.97). Changed from 100, 1030, 0.04 (EN ISO
 *              10456:2007 Table 3, which could not be read to check): the one
 *              row read that gives all three for a board of a lining's density.
 *              eps kept: the glass-fibre value; 0.97 is refractory ceramic
 *              fibre's.
 */
export const LININGS = Object.freeze({
  stone: Object.freeze({ ...INERT[0], name: "stone", label: "stone (the solver's default)" }),
  gypsum: Object.freeze({ name: "gypsum", label: "gypsum board", rho: 790, c: 900, k: 0.16, eps: 0.9 }),
  concrete: Object.freeze({ name: "concrete", label: "concrete", rho: 2280, c: 1040, k: 1.8, eps: 0.9 }),
  brick: Object.freeze({ name: "brick", label: "brick", rho: 1900, c: 750, k: 0.72, eps: 0.93 }),
  glass: Object.freeze({ name: "glass", label: "glass", rho: 2500, c: 750, k: 1.0, eps: 0.837 }),
  steel: Object.freeze({ name: "steel", label: "carbon steel", rho: 7850, c: 440, k: 53.3, eps: 0.7 }),
  softwood: Object.freeze({ name: "softwood", label: "softwood timber (thermal only)", rho: 400, c: 1630, k: 0.12, eps: 0.9 }),
  mineralWool: Object.freeze({ name: "mineralWool", label: "mineral wool", rho: 130, c: 900, k: 0.036, eps: 0.9 }),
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

/**
 * Item 13's reference timber as a lining (16.11, 16.12, decision 1): southern
 * pine, every constant from Tran and White (1992), with its timber record and
 * grading. In resolveLinings's timber mode a softwood layer becomes it.
 */
export const TIMBER_LINING = Object.freeze({ name: "timber", label: "timber, item 13's southern pine (Tran and White 1992)", rho: TIMBER_SOUTHERN_PINE.rho, c: TIMBER_SOUTHERN_PINE.c, k: TIMBER_SOUTHERN_PINE.k, eps: TIMBER_SOUTHERN_PINE.eps, stretch: TIMBER_SOUTHERN_PINE.stretch, timber: TIMBER_SOUTHERN_PINE.timber });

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
 * With `timber` (item 13), each softwood layer is TIMBER_LINING's, carrying
 * its grading and timber record.
 */
export function layered(layers, label = null, { timber = false } = {}) {
  const parts = layers.map((l) => {
    const m = LININGS[l.key];
    if (!m) throw new Error(`Unknown lining material: ${l.key} (known: ${Object.keys(LININGS).join(", ")})`);
    if (!(l.thickness > 0)) throw new Error(`A layer of ${l.key} needs a positive thickness (m)`);
    if (timber && l.key === "softwood") return { ...TIMBER_LINING, ...timberLayer(l.thickness) };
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
    layers: parts.map((l) => (l.timber ? timberLayer(l.thickness) : { thickness: l.thickness, rho: l.rho, c: l.c, k: l.k })),
  };
}

/** A lining spec (a key, {key}, {layers: [[key, thickness], ...]}) as an inert material; `opts` as layered's. */
export function materialFromSpec(spec, opts = undefined) {
  if (typeof spec === "string") {
    const m = LININGS[spec];
    if (!m) throw new Error(`Unknown lining material: ${spec} (known: ${Object.keys(LININGS).join(", ")})`);
    return { name: m.name, rho: m.rho, c: m.c, k: m.k, eps: m.eps };
  }
  if (spec?.layers) return layered(spec.layers.map((l) => (Array.isArray(l) ? { key: l[0], thickness: l[1] } : l)), spec.name || null, opts);
  if (spec?.key) return materialFromSpec(spec.key, opts);
  throw new Error(`A lining is a material name or {layers: [[name, thickness m], ...]}: ${JSON.stringify(spec)}`);
}

/**
 * An element's own material (ifc-extract.mjs materialsOf) as an inert
 * material, or null when its name maps to nothing. A layer set gives its
 * layers by name; a layer whose name maps to nothing is stone, and said.
 */
export function materialFromIfc(m, notes = null, opts = undefined) {
  if (!m) return null;
  if (m.kind === "layerSet" && m.layers?.length) {
    const layers = m.layers.filter((l) => l.thickness > 0).map((l) => {
      const key = liningForName(l.name);
      if (!key) notes?.add(`layer "${l.name}" of "${m.name}": no lining matches its name, taken as stone`);
      return { key: key || "stone", thickness: l.thickness };
    });
    if (layers.length) return layered(layers, m.name ? `${m.name} (IFC layer set)` : null, opts);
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
export function resolveLinings(spec, materials = new Map(), { timber = false } = {}) {
  if (spec == null || spec === false) return null;
  if (timber) return resolveTimberLinings(spec, materials);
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

/**
 * resolveLinings with item 13 (its `timber` option; plan 16.11, 16.12): each
 * softwood layer is TIMBER_LINING's (layered's `timber`), a material holding
 * one takes MATERIAL.WOOD's slot, 3 (16.12, decision 9; one such material a
 * run), and the others take slots 0, 1, 2 and 4 in the order met, unused slots
 * below the highest holding stone (no element is given them). Softwood with no
 * layers stays lumped and thermal only, as the solver's item takes the end
 * layers of one-dimensional walls; a timber layer over TIMBER_MAX_THICKNESS
 * stays inert (the solver lists it). Both are said in the notes.
 */
function resolveTimberLinings(spec, materials) {
  const bySpec = typeof spec === "string" ? { "*": spec } : spec;
  for (const key of Object.keys(bySpec)) if (key !== "*" && !GROUPS.includes(key)) throw new Error(`Unknown element group in linings: ${key} (groups: ${GROUPS.join(", ")}, or "*")`);
  const opts = { timber: true };
  const notes = new Set(["timber mode (item 13): every softwood layer is the reference timber, southern pine after Tran and White (1992), in the WOOD slot (3)"]);
  const inert = [];
  const used = [];
  const counts = [];
  const slotOf = new Map(); // signature -> slot
  const place = (slot, mat) => {
    for (let q = 0; q < slot; q += 1) {
      if (inert[q]) continue;
      inert[q] = { ...materialFromSpec("stone"), name: "stone (a slot no element takes)" };
      counts[q] = new Set();
    }
    inert[slot] = mat;
    counts[slot] = new Set();
    used[slot] = true;
  };
  const slotFor = (mat) => {
    const signature = JSON.stringify([mat.rho, mat.c, mat.k, mat.eps, mat.layers || null]);
    if (!slotOf.has(signature)) {
      const timberLayers = (mat.layers || []).filter((l) => l.timber);
      if (timberLayers.length) {
        if (used[MATERIAL.WOOD]) throw new Error("Timber linings: a run holds one timber material, in MATERIAL.WOOD's slot (3); this one asks for two");
        for (const l of timberLayers) if (l.thickness > TIMBER_MAX_THICKNESS) notes.add(`a timber layer of ${+(l.thickness * 1000).toFixed(1)} mm in "${mat.name}" is over ${TIMBER_MAX_THICKNESS * 1000} mm: it stays inert (16.12, decision 8)`);
        slotOf.set(signature, MATERIAL.WOOD);
        place(MATERIAL.WOOD, mat);
      } else {
        const slot = [0, 1, 2, 4].find((q) => !used[q] && q < MATERIALS);
        if (slot == null) throw new Error(`A run with timber can hold at most ${MATERIALS - 1} other lining materials; this one asks for more`);
        slotOf.set(signature, slot);
        place(slot, mat);
      }
    }
    return slotOf.get(signature);
  };
  const stone = () => materialFromSpec("stone");
  const lumpedSoftwood = (m) => {
    if (m?.name === "softwood" || /^softwood /.test(m?.name || "")) notes.add("softwood with no layers stays lumped and thermal only (item 13 takes the end layers of one-dimensional walls)");
    return m;
  };
  const fixed = new Map(); // group -> material for a group given a material
  const resolveFor = (group, itemId) => {
    const rule = bySpec[group] ?? bySpec["*"] ?? "stone";
    if (rule === "ifc") return lumpedSoftwood(materialFromIfc(materials.get(itemId), notes, opts)) || stone();
    if (!fixed.has(group)) fixed.set(group, lumpedSoftwood(materialFromSpec(rule, opts)));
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
