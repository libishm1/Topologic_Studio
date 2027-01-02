/**
 * Thermal material mapping and solver slot assignment for IFC wall, slab, roof,
 * and covering build-ups (layered walls Advanced toggle).
 *
 * Properties and cited primary sources match tools/studies/lib/linings.mjs and
 * the solver's default stone (INERT[0] in src/core/flamescapes.js):
 *   - stone:       INERT[0] solver default (rho 2700, c 800, k 2.5, eps 0.9)
 *   - gypsum:      Cooper (1992) NISTIR 4705 p. 98 (THERMAL.DF) / WTC FDS
 *   - concrete:    Peacock et al. (1988) NBSIR 88-3752 Table 2 / FDS Validation Guide
 *   - brick:       Gross (1985) NBSIR 85-3223 pp. 9, 22
 *   - glass:       Incandela et al. (2008) Table 1; Gross (1985) p. 21; Rubin (1985)
 *   - steel:       EN 1993-1-2 via Nadjai et al. (2010) pp. 122-127; Johansson (2014) p. 55
 *   - softwood:    Gross (1985) NBSIR 85-3223 pp. 14, 22 (thermal only, inert)
 *   - mineralWool: Gross (1985) NBSIR 85-3223 p. 15; Cooper (1992) p. 97
 *
 * The voxelizer holds MATERIALS (5) volume-fraction slots per cell. Slot 0 is
 * always the stone fallback so untagged elements and unmatched walls keep the
 * default stone. Up to MATERIALS - 1 (4) matched build-ups take slots 1..4.
 * When a real IFC model has more than 4 distinct build-ups, slots are assigned
 * across the dominant thermal families first and remaining build-ups coalesce
 * to their same-family slot (never crashing and never falling back to bare
 * stone when a gypsum or concrete slot already exists).
 */
import { INERT, WALL_NODES_MAX } from "./flamescapes.js";
import { MATERIAL, MATERIALS } from "./voxelize.js";

export const WALL_MATERIALS = Object.freeze({
  stone: Object.freeze({
    key: "stone",
    name: "stone",
    rho: INERT[MATERIAL.STONE].rho,
    c: INERT[MATERIAL.STONE].c,
    k: INERT[MATERIAL.STONE].k,
    eps: INERT[MATERIAL.STONE].eps,
    source: "INERT[0] solver default",
  }),
  gypsum: Object.freeze({
    key: "gypsum",
    name: "gypsum",
    rho: 790,
    c: 900,
    k: 0.16,
    eps: 0.9,
    source: "Cooper (1992) NISTIR 4705 p. 98 (THERMAL.DF) / WTC FDS",
  }),
  concrete: Object.freeze({
    key: "concrete",
    name: "concrete",
    rho: 2280,
    c: 1040,
    k: 1.8,
    eps: 0.9,
    source: "Peacock et al. (1988) NBSIR 88-3752 Table 2 / FDS Validation Guide",
  }),
  brick: Object.freeze({
    key: "brick",
    name: "brick",
    rho: 1900,
    c: 750,
    k: 0.72,
    eps: 0.93,
    source: "Gross (1985) NBSIR 85-3223 pp. 9, 22",
  }),
  glass: Object.freeze({
    key: "glass",
    name: "glass",
    rho: 2500,
    c: 750,
    k: 1.0,
    eps: 0.837,
    source: "Incandela et al. (2008) Table 1; Gross (1985) p. 21; Rubin (1985)",
  }),
  steel: Object.freeze({
    key: "steel",
    name: "steel",
    rho: 7850,
    c: 440,
    k: 53.3,
    eps: 0.7,
    source: "EN 1993-1-2 via Nadjai et al. (2010) pp. 122-127; Johansson (2014) p. 55",
  }),
  softwood: Object.freeze({
    key: "softwood",
    name: "softwood",
    rho: 400,
    c: 1630,
    k: 0.12,
    eps: 0.9,
    source: "Gross (1985) NBSIR 85-3223 pp. 14, 22 (thermal only)",
  }),
  mineralWool: Object.freeze({
    key: "mineralWool",
    name: "mineral wool",
    rho: 130,
    c: 900,
    k: 0.036,
    eps: 0.9,
    source: "Gross (1985) NBSIR 85-3223 p. 15; Cooper (1992) p. 97",
  }),
});

/**
 * IFC material-name regexes, first those of tools/studies/lib/linings.mjs,
 * which reads the studies' own names and stays as it is.
 * Order matters: mineral wool is tested before glass (so "glass wool" maps to
 * mineralWool), and brick/masonry before concrete.
 */
export const WALL_MATERIAL_RULES = Object.freeze([
  // Before insulation: "Isolierglas" is a window pane.
  ["glass", /(?:isolier|d[aä]mm)(?:ver)?glas(?![wf])|insulat(?:ing|ed)\s*(?:glazing|glass(?!\s*(?:wool|fib)))|isolatieglas|(?:double|triple)[\s-]*glaz/i],
  // Before glass: fibreglass is wool, except as the reinforcement of a board, a render or a plastic.
  ["mineralWool", /^(?!.*(?:reinforc|concrete|beton|cement|gypsum|gips|plast|polyester|resin)).*(?:fib(?:er|re)[\s-]*glass|glass[\s-]*fib(?:er|re)|fibres?\s*de\s*verre)/i],
  ["mineralWool", /mineral\s*wool|rock\s*wool|stone\s*wool|glass\s*wool|glaswol|glasull|steinwolle|mineralwolle|laine\s*(de\s*)?(roche|verre|min[eé]rale)|insulati|isolier|d[aä]mm|isolati/i],
  ["gypsum", /gypsum|plasterboard|drywall|sheetrock|gips|gipskarton|gipsplaat|pl[aâ]tre|fermacell/i],
  ["brick", /brick|ziegel|mauerwerk|masonry|baksteen|brique|tegel/i],
  // Not "reinforcement" or "placement".
  ["concrete", /concrete|beton|b[eé]ton|screed|estrich|(?:^|[^ar]|fiber)cement|c\d\d\/\d\d/i],
  ["glass", /glass|glazing|glas(?![a-z]*wol)|verre/i],
  // Short words as words: "Installationsebene" holds "stal" and "environment" holds "iron".
  ["steel", /steel|stahl|(?:^|[^a-zåäöøæ])st[aå]l(?!l)|stål(?![a-zåäöøæ])|staal|acier|(?:^|[^v])iron/i],
  ["softwood", /timber|wood|softwood|pine|spruce|(?:^|[^a-z])fir(?![a-z])|holz|(?:^|[^a-z])tre(?![a-z])|(?:^|[^a-z])hout|^(?!.*(?:without|throughout)).*hout(?![a-z])|bois|lumber|plywood|osb|clt|glulam|lvl/i],
]);

/** Map a single IFC material name to its WALL_MATERIALS key, or null if unmatched. */
export function wallMaterialForName(name) {
  const s = String(name || "").trim();
  if (!s) return null;
  for (const [key, re] of WALL_MATERIAL_RULES) if (re.test(s)) return key;
  return null;
}

/** Merge adjacent layers with identical thermal key when a stack exceeds WALL_NODES_MAX - 1. */
function compactLayers(layers) {
  if (layers.length < WALL_NODES_MAX) return layers;
  const merged = [];
  for (const layer of layers) {
    const prev = merged.at(-1);
    if (prev && prev.key === layer.key) {
      prev.thickness += layer.thickness;
    } else {
      merged.push({ ...layer });
    }
  }
  return merged.slice(0, WALL_NODES_MAX - 1);
}

/**
 * Build one solver inert material from layers [{ key, thickness (m) }],
 * using thickness-weighted rho and mass-weighted c as in linings.mjs.
 */
export function buildLayeredMaterial(layers, label = null, { seriesK = false } = {}) {
  const clean = compactLayers(layers.filter((l) => l && l.thickness > 0));
  const parts = clean.map((l) => {
    const m = WALL_MATERIALS[l.key] || WALL_MATERIALS.stone;
    return { ...m, thickness: l.thickness };
  });
  if (!parts.length) return stoneMaterial();
  const thickness = parts.reduce((a, l) => a + l.thickness, 0);
  const arealMass = parts.reduce((a, l) => a + l.rho * l.thickness, 0);
  const arealHeat = parts.reduce((a, l) => a + l.rho * l.c * l.thickness, 0);
  return {
    name: label || parts.map((l) => `${l.name} ${+(l.thickness * 1000).toFixed(1)} mm`).join(" / "),
    rho: arealMass / thickness,
    c: arealHeat / arealMass,
    // The exposed layer's k by default; with seriesK (audit C.4, off) the stack's series
    // conductivity, thickness over the sum of t/k, for walls and slabs solved as one cell.
    k: seriesK ? thickness / parts.reduce((a, l) => a + l.thickness / l.k, 0) : parts[0].k,
    eps: parts[0].eps,
    layers: parts.map((l) => ({ thickness: l.thickness, rho: l.rho, c: l.c, k: l.k })),
  };
}

function stoneMaterial() {
  const s = WALL_MATERIALS.stone;
  return { name: s.name, rho: s.rho, c: s.c, k: s.k, eps: s.eps };
}

/**
 * Resolve one IFC material record (from semantics.materials[itemId]).
 * Returns { matched, primaryKey, material, matchedPairs, unmatchedNames }.
 */
/**
 * Options (audit C.4 and C.5, all off by default):
 * - seriesK: a layer set's k in series (buildLayeredMaterial);
 * - unmatched "neighbour": an unmatched layer takes the nearest matched layer's material, not stone;
 * - roomFace: order the layers room side first: reversed for DirectionSense NEGATIVE, then, if
 *   exactly one end is a lining (gypsum), that end first. A heuristic: IFC does not say which
 *   side faces the room.
 */
export function mapIfcMaterial(entry, { seriesK = false, unmatched = "stone", roomFace = false } = {}) {
  const matchedPairs = [];
  const unmatchedNames = [];
  if (!entry) return { matched: false, primaryKey: "stone", material: null, matchedPairs, unmatchedNames };

  if (entry.kind === "layerSet" && Array.isArray(entry.layers) && entry.layers.length > 0) {
    let valid = entry.layers.filter((l) => l && typeof l.thickness === "number" && l.thickness > 0);
    if (roomFace) {
      if (/NEGATIVE/i.test(String(entry.directionSense ?? ""))) valid = valid.slice().reverse();
      const lining = (l) => wallMaterialForName(l?.name ? String(l.name).trim() : "") === "gypsum";
      if (valid.length > 1 && !lining(valid[0]) && lining(valid[valid.length - 1])) valid = valid.slice().reverse();
    }
    if (valid.length > 0) {
      let primaryKey = null;
      const mapped = valid.map((l) => {
        const raw = l.name ? String(l.name).trim() : "";
        const key = wallMaterialForName(raw);
        if (key) {
          if (!primaryKey) primaryKey = key;
          matchedPairs.push([raw, key]);
          return { key, thickness: l.thickness };
        }
        if (raw) unmatchedNames.push(raw);
        return { key: null, thickness: l.thickness };
      });
      // Unmatched layers: stone (as before), or with unmatched "neighbour" the nearest matched layer's key.
      for (let q = 0; q < mapped.length; q += 1) {
        if (mapped[q].key) continue;
        let key = "stone";
        if (unmatched === "neighbour") {
          for (let d = 1; d < mapped.length; d += 1) {
            const near = [q - d, q + d].map((x) => mapped[x]?.key && valid[x] && wallMaterialForName(String(valid[x].name || "").trim())).find(Boolean);
            if (near) { key = near; break; }
          }
        }
        mapped[q] = { key, thickness: mapped[q].thickness };
      }
      if (primaryKey) {
        return {
          matched: true,
          primaryKey,
          material: buildLayeredMaterial(mapped, entry.name ? `${entry.name}` : null, { seriesK }),
          matchedPairs,
          unmatchedNames,
        };
      }
      return { matched: false, primaryKey: "stone", material: null, matchedPairs, unmatchedNames };
    }
  }

  const names = [entry.name, ...(Array.isArray(entry.materials) ? entry.materials : [])]
    .map((n) => (n ? String(n).trim() : ""))
    .filter(Boolean);
  for (const raw of names) {
    const key = wallMaterialForName(raw);
    if (key) {
      const m = WALL_MATERIALS[key];
      matchedPairs.push([raw, key]);
      return {
        matched: true,
        primaryKey: key,
        material: { name: `${m.name} (${raw})`, rho: m.rho, c: m.c, k: m.k, eps: m.eps },
        matchedPairs,
        unmatchedNames,
      };
    }
  }
  const seen = new Set();
  for (const raw of names) {
    if (!seen.has(raw)) {
      seen.add(raw);
      unmatchedNames.push(raw);
    }
  }
  return { matched: false, primaryKey: "stone", material: null, matchedPairs, unmatchedNames };
}

function signatureOf(mat) {
  return JSON.stringify([
    +mat.rho.toFixed(6),
    +mat.c.toFixed(6),
    +mat.k.toFixed(6),
    +mat.eps.toFixed(6),
    mat.layers ? mat.layers.map((l) => [+l.thickness.toFixed(6), l.rho, l.c, l.k]) : null,
  ]);
}

const ENCLOSURE_GROUPS = Object.freeze([
  ["walls", "walls"],
  ["floors", "floors"],
  ["roofs", "roofMeshes"],
  ["ceilings", "ceilings"],
]);

/**
 * Resolve all wall, slab, roof, and covering meshes in `geometry` against
 * `semanticsMaterials` (plain object or Map keyed by IFC element expressID).
 *
 * Returns { inert, slotByItemId, summary }, ready for postMessage to the
 * Flamescapes worker. Slot 0 is always stone; up to MATERIALS - 1 matched
 * build-ups occupy slots 1..4.
 */
export function resolveWallMaterials(geometry, semanticsMaterials, options = {}) {
  const lookup = (id) => {
    if (id == null || !semanticsMaterials) return null;
    if (semanticsMaterials instanceof Map) return semanticsMaterials.get(id) ?? null;
    return semanticsMaterials[id] ?? semanticsMaterials[String(id)] ?? null;
  };

  const matchedNamesMap = new Map();
  const unmatchedNamesSet = new Set();

  // Deduplicate elements by itemId within each group (one IFC wall can emit multiple meshes).
  const elements = new Map(); // key `${group}:${id}` -> { group, itemId, mapped }
  let synthId = -1;
  for (const [group, field] of ENCLOSURE_GROUPS) {
    const list = geometry?.[field] || (group === "roofs" ? geometry?.roofs : null) || [];
    for (const mesh of list) {
      const id = mesh?.itemId != null ? mesh.itemId : synthId--;
      const key = `${group}:${id}`;
      if (elements.has(key)) continue;
      const entry = mesh?.itemId != null ? lookup(mesh.itemId) : null;
      const mapped = mapIfcMaterial(entry, options);
      for (const [raw, matKey] of mapped.matchedPairs) matchedNamesMap.set(raw, matKey);
      for (const raw of mapped.unmatchedNames) unmatchedNamesSet.add(raw);
      elements.set(key, { group, itemId: mesh?.itemId ?? null, mapped });
    }
  }

  let wallsTotal = 0;
  let wallsMatched = 0;
  let elementsTotal = 0;
  let elementsMatched = 0;

  // Group matched build-ups by exact thermal signature.
  const bySig = new Map(); // sig -> { sig, material, primaryKey, count, wallCount, itemIds }
  for (const el of elements.values()) {
    elementsTotal += 1;
    const isWall = el.group === "walls";
    if (isWall) wallsTotal += 1;
    if (!el.mapped.matched || !el.mapped.material) continue;
    elementsMatched += 1;
    if (isWall) wallsMatched += 1;
    const sig = signatureOf(el.mapped.material);
    let rec = bySig.get(sig);
    if (!rec) {
      rec = {
        sig,
        material: el.mapped.material,
        primaryKey: el.mapped.primaryKey,
        count: 0,
        wallCount: 0,
        itemIds: new Set(),
      };
      bySig.set(sig, rec);
    }
    rec.count += 1;
    if (isWall) rec.wallCount += 1;
    if (el.itemId != null) rec.itemIds.add(el.itemId);
  }

  const maxMatchedSlots = MATERIALS - 1;
  const allRecs = [...bySig.values()].sort(
    (a, b) => b.wallCount - a.wallCount || b.count - a.count || a.material.name.localeCompare(b.material.name),
  );

  const inert = [stoneMaterial()];
  const slotOfSig = new Map();
  const slotOfFamily = new Map();
  let mergedBuildups = 0;
  let overflowElements = 0;

  if (allRecs.length <= maxMatchedSlots) {
    for (const rec of allRecs) {
      const slot = inert.length;
      inert.push(rec.material);
      slotOfSig.set(rec.sig, slot);
      if (!slotOfFamily.has(rec.primaryKey)) slotOfFamily.set(rec.primaryKey, slot);
    }
  } else {
    // Pick up to maxMatchedSlots thermal families ranked by total element count (tie-break walls, then key).
    const byFamily = new Map();
    for (const rec of allRecs) {
      let fam = byFamily.get(rec.primaryKey);
      if (!fam) {
        fam = { key: rec.primaryKey, count: 0, wallCount: 0, recs: [] };
        byFamily.set(rec.primaryKey, fam);
      }
      fam.count += rec.count;
      fam.wallCount += rec.wallCount;
      fam.recs.push(rec);
    }
    const families = [...byFamily.values()].sort(
      (a, b) => b.count - a.count || b.wallCount - a.wallCount || a.key.localeCompare(b.key),
    );
    const chosen = new Set();
    for (const fam of families.slice(0, maxMatchedSlots)) {
      const rep = fam.recs[0];
      const slot = inert.length;
      inert.push(rep.material);
      slotOfSig.set(rep.sig, slot);
      slotOfFamily.set(fam.key, slot);
      chosen.add(rep.sig);
    }
    // Fill any leftover slots (when fewer than 4 thermal families exist) with next largest distinct build-ups.
    for (const rec of allRecs) {
      if (inert.length >= MATERIALS) break;
      if (chosen.has(rec.sig)) continue;
      const slot = inert.length;
      inert.push(rec.material);
      slotOfSig.set(rec.sig, slot);
      chosen.add(rec.sig);
    }
    // Map remaining build-ups to their same-family slot, or stone fallback if a 5th+ family exists.
    for (const rec of allRecs) {
      if (slotOfSig.has(rec.sig)) continue;
      const famSlot = slotOfFamily.get(rec.primaryKey);
      if (famSlot != null) {
        slotOfSig.set(rec.sig, famSlot);
        mergedBuildups += 1;
      } else {
        slotOfSig.set(rec.sig, MATERIAL.STONE);
        overflowElements += rec.count;
      }
    }
  }

  const slotByItemId = {};
  const slotElementCounts = new Array(inert.length).fill(0);
  for (const el of elements.values()) {
    let slot = MATERIAL.STONE;
    if (el.mapped.matched && el.mapped.material) {
      slot = slotOfSig.get(signatureOf(el.mapped.material)) ?? MATERIAL.STONE;
    }
    slotElementCounts[slot] += 1;
    if (el.itemId != null) slotByItemId[el.itemId] = slot;
  }

  const matchedNames = [...matchedNamesMap.entries()]
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([name, material]) => ({ name, material }));
  const unmatchedNames = [...unmatchedNamesSet].sort((a, b) => a.localeCompare(b));

  const summary = {
    wallsMatched,
    wallsTotal,
    wallsUnmatched: wallsTotal - wallsMatched,
    elementsMatched,
    elementsTotal,
    elementsUnmatched: elementsTotal - elementsMatched,
    matchedNames,
    unmatchedNames,
    distinctBuildups: allRecs.length,
    mergedBuildups,
    overflowElements,
    slots: inert.map((m, slot) => ({
      slot,
      name: m.name,
      layers: m.layers ? m.layers.length : 0,
      elements: slotElementCounts[slot],
    })),
  };

  return { inert, slotByItemId, summary };
}

/** Run-card headline required by TASK-035: "layered walls: N of M walls matched, CPU". */
export function layeredWallsSummaryLine(summary) {
  if (!summary) return "";
  return `layered walls: ${summary.wallsMatched} of ${summary.wallsTotal} walls matched, CPU`;
}

/**
 * Detail beside the headline. A wall counts as matched when one of its layers is recognised, while the
 * material names cover every element and layer, so a matched wall can still hold layers read as stone.
 */
export function layeredWallsUnmatchedLine(summary) {
  if (!summary) return "";
  const names = summary.unmatchedNames?.length ?? 0;
  const walls = summary.wallsUnmatched ?? 0;
  if (names === 0 && walls === 0) return "every IFC material name recognised";
  const parts = [];
  if (walls > 0) parts.push(`${walls} ${walls === 1 ? "wall" : "walls"} with no recognised material, read as stone`);
  if (names > 0) parts.push(`${names} IFC material ${names === 1 ? "name" : "names"} not recognised, those layers read as stone`);
  return parts.join("; ");
}
