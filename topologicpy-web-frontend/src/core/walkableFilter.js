/**
 * Walkable-surface classification and height queries for J1 (Wassim Jabi,
 * 2026-11-25): walkable places come from the building's spaces and storey
 * floors, stairs and ramps, not every upward face.
 *
 * Shared by the browser extractor (ViewerManager.js), the lattice builder
 * (lattice.js), outdoor-space filtering (outdoorSpaces.js) and the Node
 * extractor (tools/ifc-extract.mjs), so offline browser runs and Node tools
 * apply the same rules without needing the server's Navigation.ByIFC.
 */

/** Element names that mark a roof, canopy or skylight even when PredefinedType is NOTDEFINED. */
export const ROOF_OR_CANOPY_NAME =
  /(?:^|[\s:_\-/])(roof|dach|canopy|vordach|awning|overhang|eave|skylight|oberlicht|parapet)(?:$|[\s:_\-/0-9])/i;

/** Plate names that belong to curtain-wall glazing rather than walkable floor plates. */
export const NON_FLOOR_PLATE_NAME = /(?:curtain|glazed|glazing|glass|spandrel|facade|fassade)/i;

/** Storey names that declare a roof datum rather than an occupied floor. */
export const ROOF_STOREY_NAME =
  /(?:^|[\s:_\-/])(roof|dachaufsicht|da|t\/o\s*roof|parapet)(?:$|[\s:_\-/0-9])/i;

/** Space names that represent service shafts, plenums or crawl/attic voids. */
export const NON_WALKABLE_SPACE_NAME =
  /\b(schacht|shaft|duct ?space|plenum|crawl ?space|roof ?void|attic ?void|dachboden|spitzboden)\b/i;

/** Space names that are never walkable rooms even when a hallway door sits beside the shaft wall. */
export const ALWAYS_NON_WALKABLE_SPACE_NAME = /\b(schacht|shaft|duct ?space|plenum)\b/i;

/** Minimum standing headroom (m) under a roof shell or inside a doorless space. */
export const DEFAULT_MIN_HEADROOM = 1.8;

/** Maximum vertical distance (m) from a declared walkable storey elevation for a floor slab. */
export const DEFAULT_STOREY_STEP = 0.45;

/**
 * Classify an IFC element candidate for the walkable graph.
 *
 * Returns `{ walkable, bucket, landing, trueRoof }`:
 * - `bucket`: "floor" | "roof" | "ceiling" | "stair" | "drop"
 * - `landing`: true for IfcSlab PredefinedType=LANDING (exempt from storey-elevation cut)
 * - `trueRoof`: true for IfcRoof and elements typed ROOF (used for headroom checks;
 *   roof-named NOTDEFINED slabs still move to fire roofs without clipping ground terraces,
 *   and so does a ROOFING covering, which lies on the slab it covers)
 */
export function classifyWalkableElement({ type = "", predefinedType = "", predefined = "", name = "", objectType = "" } = {}) {
  const cls = String(type || "").toUpperCase();
  const pre = String(predefinedType || predefined || "").toUpperCase();
  const label = `${name || ""} ${objectType || ""}`.trim();

  if (!cls) {
    // Untyped synthetic geometry (e.g. unit tests passing plain triangle meshes).
    if (pre === "ROOF" || pre === "ROOFING") return { walkable: false, bucket: "roof", landing: false, trueRoof: true };
    if (pre === "CEILING") return { walkable: false, bucket: "ceiling", landing: false, trueRoof: false };
    if (label && ROOF_OR_CANOPY_NAME.test(label)) return { walkable: false, bucket: "roof", landing: false, trueRoof: false };
    return { walkable: true, bucket: "floor", landing: pre === "LANDING", trueRoof: false };
  }

  if (/^IFCROOF/i.test(cls)) {
    return { walkable: false, bucket: "roof", landing: false, trueRoof: true };
  }

  if (/^IFC(STAIR|RAMP)/i.test(cls)) {
    return { walkable: true, bucket: "stair", landing: false, trueRoof: false };
  }

  if (/^IFCCOVERING/i.test(cls)) {
    if (pre === "FLOORING") return { walkable: true, bucket: "floor", landing: false, trueRoof: false };
    if (pre === "CEILING") return { walkable: false, bucket: "ceiling", landing: false, trueRoof: false };
    // Not a ceiling for standing height: laid 5 cm or more thick on a terrace's slab, it took that floor away.
    if (pre === "ROOFING") return { walkable: false, bucket: "roof", landing: false, trueRoof: false };
    return { walkable: false, bucket: "drop", landing: false, trueRoof: false };
  }

  if (/^IFCSLAB/i.test(cls)) {
    if (pre === "ROOF") return { walkable: false, bucket: "roof", landing: false, trueRoof: true };
    // The file's own word goes before the name: a slab typed FLOOR and named "Roof terrace" is walked on,
    // and without it the door onto it opened onto nothing and counted as a way out.
    const stated = pre === "FLOOR" || pre === "BASESLAB" || pre === "LANDING";
    if (!stated && label && ROOF_OR_CANOPY_NAME.test(label)) return { walkable: false, bucket: "roof", landing: false, trueRoof: false };
    return { walkable: true, bucket: "floor", landing: pre === "LANDING", trueRoof: false };
  }

  if (/^IFCPLATE/i.test(cls)) {
    if (pre === "ROOF") return { walkable: false, bucket: "roof", landing: false, trueRoof: true };
    if (label && ROOF_OR_CANOPY_NAME.test(label)) return { walkable: false, bucket: "roof", landing: false, trueRoof: false };
    if (pre === "CURTAIN_PANEL" || (label && NON_FLOOR_PLATE_NAME.test(label))) {
      return { walkable: false, bucket: "drop", landing: false, trueRoof: false };
    }
    return { walkable: true, bucket: "floor", landing: false, trueRoof: false };
  }

  return { walkable: true, bucket: "floor", landing: false, trueRoof: false };
}

/**
 * Walkable storey elevations from declared IFC storeys (already in the geometry
 * frame). Roof datum storeys ("Roof", "Roof - Main", "DA") are excluded unless
 * a door or stair reaches that level within `accessBand` metres.
 */
export function walkableStoreyElevations(storeys, accessHeights = [], { accessBand = 0.6 } = {}) {
  if (!Array.isArray(storeys) || !storeys.length) return [];
  const elevs = [];
  for (const s of storeys) {
    const elev = typeof s === "number" ? s : Number(s?.elevation);
    if (!Number.isFinite(elev)) continue;
    const name = typeof s === "number" ? "" : String(s?.name || "");
    if (name && ROOF_STOREY_NAME.test(name)) {
      const reached = accessHeights.some((h) => Math.abs(h - elev) <= accessBand);
      if (!reached) continue;
    }
    elevs.push(elev);
  }
  elevs.sort((a, b) => a - b);
  const unique = [];
  for (const e of elevs) {
    if (!unique.length || Math.abs(e - unique[unique.length - 1]) > 1e-3) unique.push(e);
  }
  return unique;
}

/**
 * Uniform 2D plan grid over triangle meshes for vertical height and space-floor
 * queries along arbitrary `up`, `h0`, `h1` axes.
 */
export class SurfaceHeightGrid {
  constructor(meshes, { up = 1, h0 = 0, h1 = 2, cell = 2.0 } = {}) {
    this.up = up;
    this.h0 = h0;
    this.h1 = h1;
    this.cell = cell;
    this.tris = [];
    this.cells = new Map();
    this.empty = true;
    for (let mIdx = 0; mIdx < (meshes || []).length; mIdx += 1) {
      const m = meshes[mIdx];
      const p = m?.positions;
      const ix = m?.indices;
      if (!p || !ix) continue;
      const groupId = m.itemId ?? mIdx;
      for (let t = 0; t + 2 < ix.length; t += 3) {
        const a = ix[t] * 3;
        const b = ix[t + 1] * 3;
        const c = ix[t + 2] * 3;
        const au = p[a + h0], av = p[a + h1], ah = p[a + up];
        const bu = p[b + h0], bv = p[b + h1], bh = p[b + up];
        const cu = p[c + h0], cv = p[c + h1], ch = p[c + up];
        const den = (cu - au) * (bv - av) - (bu - au) * (cv - av);
        if (Math.abs(den) < 1e-8) continue;
        const id = this.tris.length;
        this.tris.push([au, av, ah, bu, bv, bh, cu, cv, ch, den, groupId]);
        const gx0 = Math.floor(Math.min(au, bu, cu) / cell);
        const gx1 = Math.floor(Math.max(au, bu, cu) / cell);
        const gz0 = Math.floor(Math.min(av, bv, cv) / cell);
        const gz1 = Math.floor(Math.max(av, bv, cv) / cell);
        for (let gx = gx0; gx <= gx1; gx += 1) {
          for (let gz = gz0; gz <= gz1; gz += 1) {
            const k = `${gx},${gz}`;
            let list = this.cells.get(k);
            if (!list) this.cells.set(k, (list = []));
            list.push(id);
          }
        }
      }
    }
    this.empty = this.tris.length === 0;
  }

  /** Lowest triangle height >= `hMin` at plan coordinate `(u, v)`, or Infinity. */
  minHeightAbove(u, v, hMin) {
    if (this.empty) return Infinity;
    const list = this.cells.get(`${Math.floor(u / this.cell)},${Math.floor(v / this.cell)}`);
    if (!list) return Infinity;
    let best = Infinity;
    for (let i = 0; i < list.length; i += 1) {
      const tri = this.tris[list[i]];
      const au = tri[0], av = tri[1], ah = tri[2];
      const bu = tri[3], bv = tri[4], bh = tri[5];
      const cu = tri[6], cv = tri[7], ch = tri[8];
      const den = tri[9];
      const s = ((u - au) * (bv - av) - (bu - au) * (v - av)) / den;
      const r = ((cu - au) * (v - av) - (u - au) * (cv - av)) / den;
      if (s >= -1e-5 && r >= -1e-5 && s + r <= 1 + 1e-5) {
        const hy = ah + s * (ch - ah) + r * (bh - ah);
        if (hy >= hMin && hy < best) best = hy;
      }
    }
    return best;
  }

  /**
   * Whether `(u, v, h)` lies on or inside the lower floor region of any single
   * indexed space volume: for some itemId, its vertical span `[lo, hi]` at
   * `(u, v)` satisfies `h >= lo - bottomTol && h <= hi - topClear` (so a canopy
   * sitting on top of a lower room's ceiling is not mistaken for that room's floor).
   */
  containsSpaceFloor(u, v, h, options) {
    return this.spaceFloorAt(u, v, h, options) !== null;
  }

  /** The itemId of that space, or null. */
  spaceFloorAt(u, v, h, { bottomTol = 0.35, topClear = 0.5 } = {}) {
    if (this.empty) return null;
    const list = this.cells.get(`${Math.floor(u / this.cell)},${Math.floor(v / this.cell)}`);
    if (!list) return null;
    const spans = new Map();
    for (let i = 0; i < list.length; i += 1) {
      const tri = this.tris[list[i]];
      const au = tri[0], av = tri[1], ah = tri[2];
      const bu = tri[3], bv = tri[4], bh = tri[5];
      const cu = tri[6], cv = tri[7], ch = tri[8];
      const den = tri[9];
      const s = ((u - au) * (bv - av) - (bu - au) * (v - av)) / den;
      const r = ((cu - au) * (v - av) - (u - au) * (cv - av)) / den;
      if (s >= -1e-5 && r >= -1e-5 && s + r <= 1 + 1e-5) {
        const hy = ah + s * (ch - ah) + r * (bh - ah);
        const gid = tri[10];
        let span = spans.get(gid);
        if (!span) spans.set(gid, (span = [hy, hy]));
        else {
          if (hy < span[0]) span[0] = hy;
          if (hy > span[1]) span[1] = hy;
        }
      }
    }
    for (const [id, [lo, hi]] of spans) {
      if (hi - lo < 0.1) {
        // Flat footprint mesh (no volume top): match floor height directly.
        if (Math.abs(h - lo) <= bottomTol) return id;
      } else if (h >= lo - bottomTol && h <= hi - topClear) {
        return id;
      }
    }
    return null;
  }
}
