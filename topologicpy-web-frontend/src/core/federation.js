/**
 * A second IFC model beside the architecture: an MEP model's sprinklers and
 * ducts, or a structural model's beams (wiki/research/sprinkler-ifc-mep-2026-11-07.md
 * section 6). Discipline models are meant to share one frame, and usually
 * do; what goes wrong in practice is a different coordinate base at export,
 * a unit mismatch, TrueNorth written two ways, storeys that drift or are
 * named differently, and default georeferences (section 6.3). This module
 * works out how to place the second model in the first one's frame and
 * checks the pair as section 6.4 suggests:
 *
 *   1. length units, normalised to metres (the importer reads both in metres);
 *   2. the site's world placement, origin and rotation;
 *   3. TrueNorth, as metadata only: geometry follows placements;
 *   4. an IfcMapConversion in each: when both have one, in one coordinate
 *      system, the second model is aligned through them (the buildingSMART
 *      Simple-Scene files only line up this way); when only one has it, by
 *      placements, with a warning;
 *   5. storeys matched by height where the model stands, within a tolerance,
 *      not by name;
 *   6. how much of the second model's plan lies over the first's, and whether
 *      the two stand apart in height.
 *
 * Matrices are 4 x 4, column-major (three.js `elements`), as the viewer's
 * coordination matrices are. The IFC world frame is in metres with z up;
 * the viewer frame turns it to y up (x, z, -y), then applies the model's
 * coordination matrix (core/topologicExport.js frameChange).
 */

/** The identity, column-major. */
export const IDENTITY = Object.freeze([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

/** IFC (z up) to the viewer's y up: (x, y, z) to (x, z, -y). */
const TURN = [1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1];
const UNTURN = [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1];

/** a times b, both column-major. */
export function multiply(a, b) {
  const out = new Array(16).fill(0);
  for (let c = 0; c < 4; c += 1) {
    for (let r = 0; r < 4; r += 1) {
      let s = 0;
      for (let k = 0; k < 4; k += 1) s += a[k * 4 + r] * b[c * 4 + k];
      out[c * 4 + r] = s;
    }
  }
  return out;
}

/** The inverse of an affine matrix (a linear block and a translation), column-major. */
export function invertAffine(m) {
  const [a, b, c, d, e, f, g, h, i] = [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]];
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) throw new Error("A coordination matrix that cannot be inverted.");
  const inv = [
    (e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det,
    (f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det,
    (d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det,
  ];
  const t = [m[12], m[13], m[14]];
  const out = [inv[0], inv[3], inv[6], 0, inv[1], inv[4], inv[7], 0, inv[2], inv[5], inv[8], 0, 0, 0, 0, 1];
  for (let r = 0; r < 3; r += 1) out[12 + r] = -(inv[r * 3] * t[0] + inv[r * 3 + 1] * t[1] + inv[r * 3 + 2] * t[2]);
  return out;
}

/** A point through a column-major matrix. */
export function apply(m, [x, y, z]) {
  return [0, 1, 2].map((r) => m[r] * x + m[4 + r] * y + m[8 + r] * z + m[12 + r]);
}

/**
 * IfcMapConversion as a matrix from the IFC world frame in metres to the
 * projected CRS: E = Eastings + s (a x - b y), N = Northings + s (b x + a y),
 * H = OrthogonalHeight + s z, with (a, b) the unit x axis and s the Scale per
 * file length unit, here per metre (Scale / the file's metres per unit).
 */
export function mapMatrix(map, lengthScale = 1) {
  const n = Math.hypot(map.xAxisAbscissa, map.xAxisOrdinate) || 1;
  const a = map.xAxisAbscissa / n, b = map.xAxisOrdinate / n;
  const s = (map.scale || 1) / (lengthScale || 1);
  return [s * a, s * b, 0, 0, -s * b, s * a, 0, 0, 0, 0, s, 0, map.eastings, map.northings, map.height, 1];
}

/**
 * The second model's size through the two map conversions, as a share of its
 * own: 1 where both give their scale and units rightly. Null without both.
 */
export function mapScale(main, linked) {
  const a = main?.frame?.map, b = linked?.frame?.map;
  if (!a || !b) return null;
  return ((b.scale || 1) / (linked.lengthScale || 1)) / ((a.scale || 1) / (main.lengthScale || 1));
}

/** Geographic systems: their coordinates are degrees, so a conversion in metres cannot use them. */
const DEGREES_CRS = new Set(["4326", "4258", "4979", "4269"]);
/** The EPSG code a coordinate system's name holds ("EPSG:25832", "urn:ogc:def:crs:EPSG::25832"), or that of the UTM zone it names; null otherwise. */
function crsCode(name) {
  const text = String(name ?? "").trim();
  const code = /EPSG.*?(\d{4,6})/i.exec(text)?.[1] ?? /^\d{4,6}$/.exec(text)?.[0];
  if (code) return code;
  // Not the German "zE-N" kind, whose eastings start with the zone's number.
  const zone = /(ETRS ?89|WGS ?84).*UTM.*?(\d{1,2}) ?([NS])\b(?! *\(zE)/i.exec(text);
  if (!zone) return null;
  const south = zone[3].toUpperCase() === "S";
  return `${/ETRS/i.test(zone[1]) ? "258" : south ? "327" : "326"}${zone[2].padStart(2, "0")}`;
}
const crsName = (map) => String(map?.crs ?? "").trim() || "no CRS name";

/** Whether two conversions name one coordinate system, by code where both hold one; a missing name is not a difference. */
export function sameSystem(a, b) {
  const [u, v] = [a, b].map((m) => String(m?.crs ?? "").trim().toUpperCase().replace(/\s+/g, " "));
  if (!u || !v) return true;
  const [p, q] = [crsCode(u), crsCode(v)];
  return p && q ? p === q : u === v;
}

/** Within this (m) of the other file's place, a conversion at 0, 0 is the start of a site's own grid. */
const SITE_GRID = 10000;

/**
 * The two files' map conversions, each where it says a place: null for one in
 * degrees, and for one at 0, 0 (a default some tools write; no building stands
 * there) unless the other file, in the same system, lies near it.
 */
export function placesOnMap(main, linked) {
  const maps = [main, linked].map((s) => s?.frame?.map ?? null);
  const nought = (m) => !m.eastings && !m.northings;
  const [a, b] = maps;
  const siteGrid = a && b && !(nought(a) && nought(b)) && sameSystem(a, b) && Math.hypot(a.eastings - b.eastings, a.northings - b.northings) < SITE_GRID;
  return maps.map((m) => (!m || DEGREES_CRS.has(crsCode(m.crs)) || (nought(m) && !siteGrid) ? null : m));
}

/** Two buildings on one map are drawn at one size, but for the map's own small scale factor. */
const sameSize = (scale) => Number.isFinite(scale) && Math.abs(scale - 1) <= 0.01;

/**
 * How the second model goes into the first one's IFC frame: through the two
 * map conversions when both files have one, else as they are (the placements
 * already share a frame when the models were exported alike). Also as they are
 * where the conversions would change its size (a millimetre file that leaves
 * its Scale out was drawn a thousand times too large, and called aligned),
 * where they name two coordinate systems, whose numbers are not one map's, and
 * where one of them is a default at 0, 0.
 *
 * @returns {{how: "map conversions" | "placements", relative: number[]}}
 *          relative maps the second model's IFC world (metres, z up) to the first's
 */
export function alignment(main, linked) {
  const [a, b] = placesOnMap(main, linked);
  if (a && b && sameSystem(a, b) && sameSize(mapScale(main, linked))) {
    const relative = multiply(invertAffine(mapMatrix(a, main.lengthScale)), mapMatrix(b, linked.lengthScale));
    return { how: "map conversions", relative };
  }
  return { how: "placements", relative: [...IDENTITY] };
}

/**
 * The matrix to give the second model's object in the viewer, so that it
 * sits in the first model's frame: C_main T R T^-1 C_linked^-1, where C are
 * the models' coordination matrices, T the turn to y up and R the IFC-frame
 * alignment. With R the identity this is what That Open's own
 * coordination does for a translation (FragmentsModels autoCoordinate).
 */
export function linkMatrix(coordinationMain, coordinationLinked, relative = IDENTITY) {
  const main = coordinationMain?.length === 16 ? coordinationMain : IDENTITY;
  const linked = coordinationLinked?.length === 16 ? coordinationLinked : IDENTITY;
  return multiply(multiply(multiply(multiply(main, TURN), relative), UNTURN), invertAffine(linked));
}

const degrees = (v) => (Math.atan2(v[1], v[0]) * 180) / Math.PI;
const angleBetween = (u, v) => {
  let d = degrees(u) - degrees(v);
  while (d > 180) d -= 360;
  while (d <= -180) d += 360;
  return d;
};
const fixed = (v, n = 2) => Number(v).toFixed(n);
const UNIT_NAMES = [[1, "metres"], [0.001, "millimetres"], [0.01, "centimetres"], [0.3048, "feet"], [0.0254, "inches"]];
const unitName = (scale) => UNIT_NAMES.find(([s]) => Math.abs(s - scale) < 1e-9)?.[1] ?? `${scale} m units`;

/**
 * Storeys paired by elevation (section 6.3 items 4 and 5): each storey of the
 * second model with the nearest of the first, within `tolerance` metres.
 * A storey with no placement reads its declared Elevation; when a file's
 * declared elevations fit the first model better unscaled (the NIBS MEP
 * exports give metres in a millimetre file), they are read so, and said so.
 * `placed` turns a height of the second file into the first one's: the storeys
 * are compared where the model stands, not as its file numbers them.
 * `better`: the shift up (m) of the whole second model that would match more
 * storeys and lose none of the names that agree (or agree on more names and
 * lose no storey), as {up, reached, named, sure}; null when none would. `sure`
 * when it matches two storeys or a name: a foundation model's one level can be
 * laid on any storey, which says nothing. `named`: more names agree there too.
 */
export function matchStoreys(mainStoreys = [], linkedStoreys = [], { tolerance = 0.3, lengthScale = 1, placed = (z) => z } = {}) {
  const levels = (list) => {
    const own = list.map((s) => s.elevation);
    const spread = Math.max(...own) - Math.min(...own);
    return list.length > 1 && !(spread > 0.5) && list.some((s) => Number.isFinite(s.declared)) ? list.map((s) => s.declared ?? s.elevation) : own;
  };
  const main = levels(mainStoreys);
  const pair = (values) =>
    linkedStoreys.map((s, k) => {
      const at = placed(values[k]);
      let best = -1, gap = Infinity;
      main.forEach((z, m) => {
        if (Math.abs(at - z) < gap) [best, gap] = [m, Math.abs(at - z)];
      });
      return { linked: s.name, main: best >= 0 ? mainStoreys[best].name : null, elevation: at, delta: best >= 0 ? at - main[best] : null, matched: gap <= tolerance };
    });
  const own = levels(linkedStoreys);
  let pairs = pair(own);
  let rescaled = false;
  if (lengthScale !== 1 && linkedStoreys.some((s) => Number.isFinite(s.declared))) {
    const unscaled = linkedStoreys.map((s, k) => (Number.isFinite(s.declared) && own[k] === s.declared ? s.declared / lengthScale : own[k]));
    const other = pair(unscaled);
    // Scored by the first model's storeys reached: millimetres read as metres
    // collapse every storey onto the lowest one, which all "match".
    const reached = (list) => new Set(list.filter((p) => p.matched).map((p) => p.main)).size;
    if (reached(other) > reached(pairs)) {
      pairs = other;
      rescaled = true;
    }
  }
  // How many storeys meet, one to one, with the whole model `up` metres higher, and how many of those meet under their own name.
  const reach = (up) => {
    const met = new Set(), named = new Set();
    let mine = 0;
    for (const p of pairs) {
      let any = false;
      for (let m = 0; m < main.length; m += 1) {
        if (!(Math.abs(p.elevation + up - main[m]) <= tolerance)) continue;
        any = true;
        met.add(m);
        if (sameName(p.linked, mainStoreys[m].name)) named.add(m);
      }
      if (any) mine += 1;
    }
    return [Math.min(met.size, mine), named.size];
  };
  // Every shift that sets one storey on another, sorted: a shift matches no more storeys than there
  // are of these within the tolerance of it, so most need no pairing (120 storeys took 4 s without this).
  const shifts = Float64Array.from(pairs.flatMap((p) => main.map((z) => z - p.elevation))).sort();
  const below = (v) => {
    let lo = 0, hi = shifts.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (shifts[mid] < v) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };
  const near = tolerance + 1e-6;
  const now = reach(0);
  const tried = new Set();
  let better = null;
  for (const p of pairs) {
    for (const z of main) {
      const up = z - p.elevation;
      if (tried.has(up) || below(up + near) - below(up - near) < Math.max(now[0], better?.reached ?? 0)) continue;
      tried.add(up);
      const [met, names] = reach(up);
      if (met < now[0] || names < now[1] || met + names === now[0] + now[1]) continue;
      const gain = better ? met - better.reached || names - better.names || Math.abs(better.up) - Math.abs(up) : 1;
      if (gain > 0) better = { up, reached: met, names, named: names > now[1], sure: met >= 2 || names >= 1 };
    }
  }
  return { pairs, rescaled, better, reached: now[0] };
}

const sameName = (a, b) => Boolean(a && b) && String(a).trim().toLowerCase() === String(b).trim().toLowerCase();

/** How far apart (m) two boxes stand in height: 0 where they share some. */
export function heightGap(a, b) {
  return a && b ? Math.max(0, b.min[1] - a.max[1], a.min[1] - b.max[1]) : 0;
}

/** How much nearer (m) two boxes come, lowest and highest points together, with b moved up by `up`. */
function nearer(a, b, up) {
  const miss = (by) => Math.abs(b.min[1] + by - a.min[1]) + Math.abs(b.max[1] + by - a.max[1]);
  return miss(0) - miss(up);
}

/** Boxes farther apart in height than this (m) are not one building's parts: a foundation or a roof touches it. */
const APART = 2;

/**
 * How much the two plans (x, z in the viewer) share, as a share of the
 * smaller: a site-wide model holding the building (a service model with the
 * site's terrain, or one drawn larger) overlaps it fully. And the offset
 * between their centres.
 */
export function planOverlap(a, b) {
  if (!a || !b) return null;
  const w = Math.max(0, Math.min(a.max[0], b.max[0]) - Math.max(a.min[0], b.min[0]));
  const d = Math.max(0, Math.min(a.max[2], b.max[2]) - Math.max(a.min[2], b.min[2]));
  const plan = (box) => (box.max[0] - box.min[0]) * (box.max[2] - box.min[2]);
  const area = Math.max(1e-9, Math.min(plan(a), plan(b)));
  const centre = (box) => [0, 1, 2].map((k) => (box.min[k] + box.max[k]) / 2);
  const ca = centre(a), cb = centre(b);
  return { share: Math.min(1, (w * d) / area), offset: [ca[0] - cb[0], a.min[1] - b.min[1], ca[2] - cb[2]] };
}

/**
 * The checks of section 6.4 on a pair, after the second model has been
 * placed (its box is in the first one's viewer frame).
 *
 * @param main    {name, semantics, box}   the architecture
 * @param linked  {name, semantics, box}   the second model
 * @param {object} at  how it was placed: `how` and `relative` from alignment(), `moved` the shift
 *                     (viewer frame, m) it was moved by hand since
 * @returns {{status: "aligned" | "check" | "offset" | "no geometry", how, checks: Array<{id, status, text}>, storeys, offset}}
 *          status "offset" when the plans share less than half of the smaller, or the models stand
 *          apart in height; offset: the move that would set it on the first model, plan centre to plan
 *          centre and storey to storey, where one is needed
 */
export function federationCheck(main, linked, { how = "placements", relative = IDENTITY, moved = null, storeyTolerance = 0.3, placementTolerance = 0.05, angleTolerance = 0.5 } = {}) {
  const A = main.semantics || {}, B = linked.semantics || {};
  const checks = [];
  checks.push({
    id: "units",
    status: "ok",
    text: `Lengths in ${unitName(A.lengthScale ?? 1)} and ${unitName(B.lengthScale ?? 1)}; both read in metres`,
  });

  const sa = A.frame?.site, sb = B.frame?.site;
  if (how === "map conversions") {
    checks.push({ id: "placement", status: "ok", text: "Placed through the two map conversions, not the site placements" });
  } else if (sa && sb) {
    const shift = sa.origin.map((v, k) => sb.origin[k] - v);
    const turn = angleBetween(sb.xAxis, sa.xAxis);
    const same = Math.hypot(...shift) <= placementTolerance && Math.abs(turn) <= angleTolerance;
    checks.push({
      id: "placement",
      status: same ? "ok" : "warning",
      text: same
        ? "The sites are placed alike"
        : `The second site is placed ${fixed(shift[0])}, ${fixed(shift[1])}, ${fixed(shift[2])} m and ${fixed(turn, 1)} degrees from the first; its geometry is shown where its file puts it`,
    });
  } else {
    checks.push({ id: "placement", status: "cannot tell", text: `${sa ? linked.name : main.name} places no site: compared by the geometry below` });
  }

  const na = A.frame?.trueNorth, nb = B.frame?.trueNorth;
  if (na && nb) {
    const d = angleBetween(nb, na);
    checks.push({
      id: "north",
      status: Math.abs(d) <= angleTolerance ? "ok" : "note",
      text: Math.abs(d) <= angleTolerance ? "TrueNorth agrees" : `TrueNorth differs by ${fixed(d, 1)} degrees: metadata only, the geometry follows the placements`,
    });
  } else {
    checks.push({ id: "north", status: "note", text: na || nb ? "Only one file gives TrueNorth (metadata only)" : "Neither file gives TrueNorth" });
  }

  const [ma, mb] = placesOnMap(A, B);
  const size = mapScale(A, B);
  // Conversions given but not used: a default at 0, 0, or one in degrees.
  const unused = [[main, A, ma], [linked, B, mb]].filter(([, x, m]) => x.frame?.map && !m).map(([f, x]) => `${f.name} (${crsName(x.frame.map)})`);
  checks.push(
    ma && mb && !sameSystem(ma, mb)
      ? { id: "map", status: "warning", text: `The two map conversions are in different coordinate systems (${crsName(ma)}; ${crsName(mb)}), so their numbers cannot be compared: aligned by placements instead` }
      : ma && mb && !sameSize(size)
      ? {
          id: "map",
          status: "warning",
          text: `Both have a map conversion, but through them the second model would be ${size >= 1 ? `${fixed(size, size < 10 ? 2 : 0)} times larger` : `${fixed(1 / size, 1 / size < 10 ? 2 : 0)} times smaller`}: one of them gives its scale or unit wrongly. Aligned by placements instead`,
        }
      : ma && mb
      ? { id: "map", status: "ok", text: `Both have a map conversion (${crsName(ma)}; ${crsName(mb)}): aligned through them` }
      : ma || mb
        ? { id: "map", status: "warning", text: `Only ${ma ? main.name : linked.name} has a ${unused.length ? "usable " : ""}map conversion${unused.length ? ` (that of ${unused[0]} is at 0, 0 or in degrees, so it is no place)` : ""}: aligned by placements instead` }
        : { id: "map", status: "note", text: `Neither has a ${unused.length ? "usable " : ""}map conversion: aligned by placements` },
  );

  const up = moved?.[1] ?? 0;
  const { pairs, rescaled, better: found, reached } = matchStoreys(A.storeys || [], B.storeys || [], {
    tolerance: storeyTolerance,
    lengthScale: B.lengthScale ?? 1,
    placed: (z) => relative[10] * z + relative[14] + up,
  });
  // Where no more names agree at the other height, the two boxes must come nearer there as well: a well placed
  // model that lists a basement the first does not would meet one more storey a storey higher.
  const better = found && (found.named || !main.box || !linked.box || nearer(main.box, linked.box, found.up) > 0.5 * Math.abs(found.up)) ? found : null;
  const compared = pairs.length > 0 && A.storeys?.length > 0;
  if (compared) {
    // A storey below or above all of the first model's (a structural
    // model's foundation level) is expected; one between them is not.
    const levels = (A.storeys || []).map((s) => s.elevation);
    const inside = (p) => p.elevation > Math.min(...levels) - storeyTolerance && p.elevation < Math.max(...levels) + storeyTolerance;
    const missed = pairs.filter((p) => !p.matched && inside(p));
    const outside = pairs.filter((p) => !p.matched && !inside(p));
    const drift = Math.max(...pairs.filter((p) => p.matched).map((p) => Math.abs(p.delta)), 0);
    const renamed = pairs.filter((p) => p.matched && p.main !== p.linked).length;
    checks.push({
      id: "storeys",
      status: missed.length || !reached || better?.sure ? "warning" : "ok",
      text:
        (missed.length
          ? `${missed.length} of ${pairs.length} storeys match none within ${storeyTolerance} m (${missed.map((p) => p.linked).join(", ")})`
          : reached
            ? `${pairs.length - outside.length} of ${pairs.length} storeys match by height, within ${fixed(drift)} m`
            : "None of its storeys is at the height of one of the first model's") +
        (outside.length ? `; ${outside.map((p) => p.linked).join(", ")} ${outside.length > 1 ? "lie" : "lies"} outside the first model's storeys` : "") +
        (better?.sure ? `. It ${better.named ? "looks" : "may be"} ${fixed(Math.abs(better.up))} m too ${better.up > 0 ? "low" : "high"}: moved ${better.up > 0 ? "up" : "down"}, ${better.reached > reached ? `${better.reached} would match` : "their names would match too"}` : "") +
        (renamed ? `; ${renamed} named differently` : "") +
        (rescaled ? "; its storey elevations are in metres although its unit is not" : ""),
    });
  } else {
    checks.push({ id: "storeys", status: "cannot tell", text: `The ${pairs.length ? "first" : "second"} model has no storeys to match` });
  }

  const overlap = planOverlap(main.box, linked.box);
  if (overlap) {
    const ok = overlap.share >= 0.5;
    checks.push({
      id: "overlap",
      status: ok ? "ok" : "warning",
      text: ok
        ? `The plans overlap (${Math.round(overlap.share * 100)}% of the smaller)`
        : `The plans overlap by only ${Math.round(overlap.share * 100)}% of the smaller: the centres are ${fixed(Math.hypot(overlap.offset[0], overlap.offset[2]), 1)} m apart (a different coordinate base at export?)`,
    });
  } else {
    checks.push({
      id: "overlap",
      status: linked.box ? "cannot tell" : "warning",
      text: linked.box ? "No geometry to compare" : "The file has no geometry (a properties-only export): nothing in it can be placed or drawn",
    });
  }

  const gap = heightGap(main.box, linked.box);
  if (gap > APART) checks.push({ id: "height", status: "warning", text: `The models stand ${fixed(gap, 1)} m apart in height: nothing of one is at the level of the other` });
  if (moved) {
    checks.push({
      id: "moved",
      status: "warning",
      text: `Moved by hand ${moved.map((v) => fixed(v)).join(", ")} m: compare it with the drawings before trusting the sprinklers' places`,
    });
  }

  const planOff = Boolean(overlap && overlap.share < 0.5);
  // The vertical part of a move: storey to storey. A model's lowest point is
  // its ground only for a whole building: a sprinkler model's is under a
  // ceiling, and moved to the floor it lost its heads. So the lowest points are
  // used only where one model has no storeys and the two stand clear of each other.
  const apart = gap > APART;
  const rise = better && (better.sure || apart) ? better.up : !compared && apart && overlap ? overlap.offset[1] : 0;
  const offset = overlap && (planOff || rise !== 0) ? [planOff ? overlap.offset[0] : 0, rise, planOff ? overlap.offset[2] : 0] : null;
  const status = !linked.box ? "no geometry" : planOff || apart ? "offset" : checks.some((c) => c.status === "warning") ? "check" : "aligned";
  return { status, how, checks, storeys: pairs, offset };
}
