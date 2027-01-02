/**
 * What an IFC file says about egress that its geometry does not
 * (wiki/research/ifc-handling-survey-2026-10-27.md, items 1 and 2): which
 * doors are exits, and which slabs are roofs. One pass over the relations, no
 * geometry; at most 184 ms on the survey's 18 files. Also each door's declared
 * size and each IfcSpace's name, for the two-zone fire model (src/core/rooms.js),
 * and the sprinkler heads with their properties (sprinklerHeads below; their
 * positions come from the viewer, src/core/sprinklers.js).
 *
 * Exit doors, by the survey's measurements on 18 models:
 *   - Pset_DoorCommon.FireExit or .IsExternal TRUE: 5 of 18 files. The set is
 *     PSET_TYPEDRIVENOVERRIDE, so the occurrence's own value overrides its
 *     type's (FM_ARC has 8 doors typed FALSE but set TRUE on the occurrence).
 *   - else a door whose IfcRelSpaceBoundary is EXTERNAL: 8 of 18 files, and on
 *     the files with both signals every such door is also flagged.
 * FALSE is not evidence: ISSUE_159 sets IsExternal FALSE on all 47 doors.
 * Each door also says whether it is external (IsExternal TRUE or an EXTERNAL
 * boundary) whatever its FireExit, so the doors out of the building can be
 * told from fire exits inside it (exitDoors' `final`).
 *
 * @param api      a web-ifc IfcAPI with the model open
 * @param modelID  its model id
 * @param W        the web-ifc module (for the type constants)
 */
import { componentLabels } from "./route.js";
import { everyDoorExternal, everyDoorFireExit, outsideTest, sidesSay, standsHigh, streetLevel } from "./exitEvidence.js";
import { selfClosingRating } from "./doorStates.js";
import {
  FAN_NAME_RE,
  NOT_A_FAN_RE,
  SMOKE_DAMPER_NAME_RE,
  SMOKE_DAMPER_TYPES,
  SMOKE_EXTRACT_RE,
} from "./smokeControl.js";

const val = (a) => (a && typeof a === "object" && "value" in a ? a.value : a);
/** A property value that says no: false, 0, "No", "Nein", "None", "Not applicable" ("No 3" is a name). */
const saysNo = (v) => v === false || v === 0 || (typeof v === "string" && /^\s*(\.?f\.?|false|n|no|none|non|nein|kein|nej|nee|ei|0([.,]0+)?|-+|n\/?a|not\b.*|without\b.*|ohne\b.*|sans\b.*|no\s+[^\d\s].*|kein\w*\s.*)\s*$/i.test(v));
/** A property value that says nothing: empty, or a logical left unknown. */
const saysNothing = (v) => v === null || v === undefined || (typeof v === "string" && /^\s*(\.?u\.?|unknown|unset|undefined)?\s*$/i.test(v));
const truthy = (v) => v === true || v === "T" || v === ".T." || v === "TRUE" || v === 1;

export function ifcSemantics(api, modelID, W) {
  const ids = (type) => {
    const vec = api.GetLineIDsWithType(modelID, type, true);
    const out = new Array(vec.size());
    for (let i = 0; i < out.length; i += 1) out[i] = vec.get(i);
    return out;
  };
  // Each line is asked for many times (a door's property sets once for every flag read from them), and read from the file once.
  const lines = new Map();
  const line = (id) => {
    let l = lines.get(id);
    if (l === undefined) lines.set(id, (l = api.GetLine(modelID, id)));
    return l;
  };

  const ownSets = new Map();
  for (const r of ids(W.IFCRELDEFINESBYPROPERTIES)) {
    const rel = line(r);
    for (const o of rel.RelatedObjects || []) {
      const k = val(o);
      if (!ownSets.has(k)) ownSets.set(k, []);
      ownSets.get(k).push(val(rel.RelatingPropertyDefinition));
    }
  }
  const typeOf = new Map();
  for (const r of ids(W.IFCRELDEFINESBYTYPE)) {
    const rel = line(r);
    for (const o of rel.RelatedObjects || []) typeOf.set(val(o), val(rel.RelatingType));
  }
  // An unset value ($, null) says nothing, so it does not hide the type's
  // value: a door whose own FireExit was unset over a type set TRUE read as
  // no exit (review m12).
  const prop = (setIds, name) => {
    for (const p of setIds) {
      const set = line(p);
      if (!/DoorCommon/i.test(String(val(set?.Name) ?? ""))) continue;
      for (const h of set.HasProperties || []) {
        const property = line(val(h));
        if (val(property?.Name) !== name) continue;
        const value = val(property.NominalValue);
        if (value != null) return value;
      }
    }
    return undefined;
  };
  const doorProp = (door, name) => {
    const own = prop(ownSets.get(door) || [], name);
    if (own != null) return own;
    const type = typeOf.get(door);
    return type ? prop((line(type)?.HasPropertySets || []).map(val), name) : undefined;
  };

  const external = new Set();
  for (const r of ids(W.IFCRELSPACEBOUNDARY)) {
    const rel = line(r);
    const element = val(rel.RelatedBuildingElement);
    // EXTERNAL only: not EXTERNAL_FIRE (a party wall), _EARTH or _WATER.
    if (element && /^\.?EXTERNAL\.?$/.test(String(val(rel.InternalOrExternalBoundary) ?? "").trim())) external.add(element);
  }

  // OverallWidth and OverallHeight are in the file's length unit; widthM and
  // heightM are in metres (null when not given), for the two-zone fire model's
  // door flows (src/core/rooms.js).
  const scale = lengthScale(api, modelID, W, ids, line);
  const metres = (v) => (typeof v === "number" && v > 0 ? v * scale : null);
  const rating = (id) => {
    const v = doorProp(id, "FireRating");
    return v == null || String(v).trim() === "" ? null : String(v).trim();
  };
  // How a door opens: its own OperationType, else its type's. IFC2x3 has it on
  // the IfcDoorStyle only, and IFC4 exporters mostly leave the door's own empty
  // or NOTDEFINED, so every double door in the sample models read as one wide leaf.
  const said = (v) => {
    const word = String(val(v) ?? "").trim().replace(/^\.|\.$/g, "").toUpperCase();
    return word && word !== "NOTDEFINED" && word !== "USERDEFINED" ? word : null;
  };
  const operationOf = (id, door) => said(door.OperationType) ?? (typeOf.has(id) ? said(line(typeOf.get(id))?.OperationType) : null);
  // The frame and leaf sizes, where the file states them: IfcDoorLiningProperties
  // and IfcDoorPanelProperties on the door's type (or, rarely, on the door).
  const partsOf = (id) => {
    const lining = [], leaf = [], share = [], fixed = [];
    for (const p of [...(ownSets.get(id) || []), ...(typeOf.has(id) ? line(typeOf.get(id))?.HasPropertySets || [] : []).map(val)]) {
      const set = line(p);
      if (val(set?.LiningThickness) > 0) lining.push(metres(val(set.LiningThickness)));
      if (val(set?.PanelDepth) > 0) leaf.push(metres(val(set.PanelDepth)));
      if (val(set?.PanelWidth) > 0) {
        share.push(val(set.PanelWidth));
        fixed.push(said(set.PanelOperation) === "FIXEDPANEL");
      }
    }
    // Two leaves that make up the door: the wider one is the one to open, and never a fixed panel.
    const whole = share.length === 2 && Math.abs(share[0] + share[1] - 1) < 0.05 && !(fixed[0] && fixed[1]);
    return {
      lining: lining[0] ?? null,
      leaf: leaf.length ? Math.max(...leaf) : null,
      share: whole ? Math.max(...share.filter((_, i) => !fixed[i])) : null,
      fixed: fixed.includes(true),
    };
  };
  const doors = ids(W.IFCDOOR).map((id) => {
    const door = line(id);
    const operation = operationOf(id, door);
    let exit = null;
    if (truthy(doorProp(id, "FireExit"))) exit = "Pset_DoorCommon.FireExit";
    else if (truthy(doorProp(id, "IsExternal"))) exit = "Pset_DoorCommon.IsExternal";
    else if (external.has(id)) exit = "IfcRelSpaceBoundary.EXTERNAL";
    const width = val(door.OverallWidth) ?? null;
    const height = val(door.OverallHeight) ?? null;
    return {
      id,
      name: val(door.Name) ?? null,
      operation,
      width,
      height,
      // OverallWidth is the frame's; the clear width (code checks, door flow)
      // takes off the lining each side and, for swinging leaves, the thickness
      // of each leaf standing open: the file's sizes, else 50 and 40 mm.
      ...clearWidth(metres(width), operation, partsOf(id)),
      overallWidthM: metres(width),
      heightM: metres(height),
      exit,
      external: truthy(doorProp(id, "IsExternal")) || external.has(id),
      // For the "as built" doors of a Flamescapes run (core/doorStates.js).
      fireRating: rating(id),
      selfClosing: truthy(doorProp(id, "SelfClosing")) || selfClosingRating(rating(id)),
    };
  });
  // What the site and the building say the ground is above sea level, m (core/exitEvidence.js streetLevel).
  const refHeights = [[W.IFCBUILDING, "ElevationOfRefHeight"], [W.IFCSITE, "RefElevation"]].flatMap(([type, field]) =>
    typeof type === "number" ? ids(type).map((id) => val(line(id)?.[field])).filter((v) => v != null && v !== "" && Number.isFinite(Number(v))).map((v) => Number(v) * scale) : [],
  );
  const predefined = typedPredefined(W, ids, line, typeOf);
  const roofSlabs = ids(W.IFCSLAB).filter((s) => (predefined[s] ?? val(line(s).PredefinedType)) === "ROOF");
  // Room names, to say which room the two-zone model's fire is in.
  const spaces = ids(W.IFCSPACE).map((id) => {
    const space = line(id);
    return { id, name: val(space.Name) ?? null, longName: val(space.LongName) ?? null };
  });
  return {
    schema: api.GetModelSchema(modelID),
    doors,
    roofSlabs,
    predefined,
    storeys: storeys(api, modelID, W, ids, line),
    refHeights,
    spaces,
    sprinklers: sprinklerHeads(api, modelID, W, { ids, line, ownSets, typeOf }),
    materials: elementMaterials(api, modelID, W, { ids, line, typeOf, scale }),
    smokeControl: smokeControlDevices(api, modelID, W, { ids, line, ownSets, typeOf }),
    lengthScale: scale,
    frame: modelFrame(W, ids, line, scale),
  };
}

/** The classes the walkable rules and the cores sort by PredefinedType. */
const SORTED_BY_TYPE = ["IFCSLAB", "IFCPLATE", "IFCCOVERING", "IFCTRANSPORTELEMENT"];

/**
 * PredefinedTypes stated on an element's type and not on the element itself:
 * {element id: "ROOF"}. In IFC4 the type's value then applies, and an IFC2x3
 * plate has no such attribute of its own. Left unread, a flat roof typed ROOF
 * on its IfcSlabType was checked as an occupied floor.
 */
function typedPredefined(W, ids, line, typeOf) {
  const out = {};
  const says = (v) => (v && !/^(NOTDEFINED|USERDEFINED)$/i.test(String(v)) ? String(v).toUpperCase() : null);
  const ofType = new Map();
  for (const name of SORTED_BY_TYPE) {
    if (typeof W[name] !== "number") continue;
    for (const id of ids(W[name])) {
      const type = typeOf.get(id);
      if (!type) continue;
      if (!ofType.has(type)) ofType.set(type, says(val(line(type)?.PredefinedType)));
      const stated = ofType.get(type);
      if (!stated) continue;
      const own = line(id);
      const mine = val(own.PredefinedType) || val(own.OperationType);
      if (!mine || /^NOTDEFINED$/i.test(String(mine))) out[id] = stated;
    }
  }
  return out;
}

/** The same for a model already open, for the headless reader (tools/ifc-extract.mjs). */
export function predefinedByType(api, modelID, W) {
  const ids = (type) => {
    const vec = api.GetLineIDsWithType(modelID, type, true);
    return Array.from({ length: vec.size() }, (_, i) => vec.get(i));
  };
  const line = (id) => api.GetLine(modelID, id);
  const typeOf = new Map();
  for (const r of ids(W.IFCRELDEFINESBYTYPE)) {
    const rel = line(r);
    for (const o of rel.RelatedObjects || []) typeOf.set(val(o), val(rel.RelatingType));
  }
  return typedPredefined(W, ids, line, typeOf);
}

/**
 * Where the file puts its building, for federating a second model with it
 * (core/federation.js; MEP report section 6.4): the world placement of the
 * site and the building (origin in metres, x and z axes), the model
 * context's TrueNorth, and an IFC4 IfcMapConversion with its target CRS, in
 * metres: the conversion is written in the CRS's own unit (its MapUnit), which
 * is not always the metre.
 * Null where the file has none; a failed read is null too.
 */
function modelFrame(W, ids, line, scale) {
  const point = (id) => (id ? (line(id)?.Coordinates || []).map((c) => Number(val(c)) || 0) : null);
  const direction = (id) => (id ? (line(id)?.DirectionRatios || []).map((c) => Number(val(c)) || 0) : null);
  const unit = (v) => {
    const n = Math.hypot(...v);
    return n > 0 ? v.map((c) => c / n) : v;
  };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  // An IfcLocalPlacement chain composed into origin and axes (columns x, y, z).
  const world = (placementId) => {
    let o = [0, 0, 0], x = [1, 0, 0], y = [0, 1, 0], z = [0, 0, 1];
    const chain = [];
    for (let p = placementId, guard = 0; p && guard < 32; guard += 1) {
      const local = line(p);
      chain.push(local?.RelativePlacement ? line(val(local.RelativePlacement)) : null);
      p = val(local?.PlacementRelTo);
    }
    for (const axis of chain.reverse()) {
      if (!axis) continue;
      const loc = point(val(axis.Location)) || [0, 0, 0];
      const az = unit(direction(val(axis.Axis)) || [0, 0, 1]);
      const ref = direction(val(axis.RefDirection)) || [1, 0, 0];
      const ax = unit(cross(cross(az, ref), az));
      const ay = cross(az, ax);
      const apply = (v) => [0, 1, 2].map((r) => x[r] * v[0] + y[r] * v[1] + z[r] * v[2]);
      o = [0, 1, 2].map((r) => o[r] + apply([loc[0] || 0, loc[1] || 0, loc[2] || 0])[r]);
      [x, y, z] = [apply(ax), apply(ay), apply(az)];
    }
    return { origin: o.map((c) => c * scale), xAxis: x, zAxis: z };
  };
  const placed = (type) => {
    try {
      const id = ids(type)[0];
      const placement = id ? val(line(id).ObjectPlacement) : null;
      return placement ? world(placement) : null;
    } catch {
      return null;
    }
  };
  let trueNorth = null;
  try {
    for (const c of ids(W.IFCGEOMETRICREPRESENTATIONCONTEXT)) {
      const context = line(c);
      if (val(context.ContextType) && !/model/i.test(String(val(context.ContextType)))) continue;
      const north = direction(val(context.TrueNorth));
      if (north) {
        trueNorth = unit(north.slice(0, 2));
        break;
      }
    }
  } catch {
    trueNorth = null;
  }
  let map = null;
  try {
    const conversion = W.IFCMAPCONVERSION ? ids(W.IFCMAPCONVERSION)[0] : undefined;
    if (conversion) {
      const m = line(conversion);
      const crs = val(m.TargetCRS) ? line(val(m.TargetCRS)) : null;
      // Not given: taken as metres, as most files mean it.
      const mapUnit = crs && val(crs.MapUnit) ? unitScale(line(val(crs.MapUnit)), line) : null;
      const perUnit = mapUnit > 0 ? mapUnit : 1;
      map = {
        eastings: (Number(val(m.Eastings)) || 0) * perUnit,
        northings: (Number(val(m.Northings)) || 0) * perUnit,
        height: (Number(val(m.OrthogonalHeight)) || 0) * perUnit,
        xAxisAbscissa: val(m.XAxisAbscissa) == null ? 1 : Number(val(m.XAxisAbscissa)),
        xAxisOrdinate: val(m.XAxisOrdinate) == null ? 0 : Number(val(m.XAxisOrdinate)),
        scale: (val(m.Scale) == null ? 1 : Number(val(m.Scale))) * perUnit,
        crs: crs ? String(val(crs.Name) ?? "") : null,
      };
    }
  } catch {
    map = null;
  }
  return { site: placed(W.IFCSITE), building: placed(W.IFCBUILDING), trueNorth, map };
}

const PREFIXES = { EXA: 1e18, PETA: 1e15, TERA: 1e12, GIGA: 1e9, MEGA: 1e6, KILO: 1e3, HECTO: 1e2, DECA: 10, DECI: 1e-1, CENTI: 1e-2, MILLI: 1e-3, MICRO: 1e-6, NANO: 1e-9 };

/**
 * SI units per one `unit`: an SI unit by its prefix (squared or cubed for
 * SQUARE_ and CUBIC_ units), a conversion-based unit by its factor times the
 * scale of the unit the factor is given in, which can itself be
 * conversion-based (an inch defined as 1/12 foot read as 1/12 m, review
 * m12), a derived unit by the product of its elements' scales.
 */
function unitScale(unit, line, depth = 0) {
  if (!unit || depth > 8) return 1;
  const prefix = val(unit.Prefix);
  if (prefix !== undefined && prefix !== null) {
    const name = String(val(unit.Name) ?? "");
    return (PREFIXES[prefix] ?? 1) ** (/^SQUARE/.test(name) ? 2 : /^CUBIC/.test(name) ? 3 : 1);
  }
  const factor = unit.ConversionFactor ? line(val(unit.ConversionFactor)) : null;
  const value = val(factor?.ValueComponent);
  if (typeof value === "number" && value > 0) {
    return value * (factor.UnitComponent ? unitScale(line(val(factor.UnitComponent)), line, depth + 1) : 1);
  }
  if (Array.isArray(unit.Elements)) {
    let scale = 1;
    for (const ref of unit.Elements) {
      const element = line(val(ref));
      scale *= unitScale(line(val(element?.Unit)), line, depth + 1) ** (Number(val(element?.Exponent)) || 1);
    }
    return scale;
  }
  return 1;
}

/** The project's units (IfcUnitAssignment) by UnitType, as lines. */
function projectUnits(W, ids, line) {
  const units = new Map();
  for (const a of ids(W.IFCUNITASSIGNMENT)) {
    for (const ref of line(a).Units || []) {
      const unit = line(val(ref));
      const type = val(unit?.UnitType);
      if (type && !units.has(type)) units.set(type, unit);
    }
  }
  return units;
}

/** Metres per length unit of the file (IfcUnitAssignment): SI prefixes and
 *  conversion-based units such as the foot. */
export function lengthScale(api, modelID, W, ids, line) {
  return unitScale(projectUnits(W, ids, line).get("LENGTHUNIT"), line);
}

/** A sprinkler head's name, on its type or the occurrence (MEP report section 5.3, step 4). */
export const SPRINKLER_NAME = /sprinkler|pendent|pendant|upright|side ?wall|concealed/i;
/** Fire suppression terminals that are not heads. Revit's "Sprinkler - Pendent - Hosted" is not a hose. */
const NOT_A_HEAD = /hose ?reel|hydrant|breeching/i;
const OTHER_TERMINALS = new Set(["HOSEREEL", "FIREHYDRANT", "BREECHINGINLET", "SPRINKLERDEFLECTOR", "FIREMONITOR"]);
const SPRINKLER_PSET = /^Pset_FireSuppressionTerminalTypeSprinkler$/i;
const REVIT_PSET = /revit.*fire ?protection/i;
/** Bulb colours (NFPA 13 temperature-rating table; codes report rows 50 and 51), °C. */
const BULB_C = { ORANGE: 57, RED: 68, YELLOW: 79, GREEN: 93, BLUE: 141, MAUVE: 182, PURPLE: 182 };
/** L/(min bar^1/2) per gpm/psi^1/2: 3.785411784 L per US gallon over √0.0689475729 bar per psi. */
const K_US = 3.785411784 / Math.sqrt(0.0689475729);
/** Revit's internal units, in which it writes plain IfcReal properties: feet, kelvin. */
const REVIT = { flowLpm: 0.028316846592 * 1000 * 60, pascal: 1 / 0.3048, squareMetre: 0.09290304 };

/**
 * The sprinkler heads (wiki/research/sprinkler-ifc-mep-2026-11-07.md,
 * sections 5.3, 5.5 and 5.9). Candidates are IfcFlowTerminal (IFC2x3) and
 * IfcFireSuppressionTerminal (IFC4 on). A head is one typed by an
 * IfcFireSuppressionTerminalType, or an IfcFireSuppressionTerminal, whose
 * PredefinedType is SPRINKLER; or, since every real export checked writes
 * NOTDEFINED, NOTDEFINED or USERDEFINED with the type's Name or ElementType
 * or the occurrence's Name or ObjectType naming a head (SPRINKLER_NAME) and
 * none naming a hose reel, hydrant or breeching inlet. Hose reels, hydrants,
 * breeching inlets, deflectors and monitors by enumeration are not heads. An
 * untyped IfcFlowTerminal counts only if its own name says "sprinkler":
 * "pendant" there may be a light.
 *
 * Properties, the occurrence's before its type's (PSET_TYPEDRIVENOVERRIDE),
 * the standard set before Revit's at each:
 *   activationC  Pset_FireSuppressionTerminalTypeSprinkler.ActivationTemperature
 *                (the project's temperature unit, kelvin by default), else its
 *                BulbLiquidColour/BulbLiquidColor; Revit "Temperature Rating" (kelvin)
 *   kFactor      DischargeCoefficient; Revit "K-Factor". Below 40 it is read as
 *                gpm/psi^1/2 (K5.6) and converted: metric K-factors start near 57
 *   response     Response QUICK or STANDARD; Revit "Response" only as text (its
 *                integer code is not documented)
 *   coverage     CoverageArea (m²); Revit "Coverage" only as an area (its integer
 *                code is an option, not an area)
 *   flowLpm      DischargeFlowRate; Revit "Flow" (ft³/s)
 *   pressureBar  ResidualFlowingPressure; Revit "Pressure Drop" (Revit's internal
 *                kg/(ft s²)), the pressure across the head
 * A plain IfcReal in a Revit set is in Revit's internal units; a typed measure
 * anywhere is in the project's. A property's own unit goes before either
 * (the K-factor's is not read). Each is null where the file says nothing.
 *
 * @returns {Array<{id, name, typeName, activationC, bulbUnread?, kFactor, response, coverage, flowLpm, pressureBar}>}
 *          bulbUnread: a bulb colour stated that does not say one temperature
 */
function sprinklerHeads(api, modelID, W, { ids, line, ownSets, typeOf }) {
  const FST = W.IFCFIRESUPPRESSIONTERMINAL;
  const FST_TYPE = W.IFCFIRESUPPRESSIONTERMINALTYPE;
  if (W.IFCFLOWTERMINAL === undefined && FST === undefined) return [];
  // Exact IfcFlowTerminal: in IFC4 the inherited query would bring every light,
  // outlet and sanitary terminal.
  const exact = (type) => {
    if (type === undefined) return [];
    const vec = api.GetLineIDsWithType(modelID, type, false);
    const out = new Array(vec.size());
    for (let i = 0; i < out.length; i += 1) out[i] = vec.get(i);
    return out;
  };
  const candidates = new Set([...exact(W.IFCFLOWTERMINAL), ...(FST === undefined ? [] : ids(FST))]);
  if (!candidates.size) return [];

  const units = projectUnits(W, ids, line);
  const scaleOf = (type) => unitScale(units.get(type), line);
  const temperatureUnit = () => degreesOf(units.get("THERMODYNAMICTEMPERATUREUNIT")) ?? "K";
  const scales = {
    area: scaleOf("AREAUNIT"),
    flow: scaleOf("VOLUMETRICFLOWRATEUNIT"),
    pressure: scaleOf("PRESSUREUNIT"),
  };

  const kindOf = (nominal) => String(nominal?.name ?? nominal?.label ?? "").toUpperCase();
  const numberOf = (nominal) => {
    const v = val(nominal);
    const x = typeof v === "number" ? v : typeof v === "string" && v.trim() !== "" ? Number(v) : NaN;
    return Number.isFinite(x) ? x : null;
  };
  // A property's own unit goes before the project's (IfcPropertySingleValue.Unit).
  const scaleFor = (unit, project) => (unit ? unitScale(unit, line) : project);
  const degreesOf = (unit) => {
    const name = String(val(unit?.Name) ?? "");
    return /CELSIUS|°\s*C\b/i.test(name) ? "C" : /FAHRENHEIT|°\s*F\b/i.test(name) ? "F" : /KELVIN/i.test(name) ? "K" : null;
  };
  const celsius = (v, unit) => {
    const c = unit === "C" ? v : unit === "F" ? ((v - 32) * 5) / 9 : v >= 200 ? v - 273.15 : v;
    return c >= 30 && c <= 400 ? c : null;
  };
  // Each field: the standard property names, the Revit ones, and the reading.
  // `revit` is true for a Revit set, where a plain number is in internal units.
  const FIELDS = {
    activationC: {
      std: ["ActivationTemperature"],
      revit: ["Temperature Rating"],
      read: (nominal, revit, unit) => {
        const v = numberOf(nominal);
        if (v == null) return null;
        const typed = /TEMPERATURE/.test(kindOf(nominal));
        // Its own unit first; one that is none of these says nothing.
        const degrees = unit ? degreesOf(unit) : revit && !typed ? "K" : temperatureUnit();
        return degrees && celsius(v, degrees);
      },
    },
    bulb: {
      std: ["BulbLiquidColour", "BulbLiquidColor"],
      revit: [],
      read: (nominal) => BULB_C[String(val(nominal) ?? "").toUpperCase()] ?? null,
    },
    bulbName: {
      std: ["BulbLiquidColour", "BulbLiquidColor"],
      revit: [],
      read: (nominal) => {
        const s = String(val(nominal) ?? "").trim();
        return s && !/^(other|notknown|unset|notdefined|userdefined)$/i.test(s) ? s.toLowerCase() : null;
      },
    },
    kFactor: {
      std: ["DischargeCoefficient"],
      revit: ["K-Factor"],
      read: (nominal) => {
        const v = numberOf(nominal);
        return v > 0 ? (v < 40 ? v * K_US : v) : null;
      },
    },
    response: {
      std: ["Response"],
      revit: ["Response"],
      read: (nominal) => {
        const v = val(nominal);
        if (typeof v !== "string") return null;
        return /quick|fast/i.test(v) ? "quick" : /standard/i.test(v) ? "standard" : null;
      },
    },
    coverage: {
      std: ["CoverageArea"],
      revit: ["Coverage"],
      read: (nominal, revit, unit) => {
        const kind = kindOf(nominal);
        if (/INTEGER/.test(kind)) return null;
        const v = numberOf(nominal);
        if (!(v > 0)) return null;
        return revit && !unit && !/MEASURE/.test(kind) ? v * REVIT.squareMetre : v * scaleFor(unit, scales.area);
      },
    },
    flowLpm: {
      std: ["DischargeFlowRate"],
      revit: ["Flow"],
      read: (nominal, revit, unit) => {
        const v = numberOf(nominal);
        if (!(v > 0)) return null;
        return revit && !unit && !/MEASURE/.test(kindOf(nominal)) ? v * REVIT.flowLpm : v * scaleFor(unit, scales.flow) * 60000;
      },
    },
    pressureBar: {
      std: ["ResidualFlowingPressure"],
      revit: ["Pressure Drop"],
      read: (nominal, revit, unit) => {
        const v = numberOf(nominal);
        if (!(v > 0)) return null;
        return (revit && !unit && !/MEASURE/.test(kindOf(nominal)) ? v * REVIT.pascal : v * scaleFor(unit, scales.pressure)) / 1e5;
      },
    },
  };

  // Property sets, read once each: {revit, props: Map name -> {value, unit}}, or null if not one of ours.
  const setCache = new Map();
  const readSet = (setId) => {
    if (setCache.has(setId)) return setCache.get(setId);
    const set = line(setId);
    const name = String(val(set?.Name) ?? "");
    let entry = null;
    if (SPRINKLER_PSET.test(name) || REVIT_PSET.test(name)) {
      const props = new Map();
      for (const h of set.HasProperties || []) {
        const p = line(val(h));
        const key = val(p?.Name);
        if (key != null && !props.has(key)) props.set(key, { value: p.NominalValue ?? p.EnumerationValues?.[0] ?? null, unit: p.Unit ? line(val(p.Unit)) : null });
      }
      entry = { revit: !SPRINKLER_PSET.test(name), props };
    }
    setCache.set(setId, entry);
    return entry;
  };
  const enumOf = (x) => String(val(x?.PredefinedType) ?? "").toUpperCase();
  const typeCache = new Map();
  const typeLine = (id) => {
    if (!typeCache.has(id)) typeCache.set(id, line(id));
    return typeCache.get(id);
  };
  const named = (...texts) => {
    const names = texts.map((t) => String(val(t) ?? "")).filter(Boolean);
    return names.some((t) => SPRINKLER_NAME.test(t)) && !names.some((t) => NOT_A_HEAD.test(t));
  };

  const heads = [];
  for (const id of candidates) {
    const typeId = typeOf.get(id);
    const type = typeId ? typeLine(typeId) : null;
    if (type && FST_TYPE !== undefined && type.type !== FST_TYPE) continue; // an air terminal, a light ...
    const occ = line(id);
    const fstClass = FST !== undefined && occ?.type === FST;
    let head;
    if (type || fstClass) {
      const own = enumOf(type);
      const kind = own && own !== "NOTDEFINED" && own !== "USERDEFINED" ? own : enumOf(occ);
      if (kind === "SPRINKLER") head = true;
      else if (OTHER_TERMINALS.has(kind)) head = false;
      else head = named(type?.Name, type?.ElementType, occ?.Name, occ?.ObjectType);
    } else {
      head = /sprinkler/i.test(String(val(occ?.Name) ?? "") + " " + String(val(occ?.ObjectType) ?? "")) && named(occ?.Name, occ?.ObjectType);
    }
    if (!head) continue;

    // The occurrence's sets first, then its type's; at each, the standard set before Revit's.
    const own = (ownSets.get(id) || []).map(readSet).filter(Boolean);
    const typed = typeId ? [...(type?.HasPropertySets || []).map(val), ...(ownSets.get(typeId) || [])].map(readSet).filter(Boolean) : [];
    const ordered = [own, typed].flatMap((group) => [...group.filter((e) => !e.revit), ...group.filter((e) => e.revit)]);
    const field = (name) => {
      const spec = FIELDS[name];
      for (const entry of ordered) {
        for (const key of entry.revit ? spec.revit : spec.std) {
          if (!entry.props.has(key)) continue;
          const { value, unit } = entry.props.get(key);
          const v = spec.read(value, entry.revit, unit);
          if (v != null) return v;
        }
      }
      return null;
    };
    const activationC = field("activationC") ?? field("bulb");
    const bulbUnread = activationC == null ? field("bulbName") : null;
    heads.push({
      id,
      name: val(occ?.Name) ?? null,
      typeName: val(type?.Name) ?? val(occ?.ObjectType) ?? null,
      activationC,
      // A bulb colour that does not say one temperature (black stands for several): the card names it.
      ...(bulbUnread ? { bulbUnread } : {}),
      kFactor: field("kFactor"),
      response: field("response"),
      coverage: field("coverage"),
      flowLpm: field("flowLpm"),
      pressureBar: field("pressureBar"),
    });
  }
  return heads;
}

/**
 * Storeys with their absolute height in metres: the z of the storey's local
 * placement chain (no tilt assumed), in the file's IFC frame (strategy 5 of
 * the survey; the viewer adds its coordination matrix's vertical shift). Floor
 * heights read from slab geometry collapse to one level on the dental clinic,
 * Office A and example.ifc, which declare 4, 3 and 2 storeys.
 */
function storeys(api, modelID, W, ids, line) {
  const scale = lengthScale(api, modelID, W, ids, line);
  return ids(W.IFCBUILDINGSTOREY).map((id) => {
    const storey = line(id);
    let z = 0;
    let placement = val(storey.ObjectPlacement);
    for (let guard = 0; placement && guard < 32; guard += 1) {
      const local = line(placement);
      const axis = local?.RelativePlacement ? line(val(local.RelativePlacement)) : null;
      const location = axis?.Location ? line(val(axis.Location)) : null;
      const c = location?.Coordinates || [];
      z += Number(val(c[2]) ?? 0) || 0;
      placement = val(local?.PlacementRelTo);
    }
    // The Elevation attribute too, for files that place no storey (the NIBS
    // MEP exports): federation matches storeys by it (core/federation.js).
    // Left empty (it is optional in IFC4) it is unknown, not 0 m.
    const raw = val(storey.Elevation);
    const declared = raw === null || raw === undefined || raw === "" ? NaN : Number(raw);
    return { id, name: val(storey.Name) ?? null, elevation: z * scale, declared: Number.isFinite(declared) ? declared * scale : null };
  });
}

/**
 * Fallback exits for the parts of the graph the flagged exits do not reach.
 * A model may flag only some of its exits: AdvancedProject flags one, in a
 * part holding 0.5% of the graph, so the rest had no way out. Each part
 * (connected with walls on) of at least 50 nodes and 2% of the graph that
 * holds no flagged exit gets the fallback doors standing in it.
 *
 * @param graph     {nodes, edges, blocked}, or null to skip
 * @param flagged   exit nodes from the flags
 * @param fallback  candidate nodes (doors with floor on one side)
 * @returns {number[]} the fallback nodes added
 */
export function exitsPerPart(graph, flagged, fallback) {
  if (!graph?.nodes || !fallback.length) return [];
  const { labels, sizes } = componentLabels(graph);
  const min = Math.max(50, 0.02 * labels.length);
  const served = new Set(flagged.map((n) => labels[n]));
  return fallback.filter((n) => !served.has(labels[n]) && sizes[labels[n]] >= min);
}

/**
 * The model's exit doors as graph nodes, in order of trust: the doors the IFC
 * marks as exits, plus doors with floor on one side in large parts of the
 * graph no flagged exit reaches (exitsPerPart) when the graph is given;
 * failing any flag, doors with walkable floor on one side only (73% recall
 * and 69% precision against the flags on five models).
 *
 * `final` holds the doors out of the building, for routing. A model may flag
 * the doors onto an escape route as fire exits too: the Vienna model flags 32
 * of its 81 doors, a flat's front door among them, so the nearest exit from a
 * flat was its own front door. Where the model says which doors are external,
 * the final exits are those at the level of the lowest (within STREET_BAND),
 * and the fire exits at any level that are external and open onto no
 * walkable floor (a fire escape to the outside, such as the Vienna model's
 * first-floor door at the back). An external door above street level with
 * floor beyond it opens onto a balcony or terrace and is left out. Large parts
 * of the graph none of these reaches keep their exits; a model that says
 * nothing about external doors keeps the exits above.
 *
 * `doubtful` holds doors that may lead out or may not, which none of the lists
 * above has (exitEvidence.js), each with what the file says of it (`door`) and its `why`:
 * - "high": not flagged, floor on one side only, and on an upper storey. A
 *   balcony with no slab, a French window and an outside stair the model
 *   lacks all look like this;
 * - "rooms": marked external at street level, with a room indoors on each side
 *   (a file may give the mark to a door type used indoors too);
 * - "marked": marked external in a file that marks nearly every door so, with
 *   floor on both sides and nothing to show that one of them is outdoors;
 * - "street": on the storey above the lowest outside doors, in a file that does
 *   not say which of the two is at the street.
 *
 * @param graphDoors  the graph's doors, [{itemId, node, sides}] (lattice.js doorReport)
 * @param semantics   ifcSemantics output, or null
 * @param graph       {nodes, edges, blocked, upAxis, agentHeight, levelShift}: levelShift is what the
 *                    model's heights are raised by in the graph (its coordination shift), when known
 * @returns {{nodes: number[], doors: object[], source: string|null, final: number[], finalSource: string|null,
 *            streetElevation: number|null, doubtful: Array<{node: number, itemId: number, why: string, door: object|null}>}}
 */
export function exitDoors(graphDoors, semantics, graph = null) {
  const doors = graphDoors || [];
  const marked = new Map((semantics?.doors || []).filter((d) => d.exit).map((d) => [d.id, d]));
  const roomNames = new Map((semantics?.spaces || []).map((s) => [s.id, s.longName || s.name]));
  const openAir = (d) => d.sides?.[0] === 0 || d.sides?.[1] === 0;
  // A door to a lift or a shaft has floor on one side only too, but a room on both.
  const oneSided = doors.filter((d) => d.node >= 0 && openAir(d) && sidesSay(d, roomNames) !== "inside");
  const outside = new Set((semantics?.doors || []).filter((d) => d.external).map((d) => d.id));
  const external = doors.filter((d) => d.node >= 0 && outside.has(d.itemId));
  const up = { x: 0, y: 1, z: 2 }[graph?.upAxis || "y"];
  const lift = graph?.agentHeight || 0;
  const height = (v) => graph.nodes[v * 3 + up];
  const facing = external.length ? external : oneSided;
  const lowest = graph?.nodes && facing.length ? Math.min(...facing.map((d) => height(d.node))) : null;
  const level = lowest === null ? null : streetLevel(semantics, graph, facing.map((d) => height(d.node)));
  const doubts = new Map();
  const doubt = (d, why) => doubts.has(d.node) || doubts.set(d.node, { node: d.node, itemId: d.itemId, why, door: (semantics?.doors || []).find((q) => q.id === d.itemId) ?? null });
  // Not flagged, and on an upper storey with no floor beyond it.
  const high = (d) => lowest !== null && !marked.has(d.itemId) && openAir(d) && standsHigh(graph, d.node, (level?.street ?? lowest) + STREET_BAND);
  let chosen = doors.filter((d) => d.node >= 0 && marked.has(d.itemId));
  let source = null;
  if (chosen.length) {
    const sources = new Set(chosen.map((d) => marked.get(d.itemId).exit));
    source = sources.size === 1 ? [...sources][0] : "the model's exit flags";
    const added = exitsPerPart(graph, chosen.map((d) => d.node), oneSided.map((d) => d.node));
    if (added.length) {
      const extra = new Set(added);
      chosen = [...chosen, ...oneSided.filter((d) => extra.has(d.node))];
      source = `${source}, and doors with floor on one side in parts with no flagged exit`;
    }
  } else {
    chosen = oneSided;
    if (chosen.length) source = "doors with floor on one side";
  }
  const upstairs = chosen.filter(high);
  if (upstairs.length) {
    for (const d of upstairs) doubt(d, "high");
    chosen = chosen.filter((d) => !doubts.has(d.node));
    if (source) source = `${source}, less ${upstairs.length} above street level with no floor beyond`;
  }
  const seen = new Set();
  const unique = chosen.filter((d) => !seen.has(d.node) && seen.add(d.node));
  const nodes = unique.map((d) => d.node);
  let final = nodes;
  let finalSource = null;
  let streetElevation = !external.length && level && nodes.length ? level.street - lift : null;
  if (external.length && graph?.nodes) {
    streetElevation = lowest - lift;
    // Street level is the storey streetLevel finds. A basement or lightwell
    // door below street does not remove the street doors. Without storeys, or
    // with no external door near that level, the lowest external door.
    let atStreet = (h) => h <= lowest + STREET_BAND;
    if (level && external.some((d) => Math.abs(height(d.node) - level.street) <= STREET_BAND)) {
      atStreet = (h) => Math.abs(h - level.street) <= STREET_BAND;
      streetElevation = level.street - lift;
    }
    // The mark is not enough where the door stands between two rooms, or where
    // nearly every door of the file has it. FireExit as well as external is the file
    // saying it twice, unless every door has that too.
    const everyDoor = everyDoorExternal(semantics);
    const fireSays = !everyDoorFireExit(semantics);
    const fire = (d) => fireSays && /FireExit/.test(String(marked.get(d.itemId)?.exit));
    const isOutside = everyDoor ? outsideTest(graph, roomNames) : null;
    // A file may mark only its balcony doors. Street doors with nothing beyond
    // them are then better ways out than marked doors that all stand upstairs.
    const plain = level && lowest > level.street + STREET_BAND ? oneSided.filter((d) => !outside.has(d.itemId) && Math.abs(height(d.node) - level.street) <= STREET_BAND) : [];
    const judge = (d) => {
      if (!outside.has(d.itemId) || fire(d)) return "out";
      if (sidesSay(d, roomNames) === "inside") return everyDoor ? "in" : "rooms";
      if (!everyDoor && !plain.length) return "out";
      if (everyDoor && !isOutside(d)) return "marked";
      if (!standsHigh(graph, d.node, (level?.street ?? lowest) + STREET_BAND)) return "out";
      return openAir(d) ? "high" : "in"; // upstairs, with floor beyond: a terrace
    };
    const verdicts = new Map([...external, ...unique].map((d) => [d, judge(d)]));
    const says = (d, ...words) => words.includes(verdicts.get(d));
    const street = external.filter((d) => atStreet(height(d.node)));
    let out = external.filter((d) => (atStreet(height(d.node)) && says(d, "out")) || (openAir(d) && fire(d)));
    // With no better way out at the street, or in a part below, a door the file marks is still one.
    if (!out.length && !everyDoor && !plain.length) out = street;
    const leave = [...new Set([...plain, ...out].map((d) => d.node))];
    const elsewhere = new Set(exitsPerPart(graph, leave, nodes));
    const others = unique.filter((d) => elsewhere.has(d.node));
    const sure = [...leave, ...others.filter((d) => says(d, "out")).map((d) => d.node)];
    final = [...sure, ...exitsPerPart(graph, sure, others.filter((d) => says(d, "rooms")).map((d) => d.node))];
    finalSource = everyDoor
      ? "doors with nothing or open air beyond them, as the file marks nearly every door external"
      : plain.length
        ? "street doors with floor on one side, as the doors marked external are all higher up"
        : "external doors at street level and fire exits to the open air";
    if (plain.length) streetElevation = level.street - lift;
    const settled = new Set(final);
    for (const d of [...street, ...others]) if (!settled.has(d.node) && says(d, "high", "rooms", "marked")) doubt(d, verdicts.get(d));
    if (level && level.other !== null) for (const d of external) if (!settled.has(d.node) && says(d, "out") && Math.abs(height(d.node) - level.other) <= STREET_BAND) doubt(d, "street");
  }
  return {
    nodes,
    doors: unique.map((d) => ({ itemId: d.itemId, node: d.node, name: marked.get(d.itemId)?.name ?? null })),
    source,
    final,
    finalSource,
    streetElevation,
    doubtful: [...doubts.values()],
  };
}

/** How far above the lowest external door (m) another still opens at street level. */
export const STREET_BAND = 1.5;

/**
 * Wall, slab, roof and covering material build-ups from IfcRelAssociatesMaterial
 * (IfcMaterialLayerSetUsage, IfcMaterialLayerSet, single IfcMaterial, lists,
 * constituent sets and profile sets), with type fallback via IfcRelDefinesByType
 * and parent fallback via IfcRelAggregates. Thicknesses are scaled to metres by
 * the model's lengthScale and kept in the IFC file's layer order.
 *
 * Returns a plain JSON-serializable map { [elementId]: record } cached with
 * semantics in IndexedDB (lib/fragmentCache.js).
 */
function elementMaterials(api, modelID, W, { ids, line, typeOf, scale }) {
  if (!W.IFCRELASSOCIATESMATERIAL) return {};
  const targetIds = new Set();
  for (const typeCode of [
    W.IFCWALL,
    W.IFCWALLSTANDARDCASE,
    W.IFCCURTAINWALL,
    W.IFCSLAB,
    W.IFCROOF,
    W.IFCCOVERING,
    W.IFCBUILDINGELEMENTPART,
  ]) {
    if (!typeCode) continue;
    for (const id of ids(typeCode)) targetIds.add(id);
  }
  if (!targetIds.size) return {};

  const typeCodeOf = (id, rec) => {
    if (rec && rec.type != null) return rec.type;
    if (typeof api.GetLineType === "function") {
      try {
        return api.GetLineType(modelID, id);
      } catch {
        return null;
      }
    }
    return null;
  };
  const nameOf = (id) => {
    if (!id) return null;
    try {
      return val(line(id)?.Name) ?? null;
    } catch {
      return null;
    }
  };
  const describe = (id, depth = 0, directionSense = null) => {
    if (!id || depth > 3) return null;
    let rec;
    try {
      rec = line(id);
    } catch {
      return null;
    }
    if (!rec) return null;
    const tc = typeCodeOf(id, rec);
    if (W.IFCMATERIAL && tc === W.IFCMATERIAL) {
      const name = val(rec.Name) ?? null;
      return { kind: "material", name, layers: null, materials: name ? [name] : [] };
    }
    if (W.IFCMATERIALLAYERSETUSAGE && tc === W.IFCMATERIALLAYERSETUSAGE) {
      const dir = val(rec.DirectionSense) ?? directionSense;
      return describe(val(rec.ForLayerSet), depth + 1, dir);
    }
    if (W.IFCMATERIALLAYERSET && tc === W.IFCMATERIALLAYERSET) {
      const layers = (rec.MaterialLayers || [])
        .map((ref) => {
          const layer = line(val(ref));
          if (!layer) return null;
          const rawThickness = Number(val(layer.LayerThickness));
          return {
            name: nameOf(val(layer.Material)) ?? val(layer.Name) ?? null,
            thickness: Number.isFinite(rawThickness) ? rawThickness * scale : 0,
          };
        })
        .filter(Boolean);
      return {
        kind: "layerSet",
        name: val(rec.LayerSetName) ?? null,
        layers,
        materials: layers.map((l) => l.name),
        ...(directionSense ? { directionSense: String(directionSense) } : {}),
      };
    }
    if (W.IFCMATERIALLIST && tc === W.IFCMATERIALLIST) {
      const materials = (rec.Materials || []).map((ref) => nameOf(val(ref)));
      return { kind: "list", name: materials.filter(Boolean).join(", ") || null, layers: null, materials };
    }
    if (W.IFCMATERIALCONSTITUENTSET && tc === W.IFCMATERIALCONSTITUENTSET) {
      const materials = (rec.MaterialConstituents || []).map((ref) => nameOf(val(line(val(ref))?.Material)));
      return { kind: "constituents", name: val(rec.Name) ?? null, layers: null, materials };
    }
    if (W.IFCMATERIALPROFILESETUSAGE && tc === W.IFCMATERIALPROFILESETUSAGE) {
      return describe(val(rec.ForProfileSet), depth + 1, directionSense);
    }
    if (W.IFCMATERIALPROFILESET && tc === W.IFCMATERIALPROFILESET) {
      const materials = (rec.MaterialProfiles || []).map((ref) => nameOf(val(line(val(ref))?.Material)));
      return { kind: "profiles", name: val(rec.Name) ?? null, layers: null, materials };
    }
    return null;
  };

  const own = new Map();
  for (const r of ids(W.IFCRELASSOCIATESMATERIAL)) {
    const rel = line(r);
    let material = null;
    try {
      material = describe(val(rel?.RelatingMaterial));
    } catch {
      material = null;
    }
    if (!material) continue;
    for (const obj of rel.RelatedObjects || []) {
      const id = val(obj);
      if (id != null) own.set(id, material);
    }
  }

  const out = {};
  for (const id of targetIds) {
    const direct = own.get(id);
    if (direct) {
      out[id] = { ...direct, from: "element" };
      continue;
    }
    const typeId = typeOf.get(id);
    const typed = typeId != null ? own.get(typeId) : null;
    if (typed) out[id] = { ...typed, from: "type" };
  }

  // Decomposed parts (IfcRelAggregates) inherit their parent wall/slab/roof material if they have none.
  if (W.IFCRELAGGREGATES) {
    for (const r of ids(W.IFCRELAGGREGATES)) {
      const rel = line(r);
      const parentId = val(rel?.RelatingObject);
      const parentMat = parentId != null ? out[parentId] : null;
      if (!parentMat) continue;
      for (const obj of rel.RelatedObjects || []) {
        const partId = val(obj);
        if (partId != null && !out[partId]) out[partId] = { ...parentMat, from: "parent" };
      }
    }
  }

  return out;
}

/**
 * Fans, fire/smoke dampers, and smoke-extract air terminals from the IFC
 * (TASK-037 Step 1), supporting both IFC4 classes (IfcFan, IfcDamper,
 * IfcAirTerminal) and IFC2x3 base classes typed by IfcFanType, IfcDamperType,
 * or IfcAirTerminalType. Cached with model semantics so the run card can tell
 * the user when smoke-control hardware is present but not simulated.
 */
function smokeControlDevices(api, modelID, W, { ids, line, ownSets, typeOf }) {
  const exact = (type) => {
    if (type === undefined) return [];
    const vec = api.GetLineIDsWithType(modelID, type, false);
    const out = new Array(vec.size());
    for (let i = 0; i < out.length; i += 1) out[i] = vec.get(i);
    return out;
  };
  const safeLine = (id) => {
    if (!id) return null;
    try {
      return line(id);
    } catch {
      return null;
    }
  };
  const enumOf = (rec) => String(val(rec?.PredefinedType) ?? "").toUpperCase();
  const typeCache = new Map();
  const typeLine = (id) => {
    if (!typeCache.has(id)) typeCache.set(id, safeLine(id));
    return typeCache.get(id);
  };

  const units = projectUnits(W, ids, line);
  const flowScale = unitScale(units.get("VOLUMETRICFLOWRATEUNIT"), line);

  const psetCache = new Map();
  const inspectSet = (setId) => {
    if (psetCache.has(setId)) return psetCache.get(setId);
    const set = safeLine(setId);
    if (!set) {
      psetCache.set(setId, null);
      return null;
    }
    const setName = String(val(set.Name) ?? "");
    // Smoke extract, as a property says it: yes, no, or nothing (null).
    let says = null;
    let smokeDamper = SMOKE_DAMPER_NAME_RE.test(setName);
    let nominalAirFlowM3s = null;
    const isFanPset = /Pset_FanTypeCommon/i.test(setName);
    for (const h of set.HasProperties || []) {
      const p = safeLine(val(h));
      if (!p) continue;
      const pName = String(val(p.Name) ?? "");
      const rawVal = p.NominalValue ?? p.EnumerationValues?.[0] ?? null;
      const v = val(rawVal);
      const sVal = typeof v === "string" ? v : "";
      // "Smoke extract: FALSE" says it is not one; an empty value says nothing.
      const no = saysNo(v);
      const yes = !no && !saysNothing(v);
      if ((yes && SMOKE_EXTRACT_RE.test(pName)) || (!no && SMOKE_EXTRACT_RE.test(sVal))) says = true;
      else if (no && SMOKE_EXTRACT_RE.test(pName)) says ??= false;
      if ((yes && SMOKE_DAMPER_NAME_RE.test(pName)) || (!no && SMOKE_DAMPER_NAME_RE.test(sVal))) smokeDamper = true;
      if (nominalAirFlowM3s === null && (isFanPset || /Fan/i.test(setName)) && /^NominalAirFlowRate$/i.test(pName)) {
        const num = typeof v === "number" ? v : typeof v === "string" && v.trim() !== "" ? Number(v) : NaN;
        // The property's own unit before the project's (IfcPropertySingleValue.Unit).
        if (Number.isFinite(num) && num > 0) nominalAirFlowM3s = num * (p.Unit ? unitScale(safeLine(val(p.Unit)), line) : flowScale);
      }
    }
    const entry = { says, named: SMOKE_EXTRACT_RE.test(setName), smokeDamper, nominalAirFlowM3s };
    psetCache.set(setId, entry);
    return entry;
  };

  const psetsFor = (id, typeId, typeRec) => {
    const own = ownSets.get(id) || [];
    const typed = typeId ? [...(typeRec?.HasPropertySets || []).map(val), ...(ownSets.get(typeId) || [])] : [];
    // The element's own word before its type's, and either before a set's name ("Smoke control").
    let says = null;
    let named = false;
    let smokeDamper = false;
    let nominalAirFlowM3s = null;
    for (const setIds of [own, typed]) {
      let here = null;
      for (const sid of setIds) {
        const info = inspectSet(sid);
        if (!info) continue;
        if (info.says !== null) here = here || info.says;
        if (info.named) named = true;
        if (info.smokeDamper) smokeDamper = true;
        if (nominalAirFlowM3s === null && info.nominalAirFlowM3s != null) nominalAirFlowM3s = info.nominalAirFlowM3s;
      }
      says ??= here;
    }
    return { smokeExtract: says ?? named, refused: says === false, smokeDamper, nominalAirFlowM3s };
  };

  const textsOf = (occ, typeRec) =>
    [occ?.Name, occ?.ObjectType, occ?.Description, typeRec?.Name, typeRec?.ElementType, typeRec?.Description]
      .map((x) => String(val(x) ?? ""))
      .filter(Boolean);

  const effectiveEnum = (occ, typeRec) => {
    const o = enumOf(occ);
    if (o && o !== "NOTDEFINED" && o !== "USERDEFINED") return o;
    const t = enumOf(typeRec);
    if (t && t !== "NOTDEFINED" && t !== "USERDEFINED") return t;
    return o || t || null;
  };

  // 1. Fans: IFC4 IfcFan, or IFC2x3 IfcFlowMovingDevice typed by IfcFanType (or named as a fan).
  const fanCandidates = new Set([
    ...(W.IFCFAN !== undefined ? ids(W.IFCFAN) : []),
    ...exact(W.IFCFLOWMOVINGDEVICE),
  ]);
  const fans = [];
  for (const id of fanCandidates) {
    const occ = safeLine(id);
    if (!occ) continue;
    const typeId = typeOf.get(id);
    const typeRec = typeId ? typeLine(typeId) : null;
    const isIfcFan = W.IFCFAN !== undefined && occ.type === W.IFCFAN;
    const isFanType = W.IFCFANTYPE !== undefined && typeRec?.type === W.IFCFANTYPE;
    const texts = textsOf(occ, typeRec);
    const untypedFan = !typeRec && texts.some((t) => FAN_NAME_RE.test(t)) && !texts.some((t) => NOT_A_FAN_RE.test(t));
    if (!isIfcFan && !isFanType && !untypedFan) continue;
    const pinfo = psetsFor(id, typeId, typeRec);
    const smokeExtract = pinfo.smokeExtract || texts.some((t) => SMOKE_EXTRACT_RE.test(t));
    fans.push({
      id,
      name: val(occ.Name) ?? null,
      typeName: val(typeRec?.Name) ?? val(typeRec?.ElementType) ?? null,
      predefinedType: effectiveEnum(occ, typeRec),
      smokeExtract,
      // The file says it is no smoke extract fan: never taken as one.
      ...(pinfo.refused && !smokeExtract ? { notSmokeExtract: true } : {}),
      nominalAirFlowM3s: pinfo.nominalAirFlowM3s,
    });
  }

  // 2. Smoke / fire dampers: IfcDamper or IfcFlowController+IfcDamperType with SMOKEDAMPER/FIREDAMPER/FIRESMOKEDAMPER
  //    (or USERDEFINED/NOTDEFINED explicitly named as a smoke/fire damper).
  const damperCandidates = new Set([
    ...(W.IFCDAMPER !== undefined ? ids(W.IFCDAMPER) : []),
    ...exact(W.IFCFLOWCONTROLLER),
  ]);
  const smokeDampers = [];
  for (const id of damperCandidates) {
    const occ = safeLine(id);
    if (!occ) continue;
    const typeId = typeOf.get(id);
    const typeRec = typeId ? typeLine(typeId) : null;
    const isIfcDamper = W.IFCDAMPER !== undefined && occ.type === W.IFCDAMPER;
    const isDamperType = W.IFCDAMPERTYPE !== undefined && typeRec?.type === W.IFCDAMPERTYPE;
    const texts = textsOf(occ, typeRec);
    const untypedDamper = !typeRec && texts.some((t) => SMOKE_DAMPER_NAME_RE.test(t));
    if (!isIfcDamper && !isDamperType && !untypedDamper) continue;
    const kind = effectiveEnum(occ, typeRec);
    const pinfo = psetsFor(id, typeId, typeRec);
    const byEnum = kind != null && SMOKE_DAMPER_TYPES.has(kind);
    const byText =
      (!kind || kind === "NOTDEFINED" || kind === "USERDEFINED") &&
      (pinfo.smokeDamper || texts.some((t) => SMOKE_DAMPER_NAME_RE.test(t)));
    if (!byEnum && !byText) continue;
    smokeDampers.push({
      id,
      name: val(occ.Name) ?? null,
      typeName: val(typeRec?.Name) ?? val(typeRec?.ElementType) ?? null,
      predefinedType: kind,
    });
  }

  // 3. Air terminals marked as smoke extract / exhaust by name, ObjectType, type, or property sets.
  const terminalCandidates = new Set([
    ...(W.IFCAIRTERMINAL !== undefined ? ids(W.IFCAIRTERMINAL) : []),
    ...exact(W.IFCFLOWTERMINAL),
  ]);
  const smokeTerminals = [];
  for (const id of terminalCandidates) {
    const occ = safeLine(id);
    if (!occ) continue;
    const typeId = typeOf.get(id);
    const typeRec = typeId ? typeLine(typeId) : null;
    if (W.IFCFIRESUPPRESSIONTERMINAL !== undefined && occ.type === W.IFCFIRESUPPRESSIONTERMINAL) continue;
    if (W.IFCFIRESUPPRESSIONTERMINALTYPE !== undefined && typeRec?.type === W.IFCFIRESUPPRESSIONTERMINALTYPE) continue;
    const isAirTerminal =
      (W.IFCAIRTERMINAL !== undefined && occ.type === W.IFCAIRTERMINAL) ||
      (W.IFCAIRTERMINALTYPE !== undefined && typeRec?.type === W.IFCAIRTERMINALTYPE) ||
      !typeRec;
    if (!isAirTerminal) continue;
    const texts = textsOf(occ, typeRec);
    const pinfo = psetsFor(id, typeId, typeRec);
    if (!pinfo.smokeExtract && !texts.some((t) => SMOKE_EXTRACT_RE.test(t))) continue;
    smokeTerminals.push({
      id,
      name: val(occ.Name) ?? null,
      typeName: val(typeRec?.Name) ?? val(typeRec?.ElementType) ?? null,
      predefinedType: effectiveEnum(occ, typeRec),
    });
  }

  return { fans, smokeDampers, smokeTerminals };
}

/** Lining each side and a leaf open at 90 degrees, m (estimates, see clearWidth). */
export const DOOR_LINING = 0.05;
export const DOOR_LEAF = 0.04;

/**
 * Whether an OperationType is a pair of which one leaf may be opened alone
 * (DOUBLE_DOOR_..., DOUBLE_PANEL_... in IFC4.3). DOUBLE_SWING_LEFT and _RIGHT are
 * one leaf that swings both ways, and a sliding pair opens together.
 */
export function pairOfLeaves(operation) {
  const op = String(operation || "").toUpperCase();
  return /^\.?DOUBLE_(DOOR|PANEL)/.test(op) && !/SLIDING/.test(op);
}

/**
 * A door's clear width from its OverallWidth (m) and OperationType: {widthM,
 * leafM, leaves, leafShare, widthEstimated, sizesStated, fixedPanel,
 * shareStated}. Double doors also give
 * the clear width of one leaf (leafM), which the codes check (IBC and SBC
 * 1010.1.1). `parts` holds the frame's and the leaf's thickness (m) and the wider
 * leaf's share of the door, where the file states them. The width stays an
 * estimate even then: where the open leaf stops, and its hinges, are not given.
 * Beside a fixed panel (SWING_FIXED_..., or a panel the file calls fixed) only
 * the leaf's share opens; half is taken where the file gives none, and
 * `shareStated` then says so (core/doorWidths.js, which also names the doors
 * whose width this cannot tell).
 */
export function clearWidth(overall, operation, { lining = null, leaf = null, share = null, fixed = false } = {}) {
  if (!(overall > 0)) return { widthM: null, leafM: null, leaves: 1, leafShare: 1, widthEstimated: false, sizesStated: false, fixedPanel: false, shareStated: false };
  const op = String(operation || "").toUpperCase();
  const leaves = pairOfLeaves(op) ? 2 : 1;
  const swing = !/SLIDING|FOLDING|ROLLING|REVOLVING/.test(op);
  // A frame or a leaf thicker than these is a slip in the file, not a door.
  const frame = lining > 0 && lining <= 0.25 ? lining : null;
  const thick = leaf > 0 && leaf <= 0.15 ? leaf : null;
  const inner = overall - 2 * (frame ?? DOOR_LINING);
  const open = swing ? (thick ?? DOOR_LEAF) : 0;
  const fixedPanel = leaves === 1 && (fixed || /SWING_FIXED/.test(op));
  const shareStated = (leaves > 1 && share >= 0.5 && share < 1) || (fixedPanel && share > 0 && share < 1);
  const leafShare = shareStated ? share : leaves > 1 || fixedPanel ? 0.5 : 1;
  return {
    widthM: Math.max(0, fixedPanel ? inner * leafShare - open : inner - leaves * open),
    leafM: Math.max(0, inner * leafShare - open),
    leaves,
    leafShare,
    widthEstimated: true,
    sizesStated: frame !== null && (!swing || thick !== null),
    fixedPanel,
    shareStated,
  };
}
