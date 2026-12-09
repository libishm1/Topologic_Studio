/**
 * Smoke-control device inventory and run-card messaging (TASK-037 Step 1).
 *
 * Summarises IFC fans, fire/smoke dampers, and smoke-extract air terminals
 * extracted by core/ifcSemantics.js (across the primary IFC and any linked MEP
 * models) so the run card can tell the user plainly when smoke-control
 * hardware is present in the BIM but not simulated.
 */

export const SMOKE_DAMPER_TYPES = new Set([
  "SMOKEDAMPER",
  "FIREDAMPER",
  "FIRESMOKEDAMPER",
]);

/** Names, ObjectTypes, or property values marking mechanical smoke extract / exhaust. */
export const SMOKE_EXTRACT_RE =
  /smoke[\s/_-]*(extract|exhaust|control|vent|evac|clearance|purg|removal)|extract[\s/_-]*smoke|exhaust[\s/_-]*smoke|rauchabzug|entrauch|d[eé]senfumage|\bshev\b/i;

/** Damper names used when IFC PredefinedType is USERDEFINED or NOTDEFINED. */
export const SMOKE_DAMPER_NAME_RE =
  /\b(smoke|fire|fire[\s/_-]*smoke)[\s/_-]*damper\b|brandschutzklappe|entrauchungsklappe|clapet[\s/_-]*(coupe[\s/_-]*feu|d[eé]senfumage)/i;

/** Fan names used for untyped IFC2x3 IfcFlowMovingDevice occurrences (excluding pumps and compressors). */
export const FAN_NAME_RE = /\b(fan|blower|ventilator|extractor|exhaust[\s/_-]*unit|smoke[\s/_-]*fan)\b/i;
export const NOT_A_FAN_RE = /\b(pump|compressor|chiller|boiler|valve|sprinkler|hydrant|hose)\b/i;

/**
 * Combine smoke-control inventories from the primary model's semantics and any
 * linked MEP models. Returns null when no fans, smoke dampers, or smoke-extract
 * air terminals were found.
 */
export function summarizeSmokeControl(semantics, linked = []) {
  const sources = [semantics?.smokeControl, ...(linked || []).map((m) => m?.semantics?.smokeControl)].filter(Boolean);
  if (!sources.length) return null;

  let fans = 0;
  let smokeExtractFans = 0;
  let smokeDampers = 0;
  let smokeTerminals = 0;
  let fansWithFlow = 0;

  for (const sc of sources) {
    const fanList = Array.isArray(sc.fans) ? sc.fans : [];
    const damperList = Array.isArray(sc.smokeDampers) ? sc.smokeDampers : [];
    const termList = Array.isArray(sc.smokeTerminals) ? sc.smokeTerminals : [];
    fans += fanList.length;
    smokeExtractFans += fanList.filter((f) => f?.smokeExtract).length;
    fansWithFlow += fanList.filter((f) => typeof f?.nominalAirFlowM3s === "number" && f.nominalAirFlowM3s > 0).length;
    smokeDampers += damperList.length;
    smokeTerminals += termList.length;
  }

  if (fans === 0 && smokeDampers === 0 && smokeTerminals === 0) return null;
  return {
    fans,
    smokeExtractFans,
    fansWithFlow,
    smokeDampers,
    smokeTerminals,
  };
}

/**
 * One-line run-card note when the IFC carries fans, smoke dampers, or
 * smoke-extract air terminals.
 */
export function smokeControlLine(summary) {
  if (!summary) return null;
  const fans = summary.fans || 0;
  const dampers = summary.smokeDampers || 0;
  const terminals = summary.smokeTerminals || 0;
  if (fans === 0 && dampers === 0 && terminals === 0) return null;

  const fanWord = fans === 1 ? "fan" : "fans";
  const damperWord = dampers === 1 ? "smoke damper" : "smoke dampers";
  const termWord = terminals === 1 ? "smoke-extract air terminal" : "smoke-extract air terminals";

  if (fans === 0 && dampers === 0) {
    return `This model has ${terminals} ${termWord}; smoke control is not simulated, so the smoke spreads as if they were off.`;
  }
  const extra = terminals > 0 ? ` and ${terminals} ${termWord}` : "";
  return `This model has ${fans} ${fanWord} and ${dampers} ${damperWord}${extra}; smoke control is not simulated, so the smoke spreads as if they were off.`;
}
