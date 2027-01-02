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
 * smoke-extract air terminals. When `smokeExhaust` is active, fan extraction
 * is simulated and the note only calls out unsimulated smoke dampers if any.
 */
export function smokeControlLine(summary, smokeExhaust = null) {
  if (!summary) return null;
  const fans = summary.fans || 0;
  const dampers = summary.smokeDampers || 0;
  const terminals = summary.smokeTerminals || 0;
  if (fans === 0 && dampers === 0 && terminals === 0) return null;

  const fanWord = fans === 1 ? "fan" : "fans";
  const damperWord = dampers === 1 ? "smoke damper" : "smoke dampers";
  const termWord = terminals === 1 ? "smoke-extract air terminal" : "smoke-extract air terminals";

  if (smokeExhaust?.active) {
    if (dampers > 0) {
      return `This model also has ${dampers} ${damperWord}; smoke dampers are not simulated.`;
    }
    return null;
  }

  if (fans === 0 && dampers === 0) {
    return `This model has ${terminals} ${termWord}; smoke control is not simulated, so the smoke spreads as if they were off.`;
  }
  const extra = terminals > 0 ? ` and ${terminals} ${termWord}` : "";
  return `This model has ${fans} ${fanWord} and ${dampers} ${damperWord}${extra}; smoke control is not simulated, so the smoke spreads as if they were off.`;
}

/**
 * Collect smoke-exhaust fan devices from the primary model and any linked MEP
 * models for Step 2 placement. Uses IFC fans when present (preferring fans
 * explicitly tagged as smoke extract if mixed with general fans, and never one
 * the file says is not), else falls back to smoke-extract air terminals.
 */
export function collectSmokeExhaustDevices(semantics, linked = []) {
  const buckets = [
    { sc: semantics?.smokeControl, linkedId: null, linkedName: null },
    ...(linked || []).map((m) => ({ sc: m?.semantics?.smokeControl, linkedId: m?.id ?? null, linkedName: m?.name ?? null })),
  ];
  const allFans = [];
  const allTerminals = [];
  for (const { sc, linkedId, linkedName } of buckets) {
    if (!sc) continue;
    for (const f of sc.fans || []) {
      allFans.push({
        key: `${linkedId || "main"}:${f.id}`,
        id: f.id,
        name: f.name || f.type || "Fan",
        linkedId,
        linkedName,
        kind: "fan",
        smokeExtract: Boolean(f.smokeExtract),
        notSmokeExtract: Boolean(f.notSmokeExtract),
        nominalAirFlowM3s: typeof f.nominalAirFlowM3s === "number" && f.nominalAirFlowM3s > 0 ? f.nominalAirFlowM3s : null,
      });
    }
    for (const t of sc.smokeTerminals || []) {
      allTerminals.push({
        key: `${linkedId || "main"}:${t.id}`,
        id: t.id,
        name: t.name || t.type || "Smoke extract terminal",
        linkedId,
        linkedName,
        kind: "terminal",
        smokeExtract: true,
        nominalAirFlowM3s: typeof t.nominalAirFlowM3s === "number" && t.nominalAirFlowM3s > 0 ? t.nominalAirFlowM3s : null,
      });
    }
  }
  if (allFans.length > 0) {
    const tagged = allFans.filter((f) => f.smokeExtract);
    if (tagged.length > 0) return tagged;
    // None marked: every fan the file does not rule out.
    const open = allFans.filter((f) => !f.notSmokeExtract);
    if (open.length > 0) return open;
  }
  return allTerminals;
}

/** A fan above this (m³/s) is more likely a unit read wrongly than a fan: the card asks for a look. */
export const LARGE_FAN_M3S = 100;

/**
 * Resolve Step 2 smoke-exhaust fan specs from IFC devices, resolved 3D
 * positions, and user settings. Never invents a default flow rate when a fan
 * lacks Pset_FanTypeCommon.NominalAirFlowRate in the IFC.
 */
export function resolveSmokeExhaustPlan(
  devices,
  positionsByKey,
  { enabled = false, assumedFlowM3s = null, startMode = "detection", startDelayS = 0 } = {},
) {
  if (!enabled || !Array.isArray(devices) || devices.length === 0) return null;
  const assumedVal = typeof assumedFlowM3s === "number" && Number.isFinite(assumedFlowM3s) && assumedFlowM3s > 0 ? assumedFlowM3s : null;
  const start = startMode === "time" ? Math.max(0, Number(startDelayS) || 0) : "detection";
  const ifcFlowCount = devices.filter((d) => d.nominalAirFlowM3s > 0).length;
  const largeFlows = devices.filter((d) => d.nominalAirFlowM3s > LARGE_FAN_M3S);
  // None is marked, so all were taken (collectSmokeExhaustDevices).
  const unmarked = devices.filter((d) => d.kind === "fan" && !d.smokeExtract).length;
  const missingFlowCount = devices.length - ifcFlowCount;

  if (missingFlowCount > 0 && !(assumedVal > 0)) {
    return {
      ready: false,
      needsAssumedFlow: true,
      total: devices.length,
      ifcFlowCount,
      missingFlowCount,
      assumedFlowM3s: null,
      startMode: start === "detection" ? "detection" : "time",
      startDelayS: start === "detection" ? 0 : start,
      fans: [],
      summary: null,
    };
  }

  const fans = [];
  let assumedFlowCount = 0;
  let totalFlowM3s = 0;
  let positioned = 0;
  for (const d of devices) {
    const pos = positionsByKey instanceof Map ? positionsByKey.get(d.key) : positionsByKey?.[d.key];
    const hasIfcFlow = typeof d.nominalAirFlowM3s === "number" && d.nominalAirFlowM3s > 0;
    const flow = hasIfcFlow ? d.nominalAirFlowM3s : assumedVal;
    if (!hasIfcFlow) assumedFlowCount += 1;
    if (!pos) continue;
    positioned += 1;
    totalFlowM3s += flow;
    fans.push({
      id: d.key,
      name: d.name,
      position: pos,
      flow,
      start,
      assumed: !hasIfcFlow,
    });
  }

  return {
    ready: positioned > 0,
    needsAssumedFlow: false,
    total: devices.length,
    positioned,
    ifcFlowCount,
    missingFlowCount,
    assumedFlowCount,
    assumedFlowM3s: assumedFlowCount > 0 ? assumedVal : null,
    totalFlowM3s,
    startMode: start === "detection" ? "detection" : "time",
    startDelayS: start === "detection" ? 0 : start,
    fans,
    summary: {
      active: positioned > 0,
      total: devices.length,
      placed: positioned,
      outside: devices.length - positioned,
      ifcFlowCount,
      assumedFlowCount,
      assumedFlowM3s: assumedFlowCount > 0 ? assumedVal : null,
      totalFlowM3s,
      startMode: start === "detection" ? "detection" : "time",
      startDelayS: start === "detection" ? 0 : start,
      ...(largeFlows.length ? { largeFlows: largeFlows.length, largestM3s: Math.max(...largeFlows.map((d) => d.nominalAirFlowM3s)) } : {}),
      ...(unmarked ? { unmarked } : {}),
    },
  };
}

/**
 * Concise one-line description of active smoke exhaust for the Run card,
 * explicitly calling out any user-entered assumption and CPU execution.
 */
export function smokeExhaustCardLine(info) {
  if (!info || !info.active) return null;
  const placed = info.placed ?? 0;
  const total = info.total ?? placed;
  const fanWord = placed === 1 ? "fan" : "fans";
  const totalWord = total === 1 ? "fan" : "fans";
  const countText = placed === total ? `${placed} ${fanWord}` : `${placed} of ${total} ${totalWord} in grid`;
  const flowTotal = typeof info.totalFlowM3s === "number" ? `${info.totalFlowM3s.toFixed(1)} m3/s` : "0 m3/s";
  const flowSource =
    info.assumedFlowCount > 0 && info.ifcFlowCount > 0
      ? `(${info.ifcFlowCount} from IFC; ${info.assumedFlowCount} assumed at ${info.assumedFlowM3s} m3/s each, not in IFC)`
      : info.assumedFlowCount > 0
        ? `(assumed ${info.assumedFlowM3s} m3/s per fan, not in IFC)`
        : "(from IFC NominalAirFlowRate)";
  const startText = info.startMode === "time" ? `starts at ${info.startDelayS} s` : "starts on first smoke detection";
  const doubts = [
    info.unmarked ? "the file marks no fan as smoke extract, so every fan it does not rule out is taken as one" : null,
    info.largeFlows ? `${info.largeFlows === 1 ? "one fan is" : `${info.largeFlows} fans are`} read as up to ${Math.round(info.largestM3s)} m3/s, which is very large: check its unit in the IFC` : null,
  ].filter(Boolean);
  return `${countText}, ${flowTotal} total ${flowSource}; ${startText}; runs on CPU.${doubts.length ? ` ${doubts.map((d) => d[0].toUpperCase() + d.slice(1)).join(". ")}.` : ""}`;
}
