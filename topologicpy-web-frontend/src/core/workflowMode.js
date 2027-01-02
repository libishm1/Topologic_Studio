/**
 * Item 7 three-step workflow helpers (Load, Run, Results), Bambu-style feature
 * tiers (Basic, Advanced, Research), validated-configuration tracking, and
 * Section 22 results-first summaries. Pure logic with no DOM/WebGL imports so
 * every rule is tested directly under `npm test`.
 */
import { astar, astarToAny, componentLabels, snap } from "./route.js";
import { farthestFromExits, guidedOrigin } from "./guided.js";
import { graphIsSplit, reachablePct } from "./graph.js";
import { lostFloorText } from "./lostFloor.js";
import { describeExcludedSpaces } from "./excludedSpaces.js";
import { solverOptionsFor } from "./solverVersions.js";
import { FIRE_CLASSES, designFireFor, waterResponse } from "./fireClasses.js";
import { layeredWallsSummaryLine, layeredWallsUnmatchedLine } from "./wallMaterials.js";
import { afterFireText } from "./afterFire.js";
import { smokeDoubt } from "./smokeBudget.js";
import { exitTimeText, walkEnd } from "./crowdWords.js";
import { isPlumeGraph } from "./fireShown.js";
import { COVERED, nearestTestedCell, validationVerdict } from "./calibrationStatus.js";

/** The three primary steps of the IFC workflow (Dr Jabi item 7). */
export const WORKFLOW_TABS = Object.freeze([
  Object.freeze({ id: "load", label: "Load" }),
  Object.freeze({ id: "run", label: "Run" }),
  Object.freeze({ id: "results", label: "Results" }),
]);

/** Map legacy 4-step tab ids (guided runs, field notes) onto the 3-step flow. */
const LEGACY_TAB_MAP = Object.freeze({
  load: "load",
  model: "load",
  run: "run",
  graph: "run",
  results: "results",
  route: "results",
  simulate: "results",
});

export function resolveWorkflowTab(tabId) {
  return LEGACY_TAB_MAP[tabId] || "load";
}

/**
 * Exploratory empirical timing ratio bounds (10th to 90th percentile inverted
 * from the 0.27 m, 60 C held-out comparison, technical review section 14).
 * Presented strictly as an exploratory sensitivity interval, not a safety bound.
 */
export const TIMING_SENSITIVITY_BOUNDS = Object.freeze({
  lowFactor: 0.617,
  highFactor: 2.174,
});

/** Coarse fast preview budget (Q2): 60 s simulated fire on a coarse grid. */
export const PREVIEW_PRESET = Object.freeze({
  grid: "preview",
  maxCells: 10000,
  horizon: 60,
  maxSteps: 30,
});

/** All fire models, their user-facing labels, and their Bambu tier (Q3). */
export const FIRE_MODEL_CATALOG = Object.freeze([
  Object.freeze({
    value: "flamescapes",
    label: "PlumeGraph: fire and smoke",
    tier: "basic",
    requiresRooms: false,
    isGraphModel: false,
  }),
  Object.freeze({
    value: "zone",
    label: "Fast room-scale screening (Two-zone)",
    tier: "advanced",
    requiresRooms: true,
    isGraphModel: false,
  }),
  Object.freeze({
    value: "flamescapes-embers",
    label: "PlumeGraph: fire, smoke and embers",
    tier: "research",
    requiresRooms: false,
    isGraphModel: false,
  }),
  Object.freeze({
    value: "temperature",
    label: "Heat diffusion (graph model)",
    tier: "research",
    requiresRooms: false,
    isGraphModel: true,
  }),
  Object.freeze({
    value: "flood",
    label: "Spread along links (graph model)",
    tier: "research",
    requiresRooms: false,
    isGraphModel: true,
  }),
  Object.freeze({
    value: "radial",
    label: "Distance bands (graph model)",
    tier: "research",
    requiresRooms: false,
    isGraphModel: true,
  }),
]);

/**
 * The badge of a run with the solver settings of the tests against measured
 * fires: a fact about its settings, in a neutral colour, since what those tests
 * support is not what the run draws (its visibility and temperature are not
 * calibrated), and the building is set up in another way (fireSetup.js).
 */
export const SAME_SET_UP = "Same solver settings as the measured-fire tests";

/** Whether a fire model id is one of the three unvalidated graph fire models. */
export function isGraphFireModel(model) {
  return model === "temperature" || model === "flood" || model === "radial";
}

/**
 * Fire models visible at the current tier and model room availability (Q3):
 * - Basic: Flamescapes only.
 * - Advanced: adds Two-zone screening only when the IFC has IfcSpace rooms.
 * - Research: adds Flamescapes with embers and the three graph fire models.
 */
export function visibleFireModels({ hasRooms = false, advanced = false, research = false } = {}) {
  return FIRE_MODEL_CATALOG.filter((m) => {
    if (m.tier === "basic") return true;
    if (m.tier === "advanced") return (advanced || research) && (!m.requiresRooms || hasRooms);
    if (m.tier === "research") return research;
    return false;
  });
}

/**
 * Settings only Research mode shows (the Run step's research sections). Off
 * Research nobody can see or change them, so a run must not use a value left
 * from Research: they go back to their defaults (hiddenSettingsPatch).
 */
export const RESEARCH_ONLY_SETTINGS = Object.freeze([
  "flamescapesSolver",
  "flamescapesSnapDoors",
  "flamescapesVapourBurner",
  "flamescapesFlameCapDet",
  "flamescapesBackend",
  "flamescapesGridPolicy",
  "flamescapesCalibratedGrid",
  "flamescapesRepeats",
  "forecastSecondsPerStep",
  "untenableAbove",
  "engine",
  "rectilinear",
]);

/** The settings a fire model choice sets: the Flamescapes flag is on for every model but the graph ones. */
export function fireModelPatch(model) {
  return { fireModel: model, flamescapes: !isGraphFireModel(model) };
}

/**
 * What to change so that a run uses only what the interface offers at this
 * level, or null when it already does. A fire model the fire model list does
 * not offer (a Research model with Research off) shows as the list's first
 * entry, Flamescapes, and picking that sends no change: it becomes
 * Flamescapes. The Flamescapes flag follows the model, so that Two-zone on a
 * model without rooms falls back to Flamescapes, not to a graph model. Rooms
 * are not checked here: fireModelIn falls back without them and keeps the
 * choice for the next model.
 */
export function hiddenSettingsPatch(settings, defaults, { research = false } = {}) {
  const patch = {};
  if (!research) {
    for (const key of RESEARCH_ONLY_SETTINGS) {
      if (key in defaults && settings[key] !== defaults[key]) patch[key] = defaults[key];
    }
  }
  const offered = visibleFireModels({ hasRooms: true, advanced: true, research }).map((m) => m.value);
  const model = offered.includes(settings.fireModel) ? settings.fireModel : "flamescapes";
  if (model !== settings.fireModel) patch.fireModel = model;
  const flames = !isGraphFireModel(model);
  if (settings.flamescapes !== flames) patch.flamescapes = flames;
  return Object.keys(patch).length ? patch : null;
}

/**
 * Solver options passed to createSolver for a Flamescapes run (Q2):
 * validated baseline uses burnerVapour = 1 and keeps conserveMass off (0).
 */
export function solverOptionsWithRun(settings = {}) {
  const base = solverOptionsFor(settings.flamescapesSolver);
  const vapourOn = settings.flamescapesVapourBurner !== false;
  const out = vapourOn ? { ...base, burnerVapour: 1 } : { ...base };
  if (settings.flamescapesLayeredWalls) out.thickWalls = 1;
  if (settings.flamescapesFlameCapDet) out.flameCapDeterministic = 1;
  return out;
}

/**
 * Unify the single Sprinklers toggle across Simulate (`sprinklers`) and
 * Route's travel-distance code check (`codeSprinklered`) (Q1 change 3).
 */
export function syncSprinklerSettings(patch) {
  if (!patch || typeof patch !== "object") return patch;
  const hasSim = Object.prototype.hasOwnProperty.call(patch, "sprinklers");
  const hasCode = Object.prototype.hasOwnProperty.call(patch, "codeSprinklered");
  if (hasSim && !hasCode) return { ...patch, codeSprinklered: Boolean(patch.sprinklers) };
  if (hasCode && !hasSim) return { ...patch, sprinklers: Boolean(patch.codeSprinklered) };
  return patch;
}

/**
 * Classify which configuration ran, or will run. With a run's own record
 * (`combustionInfo`, core/flamescapesRun.js and the worker's describe) the
 * badge reads that record, never the settings as they are now: `settings` are
 * then the ones the run started with (App.jsx fire.started), for runs kept
 * before the record held a field. The validated badge goes ONLY to the
 * validated PlumeGraph configuration (snapHoles + burnerVapour, validated
 * solver, non-preview, non-FDS, non-embers, conserveMass off) on cells, for a
 * length and at a heat release the tests against measured fires covered
 * (core/calibrationStatus.js).
 */
export function classifyRunConfig({
  fireModel = "flamescapes",
  settings = {},
  preview = false,
  combustionInfo = null,
} = {}) {
  const lw = combustionInfo?.layeredWalls || null;
  const layeredDetail = lw
    ? ` ${layeredWallsSummaryLine(lw)}; ${layeredWallsUnmatchedLine(lw)}.`
    : settings.flamescapesLayeredWalls
      ? " Layered walls (from the IFC) enabled on CPU."
      : "";
  const isPreview = Boolean(preview || combustionInfo?.policy === "preview");
  if (isPreview) {
    return {
      kind: "preview",
      isValidated: false,
      badge: "Quick preview (coarse, 60 s)",
      detail: `Coarse preview grid for fast inspection; not at validation resolution.${layeredDetail}`,
    };
  }
  if (fireModel === "zone") {
    return {
      kind: "unvalidated",
      isValidated: false,
      badge: "Two-zone screening (unvalidated)",
      detail: "Fast room-scale two-zone screening model, separate from the PlumeGraph validation suite.",
    };
  }
  if (isGraphFireModel(fireModel)) {
    return {
      kind: "unvalidated",
      isValidated: false,
      badge: "Research graph model (unvalidated)",
      detail: "Simplified graph fire model for exploration only; not experimentally validated.",
    };
  }
  const imported = combustionInfo ? Boolean(combustionInfo.imported) : settings.flamescapesSource === "fds";
  if (imported) {
    return {
      kind: "modified",
      isValidated: false,
      badge: "FDS imported replay",
      detail: "Pre-computed FDS 6.11.2 reference replay rather than live PlumeGraph run.",
    };
  }
  const diffs = [];
  if (fireModel === "flamescapes-embers") diffs.push("embers enabled");
  const solver = combustionInfo?.solver ?? settings.flamescapesSolver;
  if (solver && solver !== "validated") diffs.push("previous solver");
  const snapOn = combustionInfo?.snapDoors !== undefined ? Boolean(combustionInfo.snapDoors) : Boolean(settings.flamescapesSnapDoors);
  if (!snapOn) diffs.push("door snapping off");
  const vapourOn = combustionInfo?.burnerVapour !== undefined ? Boolean(combustionInfo.burnerVapour) : settings.flamescapesVapourBurner !== false;
  if (!vapourOn) diffs.push("vapour burner off");
  const smokeExhaustOn = combustionInfo ? Boolean(combustionInfo.smokeExhaust?.active) : Boolean(settings.flamescapesSmokeExhaust);
  if (smokeExhaustOn) diffs.push("smoke exhaust on CPU (failed NFPA 92 verification; calibration covers natural ventilation only)");
  const flameCapDetOn = combustionInfo?.flameCapDeterministic !== undefined ? Boolean(combustionInfo.flameCapDeterministic) : Boolean(settings.flamescapesFlameCapDet);
  if (flameCapDetOn) diffs.push("deterministic flame-cap thinning enabled");
  if (diffs.length > 0) {
    return {
      kind: "modified",
      isValidated: false,
      badge: "Modified configuration",
      detail: `Differs from the set-up of the measured-fire tests: ${diffs.join(", ")}.`,
    };
  }
  const same = (detail) => ({ kind: "validated", isValidated: true, badge: SAME_SET_UP, detail: `Doors snapped and a vapour burner, as in those tests; how the building itself is put on the grid (ceilings, shut doors and windows, contents) is newer than they are. ${detail}${layeredDetail}`.trim() });
  if (!combustionInfo) return same("The size of the grid's cells is known once the run starts: Results then says what the tests support.");
  // The run's own cells, length and peak against what the tests covered.
  const { cell = 0, horizon = null, peak = null } = combustionInfo;
  if (!(cell > 0)) return same("");
  const verdict = validationVerdict(cell, { peakKW: peak, horizon });
  const outside = nearestTestedCell(cell) === null || peak > COVERED.peakKW || horizon > COVERED.horizon;
  return outside ? { kind: "modified", isValidated: false, badge: "Outside the tested range", detail: `${verdict}${layeredDetail}` } : same(verdict);
}

/**
 * Pick default Start, Exit, and Fire origin coordinates on a built graph so a
 * first-time user can reach Results in one Run click without manual picking.
 * Preserves any point the user already placed manually.
 */
export function pickAutoPoints(graph, exits, { existing = {}, candidates = [], useWalls = true } = {}) {
  if (!graph?.nodes?.length) return { start: existing.start || null, exit: existing.exit || null, fire: existing.fire || null };
  const P = graph.nodes;
  const n = P.length / 3;
  const ptOf = (idx) => (idx >= 0 && idx < n ? [P[idx * 3], P[idx * 3 + 1], P[idx * 3 + 2]] : null);
  const exitList = exits?.final?.length ? exits.final : exits?.nodes || [];

  const nearestNode = (point) => {
    const { labels, sizes } = componentLabels(graph);
    let best = -1;
    let bestD = Infinity;
    let bestSize = -1;
    for (let i = 0; i < n; i += 1) {
      const dx = P[i * 3] - point[0];
      const dy = P[i * 3 + 1] - point[1];
      const dz = P[i * 3 + 2] - point[2];
      const d = dx * dx + dy * dy + dz * dz;
      const sz = sizes[labels[i]] || 0;
      if (d < bestD - 1e-9 || (Math.abs(d - bestD) <= 1e-9 && sz > bestSize)) {
        bestD = d;
        best = i;
        bestSize = sz;
      }
    }
    const maxSnap = Math.max(1.5, 2 * (graph.spacing || 0.5));
    return best >= 0 && bestD <= maxSnap * maxSnap ? best : snap(graph, point);
  };

  let start = existing.start || null;
  let startNode = start ? nearestNode(start) : -1;
  if (!start) {
    startNode = exitList.length ? farthestFromExits(graph, exitList) : 0;
    if (startNode < 0) startNode = 0;
    start = ptOf(startNode);
  }

  let exit = existing.exit || null;
  let routeNodes = [];
  if (!exit && exitList.length) {
    let bestExit = exitList[0];
    let bestIds = [];
    if (startNode >= 0 && startNode < n) {
      const res = astarToAny(graph, startNode, exitList, { useWalls });
      if (res) {
        bestExit = res.end;
        bestIds = res.nodes || [];
      }
    }
    exit = ptOf(bestExit);
    routeNodes = bestIds;
  } else if (exit && startNode >= 0 && startNode < n) {
    const exitNode = nearestNode(exit);
    const res = exitNode >= 0 && exitNode < n ? astar(graph, startNode, exitNode, { useWalls }) : null;
    if (res) routeNodes = res.nodes || [];
  }

  let fire = existing.fire || null;
  if (!fire) {
    const chosen = guidedOrigin(graph, {
      candidates,
      route: routeNodes,
      exits: exitList,
      start: startNode,
      clear: 2.5,
      along: 0.45,
    });
    if (chosen && chosen.node >= 0) {
      fire = ptOf(chosen.node);
    } else {
      // Fallback: pick a floor node near the middle of the node list
      let fallback = Math.floor(n / 2);
      for (let i = 0; i < n; i += 1) {
        const idx = (fallback + i) % n;
        if ((graph.kinds?.[idx] ?? 0) === 0 && idx !== startNode) {
          fallback = idx;
          break;
        }
      }
      fire = ptOf(fallback);
    }
  }
  return { start, exit, fire };
}

/**
 * Earliest untenable time (seconds) across a Flamescapes run's frames under the
 * configured head-height gas temperature and visibility limits. Returns null if
 * no node crossed the limits during the run.
 */
export function firstHazardCrossing(frames, { untenableC = 60, smoke = true, visibilityLimit = 10 } = {}) {
  if (!frames?.length) return null;
  for (const frame of frames) {
    const T = frame?.T;
    const vis = frame?.vis;
    const count = T?.length || 0;
    for (let i = 0; i < count; i += 1) {
      if (T[i] >= untenableC) return frame.time;
      if (smoke && vis && vis[i] > 0 && vis[i] < visibilityLimit) return frame.time;
    }
  }
  return null;
}

/**
 * Build the Section 22 results-first summary object displayed at the top of Step 3:
 * exit times, people cut off, hazard arrival + exploratory sensitivity range,
 * travel-distance code verdict, explicit "not simulated" spaces, and config badge.
 */
export function summarizeResults({
  graph = null,
  path = null,
  dynamicPath = null,
  fire = null,
  fireFrames = null,
  combustionInfo = null,
  crowdResult = null,
  // Whether the people's walk kept out of the fire on screen; null when not told.
  crowdWithFire = null,
  codeResult = null,
  perfResult = null,
  preview = false,
  settings = {},
} = {}) {
  const walkSpeed = settings.walkSpeed > 0 ? settings.walkSpeed : 1.2;
  const routeWalkSec = path?.found && Number.isFinite(path.length) ? path.length / walkSpeed : null;
  const crowdLastOut = crowdResult && Number.isFinite(crowdResult.lastOut) ? crowdResult.lastOut : null;
  const rsetWorst = perfResult?.cases?.[0]?.rset ?? null;

  let exitTimeLabel = "Not run";
  if (crowdLastOut !== null) {
    exitTimeLabel = `${exitTimeText(crowdResult)}${routeWalkSec !== null ? `, ${Math.round(routeWalkSec)} s route` : ""}`;
  } else if (routeWalkSec !== null) {
    exitTimeLabel = `${Math.round(routeWalkSec)} s (${path.length.toFixed(1)} m at ${walkSpeed.toFixed(1)} m/s)`;
  }
  if (Number.isFinite(rsetWorst)) exitTimeLabel += ` | RSET ${Math.round(rsetWorst)} s`;

  // People cut off: crowd occupants cut off / trapped, else dynamic route blocked check. Those still
  // on the way when the walk stopped are said beside it: no fire holds them.
  // Those who got out only by walking through places already untenable are said with them: a
  // faster fire reaches more people before they move, so it cuts fewer off and would read as safer.
  const outThroughFireCount = Number.isFinite(crowdResult?.outThroughFire) ? crowdResult.outThroughFire : 0;
  let cutOffCount = null;
  let onTheWayCount = 0;
  let totalPeople = null;
  let peopleCutOffLabel = "Not run";
  if (crowdResult && typeof crowdResult.people === "number") {
    const trapped = Number.isFinite(crowdResult.trapped) ? crowdResult.trapped : 0;
    const { cutOff, walking } = walkEnd(crowdResult);
    totalPeople = crowdResult.people + trapped;
    cutOffCount = cutOff + trapped;
    onTheWayCount = walking;
    const pct = totalPeople > 0 ? Math.round((cutOffCount / totalPeople) * 100) : 0;
    const leftOut = crowdResult.capped && crowdResult.wanted > 0 ? crowdResult.wanted - crowdResult.people : 0;
    peopleCutOffLabel =
      `${cutOffCount} of ${totalPeople} (${pct}%)${leftOut > 0 ? `, ${leftOut.toLocaleString("en")} more not simulated` : ""}${outThroughFireCount > 0 ? `; ${outThroughFireCount} got out only through untenable places` : ""}` +
      `${walking > 0 ? `; ${walking} more still on the way` : ""}${crowdWithFire === false && fire?.model ? "; the fire is not counted" : ""}`;
  } else if (crowdResult && Array.isArray(crowdResult.people)) {
    totalPeople = crowdResult.people.length;
    cutOffCount = crowdResult.people.filter((p) => p.blocked || p.cutOff || !Number.isFinite(p.outAt)).length;
    const pct = totalPeople > 0 ? Math.round((cutOffCount / totalPeople) * 100) : 0;
    peopleCutOffLabel = `${cutOffCount} of ${totalPeople} (${pct}%)`;
  } else if (dynamicPath && dynamicPath.found === false) {
    peopleCutOffLabel = "Selected route cut off by fire";
  } else if (Number.isFinite(dynamicPath?.lostAt)) {
    peopleCutOffLabel = `No safe route from step ${dynamicPath.lostAt} to step ${dynamicPath.safeBy}`;
  } else if (graph || path || fire?.model) {
    // Nobody was counted: a route says nothing of the people.
    peopleCutOffLabel = settings.crowd ? "Not worked out yet" : "Not worked out (people leaving is off)";
  }

  // Hazard arrival, read only from the fire on screen: a PlumeGraph run's own frames, with the
  // exploratory timing interval (review section 14), or the two-zone model's rooms (App.jsx
  // fire.zone). The graph models have no clock or temperature of their own to read it from.
  const plume = isPlumeGraph(fire?.model);
  const framesOf = plume && fireFrames?.length ? fireFrames : null;
  let firstUntenableSec = null;
  let hazardLabel = "Fire not run";
  let hazardInterval = null;
  const smokeNote = smokeDoubt(combustionInfo?.smokeSummary)
    ? `${Math.round(100 * combustionInfo.smokeSummary.lost)} % of the smoke the fire made was lost in the calculation, so smoke may reach people sooner than shown.`
    : null;
  if (plume) {
    firstUntenableSec = firstHazardCrossing(framesOf, {
      untenableC: settings.flamescapesUntenableC ?? 60,
      smoke: settings.flamescapesSmoke !== false,
      visibilityLimit: settings.flamescapesVisibility ?? 10,
    });
    if (firstUntenableSec !== null) {
      const lo = Math.round(firstUntenableSec * TIMING_SENSITIVITY_BOUNDS.lowFactor);
      const hi = Math.round(firstUntenableSec * TIMING_SENSITIVITY_BOUNDS.highFactor);
      hazardLabel = `${Math.round(firstUntenableSec)} s`;
      hazardInterval = `Exploratory range ${lo} to ${hi} s (not a safety bound)`;
    } else if (fire.running) hazardLabel = "Computing...";
    else hazardLabel = framesOf ? `None crossed in ${Math.round(framesOf.at(-1).time)} s` : "The run gave no result";
  } else if (fire?.model === "zone") {
    if (!fire.zone) hazardLabel = fire.running ? "Computing..." : "The run gave no result";
    else if (Number.isFinite(fire.zone.first)) {
      firstUntenableSec = fire.zone.first;
      hazardLabel = `${Math.round(firstUntenableSec)} s (two-zone rooms)`;
    } else hazardLabel = `None crossed in ${Math.round(fire.zone.horizon)} s (two-zone rooms)`;
  } else if (fire?.model) hazardLabel = "Not read for this fire model";

  // Spaces explicitly marked "not simulated" (Section 22).
  const notSimulated = [];
  if (graph?.outdoorSpaces?.length) {
    const { parts } = describeExcludedSpaces(graph.outdoorSpaces);
    if (parts.length) notSimulated.push(`${parts.join("; ")} not simulated`);
  }
  if (graph?.stats && graphIsSplit(graph.stats)) {
    const pct = reachablePct(graph.stats);
    notSimulated.push(`${100 - pct}% of walkable nodes sit in ${graph.stats.components - 1} disconnected part${graph.stats.components - 1 === 1 ? "" : "s"}`);
  }
  const lostText = lostFloorText(graph?.lost, graph?.levelShift || 0);
  if (lostText) notSimulated.push(lostText);
  if (combustionInfo?.clipped) {
    notSimulated.push("Spaces outside the clipped fire domain are not simulated");
  }
  if (!fire?.running && !fire?.model && !(fire?.step > 0)) {
    notSimulated.push("Fire spread not simulated yet");
  }

  // Automatic code check summary across all storey checks and exit door widths.
  let codeSummary = "Not run";
  let codePass = null;
  if (codeResult) {
    const KIND_LABELS = {
      travel: "travel",
      unreached: "unreached",
      exits: "exits",
      separation: "separation",
      doors: "door widths",
      sprinklers: "sprinklers",
      offgraph: "floor not on the graph",
      coarse: "grid too coarse at a door",
      missing: "storeys not on the graph",
    };
    const labelOf = (c) => KIND_LABELS[c.id] || c.id || "check";
    const checks = (codeResult.storeys || []).flatMap((s) => s.checks || []);
    if (codeResult.doors && codeResult.doors.status) {
      checks.push({ id: "doors", ...codeResult.doors });
    }
    // Asked for by the building's height, so on no storey's own list ("n/a" on a lower building).
    if (codeResult.building?.sprinklers) checks.push({ id: "sprinklers", status: codeResult.building.sprinklers.status });
    // A level the graph lacks was not judged, and neither was a building with no storey on it.
    for (const level of codeResult.missing || []) checks.push({ id: "missing", status: level.status });
    const noStorey = Array.isArray(codeResult.storeys) && !codeResult.storeys.length;
    const failChecks = checks.filter((c) => c.status === "fail");
    const unknownChecks = checks.filter((c) => c.status === "cannot tell");
    const limit = Number.isFinite(codeResult.limit) ? `${codeResult.limit.toFixed(1)} m` : "";
    if (failChecks.length > 0) {
      const failKinds = [...new Set(failChecks.map(labelOf))];
      const extra = unknownChecks.length ? `; ${unknownChecks.length} cannot tell` : "";
      codePass = false;
      codeSummary = `Fail: ${failKinds.join(", ")} (${failChecks.length} check${failChecks.length === 1 ? "" : "s"}${extra})`;
    } else if (unknownChecks.length > 0) {
      const unknownKinds = [...new Set(unknownChecks.map(labelOf))];
      codePass = false;
      codeSummary = `Cannot tell: ${unknownKinds.join(", ")}`;
    } else if (noStorey) {
      codePass = false;
      codeSummary = "Cannot tell: no storey could be judged";
    } else {
      codePass = true;
      codeSummary = limit ? `Pass (limit ${limit})` : "Pass";
    }
  }

  // The badge of the fire on screen, by the settings it started with; none before a fire, or for a
  // PlumeGraph run that ended with no record of itself (it failed before its scene was built).
  const config = fire?.model && !(plume && !combustionInfo && !fire.running) ? classifyRunConfig({ fireModel: fire.model, settings: fire.started?.settings ?? settings, preview, combustionInfo }) : null;

  return {
    exitTimeLabel,
    peopleCutOffLabel,
    cutOffCount,
    // Still walking or queueing when the walk stopped.
    onTheWayCount,
    outThroughFireCount,
    // People still walking when the fire run ended: the exit time then rests on a held fire.
    afterFireNote: afterFireText(crowdResult),
    totalPeople,
    hazardLabel,
    hazardInterval,
    firstUntenableSec,
    codeSummary,
    codePass,
    notSimulated,
    smokeNote,
    config,
  };
}

/** Order examples with Duplex apartment first so the primary walkthrough example sits at the top. */
export function orderExamples(examples) {
  if (!Array.isArray(examples) || !examples.length) return [];
  const isDuplex = (e) => /duplex/i.test(e.id || "") || /duplex/i.test(e.name || "");
  return [...examples.filter(isDuplex), ...examples.filter((e) => !isDuplex(e))];
}

/** Where the exit doors came from, in plain words. */
export function exitSourceText(source) {
  if (!source) return "nowhere";
  if (source.startsWith("Pset_DoorCommon")) return `the model's ${source.split(".")[1]} flags`;
  if (source.startsWith("IfcRelSpaceBoundary")) return "the model's external space boundaries";
  return source;
}

export const EXTINGUISHER_UNITS = [
  { value: "abc-2.3", label: "ABC dry chemical, 2.3 kg (2-A:10-B:C), 14 s" },
  { value: "abc-4.5", label: "ABC dry chemical, 4.5 kg (4-A:80-B:C), 20 s" },
  { value: "water-9.5", label: "Water, 9.5 L (2-A), 60 s" },
  { value: "foam-9.5", label: "Foam, 9.5 L (3-A:20-B), 50 s" },
  { value: "co2-2", label: "CO2, 2 kg (34B), 8.5 s" },
];

export const ZONE_GROWTH = [
  { value: "slow", label: "Slow (1 MW in 600 s)" },
  { value: "medium", label: "Medium (1 MW in 300 s)" },
  { value: "fast", label: "Fast (1 MW in 150 s)" },
  { value: "ultra-fast", label: "Ultra-fast (1 MW in 75 s)" },
];

/** How the Flamescapes first item grows (fireClasses.js designFireFor). */
export function itemGrowthOptions(cls) {
  return [
    { value: "class", label: `As its fire class (${cls.growth?.class ?? "its own burning"})` },
    ...ZONE_GROWTH,
    { value: "solver", label: "As the solver burns it (before 2026-11-08)" },
  ];
}

/** What the first item does, for the growth choice hint. */
export function itemGrowthHint(clsKey, growth) {
  const cls = FIRE_CLASSES[clsKey] || FIRE_CLASSES.A;
  const fire = designFireFor(clsKey, growth);
  if (growth === "solver") return "The solver lights and burns the item itself: about 500 kW within 15 s in the examples, faster than any design fire, so sprinklers open when the fire is already large.";
  if (!fire) return `A class ${cls.short} item keeps its own burning (a metal or a battery pack is not a t-squared item).`;
  const energy = cls.item.mass * cls.fuel.heatOfCombustion;
  const a = fire.alpha * 1000;
  const liquid = cls.fuel.liquid;
  const cap = liquid ? liquid.mInf * (1 - Math.exp(-liquid.kBeta * Math.sqrt((4 * cls.item.area) / Math.PI))) * cls.item.area * cls.fuel.heatOfCombustion : Infinity;
  const grow = Math.min(Math.cbrt((3 * energy) / a), Math.sqrt(cap / a));
  const peak = a * grow * grow;
  const end = grow + (energy - (a * grow ** 3) / 3) / peak;
  const held = end > grow + 1;
  const water = waterResponse(cls.fuel).wets ? "Sprinkler water over it decays it as Evans measured" : "Sprinkler water does not act on it (on oil it boils and throws the oil out, which is not modelled)";
  return (
    `${/^[aeiou]/i.test(fire.growth) ? "An" : "A"} ${fire.growth} t-squared fire, ${fire.alpha} kW/s²: the ${cls.item.mass} kg item (${Math.round(energy / 1e6)} MJ) ` +
    (held
      ? `grows in ${Math.round(grow)} s to ${Math.round(peak / 1000)} kW, the pool's steady burning rate (Babrauskas), and burns at it until spent at ${Math.round(end)} s. `
      : `would reach ${Math.round(peak / 1000)} kW when it burns out at ${Math.round(end)} s. `) +
    `The room's contents catch from it. ${water}; clean agent at the ${liquid ? "heptane" : "class A"} concentration puts it out.`
  );
}
