#!/usr/bin/env node
/**
 * The materials and furniture study's runner (fire-calibration-plan-2026-11-11.md,
 * 16.9, features (a) to (c)): an IFC model and a JSON of variants, each
 * variant one run of the CPU Flamescapes solver as the app runs it
 * (flamescapesRun.js buildScene and runScene, as tools/fire-bench.mjs calls
 * them), with
 *   (a) linings: each element group's material, or the IFC's own
 *       (lib/linings.mjs), passed as the solver's inert materials;
 *   (b) furniture: the spread fire load (the app's, the default), the
 *       furniture's own contents at a load per class (lib/furniture.mjs), or
 *       no contents;
 *   (c) the smoke layer at named points (lib/layer.mjs, the harness's trees
 *       and its Janssens and Tran reduction).
 * It changes no physics: a timber lining is thermal only, unless a variant
 * sets `timber` (item 13, plan 16.11 and 16.12): then each softwood layer is
 * item 13's reference timber (southern pine, lib/linings.mjs TIMBER_LINING)
 * in MATERIAL.WOOD's slot, and the solver's timberLinings is on, so a
 * one-dimensional wall's timber face pyrolyses, ignites and adds its fuel.
 *
 *   node tools/studies/materials-study.mjs model.ifc variants.json --out DIR
 *        [--jobs N (1 to 8, default 1)] [--only REGEX] [--horizon S]
 *
 * variants.json: {"defaults": {...}, "variants": [{"id": "...", ...}, ...]},
 * each variant's keys over the defaults over these:
 *   cell 0.27 (m; the grid is cells of exactly this size, clipped round the
 *     fire only past maxCells 400000); horizon 300 (s); frameSeconds 1 (s);
 *   fireClass "A" and growth "class" (fireClasses.js fuelsFor, designFireFor:
 *     "class", "slow", "medium", "fast", "ultra-fast" or "solver");
 *   fire: {space: "name"} (the space's plan centre; offset [dx, dz] m),
 *     {at: [x, y, z]} (the viewer frame, y the floor's height), or null for
 *     the first room's centre;
 *   doors "open" (every leaf left out) or "closed" (every IfcDoor solid);
 *   snapDoors false (or --snap-doors): pass open doors as geometry.openings so
 *     buildScene snaps them to the nearest cell plane (voxelize.js snapHoles);
 *   furniture "spread" (the app's fire load, fireLoad MJ/m^2, 780), "on"
 *     (the furniture as contents; furnitureLoads {class: {mass | perArea}}
 *     overrides lib/furniture.mjs's table, furnitureScale multiplies every
 *     mass) or "off" (no contents);
 *   linings: null (every element stone, as the app), "ifc" (each element's
 *     IFC material), or {group | "*": "ifc" | material | {layers: [[material,
 *     thickness m], ...]}} with groups walls, floors, roofs, ceilings, stairs,
 *     obstacles, doors and materials stone, gypsum, concrete, brick, glass,
 *     steel, softwood, mineralWool;
 *   points "rooms" (each space's plan centre on its floor) or [{id, space} |
 *     {id, at: [x, y, z]}]; threshold 1.8 (m over the floor); minRise 1 (K:
 *     a tree spanning less has no layer, lib/layer.mjs), and rises [1, 2, 5,
 *     10] (K), the minRise values the time below the threshold is also given for;
 *   sprinklers false, true or {mode: "activation" | "evans" | "spray",
 *     openOn: "estimate" | "late"}: heads laid out per room by NFPA 13
 *     (sprinklers.js layoutRooms; "activation" by default, so no water);
 *   seed 1 (the spread contents' draw; the solver's seed is 1, as the app's);
 *   solver {}: extra solver options (none by default);
 *   timber: true turns item 13 on (see above; unset, the run is as before:
 *     softwood thermal only). Its result then carries `timber`: the timber
 *     faces, those past onset and the first onset, the timber pyrolysed, sent
 *     out of the grid, its endotherm and its vapour's heat released, and any
 *     timber layer refused for its thickness; its ledger, the same tallies.
 *
 * Output: DIR/<id>.json per variant (the layer height against time and the
 * time it first falls below the threshold per point, the head-height gas
 * temperature and visibility per point, the heat release per frame and its
 * peak, the first sprinkler, the heat ledger, the seeds and the solver's
 * revision) and DIR/summary.csv, one row a variant.
 */
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../..");
const CORE = path.join(ROOT, "topologicpy-web-frontend/src/core");

export const DEFAULTS = Object.freeze({
  cell: 0.27,
  maxCells: 400000,
  horizon: 300,
  frameSeconds: 1,
  fireClass: "A",
  growth: "class",
  fire: null,
  doors: "open",
  snapDoors: false,
  furniture: "spread",
  fireLoad: 780,
  furnitureLoads: {},
  furnitureScale: 1,
  linings: null,
  points: "rooms",
  threshold: 1.8,
  minRise: 1,
  rises: [1, 2, 5, 10],
  sprinklers: false,
  seed: 1,
  solver: {},
});

const AGENT = 0.75;
const HEAD = 1.8;

/** The model's rooms: each IfcSpace's name, plan centre, floor and top (viewer frame, y up), voids marked. */
export function roomsOf(geo, voidName) {
  const names = new Map((geo.semantics?.spaces || []).map((sp) => [sp.id, sp.longName || sp.name || null]));
  const byId = new Map();
  for (const m of geo.spaces || []) {
    const id = m.itemId;
    if (!byId.has(id)) byId.set(id, { lo: [Infinity, Infinity, Infinity], hi: [-Infinity, -Infinity, -Infinity] });
    const b = byId.get(id);
    const p = m.positions;
    for (let v = 0; v + 2 < p.length; v += 3) {
      for (let d = 0; d < 3; d += 1) {
        b.lo[d] = Math.min(b.lo[d], p[v + d]);
        b.hi[d] = Math.max(b.hi[d], p[v + d]);
      }
    }
  }
  return [...byId.entries()].map(([id, b]) => {
    const name = names.get(id) || `space ${id}`;
    return { id, name, centre: [(b.lo[0] + b.hi[0]) / 2, b.lo[1], (b.lo[2] + b.hi[2]) / 2], floor: b.lo[1], top: b.hi[1], void: voidName.test(name) };
  });
}

function findRoom(rooms, name) {
  const room = rooms.find((r) => r.name === name) || rooms.find((r) => r.name.toLowerCase().includes(String(name).toLowerCase()));
  if (!room) throw new Error(`No space named "${name}" (spaces: ${rooms.map((r) => r.name).join(", ")})`);
  return room;
}

/** A point on a floor, [x, y, z] in the viewer frame with y the floor's height. */
function floorPoint(spec, rooms) {
  if (Array.isArray(spec)) return spec;
  if (spec?.at) return spec.at;
  const room = spec?.space ? findRoom(rooms, spec.space) : rooms.find((r) => !r.void);
  if (!room) throw new Error("The model has no space to put the fire or a point in: give {at: [x, y, z]}");
  const [dx, dz] = spec?.offset || [0, 0];
  return [room.centre[0] + dx, room.floor, room.centre[2] + dz];
}

/** The solver's revision: the commit, whether the solver's files differ from it, and their digests. */
function solverRevision() {
  const git = (...a) => {
    try {
      return execFileSync("git", a, { cwd: ROOT, encoding: "utf8" }).trim();
    } catch {
      return null;
    }
  };
  const digests = {};
  for (const f of ["flamescapes.js", "flamescapesRun.js", "voxelize.js", "fireClasses.js", "suppression.js", "sprinklers.js"]) {
    try {
      digests[f] = createHash("sha256").update(readFileSync(path.join(CORE, f))).digest("hex").slice(0, 16);
    } catch {
      digests[f] = null;
    }
  }
  const diff = git("diff", "--stat", "HEAD", "--", "topologicpy-web-frontend/src/core");
  return { commit: git("rev-parse", "HEAD"), branch: git("rev-parse", "--abbrev-ref", "HEAD"), solverDirty: Boolean(diff), digests };
}

// ================================================================ one variant (a worker)

export async function runVariant({ geo, rooms, variant, revision, model }) {
  const R = await import("../../topologicpy-web-frontend/src/core/flamescapesRun.js");
  const FC = await import("../../topologicpy-web-frontend/src/core/fireClasses.js");
  const SF = await import("../../topologicpy-web-frontend/src/core/spaceFloors.js");
  const SP = await import("../../topologicpy-web-frontend/src/core/sprinklers.js");
  const { resolveLinings } = await import("./lib/linings.mjs");
  const { furnitureItems } = await import("./lib/furniture.mjs");
  const { layerTree, layerRecorder } = await import("./lib/layer.mjs");
  const v = variant;
  const t0 = performance.now();

  // The scene's geometry, as the app's combustionInputs builds it (App.jsx): voids
  // are no floor; spaces stand in for missing slabs; doors solid only when closed.
  const isVoid = (m) => rooms.find((r) => r.id === m.itemId)?.void;
  const spaces = geo.spaces || [];
  const floors = [...(geo.floors || []), ...(spaces.length && SF.slabsMissing(geo.floors, spaces, { upAxis: "y" }) ? SF.floorsFromSpaces(spaces.filter((m) => !isVoid(m)), { upAxis: "y" }) : [])];
  const leaves = (geo.doors || []).filter((m) => m.kind !== "opening");
  const openDoors = (geo.doors || []).filter((m) => v.doors !== "closed" || m.kind === "opening");
  const geometry = {
    walls: geo.walls || [],
    floors,
    voids: spaces.filter(isVoid),
    roofs: geo.roofs || [],
    ceilings: geo.ceilings || [],
    stairs: geo.stairs || [],
    obstacles: geo.obstacles || [],
    ...(v.doors === "closed" ? { doors: leaves } : {}),
    ...(v.snapDoors && openDoors.length ? { openings: openDoors } : {}),
  };
  if (!["open", "closed"].includes(v.doors)) throw new Error(`doors: "open" or "closed", not ${v.doors}`);

  // (a) linings; with `timber`, item 13's (lib/linings.mjs resolveTimberLinings)
  const linings = v.timber ? resolveLinings(v.linings, geo.materials || new Map(), { timber: true }) : resolveLinings(v.linings, geo.materials || new Map());
  // (b) contents
  let contents = null, items = null;
  if (v.furniture === "on") {
    items = furnitureItems(geo.furniture || [], { loads: v.furnitureLoads, scale: v.furnitureScale });
    contents = { mode: "furniture", items };
  } else if (v.furniture === "off") contents = { mode: "none" };
  else if (v.furniture !== "spread") throw new Error(`furniture: "spread", "on" or "off", not ${v.furniture}`);

  const { contentsFuel, ignitionFuel, item } = FC.fuelsFor(v.fireClass);
  const designFire = FC.designFireFor(v.fireClass, v.growth);
  const fireFloor = floorPoint(v.fire, rooms);
  const fire = [fireFloor[0], fireFloor[1] + AGENT, fireFloor[2]];
  const scene = R.buildScene(geometry, {
    upAxis: "y",
    fire,
    maxCells: v.maxCells,
    minCell: v.cell,
    maxCell: v.cell,
    fireLoad: v.fireLoad * 1e6,
    contentsFuel,
    ignitionFuel,
    item,
    designFire,
    seed: v.seed,
    ...(linings ? { materialOf: linings.materialOf } : {}),
    ...(contents ? { contents } : {}),
  });
  if (!scene.ignition) throw new Error("The fire origin is not inside the fire grid: put it on a floor of the building");

  // (c) the points' trees; the solver read at their head height too.
  const pointSpecs = v.points === "rooms" ? rooms.filter((r) => !r.void).map((r) => ({ id: r.name, at: [r.centre[0], r.floor, r.centre[2]] })) : v.points;
  const points = pointSpecs.map((p, n) => ({ id: p.id ?? (p.space || `point ${n + 1}`), at: floorPoint(p.space ? { space: p.space, offset: p.offset } : p, rooms) }));
  const trees = points.map((p) => layerTree(scene.grid, scene.solid, p.at, p.id));
  const layers = layerRecorder(trees, { minRise: v.minRise, rises: v.rises });
  const nodes = Float32Array.from(points.flatMap((p) => [p.at[0], p.at[1] + AGENT, p.at[2]]));

  // Sprinklers, when asked: NFPA 13 per room (as tools/fire-bench.mjs lays them).
  let sprinklers = null;
  if (v.sprinklers) {
    const names = new Map(rooms.map((r) => [r.id, r.name]));
    const heads = SP.layoutRooms(SP.roomsFromSpaces(spaces.filter((m) => !isVoid(m)), { upAxis: "y", names, overhead: [...floors, ...(geo.roofs || [])], ceilings: geo.ceilings, walls: geo.walls })).heads;
    const opt = typeof v.sprinklers === "object" ? v.sprinklers : {};
    sprinklers = heads.length ? { heads, mode: opt.mode || "activation", openOn: opt.openOn || "estimate" } : null;
  }

  // The heat ledger, about ten times a run (MJ), as the harness keeps it (validation-suite.mjs).
  const ledger = [];
  const frames = Math.max(1, Math.round(v.horizon / v.frameSeconds));
  const every = Math.max(1, Math.round(frames / 10));
  const MJ = (x) => (Number.isFinite(x) ? +(x / 1e6).toFixed(4) : null);
  let lastSim = null;
  const inspect = (sim, { k, time, reading }) => {
    lastSim = sim;
    layers.record(sim.T, time);
    if ((k + 1) % every !== 0 && k + 1 !== frames) return;
    const Ta = sim.P.ambient;
    let walls = 0, fuel = 0;
    for (let c = 0; c < sim.N; c += 1) {
      if (sim.inertC[c] > 0) walls += sim.inertC[c] * (sim.Ts[c] - Ta);
      fuel += sim.fuelMass[c];
    }
    const st = sim.stats;
    ledger.push({ t: time, released: MJ(st.released), burner: MJ(sim.burner?.released), pilot: MJ(st.pilotHeat), radiated: MJ(st.radiated), gas: MJ(reading.gasHeat), walls: MJ(walls), shell: MJ(st.shellHeat), leak: MJ(st.leakHeat ?? st.leakEnthalpy), leakAbs: MJ(st.leakEnthalpy), leakKg: +st.leakMass.toFixed(4), fuelLeftKg: +fuel.toFixed(3), ...(v.timber ? timberTallies(sim) : {}) });
  };
  // Item 13's tallies (a variant with `timber`), MJ and kg.
  function timberTallies(sim) {
    const st = sim.stats, TB = sim.wall?.timber;
    const onsets = TB ? Array.from(TB.charAt).filter((x) => x < Infinity) : [];
    return { timberFaces: TB ? TB.faces : 0, timberOnset: onsets.length, timberFirstOnset: onsets.length ? +Math.min(...onsets).toFixed(2) : null, timberPyrolysedKg: +(st.timberPyrolysed ?? 0).toFixed(4), timberOutKg: +(st.timberOut ?? 0).toFixed(4), timberEndotherm: MJ(st.timberEndotherm ?? 0), timberReleased: MJ(st.timberReleased ?? 0) };
  }

  const built = performance.now();
  const out = R.runScene(scene, {
    nodes,
    upAxis: "y",
    agentHeight: AGENT,
    headHeight: HEAD,
    horizon: v.horizon,
    frameSeconds: v.frameSeconds,
    particles: 0,
    smoke: false,
    sprinklers,
    solverOptions: { ...(linings ? { inert: linings.inert } : {}), ...(v.timber ? { timberLinings: 1 } : {}), ...(v.solver || {}) },
    inspect,
  });
  const ran = performance.now();

  const hrr = Array.from(out.hrr, (x) => +x.toFixed(2));
  let peak = 0, peakAt = null;
  hrr.forEach((q, n) => {
    if (q > peak) [peak, peakAt] = [q, (n + 1) * out.frameSeconds];
  });
  const heads = out.sprinklers?.heads || [];
  const firstOf = (key) => heads.reduce((best, hd) => (hd[key] != null && (best == null || hd[key] < best.time) ? { time: hd[key], id: hd.id } : best), null);
  const n = out.n;
  const perPoint = (arr, q) => Array.from({ length: out.K }, (_, k) => +arr[k * n + q].toFixed(2));
  const g = scene.grid;
  return {
    id: v.id,
    model,
    variant: v,
    revision,
    seed: { contents: v.seed, solver: v.solver?.seed ?? 1 },
    grid: { nx: g.nx, ny: g.ny, nz: g.nz, h: +g.h.toFixed(4), cells: g.cells, clipped: scene.clipped },
    ...(scene.openingsSnapped ? { openingsSnapped: scene.openingsSnapped } : {}),
    linings: linings ? { slots: linings.slots(), notes: linings.notes() } : null,
    contents: { ...scene.contentsSummary, ...(scene.contentsSummary.items ? { items: scene.contentsSummary.items.map((it, q) => ({ ...it, name: items?.[q]?.name, class: items?.[q]?.class, source: items?.[q]?.source })) } : {}) },
    fire: { origin: fire.map((x) => +x.toFixed(3)), ignitionCell: scene.ignition.cell, designFire: out.designFire ?? null },
    health: out.health,
    heatRelease: { frameSeconds: out.frameSeconds, kW: hrr, peakKw: +peak.toFixed(2), peakAt, releasedMJ: MJ(out.stats.released) },
    layer: layers.summary(v.threshold),
    head: points.map((p, q) => ({ id: p.id, at: p.at.map((x) => +x.toFixed(3)), height: HEAD, T: perPoint(out.T, q), visibility: perPoint(out.vis, q) })),
    sprinklers: out.sprinklers ? { mode: out.sprinklers.mode, heads: heads.length, onGrid: heads.filter((h) => h.onGrid).length, firstEstimate: firstOf("estimate"), firstLate: firstOf("late"), all: heads } : null,
    ledger,
    ...(v.timber ? { timber: { ...(lastSim ? timberTallies(lastSim) : {}), timberLinings: lastSim?.P.timberLinings ?? null, refused: lastSim?.wall?.timberRefused ?? [], onsetsBy30s: lastSim?.wall?.timber ? Array.from(lastSim.wall.timber.charAt).reduce((acc, x) => { if (x < Infinity) acc[Math.floor(x / 30)] = (acc[Math.floor(x / 30)] || 0) + 1; return acc; }, Array(Math.ceil(v.horizon / 30)).fill(0)) : [], ...(lastSim ? {} : { note: "no frame was read" }) } } : {}),
    timing: { setupS: +((built - t0) / 1000).toFixed(2), runS: +((ran - built) / 1000).toFixed(2) },
  };
}

// ================================================================ main

const csvCell = (x) => (x == null ? "" : /[",\n]/.test(String(x)) ? `"${String(x).replace(/"/g, '""')}"` : String(x));

function summaryCsv(results) {
  const pointIds = [...new Set(results.flatMap((r) => (r.layer || []).map((p) => p.id)))];
  const rises = [...new Set(results.flatMap((r) => (r.layer || []).flatMap((p) => Object.keys(p.timeBelowByMinRise || {}))))];
  const head = ["id", "ok", "error", "cell", "horizon", "fireClass", "growth", "doors", "furniture", "linings", "contentsMassKg", "peakKw", "peakAtS", "releasedMJ", "firstSprinklerS", ...pointIds.map((p) => `belowThreshold_${p}`), ...pointIds.flatMap((p) => rises.map((q) => `belowThreshold_${p}_rise${q}K`)), ...pointIds.map((p) => `minHeight_${p}`), "seedContents", "seedSolver", "commit", "solverDirty", "runS"];
  const rows = results.map((r) => {
    const v = r.variant || {};
    const at = (p, key) => (r.layer || []).find((x) => x.id === p)?.[key];
    return [r.id, r.health?.ok ?? false, r.error || "", v.cell, v.horizon, v.fireClass, v.growth, v.doors, v.furniture, v.linings == null ? "stone" : JSON.stringify(v.linings), r.contents?.mass != null ? +r.contents.mass.toFixed(3) : "", r.heatRelease?.peakKw, r.heatRelease?.peakAt, r.heatRelease?.releasedMJ, r.sprinklers?.firstEstimate?.time ?? "", ...pointIds.map((p) => at(p, "timeBelow")), ...pointIds.flatMap((p) => rises.map((q) => at(p, "timeBelowByMinRise")?.[q])), ...pointIds.map((p) => { const m = at(p, "minHeight"); return Number.isFinite(m) ? m : ""; }), r.seed?.contents, r.seed?.solver, r.revision?.commit, r.revision?.solverDirty, r.timing?.runS];
  });
  return [head, ...rows].map((row) => row.map(csvCell).join(",")).join("\n") + "\n";
}

async function main() {
  const args = process.argv.slice(2);
  const flag = (name, fallback = null) => {
    const i = args.indexOf(name);
    return i >= 0 ? args[i + 1] : fallback;
  };
  const VAL_FLAGS = new Set(["--out", "--jobs", "--only", "--horizon"]);
  const positional = args.filter((a, i) => !a.startsWith("--") && !(i > 0 && VAL_FLAGS.has(args[i - 1])));
  const [ifcPath, variantsPath] = positional;
  const outDir = flag("--out");
  if (!ifcPath || !variantsPath || !outDir) {
    console.error("usage: node tools/studies/materials-study.mjs model.ifc variants.json --out DIR [--jobs N] [--only REGEX] [--horizon S] [--snap-doors]");
    process.exit(2);
  }
  const jobs = Math.max(1, Math.min(8, Number(flag("--jobs", 1)) || 1));
  const only = flag("--only") ? new RegExp(flag("--only")) : null;
  const horizonCap = flag("--horizon") ? Number(flag("--horizon")) : null;
  const snapDoorsCli = args.includes("--snap-doors");
  const spec = JSON.parse(readFileSync(variantsPath, "utf8"));
  const list = (spec.variants || [{ id: "default" }]).map((v, q) => ({ ...DEFAULTS, ...(spec.defaults || {}), ...v, ...(snapDoorsCli ? { snapDoors: true } : {}), id: String(v.id ?? `variant-${q + 1}`) })).filter((v) => !only || only.test(v.id));
  if (horizonCap) for (const v of list) v.horizon = Math.min(v.horizon, horizonCap);
  const ids = new Set();
  for (const v of list) {
    if (ids.has(v.id)) throw new Error(`Two variants share the id ${v.id}`);
    ids.add(v.id);
  }

  const { extract } = await import("../ifc-extract.mjs");
  const { isFurniture } = await import("./lib/furniture.mjs");
  const { VOID_NAME } = await import("../../topologicpy-web-frontend/src/core/spaceFloors.js");
  const t0 = performance.now();
  const geo = await extract(ifcPath, { withDoorFlags: true, withMaterials: true, withFurniture: true, isFurniture });
  const rooms = roomsOf(geo, VOID_NAME);
  const revision = solverRevision();
  const model = { file: path.basename(ifcPath), sha256: createHash("sha256").update(readFileSync(ifcPath)).digest("hex").slice(0, 16) };
  console.log(`${model.file}: ${rooms.length} spaces, ${(geo.furniture || []).length} furniture meshes, ${geo.materials?.size ?? 0} elements with a material (${((performance.now() - t0) / 1000).toFixed(1)} s)`);
  for (const r of rooms) console.log(`  space "${r.name}": centre ${r.centre.map((x) => x.toFixed(2)).join(", ")} (viewer frame, y the floor)${r.void ? ", a void" : ""}`);
  console.log(`solver ${revision.commit?.slice(0, 7)}${revision.solverDirty ? " (solver files differ from it)" : ""}; ${list.length} variant(s), ${jobs} job(s)`);
  mkdirSync(outDir, { recursive: true });

  const shared = { geo: { ...geo, doorFlags: undefined, cores: undefined, coreMeshes: undefined }, rooms, revision, model };
  const results = new Array(list.length);
  let next = 0;
  const runOne = (q) =>
    new Promise((resolve) => {
      const v = list[q];
      const w = new Worker(fileURLToPath(import.meta.url), { workerData: { ...shared, variant: v } });
      w.once("message", (r) => resolve(r));
      w.once("error", (e) => resolve({ id: v.id, variant: v, error: e.message, health: { ok: false } }));
    });
  const lane = async () => {
    while (next < list.length) {
      const q = next++;
      const t = performance.now();
      const r = await runOne(q);
      results[q] = r;
      const file = path.join(outDir, `${list[q].id.replace(/[^A-Za-z0-9._-]+/g, "_")}.json`);
      writeFileSync(file, JSON.stringify(r, null, 1));
      const layer = (r.layer || []).map((p) => `${p.id} ${p.timeBelow ?? "-"} s`).join(", ");
      console.log(`${list[q].id}: ${r.error ? `error: ${r.error}` : `peak ${r.heatRelease.peakKw} kW at ${r.heatRelease.peakAt} s, below ${list[q].threshold} m: ${layer || "no points"}`} (${((performance.now() - t) / 1000).toFixed(1)} s) -> ${file}`);
    }
  };
  await Promise.all(Array.from({ length: Math.min(jobs, list.length) }, lane));
  writeFileSync(path.join(outDir, "summary.csv"), summaryCsv(results));
  console.log(`summary: ${path.join(outDir, "summary.csv")}`);
}

if (isMainThread) {
  if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
} else {
  try {
    parentPort.postMessage(await runVariant(workerData));
  } catch (error) {
    parentPort.postMessage({ id: workerData.variant.id, variant: workerData.variant, error: String(error?.stack || error), health: { ok: false } });
  }
}
