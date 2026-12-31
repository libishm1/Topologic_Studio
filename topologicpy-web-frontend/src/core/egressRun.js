/**
 * The egress map and the accessibility audit as one run each, for the worker
 * (workers/egress.worker.js) and the headless check (tools/egress-map-check.mjs):
 * core/egressMap.js on the walkable graph, core/floorRaster.js and
 * core/accessAudit.js on each storey's measuring grid, and what the viewer
 * draws from them.
 */
import { egressMap, prepareEgress, exitField } from "./egressMap.js";
import { compareFields, fastMarching, gridField, RASTER_DEFAULTS, storeyRaster, widthClasses, WIDTH_CLASSES, cellsNear } from "./floorRaster.js";
import { auditStorey, snapStairToBody, stairWidths } from "./accessAudit.js";
import { roomsFromSpaces } from "./sprinklers.js";
import { storeysOf } from "./codeCheck.js";
import { VOID_NAME } from "./spaceFloors.js";
const KIND_DOOR = 2;
const KIND_LIFT = 3;

/** Segments (viewer frame, six numbers each) along routes given as node lists. */
function routeSegments(P, routes) {
  const out = [];
  for (const route of routes) for (let i = 1; i < route.length; i += 1) out.push(P[route[i - 1] * 3], P[route[i - 1] * 3 + 1], P[route[i - 1] * 3 + 2], P[route[i] * 3], P[route[i] * 3 + 1], P[route[i] * 3 + 2]);
  return Float32Array.from(out);
}

/** Segments of the graph's links between nodes of a set. */
function setSegments(graph, nodes) {
  const inSet = new Uint8Array(graph.nodes.length / 3);
  for (const v of nodes) inSet[v] = 1;
  const P = graph.nodes, E = graph.edges;
  const out = [];
  for (let e = 0; e < E.length / 2; e += 1) {
    const a = E[e * 2], b = E[e * 2 + 1];
    if (inSet[a] && inSet[b]) out.push(P[a * 3], P[a * 3 + 1], P[a * 3 + 2], P[b * 3], P[b * 3 + 1], P[b * 3 + 2]);
  }
  return Float32Array.from(out);
}

export function rooms(geometry, names, upAxis) {
  if (!geometry?.spaces?.length) return [];
  const overhead = [...(geometry.floors || []), ...(geometry.roofMeshes || [])];
  const found = roomsFromSpaces(geometry.spaces, { upAxis, names, overhead, ceilings: geometry.ceilings, walls: geometry.walls });
  return (found?.rooms ? found.rooms : found) || [];
}

/** The map, with what the viewer draws made here. */
export function runMap(graph, opts, roomList, widthAt = null) {
  const result = egressMap(graph, { ...opts, rooms: roomList, widthAt });
  const P = graph.nodes;
  result.routeLinks = routeSegments(P, result.rooms.filter((r) => r.route.length > 1).map((r) => r.route));
  result.deadLinks = result.deadEnds ? setSegments(graph, result.deadEnds.corridors.flatMap((c) => c.nodes)) : new Float32Array(0);
  if (result.deadEnds) for (const c of result.deadEnds.corridors) delete c.nodes;
  for (const r of result.rooms) delete r.route;
  return result;
}

/** RGBA for a storey: the walk to the nearest exit in 5 m bands up to the limit, red beyond, grey where it reaches none. */
function distanceImage(R, dist, limit) {
  const N = R.w * R.h;
  const out = new Uint8ClampedArray(N * 4);
  const top = Number.isFinite(limit) ? limit : 60;
  // A sequential ramp, light near an exit to dark far from it.
  const ramp = [[254, 240, 138], [163, 230, 53], [52, 211, 153], [34, 211, 238], [59, 130, 246], [99, 102, 241], [124, 58, 237], [76, 29, 149]];
  for (let k = 0; k < N; k += 1) {
    if (!R.walk[k]) continue;
    const d = dist[k];
    let c;
    if (!Number.isFinite(d)) c = [148, 163, 184];
    else if (d > top) c = [220, 38, 38];
    else c = ramp[Math.min(ramp.length - 1, Math.floor((d / top) * ramp.length))];
    // A contour every 5 m.
    const edge = Number.isFinite(d) && d % 5 < R.cell * 1.2 && d > R.cell;
    out[k * 4] = edge ? 30 : c[0];
    out[k * 4 + 1] = edge ? 41 : c[1];
    out[k * 4 + 2] = edge ? 59 : c[2];
    out[k * 4 + 3] = 210;
  }
  return out;
}

/** RGBA for the audit: green where a wheelchair goes, darker where it can turn; blue where width is estimated (cannot tell); amber on foot only; red reached by neither. */
function accessImage(R, audit) {
  const N = R.w * R.h;
  const out = new Uint8ClampedArray(N * 4);
  const chair = audit.fields.chair.dist;
  const chairOpt = audit.fields.chairOpt?.dist;
  const foot = audit.fields.foot.dist;
  const ctRooms = audit.reached?.cannotTell;
  for (let k = 0; k < N; k += 1) {
    if (!R.walk[k]) continue;
    let c;
    const inCtRoom = ctRooms && R.room[k] >= 0 && ctRooms.has(R.room[k]);
    if (inCtRoom) c = [14, 165, 233];
    else if (Number.isFinite(chair[k])) c = audit.turn[k] ? [21, 128, 61] : [74, 222, 128];
    else if (chairOpt && Number.isFinite(chairOpt[k])) c = [14, 165, 233];
    else if (Number.isFinite(foot[k])) c = [245, 158, 11];
    else if (R.body[k]) c = [220, 38, 38];
    else c = [203, 213, 225];
    out[k * 4] = c[0];
    out[k * 4 + 1] = c[1];
    out[k * 4 + 2] = c[2];
    out[k * 4 + 3] = 200;
  }
  return out;
}

/**
 * The height a storey's measuring grid is laid at: `level`, unless another
 * floor height has more of the storey's floor within the grid's band. A storey
 * with a lower or raised part has the mean height of both (floorLevels), which
 * may be more than the band away from every floor it has.
 */
export function gridLevel(heights, level, band = RASTER_DEFAULTS.band) {
  const near = (z, within) => heights.reduce((n, h) => n + (Math.abs(h - z) <= within + 1e-6 ? 1 : 0), 0);
  let best = level, most = near(level, band);
  if (most === heights.length) return level;
  // Between floors, `level` gives way to a floor with as much in its band.
  let floorless = near(level, 0.02) < 0.1 * heights.length;
  for (const z of new Set(heights.map((h) => Math.round(h * 100) / 100))) {
    // Only a height with floor of its own, not one on the way up a ramp.
    if (near(z, 0.02) < 0.1 * heights.length) continue;
    const n = near(z, band);
    if (n > most || (n === most && (floorless || (best !== level && Math.abs(z - level) < Math.abs(best - level))))) {
      best = z;
      most = n;
      floorless = false;
    }
  }
  return best;
}

/** Whether plan point (x, y) is in a footprint (triangles, six numbers each). */
function inFootprint(T, x, y) {
  for (let t = 0; t + 5 < T.length; t += 6) {
    const d = (T[t + 3] - T[t + 5]) * (T[t] - T[t + 4]) + (T[t + 4] - T[t + 2]) * (T[t + 1] - T[t + 5]);
    if (!d) continue;
    const u = ((T[t + 3] - T[t + 5]) * (x - T[t + 4]) + (T[t + 4] - T[t + 2]) * (y - T[t + 5])) / d;
    const v = ((T[t + 5] - T[t + 1]) * (x - T[t + 4]) + (T[t] - T[t + 4]) * (y - T[t + 5])) / d;
    if (u >= 0 && v >= 0 && u + v <= 1) return true;
  }
  return false;
}

export function runFine(graph, opts, geometry, roomList, names) {
  const t0 = performance.now();
  const P = graph.nodes;
  const up = { x: 0, y: 1, z: 2 }[graph.upAxis || "y"] ?? 1;
  const [ha, hb] = [0, 1, 2].filter((c) => c !== up);
  const n = P.length / 3;
  const kinds = graph.kinds || new Uint8Array(n);
  const storeyOf = storeysOf(graph, opts.levels);
  const base = prepareEgress(graph, { exits: opts.exits, levels: opts.levels, useWalls: opts.useWalls, streetElevation: opts.streetElevation ?? null, rooms: roomList });
  const graphField = exitField(base);
  const floors = base.floors;
  const declared = opts.doorWidth || new Float32Array(n);
  const frameWidths = opts.doorFrameWidth || null;
  const estimatedFlags = opts.doorEstimated || null;
  const statedFlags = opts.doorSizesStated || null;
  const pairWidths = opts.doorPairWidth || null;
  const pairFrames = opts.doorPairFrame || null;
  const doubts = opts.doorDoubts || {};
  const storeys = [];
  const nodeWidth = new Float32Array(n);
  const images = [];
  // When a real stair entrance starts inside the stair's own raster footprint
  // (zero R.body cells within 0.75 m), walk outward on unblocked same-storey
  // graph edges first (never crossing a party wall) to find the nearest
  // walkable R.body landing point, falling back to raster stair flood. The
  // doors passed on the way are kept: the audit must not carry a wheelchair
  // through one too narrow for it.
  const walkToBody = (R, s, v, x0, y0) => {
    if (cellsNear(R, x0, y0, 0.75, R.body).cells.length) return { x: x0, y: y0, viaDoors: [] };
    const seen = new Set([v]);
    const q = [[v, 0, []]];
    for (let head = 0; head < q.length; head += 1) {
      const [u, d, passed] = q[head];
      if (d > 3.0) continue;
      const viaDoors = kinds[u] === KIND_DOOR ? [...passed, u] : passed;
      if (u !== v) {
        const ux = P[u * 3 + ha], uy = P[u * 3 + hb];
        const i = Math.floor((ux - R.a0) / R.cell), j = Math.floor((uy - R.b0) / R.cell);
        if (i >= 0 && j >= 0 && i < R.w && j < R.h && R.body[j * R.w + i]) return { x: ux, y: uy, viaDoors };
      }
      for (let k = base.indptr[u]; k < base.indptr[u + 1]; k += 1) {
        if (base.blocked && base.blocked[base.edgeIds[k]]) continue;
        const w = base.neighbours[k];
        if (seen.has(w) || base.storeyOf[w] !== s) continue;
        seen.add(w);
        q.push([w, d + base.lengths[base.edgeIds[k]], viaDoors]);
      }
    }
    return snapStairToBody(R, x0, y0);
  };
  for (let s = 0; s < floors.length; s += 1) {
    const level = floors[s];
    const seeds = [], heights = [], indoors = [];
    for (let v = 0; v < n; v += 1) {
      if (storeyOf[v] !== s || kinds[v] === KIND_DOOR) continue;
      seeds.push([P[v * 3 + ha], P[v * 3 + hb]]);
      heights.push(P[v * 3 + up] - (graph.agentHeight || 0));
      if (!graph.exterior?.[v]) indoors.push(heights[heights.length - 1]);
    }
    if (!seeds.length) continue;
    const laid = gridLevel(indoors.length ? indoors : heights, level);
    const R = storeyRaster(geometry, { level: laid, upAxis: graph.upAxis || "y", seeds, rooms: roomList, spaceNames: names, cell: opts.cell || 0.05, maxCells: opts.maxCells || 2.5e6 });
    if (!R) continue;
    // Sources: this storey's exit entrances (exit doors, stair entrances), each from the plan point of its nodes.
    const ways = [];
    base.groupOf[s].forEach((g, v) => {
      const kind = base.groups[g].kind === "door" ? "exit" : "stair";
      const rx = P[v * 3 + ha], ry = P[v * 3 + hb];
      const pt = kind === "stair" ? walkToBody(R, s, v, rx, ry) : { x: rx, y: ry };
      // An exit is passed through its own door, which must be wide enough like any other.
      const own = kind === "exit" && kinds[v] === KIND_DOOR ? [v] : [];
      ways.push({ x: pt.x, y: pt.y, rawX: rx, rawY: ry, g, kind, viaDoors: [...(pt.viaDoors || []), ...own] });
    });
    const sources = ways.map((w) => ({ ...cellsNear(R, w.x, w.y, 0.75, R.body), id: w.g }));
    const field = gridField(R, sources, { passable: R.body, levelChange: 0.35 });
    let far = 0, farAt = -1, sum = 0, count = 0, none = 0;
    for (let k = 0; k < field.dist.length; k += 1) {
      if (!R.body[k]) continue;
      const d = field.dist[k];
      if (!Number.isFinite(d)) {
        none += 1;
        continue;
      }
      if (d > far) {
        far = d;
        farAt = k;
      }
      sum += d;
      count += 1;
    }
    // The graph's farthest walk on this storey, for the comparison.
    let graphFar = 0;
    for (let v = 0; v < n; v += 1) if (storeyOf[v] === s && kinds[v] !== KIND_DOOR && Number.isFinite(graphField.dist[v])) graphFar = Math.max(graphFar, graphField.dist[v]);
    const check = opts.fastMarching ? compareFields(field.dist, fastMarching(R, sources, { passable: R.body }), R.body) : null;
    // Each graph node's clear width on the grid, for the dead-end exception.
    for (let v = 0; v < n; v += 1) {
      if (storeyOf[v] !== s) continue;
      const i = Math.floor((P[v * 3 + ha] - R.a0) / R.cell), j = Math.floor((P[v * 3 + hb] - R.b0) / R.cell);
      if (i < 0 || j < 0 || i >= R.w || j >= R.h) continue;
      let best = 0;
      for (const k of cellsNear(R, P[v * 3 + ha], P[v * 3 + hb], 0.3).cells) best = Math.max(best, R.clear[k]);
      if (best > 0) nodeWidth[v] = 2 * best + R.cell / 2;
    }
    // The audit.
    const doors = [];
    for (let v = 0; v < n; v += 1) {
      if (storeyOf[v] === s && kinds[v] === KIND_DOOR) {
        const fw = frameWidths && frameWidths[v] > 0 ? frameWidths[v] : null;
        const est = Boolean(estimatedFlags && estimatedFlags[v]);
        doors.push({
          x: P[v * 3 + ha],
          y: P[v * 3 + hb],
          width: declared[v] > 0 ? declared[v] : null,
          frameWidth: fw,
          widthEstimated: est,
          sizesStated: Boolean(statedFlags && statedFlags[v]),
          pairWidth: pairWidths && pairWidths[v] > 0 ? pairWidths[v] : null,
          pairFrame: pairFrames && pairFrames[v] > 0 ? pairFrames[v] : null,
          doubt: doubts[v] || null,
          label: opts.doorNames?.[v] || null,
          node: v,
        });
      }
    }
    const stairList = stairWidths(R);
    const lifts = [];
    for (let v = 0; v < n; v += 1) if (storeyOf[v] === s && kinds[v] === KIND_LIFT) lifts.push({ x: P[v * 3 + ha], y: P[v * 3 + hb], kind: "lift" });
    const discharge = base.discharge.has(s);
    const entrances = discharge ? ways.filter((w) => w.kind === "exit") : lifts;
    const wayList = [
      ...ways.filter((w) => w.kind === "exit"),
      ...ways.filter((w) => w.kind === "stair").map((w) => {
        let width = null, best = Infinity;
        const sx = w.rawX ?? w.x, sy = w.rawY ?? w.y;
        for (const st of stairList) {
          const d = Math.hypot(st.x - sx, st.y - sy);
          if (d < best && d < 6) {
            best = d;
            width = st.width;
          }
        }
        return { ...w, width };
      }),
      ...lifts,
    ];
    // The load is on the walkable floor, as in the code check, not on where a body's
    // centre fits: that left out a strip along every wall and undercounted by a fifth.
    const occupants = Math.ceil(R.walkArea / (opts.occupantArea || 9));
    const audit = auditStorey(R, { profile: opts.profile || "icc", rooms: roomList, doors, entrances, ways: wayList, required: occupants > 49 ? 2 : 1 });
    // Rooms of this storey with floor on the graph, too far above or below the grid to be measured on it.
    const notMeasured = (roomList || []).filter((r) => {
      if (!r?.footprint || !Number.isFinite(r.floor) || Math.abs(r.floor - laid) <= RASTER_DEFAULTS.band || VOID_NAME.test(r.name || "")) return false;
      let of = 0;
      for (let i = 0; i < floors.length; i += 1) if (floors[i] <= r.floor + 0.5) of = i;
      return of === s && seeds.some(([x, y], i) => Math.abs(heights[i] - r.floor) <= RASTER_DEFAULTS.band && inFootprint(r.footprint, x, y));
    }).map((r) => ({ name: r.name || null, above: r.floor - laid }));
    const widths = widthClasses(R);
    let narrowArea = 0;
    const passageClass = WIDTH_CLASSES.indexOf(audit.profile.passage);
    for (let k = 0; k < widths.length; k += 1) if (R.walk[k] && widths[k] < passageClass) narrowArea += R.cell * R.cell;
    const at = (k) => {
      const p = [0, 0, 0];
      p[ha] = R.a0 + ((k % R.w) + 0.5) * R.cell;
      p[hb] = R.b0 + (Math.floor(k / R.w) + 0.5) * R.cell;
      p[up] = laid;
      return p;
    };
    const lift3 = (xy) => {
      if (!xy) return null;
      const p = [0, 0, 0];
      p[ha] = xy[0];
      p[hb] = xy[1];
      p[up] = laid;
      return p;
    };
    storeys.push({
      storey: s,
      level,
      cell: R.cell,
      cells: R.w * R.h,
      walkArea: R.walkArea,
      bodyArea: R.bodyArea,
      farthest: far,
      farthestAt: farAt >= 0 ? at(farAt) : null,
      graphFarthest: graphFar,
      mean: count ? sum / count : 0,
      noWayOut: none * R.cell * R.cell,
      fastMarching: check,
      narrowArea,
      stairs: stairList.map((st) => ({ width: st.width, at: lift3([st.x, st.y]) })),
      audit: {
        profile: audit.profile.label,
        clause: audit.profile.clause,
        rooms: audit.rooms,
        notMeasured,
        bothLeaves: audit.bothLeaves,
        issues: audit.issues.map((i) => ({ ...i, at: lift3(i.at) })),
        act: audit.act.map((a) => ({ ...a, at: lift3(a.at) })),
        egress: audit.egress,
        required: occupants > 49 ? 2 : 1,
      },
    });
    images.push({ storey: s, level: laid, a0: R.a0, b0: R.b0, cell: R.cell, w: R.w, h: R.h, distance: distanceImage(R, field.dist, opts.limit), access: accessImage(R, audit) });
  }
  const map = runMap(graph, opts, roomList, nodeWidth);
  return { storeys, images, map, ms: performance.now() - t0 };
}

