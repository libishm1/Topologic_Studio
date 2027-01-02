/**
 * The egress map and the accessibility audit as one run each, for the worker
 * (workers/egress.worker.js) and the headless check (tools/egress-map-check.mjs):
 * core/egressMap.js on the walkable graph, core/floorRaster.js and
 * core/accessAudit.js on each storey's measuring grid, and what the viewer
 * draws from them.
 */
import { egressMap, prepareEgress, exitField } from "./egressMap.js";
import { compareFields, fastMarching, gridField, RASTER_DEFAULTS, storeyRaster, cellsNear } from "./floorRaster.js";
import { auditStorey, snapStairToBody, stairWidths } from "./accessAudit.js";
import { roomsFromSpaces } from "./sprinklers.js";
import { codeCheck, nodeAreaWeight, storeysOf } from "./codeCheck.js";
import { liftLandings, liftShafts, refugeWidth, stepLinks } from "./accessLinks.js";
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
function setSegments(graph, nodes, useWalls = true) {
  const inSet = new Uint8Array(graph.nodes.length / 3);
  for (const v of nodes) inSet[v] = 1;
  const P = graph.nodes, E = graph.edges;
  const out = [];
  for (let e = 0; e < E.length / 2; e += 1) {
    const a = E[e * 2], b = E[e * 2 + 1];
    if (inSet[a] && inSet[b] && !(useWalls && graph.blocked?.[e])) out.push(P[a * 3], P[a * 3 + 1], P[a * 3 + 2], P[b * 3], P[b * 3 + 1], P[b * 3 + 2]);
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
  result.deadLinks = result.deadEnds ? setSegments(graph, result.deadEnds.corridors.flatMap((c) => c.nodes), opts.useWalls !== false) : new Float32Array(0);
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
  const centres = opts.doorCentre || null;
  const byStorey = new Map(); // storey -> {out, image}
  const nodeWidth = new Float32Array(n);
  const ctx = { graph, base, up, ha, hb, rooms: roomList || [], stairs: geometry.stairs || [] };
  // How many exits the part of a storey each node is in needs, by the code check's own people and
  // rule, not by this grid's floor area: the fewest, and the most where the model leaves it open.
  const { needs } = codeCheck(graph, { exits: opts.exits, levels: opts.levels, useWalls: opts.useWalls, sprinklered: opts.sprinklered, streetElevation: opts.streetElevation ?? null, doubtfulExits: opts.doubtfulExits || [], needs: true });
  // Each lift, and whether a wheelchair gets to it: null until a storey it stops at has been audited.
  const shafts = liftShafts(graph, ha, hb);
  const lifted = new Array(shafts.count).fill(null);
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
  // One storey. Returns the lifts a wheelchair is now known to get to better than before.
  const measure = (s) => {
    const level = floors[s];
    const seeds = [], heights = [], indoors = [];
    for (let v = 0; v < n; v += 1) {
      if (storeyOf[v] !== s || kinds[v] === KIND_DOOR) continue;
      seeds.push([P[v * 3 + ha], P[v * 3 + hb]]);
      heights.push(P[v * 3 + up] - (graph.agentHeight || 0));
      if (!graph.exterior?.[v]) indoors.push(heights[heights.length - 1]);
    }
    if (!seeds.length) return [];
    const laid = gridLevel(indoors.length ? indoors : heights, level);
    const R = storeyRaster(geometry, { level: laid, upAxis: graph.upAxis || "y", seeds, rooms: roomList, spaceNames: names, cell: opts.cell || 0.05, maxCells: opts.maxCells || 2.5e6 });
    if (!R) return [];
    R.links = stepLinks(ctx, R, s, (v) => walkToBody(R, s, v, P[v * 3 + ha], P[v * 3 + hb]));
    // Sources: this storey's exit entrances (exit doors, stair entrances), each from the plan point of its nodes.
    const ways = [];
    // On the entrance floor a stair is a way out only for floor that reaches no exit door, as on the
    // graph, and not for the hall beside it: each cell goes by the graph's node nearest to it.
    const leavesBy = (c, g) => {
      const x = R.a0 + ((c % R.w) + 0.5) * R.cell, y = R.b0 + (Math.floor(c / R.w) + 0.5) * R.cell;
      let best = -1, bestD = Infinity;
      for (let u = 0; u < n; u += 1) {
        if (storeyOf[u] !== s || kinds[u] === KIND_DOOR) continue;
        const d = Math.hypot(P[u * 3 + ha] - x, P[u * 3 + hb] - y);
        if (d < bestD) {
          bestD = d;
          best = u;
        }
      }
      return graphField.exit[best] === g;
    };
    base.groupOf[s].forEach((g, v) => {
      const kind = base.groups[g].kind === "door" ? "exit" : "stair";
      const rx = P[v * 3 + ha], ry = P[v * 3 + hb];
      const pt = kind === "stair" ? walkToBody(R, s, v, rx, ry) : { x: rx, y: ry };
      if (kind === "stair" && base.discharge.has(s) && !cellsNear(R, pt.x, pt.y, 0.75, R.body).cells.some((c) => leavesBy(c, g))) return;
      // An exit is passed through its own door, which must be wide enough like any other.
      const own = kind === "exit" && kinds[v] === KIND_DOOR ? [v] : [];
      ways.push({ x: pt.x, y: pt.y, rawX: rx, rawY: ry, g, kind, viaDoors: [...(pt.viaDoors || []), ...own] });
    });
    const sources = ways.map((w) => ({ ...cellsNear(R, w.x, w.y, 0.75, R.body), id: w.g }));
    const field = gridField(R, sources, { passable: R.body, levelChange: 0.35, links: R.links });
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
    // The graph's farthest walk on this storey, for the comparison, and the floor it reaches that this grid does not.
    let graphFar = 0, onGrid = 0, missed = 0;
    const onGraph = new Map(); // room -> {reached: whether the graph reaches it, asks: its nodes by the exits their part needs}
    for (let v = 0; v < n; v += 1) {
      if (storeyOf[v] !== s || kinds[v] === KIND_DOOR) continue;
      const reached = Number.isFinite(graphField.dist[v]);
      const r = base.roomOf[v];
      if (r >= 0 && kinds[v] === 0) {
        if (!onGraph.has(r)) onGraph.set(r, { reached: false, asks: new Map() });
        const q = onGraph.get(r), ask = 10 * needs[0][v] + needs[1][v];
        q.reached ||= reached;
        if (ask) q.asks.set(ask, (q.asks.get(ask) || 0) + 1);
      }
      if (!reached) continue;
      graphFar = Math.max(graphFar, graphField.dist[v]);
      if (cellsNear(R, P[v * 3 + ha], P[v * 3 + hb], 0.4, R.body).cells.some((k) => Number.isFinite(field.dist[k]))) onGrid = Math.max(onGrid, graphField.dist[v]);
      else missed += nodeAreaWeight(graph, v) * (graph.spacing || 0.5) ** 2;
    }
    const check = opts.fastMarching ? compareFields(field.dist, fastMarching(R, sources, { passable: R.body, links: R.links }), R.body) : null;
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
          // The door's own centre: its node may stand up to a grid step beside it.
          x: centres && !Number.isNaN(centres[v * 2]) ? centres[v * 2] : P[v * 3 + ha],
          y: centres && !Number.isNaN(centres[v * 2 + 1]) ? centres[v * 2 + 1] : P[v * 3 + hb],
          nodeAt: [P[v * 3 + ha], P[v * 3 + hb]],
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
    const stairList = graph.widths ? [] : stairWidths(R);
    const discharge = base.discharge.has(s);
    const lifts = [];
    for (const [v, shaft] of shafts.of) {
      // On the entrance floor a lift is only asked for; elsewhere it brings what it got there.
      const known = discharge ? "pass" : lifted[shaft] || "fail";
      for (const at of storeyOf[v] === s ? liftLandings(ctx, R, s, v) : []) {
        const state = at.unsure && known === "pass" ? "cannot tell" : known;
        const why = known === "fail" ? "no wheelchair way to the lift from the entrance" : at.unsure ? "no door drawn in the lift's shaft" : "the way to the lift from the entrance is not certain";
        lifts.push({ x: at.x, y: at.y, kind: "lift", shaft, viaDoors: at.viaDoors, unsure: at.unsure, state, why });
      }
    }
    const entrances = discharge ? ways.filter((w) => w.kind === "exit") : lifts;
    const wayList = [
      ...ways.filter((w) => w.kind === "exit"),
      ...ways.filter((w) => w.kind === "stair").map((w) => {
        if (graph.widths) return { ...w, width: refugeWidth(ctx, R, s, w.g) };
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
      // On the entrance floor a lift leads only to other floors: no way out.
      ...(discharge ? [] : lifts),
    ];
    // Two accessible ways out where the code check asks a room's part of the storey for two exits or
    // more, else one; for a room with no part of its own, what most of the storey is asked.
    const most = (asks) => [...asks].sort((a, b) => b[1] - a[1] || b[0] - a[0])[0]?.[0];
    const storeyAsks = new Map();
    for (const { asks } of onGraph.values()) for (const [ask, k] of asks) storeyAsks.set(ask, (storeyAsks.get(ask) || 0) + k);
    const required = (r) => {
      const ask = most(onGraph.get(r)?.asks || []) ?? most(storeyAsks) ?? 11;
      return [Math.floor(ask / 10) > 1 ? 2 : 1, ask % 10 > 1 ? 2 : 1];
    };
    const audit = auditStorey(R, { profile: opts.profile || "icc", rooms: roomList, doors, entrances, ways: wayList, lifts: discharge ? lifts : [], required });
    // Rooms of this storey with floor on the graph, too far above or below the grid to be measured on it.
    const notMeasured = (roomList || []).filter((r) => {
      if (!r?.footprint || !Number.isFinite(r.floor) || Math.abs(r.floor - laid) <= RASTER_DEFAULTS.band || VOID_NAME.test(r.name || "")) return false;
      let of = 0;
      for (let i = 0; i < floors.length; i += 1) if (floors[i] <= r.floor + 0.5) of = i;
      return of === s && seeds.some(([x, y], i) => Math.abs(heights[i] - r.floor) <= RASTER_DEFAULTS.band && inFootprint(r.footprint, x, y));
    }).map((r) => ({ name: r.name || null, above: r.floor - laid }));
    // Rooms on this grid that it could not walk to: by the graph there is a way in, or there is none.
    const offGrid = [], noWayIn = [];
    const left = new Map([...onGraph.keys()].filter((r) => !audit.reached.foot.has(r) && Math.abs(roomList[r].floor - laid) <= RASTER_DEFAULTS.band && !VOID_NAME.test(roomList[r].name || "")).map((r) => [r, { cells: 0, stair: 0, body: 0 }]));
    if (left.size) for (let k = 0; k < R.room.length; k += 1) {
      const c = left.get(R.room[k]);
      if (!c) continue;
      c.cells += 1;
      c.stair += R.stair[k];
      c.body += R.body[k];
    }
    for (const [r, c] of left) {
      // A stair's own room, its floor all treads, is no room to reach.
      if (c.stair > c.cells / 2 || (c.stair && !c.body)) continue;
      const { reached } = onGraph.get(r);
      (reached ? offGrid : noWayIn).push({ name: roomList[r].name || null, area: roomList[r].area });
      if (!reached) continue;
      audit.reached.cannotTell.add(r);
      audit.issues.push({ kind: "Not on the fine grid (cannot tell)", severity: "medium", room: r, name: roomList[r].name || `Room ${r}`, measured: "the graph reaches it, the fine grid does not", required: "a check on site" });
    }
    audit.rooms.onFoot += offGrid.length;
    audit.rooms.total += offGrid.length;
    audit.rooms.cannotTell += offGrid.length;
    if (offGrid.length) audit.rooms.cannotTellReasons.push("not on the fine grid");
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
    const better = audit.lifts.filter(({ shaft, state }) => state !== "fail" && lifted[shaft] !== "pass" && lifted[shaft] !== state).map(({ shaft, state }) => {
      // One that is surely reached at one of its stops stays so.
      if (lifted[shaft] !== "pass") lifted[shaft] = state;
      return shaft;
    });
    const asked = audit.egress.map((q) => q.required);
    const out = {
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
      // Floor the graph reaches and this grid does not, m2, where the graph's farthest walk starts on
      // it: `farthest` is then not the storey's. Null otherwise.
      missed: graphFar > onGrid + 0.5 ? missed : null,
      fastMarching: check,
      stairs: wayList.filter((w) => w.kind === "stair").map((w) => ({ width: w.width, at: lift3([w.x, w.y]) })),
      audit: {
        profile: audit.profile.label,
        clause: audit.profile.clause,
        rooms: audit.rooms,
        notMeasured,
        noWayIn,
        bothLeaves: audit.bothLeaves,
        issues: audit.issues.map((i) => ({ ...i, at: lift3(i.at) })),
        act: audit.act.map((a) => ({ ...a, at: lift3(a.at) })),
        egress: audit.egress,
        // The ways out a room needs, the most of any; `mixed` where parts of the storey need different numbers.
        required: asked.length ? Math.max(...asked) : required(-1)[1],
        mixed: new Set(asked).size > 1,
        entrance: discharge,
        lifts: new Set(lifts.map((q) => q.shaft)).size,
      },
    };
    byStorey.set(s, { out, image: { storey: s, level: laid, a0: R.a0, b0: R.b0, cell: R.cell, w: R.w, h: R.h, distance: distanceImage(R, field.dist, opts.limit), access: accessImage(R, audit) } });
    return better;
  };
  // The entrance floor first: which lifts a wheelchair gets to there decides the other floors, and
  // a lift reached only by another lift is taken to its floors after that.
  const stops = (s, shaft) => [...shafts.of].some(([v, g]) => g === shaft && storeyOf[v] === s);
  const left = floors.map((_, s) => s).sort((a, b) => (base.discharge.has(b) ? 1 : 0) - (base.discharge.has(a) ? 1 : 0));
  while (left.length) {
    const next = left.findIndex((s) => base.discharge.has(s) || lifted.some((state, g) => state && stops(s, g)));
    const s = left.splice(Math.max(0, next), 1)[0];
    for (const g of measure(s)) for (const t of byStorey.keys()) if (t !== s && !base.discharge.has(t) && !left.includes(t) && stops(t, g)) left.push(t);
  }
  const done = [...byStorey.keys()].sort((a, b) => a - b).map((s) => byStorey.get(s));
  const storeys = done.map((q) => q.out), images = done.map((q) => q.image);
  const map = runMap(graph, opts, roomList, nodeWidth);
  return { storeys, images, map, ms: performance.now() - t0 };
}

