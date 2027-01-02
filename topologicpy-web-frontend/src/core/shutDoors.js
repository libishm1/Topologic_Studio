/**
 * What shutting a door does to the ways out, for the egress map (egressMap.js).
 *
 * The walkable graph is condensed once into parts: pieces of floor joined
 * without passing a doorway, flights of stairs, and the doors between them. A
 * door is its doorway, not its node alone: on a fine grid other links pass
 * through the same opening beside the node, and a door shut only at its node
 * could still be walked through. A few hundred parts stand for tens of
 * thousands of places, so searching them again for every closed exit costs
 * next to nothing.
 */
const KIND_FLOOR = 0;
const KIND_STAIR = 1;
const KIND_DOOR = 2;
/** Floor this close (m) to a door's line stands in the doorway: some leaves are drawn a few degrees off their wall. */
const IN_DOORWAY_M = 0.1;
/** A link this far (m) past the door's measured width still goes through its opening. */
const JAMB_M = 0.05;
/** Floor and links more than this (m) above or below a door's sill are not in its doorway. */
const SILL_M = 0.5;
/** Plan cells (m) the doors are looked up in. */
const CELL_M = 2;

/**
 * Each doorway: the places standing in it, and the links that go through it
 * beside those. Only the door's own node where the graph does not say which
 * way the door faces. Shared with the sprinkler layout (storeyHeads.js).
 */
export function doorways(base) {
  const { graph, n, kinds, indptr, neighbours, edgeIds, up, h0, h1 } = base;
  const P = graph.nodes;
  const lift = graph.agentHeight || 0;
  const cells = new Map();
  const list = [];
  const key = (i, j) => i * 1e6 + j;
  (graph.doors || []).forEach((d, i) => {
    const ux = d.ux ?? graph.doorPoints?.[i]?.[3], uy = d.uy ?? graph.doorPoints?.[i]?.[4];
    if (!(d.node >= 0) || !Number.isFinite(ux) || !Number.isFinite(uy) || !(d.width > 0)) return;
    const door = { ...d, ux, uy, half: d.width / 2 + JAMB_M, nodes: [], links: [] };
    const r = door.half + 1;
    for (let a = Math.floor((d.x - r) / CELL_M); a <= Math.floor((d.x + r) / CELL_M); a += 1) {
      for (let b = Math.floor((d.y - r) / CELL_M); b <= Math.floor((d.y + r) / CELL_M); b += 1) {
        const k = key(a, b);
        if (!cells.has(k)) cells.set(k, []);
        cells.get(k).push(door);
      }
    }
    list.push(door);
  });
  if (!list.length) return list;
  const at = (door, v) => {
    const x = P[v * 3 + h0] - door.x, y = P[v * 3 + h1] - door.y;
    return [x * door.ux + y * door.uy, y * door.ux - x * door.uy];
  };
  for (let v = 0; v < n; v += 1) {
    const near = cells.get(key(Math.floor(P[v * 3 + h0] / CELL_M), Math.floor(P[v * 3 + h1] / CELL_M)));
    if (!near) continue;
    for (const door of near) {
      if (Math.abs(P[v * 3 + up] - lift - door.sill) > SILL_M) continue;
      const [along, across] = at(door, v);
      if (kinds[v] === KIND_FLOOR && Math.abs(along) <= door.half && Math.abs(across) <= IN_DOORWAY_M) door.nodes.push(v);
      for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
        const w = neighbours[k];
        if (w < v) continue;
        const [along2, across2] = at(door, w);
        if (across >= 0 === across2 >= 0) continue;
        if (Math.abs(along + (across / (across - across2)) * (along2 - along)) <= door.half) door.links.push(edgeIds[k]);
      }
    }
  }
  return list;
}

/**
 * The building's parts and what joins them, made once and kept on `base`
 * (egressMap.js prepareEgress).
 *
 * @returns {{partOf: Int32Array, count: number, adj: number[][], storey: Int32Array,
 *            stair: Int32Array, outdoor: Uint8Array, door: Int32Array, links: number[][],
 *            exit: Uint8Array, flights: number[]}}
 *   partOf   node -> part, -1 on lifts and escalators
 *   storey   the storey a part is walked on, -1 on stairs between storeys
 *   stair    the exit stair a part belongs to (its piece), else -1
 *   door     the door node a part is the doorway of, else -1
 *   links    doorway part -> the links shut with it
 *   exit     1 on a doorway that is a way out of the building
 *   flights  the parts that are flights of an exit stair
 */
export function buildingParts(base) {
  if (base.parts) return base.parts;
  const { n, kinds, storeyOf, interiorStep, stairPiece, outdoor, indptr, neighbours, edgeIds, blocked, entrances } = base;
  const open = (k) => !(blocked && blocked[edgeIds[k]]);
  const walkStorey = (v) => (storeyOf[v] >= 0 ? storeyOf[v] : interiorStep[v]);
  const flight = (v) => (storeyOf[v] < 0 && interiorStep[v] < 0 ? stairPiece[v] : -1);
  const passable = (v) => kinds[v] === KIND_FLOOR || kinds[v] === KIND_DOOR || kinds[v] === KIND_STAIR;
  const wayOut = new Uint8Array(n);
  for (const v of base.exits) {
    // A door between two halls that each have a final exit is on the list, but is not itself a way out (codeCheck.js).
    if (v >= 0 && v < n && (storeyOf[v] < 0 || entrances[storeyOf[v]].has(v))) wayOut[v] = 1;
  }
  // The places at the head of a ramp that leads down and out are shut with it, like a doorway, though no door is there.
  const head = new Uint8Array(n);
  for (const map of entrances) for (const [v, id] of map) if (id.startsWith("ramp ")) head[v] = 1;

  const partOf = new Int32Array(n).fill(-1);
  const door = [];
  for (let v = 0; v < n; v += 1) if (kinds[v] === KIND_DOOR || wayOut[v] || head[v]) partOf[v] = door.push(v) - 1;
  const links = door.map(() => []);
  const through = new Map(); // link -> the doorways it goes through beside their nodes
  for (const d of doorways(base)) {
    const p = partOf[d.node];
    // Only the places joined to the door's own node: floor on the same line below a ramp's gate is not at the gate.
    const standing = new Set(d.nodes), queue = [d.node];
    for (let i = 0; i < queue.length; i += 1) {
      for (let k = indptr[queue[i]]; k < indptr[queue[i] + 1]; k += 1) {
        const w = neighbours[k];
        if (partOf[w] >= 0 || !standing.has(w) || !open(k)) continue;
        partOf[w] = p;
        queue.push(w);
      }
    }
    for (const e of d.links) {
      if (!through.has(e)) through.set(e, []);
      through.get(e).push(p);
      links[p].push(e);
    }
  }

  // Everything else, joined by the links that are open and go through no doorway.
  let count = door.length;
  const first = [];
  for (let v = 0; v < n; v += 1) {
    if (partOf[v] >= 0 || !passable(v)) continue;
    const s = walkStorey(v), f = flight(v), o = outdoor[v];
    partOf[v] = count;
    first.push(v);
    const stack = [v];
    while (stack.length) {
      const u = stack.pop();
      for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
        const w = neighbours[k];
        if (partOf[w] >= 0 || !open(k) || !passable(w) || through.has(edgeIds[k])) continue;
        if (walkStorey(w) !== s || flight(w) !== f || outdoor[w] !== o) continue;
        partOf[w] = count;
        stack.push(w);
      }
    }
    count += 1;
  }

  const sets = Array.from({ length: count }, () => new Set());
  const join = (a, b) => {
    if (a === b) return;
    sets[a].add(b);
    sets[b].add(a);
  };
  for (let v = 0; v < n; v += 1) {
    const a = partOf[v];
    if (a < 0) continue;
    for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
      const w = neighbours[k], b = partOf[w], e = edgeIds[k];
      if (b < 0) continue;
      if (a < door.length) links[a].push(e);
      if (w < v || !open(k)) continue;
      const via = a >= door.length && b >= door.length ? through.get(e) : null;
      if (via) for (const p of via) {
        join(a, p);
        join(p, b);
      }
      else join(a, b);
    }
  }
  const storey = new Int32Array(count).fill(-1), stair = new Int32Array(count).fill(-1);
  const outside = new Uint8Array(count), exit = new Uint8Array(count), doorOf = new Int32Array(count).fill(-1);
  door.forEach((v, p) => {
    doorOf[p] = kinds[v] === KIND_DOOR || wayOut[v] ? v : -1;
    exit[p] = wayOut[v];
    storey[p] = walkStorey(v);
  });
  first.forEach((v, i) => {
    const p = door.length + i;
    storey[p] = walkStorey(v);
    stair[p] = flight(v);
    outside[p] = outdoor[v];
  });
  const flights = [];
  for (let p = 0; p < count; p += 1) if (stair[p] >= 0) flights.push(p);
  base.parts = { partOf, count, adj: sets.map((x) => [...x]), storey, stair, outdoor: outside, door: doorOf, links, exit, flights };
  return base.parts;
}

/**
 * Each storey's regions, with the parts in `shut` out of use: the parts joined
 * without leaving the storey. `out`: whether a region has an open exit door;
 * `stairs`: per region, stair -> its flights that reach it.
 */
function regionsOf(parts, shut) {
  const region = new Int32Array(parts.count).fill(-1);
  const out = [], stairs = [];
  for (let p = 0; p < parts.count; p += 1) {
    if (region[p] >= 0 || shut[p] || parts.storey[p] < 0) continue;
    const r = out.push(false) - 1;
    region[p] = r;
    const queue = [p];
    for (let i = 0; i < queue.length; i += 1) {
      if (parts.exit[queue[i]]) out[r] = true;
      for (const q of parts.adj[queue[i]]) {
        if (region[q] >= 0 || shut[q] || parts.storey[q] !== parts.storey[p]) continue;
        region[q] = r;
        queue.push(q);
      }
    }
  }
  for (const p of parts.flights) {
    if (shut[p]) continue;
    for (const q of parts.adj[p]) {
      const r = region[q];
      if (r < 0) continue;
      const at = (stairs[r] ||= new Map());
      if (!at.has(parts.stair[p])) at.set(parts.stair[p], []);
      if (at.get(parts.stair[p]).at(-1) !== p) at.get(parts.stair[p]).push(p);
    }
  }
  return { region, out, stairs };
}

/**
 * Whether a flight comes down on open ground, which has led people out. A hall
 * with a door to open ground that is no exit has not: its own floor is not
 * counted as having a way out, so a stair into it is not either.
 */
const ontoOpenGround = (base, parts, p) => parts.stair[p] >= 0 && parts.adj[p].some((q) => parts.outdoor[q] && base.discharge.has(parts.storey[q]));
/** Whether a flight has no floor drawn at its foot: taken to lead out, as the code check takes it. */
const footless = (base, parts, p) => parts.stair[p] >= 0 && base.loosePiece[parts.stair[p]] === 1;

/**
 * Whether stair `piece`, entered from region `r`, still leads out: to an open
 * exit door, onto open ground or down a flight with no floor at its foot,
 * without coming back to the region or going on by another stair of it, which
 * would then be the way out and not this one.
 */
function leadsOut(base, parts, { region, stairs }, r, piece, shut) {
  const own = stairs[r];
  const queue = own?.get(piece)?.slice() || [];
  const seen = new Set(queue);
  for (let i = 0; i < queue.length; i += 1) {
    if (parts.exit[queue[i]] || ontoOpenGround(base, parts, queue[i]) || footless(base, parts, queue[i])) return true;
    for (const q of parts.adj[queue[i]]) {
      if (seen.has(q) || shut[q] || region[q] === r) continue;
      if (parts.stair[q] >= 0 && parts.stair[q] !== piece && own.has(parts.stair[q])) continue;
      seen.add(q);
      queue.push(q);
    }
  }
  return false;
}

/**
 * The parts with a way out by any floor, door or stair, with the parts in
 * `shut` out of use: a search from the open exit doors and from the flights
 * that come down on open ground. `loose`: a flight with no floor drawn at its
 * foot leads out too, as the code check reads it.
 */
export function partsWithWayOut(base, shut = null, { pocket = null, loose = false } = {}) {
  const parts = buildingParts(base);
  const seen = new Uint8Array(parts.count);
  const queue = [];
  const start = (p) => {
    if (seen[p] || shut?.[p]) return;
    seen[p] = 1;
    queue.push(p);
  };
  for (let p = 0; p < parts.count; p += 1) if (parts.exit[p]) start(p);
  for (const p of parts.flights) {
    if ((loose && footless(base, parts, p)) || ontoOpenGround(base, parts, p)) start(p);
  }
  for (let i = 0; i < queue.length; i += 1) {
    for (const q of parts.adj[queue[i]]) {
      if (seen[q] || shut?.[q] || pocket?.[q]) continue;
      seen[q] = 1;
      queue.push(q);
    }
  }
  return seen;
}

/**
 * The same for a ramp entered at part `head` of region `r`: past its head and
 * off the region's storey, by no stair of the region and no other ramp's head,
 * to an open exit door or open ground.
 */
function rampLeadsOut(base, parts, { region, stairs }, r, head, heads, shut) {
  const own = stairs[r];
  const queue = [head], seen = new Set(queue);
  for (let i = 0; i < queue.length; i += 1) {
    const here = queue[i], away = region[here] !== r;
    if (away && (parts.exit[here] || (parts.outdoor[here] && base.discharge.has(parts.storey[here])) || footless(base, parts, here))) return true;
    for (const q of parts.adj[here]) {
      if (seen.has(q) || shut[q] || (away && region[q] === r) || (!away && heads.has(q))) continue;
      if (parts.stair[q] >= 0 && own?.has(parts.stair[q])) continue;
      seen.add(q);
      queue.push(q);
    }
  }
  return false;
}

/**
 * `base` with the exits in `closed` out of use, for exitField: nobody walks
 * through a closed door, and a stair that now leads nowhere is no exit either,
 * whichever door or lower stair it depended on. No stair becomes an exit that
 * was none, and the storey of exit discharge stays what it was.
 *
 * @returns {{view: object, shut: Uint8Array}} view: `base` so changed; shut: the parts out of use
 */
export function closeExits(base, closed) {
  const parts = buildingParts(base);
  const { groups, groupOf, n } = base;
  const shut = new Uint8Array(parts.count);
  const blocked = base.blocked ? base.blocked.slice() : new Uint8Array(base.graph.edges.length / 2);
  for (const g of closed) {
    if (groups[g].kind === "stair") {
      for (const p of parts.flights) if (parts.stair[p] === groups[g].piece) shut[p] = 1;
      continue;
    }
    for (const v of groups[g].nodes) {
      const p = parts.partOf[v];
      shut[p] = 1;
      for (const e of parts.links[p]) blocked[e] = 1;
    }
  }
  const regions = regionsOf(parts, shut);
  const leads = new Map();
  const entrances = base.entrances.map((map, s) => {
    const kept = new Map();
    const heads = new Set();
    for (const [v, id] of map) if (id.startsWith("ramp ")) heads.add(parts.partOf[v]);
    for (const [v, id] of map) {
      const g = groupOf[s].get(v);
      if (closed.has(g)) continue;
      if (groups[g].kind === "stair") {
        const r = regions.region[parts.partOf[v]], key = r * groups.length + g;
        if (!leads.has(key)) leads.set(key, leadsOut(base, parts, regions, r, groups[g].piece, shut));
        if (!leads.get(key)) continue;
      } else if (id.startsWith("ramp ")) {
        const head = parts.partOf[v];
        if (!rampLeadsOut(base, parts, regions, regions.region[head], head, heads, shut)) continue;
      }
      kept.set(v, id);
    }
    return kept;
  });
  // Indoor floor of the discharge storey that reaches no open exit door on it leaves by a stair, where one leads out.
  const pocket = new Uint8Array(parts.count);
  let pockets = 0;
  for (let p = 0; p < parts.count; p += 1) {
    if (shut[p] || parts.outdoor[p] || !base.discharge.has(parts.storey[p]) || regions.out[regions.region[p]]) continue;
    pocket[p] = 1;
    pockets += 1;
  }
  const dischargePocket = new Uint8Array(n), stairReachesExit = new Uint8Array(n);
  if (pockets) {
    const out = partsWithWayOut(base, shut, { pocket });
    for (let v = 0; v < n; v += 1) {
      const p = parts.partOf[v];
      if (p < 0) continue;
      dischargePocket[v] = pocket[p];
      if (parts.stair[p] >= 0) stairReachesExit[v] = out[p];
    }
  }
  return { view: { ...base, blocked, entrances, dischargePocket, stairReachesExit }, shut };
}

/** What egressMap.js criticalDoors found, in words for the panel. */
export function criticalText({ doors, suites, floorOnly = [], rooms }) {
  const only = (k, what) => `${k} door${k === 1 ? " is" : "s are"} the only way out of ${what}`;
  const most = floorOnly.length ? `, up to ${Math.round(floorOnly[0].area)} m² behind one door` : "";
  if (!rooms) return `The model has no rooms (IfcSpace), so what a door serves cannot be told by room: ${floorOnly.length ? `${only(floorOnly.length, "some floor")}${most}` : "no door is the only way out of any floor"}.`;
  const listed = doors.length
    ? `${only(doors.length, doors.length === 1 ? "what is behind it" : "the rooms behind them")}${suites.length ? `; ${suites.length} of them serve${suites.length === 1 ? "s" : ""} more than one room` : ""}.`
    : "No door is the only way out of a room.";
  return `${listed}${floorOnly.length ? ` ${only(floorOnly.length, "floor in no room (IfcSpace)")}${most}.` : ""}`;
}

/** What closing exits does (egressMap.js exitSweep), in words for the panel. */
export function closingText({ single = [], cascade = [] }) {
  const worst = [...single].sort((a, b) => b.unreachedArea - a.unreachedArea || b.farthest - a.farthest)[0];
  if (!worst) return "";
  const rooms = (k, what) => (k ? `, ${k} room${k === 1 ? "" : "s"} ${what}` : "");
  const area = (x) => (x.unreachedArea >= 0.5 ? `, ${Math.round(x.unreachedArea)} m² left with no way out` : "");
  const walk = (x) => (x.nobody ? "nobody gets out" : `the farthest walk ${x.farthest.toFixed(1)} m`);
  const one = ` Closing one exit at a time, the worst is ${worst.label}: ${walk(worst)}${rooms(worst.roomsCutOff, "cut off")}${rooms(worst.roomsRerouted, "rerouted")}${area(worst)}.`;
  if (cascade.length < 2) return one;
  const names = cascade.slice(0, 2).map((c) => c.label).join(" then ");
  return `${one} Worst first: losing ${names}, ${walk(cascade[1])}${area(cascade[1])}.`;
}

/** Dead ends and common paths (egressMap.js deadEnds), in words for the panel. */
export function deadEndText(dead) {
  if (!dead) return "Dead ends not worked out (more than 40 exits).";
  const m = (x) => `${x.toFixed(1)} m`;
  const c = dead.corridors;
  const judged = dead.judged
    ? `Dead-end corridors: ${c.length}${c.length ? `, ${c.filter((x) => x.over).length} past ${m(dead.limit)}, the longest ${m(c[0].length)}${c[0].width ? ` and ${c[0].width.toFixed(2)} m wide` : ""}` : ""}. Rooms whose common path passes Table 1006.2.1: ${dead.rooms.filter((x) => x.over).length}.`
    : `Dead-end corridors and rooms' common paths: not judged, ${dead.spaces ? "no walkable floor lies in the model's rooms" : "the model has no rooms"} (IfcSpace).`;
  if (!dead.bare) return judged;
  const { length, status, room, few } = dead.bare;
  const says = {
    "within both": `within the limits for a corridor (${m(dead.limit)}) and a room (${m(room)})`,
    "past both": `past the limits for a corridor (${m(dead.limit)}) and a room (${m(room)})`,
    "cannot tell": `too long for a corridor (${m(dead.limit)}), not for a room${few ? ` of up to ${few} people` : ""} (${m(room)}): the model does not say which it is`,
  }[status];
  return `${judged} On floor in no room, the longest walk with one way out is ${m(length)}, ${says}.`;
}
