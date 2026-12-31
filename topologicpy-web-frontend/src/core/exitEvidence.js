/**
 * What shows that a door leads out of the building, for ifcSemantics.js
 * exitDoors: the rooms on its two sides, whether the file's own flag says
 * anything, which storey is at the street, and whether the door stands high
 * on the outside wall with nothing beyond it.
 *
 * Where these do not settle it, the door is `doubtful`: routes, the egress map
 * and the crowd do not use it, and the code check judges the storeys with it
 * and without it and says "cannot tell" where the two differ (codeCheck.js).
 */

/** A room outdoors by its name: a door onto it leads outside. */
export const OUTDOOR_ROOM_NAME =
  /(?:^|[^\p{L}])(?:roof|rooftop|dach|(?:dach)?terrass?en?|terrace|balcon|balcony|balkon|deck|patio|ver?anda|loggia|porch|car ?port|arcade|arkade|laubengang|yard|court ?yard|(?:innen|vor)?hof|garden|garten|street|stra(?:ss|ß)e|outdoors?|outside|exterior)(?:$|[^\p{L}])/iu;

/** A storey below ground by its name, for files that give their heights above sea level. */
export const BASEMENT_NAME =
  /(?:^|[^\p{L}])(?:basement|cellar|keller|kellergeschoss|kjeller|k[æä]lder|källare|kelder|souterrain|sous[- ]?sol|s[óo]tano|foundation|fundament\p{L}*|footing|kg|ug|подвал|قبو|بدروم)(?:$|[^\p{L}])|(?:^|\s)-\d(?![\d.,])|^[BU]\d/iu;

/** A storey this near 0 m (m) shows that the file counts its heights from the ground floor. */
const NEAR_ZERO = 2;
/** From this many doors on, a flag set on nearly all of them (this share) says nothing about any one. */
const MANY_DOORS = 5;
const NEARLY_ALL = 0.95;
/** Floor this far (m) below a door, within BENEATH_REACH (m) of it in plan, puts it on an upper storey. */
const BENEATH_M = 2;
const BENEATH_REACH = 2;

/**
 * The room on each side of every door: {rooms: [id, id]} is set on the doors,
 * null where no room is. Probed across the opening, past the wall.
 *
 * @param {Array<object>} doors  the graph's doors (lattice.js doorReport); `sides` in the same order
 * @param {Array<number[]>} at   doorWaypoints, in the same order: [x, y, sill, ux, uy, width]
 * @param {object} grid          the rooms' SurfaceHeightGrid, or null when the model has none
 */
export function doorRooms(doors, at, grid) {
  if (!grid) return;
  doors.forEach((d, i) => {
    const [x, y, sill, ux, uy] = at[i];
    d.rooms = [1, -1].map((side) => {
      for (const r of [0.35, 0.6, 0.9]) {
        const room = grid.spaceFloorAt(x - side * r * uy, y + side * r * ux, sill);
        if (room !== null) return room;
      }
      return null;
    });
  });
}

/** Whether nearly every door of the file is marked external: then the mark says nothing (Revit 2010 sets it on all). */
export function everyDoorExternal(semantics) {
  const doors = semantics?.doors || [];
  return doors.length >= MANY_DOORS && doors.filter((d) => d.external).length >= NEARLY_ALL * doors.length;
}

/** The same for FireExit. */
export function everyDoorFireExit(semantics) {
  const doors = semantics?.doors || [];
  return doors.length >= MANY_DOORS && doors.filter((d) => /FireExit/.test(String(d.exit))).length >= NEARLY_ALL * doors.length;
}

/** What a door's two sides say: "inside" (a room indoors on both), "outside", or null where they do not tell. */
export function sidesSay(door, names) {
  const rooms = door.rooms;
  if (!rooms) return null;
  const outdoors = (id) => id !== null && OUTDOOR_ROOM_NAME.test(String(names.get(id) ?? ""));
  if (outdoors(rooms[0]) || outdoors(rooms[1])) return "outside";
  return rooms[0] !== null && rooms[1] !== null ? "inside" : null;
}

/**
 * Whether a door of a file that marks every door external does lead outside:
 * nothing beyond it, a room on one side only where most of the floor is in
 * rooms, or a door that divides floor under a roof from floor open to the sky.
 */
export function outsideTest(graph, names) {
  const { nodes, edges, exterior, openAir, kinds } = graph;
  let floor = 0, roomless = 0;
  if (exterior) for (let v = 0; v < exterior.length; v += 1) if (!kinds || kinds[v] === 0) {
    floor += 1;
    roomless += exterior[v];
  }
  const roomsDrawn = floor > 0 && roomless * 2 < floor;
  const beside = (door) => {
    const out = [];
    for (let e = 0; e < edges.length; e += 2) {
      const w = edges[e] === door ? edges[e + 1] : edges[e + 1] === door ? edges[e] : -1;
      if (w >= 0 && (!kinds || kinds[w] === 0)) out.push(w);
    }
    return out;
  };
  const dividesSky = (door) => {
    if (!openAir) return false;
    const offsets = beside(door).map((v) => ({ sky: Boolean(openAir[v]), at: [0, 1, 2].map((c) => nodes[v * 3 + c] - nodes[door * 3 + c]) }));
    const mean = (list) => [0, 1, 2].map((c) => list.reduce((s, o) => s + o.at[c], 0) / list.length);
    const sky = offsets.filter((o) => o.sky), covered = offsets.filter((o) => !o.sky);
    if (!sky.length || !covered.length) return false;
    const a = mean(sky), b = mean(covered);
    const along = (o) => o.at.reduce((s, x, c) => s + x * (a[c] - b[c]), 0);
    return sky.every((o) => along(o) > 0) && covered.every((o) => along(o) < 0);
  };
  return (d) => {
    const says = sidesSay(d, names);
    if (says) return says === "outside";
    if (d.sides?.[0] === 0 || d.sides?.[1] === 0) return true;
    if (roomsDrawn && d.rooms && (d.rooms[0] === null) !== (d.rooms[1] === null)) return true;
    return dividesSky(d.node);
  };
}

/**
 * The height of the street in the graph (its nodes' heights, agent lift
 * included), from the storeys: the one nearest 0 m, where the model's own shift
 * puts it. Without the shift it is estimated from the lowest storey sitting at
 * the graph's lowest node, which a footing level with no floor of its own
 * breaks: street level then came out too high by its depth and an upstairs
 * balcony door replaced the street doors.
 *
 * A file may count its heights from the sea instead, and the storey nearest 0
 * is then the basement. The street is then the storey the file is drawn from,
 * where others lie under it, or the one at the height the site or the building
 * states, else the lowest storey with an outside door that is not named as a
 * basement. Where the storey above that one has more outside
 * doors, the file does not say which of the two is at the street: `other`.
 *
 * @param {number[]} doorHeights  heights of the outside doors' nodes
 * @returns {{street: number, other: number|null}|null}  null where the storeys do not tell
 */
export function streetLevel(semantics, graph, doorHeights) {
  const up = { x: 0, y: 1, z: 2 }[graph.upAxis || "y"];
  const lift = graph.agentHeight || 0;
  const levels = (semantics?.storeys || []).map((s) => ({ at: s.declared ?? s.elevation, placed: s.elevation, name: String(s.name ?? "") })).filter((l) => Number.isFinite(l.at));
  if (levels.length < 2) return null;
  // A file that places no storey has them all at one height: then their elevations tell.
  const apart = levels.some((l) => l.placed !== levels[0].placed);
  let heightOf;
  if (Number.isFinite(graph.levelShift) && levels.every((l) => Number.isFinite(apart ? l.placed : l.at)) && up === 1) heightOf = (l) => (apart ? l.placed : l.at) + graph.levelShift + lift;
  else {
    let floorMin = Infinity;
    for (let v = up; v < graph.nodes.length; v += 3) floorMin = Math.min(floorMin, graph.nodes[v]);
    const lowest = Math.min(...levels.map((l) => l.at));
    heightOf = (l) => floorMin + (l.at - lowest);
  }
  const nearest = (key, target = 0) => levels.reduce((a, b) => (Math.abs(b[key] - target) < Math.abs(a[key] - target) ? b : a));
  const found = (l) => ({ street: heightOf(l), other: null });
  const datum = nearest("at");
  if (Math.abs(datum.at) <= NEAR_ZERO) return found(datum);
  // Placed round 0 with storeys under it: drawn from the ground floor, whatever the Elevation says.
  const origin = nearest("placed");
  if (apart && Math.abs(origin.placed) <= NEAR_ZERO && levels.some((l) => l.placed < origin.placed)) return found(origin);
  for (const ref of semantics.refHeights || []) if (Math.abs(nearest("at", ref).at - ref) <= NEAR_ZERO) return found(nearest("at", ref));
  const rising = levels.map((l) => ({ name: l.name, height: heightOf(l), doors: 0 })).sort((a, b) => a.height - b.height);
  for (const h of doorHeights) {
    let k = 0;
    for (let i = 1; i < rising.length; i += 1) if (rising[i].height <= h + 0.5) k = i;
    rising[k].doors += 1;
  }
  const withDoors = rising.filter((l) => l.doors);
  if (!withDoors.length) return found(datum);
  const above = withDoors.filter((l) => !BASEMENT_NAME.test(l.name));
  const [first, next] = above.length ? above : withDoors;
  return { street: first.height, other: next && next.doors > first.doors ? next.height : null };
}

/**
 * Whether a door above the street (`limit`: the highest it may stand at street
 * level) has a storey of the model under it. Without one it stands on its own
 * ground, as the street door of a building higher up a slope does.
 */
export function standsHigh(graph, node, limit) {
  const up = { x: 0, y: 1, z: 2 }[graph.upAxis || "y"];
  const [h0, h1] = [0, 1, 2].filter((c) => c !== up);
  const P = graph.nodes;
  const h = P[node * 3 + up];
  if (!(h > limit)) return false;
  for (let v = 0; v < P.length / 3; v += 1) {
    if ((graph.kinds && graph.kinds[v] !== 0) || P[v * 3 + up] > h - BENEATH_M) continue;
    if (Math.hypot(P[v * 3 + h0] - P[node * 3 + h0], P[v * 3 + h1] - P[node * 3 + h1]) <= BENEATH_REACH) return true;
  }
  return false;
}

const WHY = {
  high: (n) => `${n} door${n === 1 ? "" : "s"} above street level ${n === 1 ? "opens" : "open"} onto no floor in the model`,
  rooms: (n) => `${n} door${n === 1 ? "" : "s"} marked external ${n === 1 ? "stands" : "stand"} between two rooms`,
  marked: (n) => `nearly every door in the file is marked external, and ${n} ${n === 1 ? "has" : "have"} floor on both sides`,
  street: (n) => `the file does not say which storey is at the street, and ${n} outside door${n === 1 ? "" : "s"} may be there`,
};

/**
 * Why doors left the check open, for its text: those on the storey, else those
 * of the other storeys; without a storey, all of them.
 *
 * @param {Array<{node: number, why: string}>} doubtful  exitDoors' `doubtful`
 * @param {Int32Array} [storeyOf]  the storey of each node
 * @param {number} [storey]
 */
export function doubtfulText(doubtful, storeyOf = null, storey = null) {
  const here = storeyOf ? doubtful.filter((d) => storeyOf[d.node] === storey) : doubtful;
  const list = here.length ? here : doubtful;
  const counts = new Map();
  for (const d of list) counts.set(d.why, (counts.get(d.why) || 0) + 1);
  const said = [...counts].map(([why, n]) => (WHY[why] || WHY.high)(n)).join("; ");
  return `${said}${here.length ? "" : " (on other storeys)"}, so ${list.length === 1 ? "it" : "they"} may or may not be ${list.length === 1 ? "a way" : "ways"} out`;
}
