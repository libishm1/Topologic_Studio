/**
 * Which floor is outdoors, for the exit rules (codeCheck.js exitEntrances).
 *
 * The graph's `exterior` flag says only that a floor node lies in no IfcSpace
 * (lattice.js). A patio does, and so does a corridor whose space was never
 * drawn. Taking both as outdoors lets an upper storey with no spaces drop out
 * of the check, and cuts rooms off from the exits at the end of their corridor.
 *
 * What settles it, in order:
 * - `openAir`: nothing overhead, on a level whose rooms do have cover;
 * - on the exit discharge storey, whether the floor is joined to the rooms
 *   other than through a final exit door (then it is inside), or only through
 *   one (then it is outside).
 * What is left is `unsure`: the check judges it both ways.
 */
const KIND_FLOOR = 0;
const KIND_STAIR = 1;

function unionFind(n) {
  const parent = Int32Array.from({ length: n }, (_, i) => i);
  const find = (x) => {
    while (parent[x] !== x) x = parent[x] = parent[parent[x]];
    return x;
  };
  return { find, join: (a, b) => { parent[find(a)] = find(b); } };
}

/**
 * @param {object} graph      kinds, exterior, openAir (both optional)
 * @param {object} base       storeyOf, indptr, neighbours, edgeIds, blocked, exitSet, discharge (Set of storeys)
 * @returns {{outdoor: Uint8Array, unsure: Uint8Array, anyUnsure: boolean}}
 */
export function settleOutdoors(graph, { storeyOf, indptr, neighbours, edgeIds, blocked, exitSet, discharge }) {
  const n = storeyOf.length;
  const kinds = graph.kinds || new Uint8Array(n);
  const flagged = graph.exterior || null;
  const openAir = graph.openAir || null;
  const landing = graph.landing || null;
  const outdoor = new Uint8Array(n);
  const unsure = new Uint8Array(n);
  const none = { outdoor, unsure, anyUnsure: false };
  let hasFlags = false;
  if (flagged) for (let v = 0; v < n && !hasFlags; v += 1) if (flagged[v] && storeyOf[v] >= 0) hasFlags = true;
  const open = (k) => !(blocked && blocked[edgeIds[k]]);

  // Flagged floor joined by open floor (no door between) is one place: open air if most of it is.
  if (hasFlags) {
    const places = unionFind(n);
    const isPlace = (v) => storeyOf[v] >= 0 && flagged[v] && !exitSet.has(v);
    for (let u = 0; u < n; u += 1) {
      if (!isPlace(u)) continue;
      for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
        const w = neighbours[k];
        if (w > u && isPlace(w) && storeyOf[w] === storeyOf[u] && open(k)) places.join(u, w);
      }
    }
    const size = new Int32Array(n), sky = new Int32Array(n);
    for (let v = 0; v < n; v += 1) {
      if (!isPlace(v)) continue;
      const r = places.find(v);
      size[r] += 1;
      if (openAir?.[v]) sky[r] += 1;
    }
    for (let v = 0; v < n; v += 1) {
      if (!isPlace(v)) continue;
      const r = places.find(v);
      if (sky[r] * 2 >= size[r]) outdoor[v] = 1;
    }
  }

  // Everything else on a storey, joined by floor, doors that are not final exits, and steps within the storey.
  const joined = unionFind(n);
  const inside = (v) => storeyOf[v] >= 0 && !exitSet.has(v) && !outdoor[v];
  for (let u = 0; u < n; u += 1) {
    if (!inside(u)) continue;
    for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
      const w = neighbours[k];
      if (w > u && inside(w) && storeyOf[w] === storeyOf[u] && open(k)) joined.join(u, w);
    }
  }
  const seen = new Uint8Array(n);
  for (let v = 0; v < n; v += 1) {
    if (kinds[v] !== KIND_STAIR || seen[v]) continue;
    const stack = [v], ends = [];
    seen[v] = 1;
    while (stack.length) {
      const u = stack.pop();
      for (let k = indptr[u]; k < indptr[u + 1]; k += 1) {
        const w = neighbours[k];
        if (!open(k)) continue;
        if (inside(w)) ends.push(w);
        else if ((kinds[w] === KIND_STAIR || landing?.[w]) && !seen[w]) {
          seen[w] = 1;
          stack.push(w);
        }
      }
    }
    if (ends.length > 1 && ends.every((w) => storeyOf[w] === storeyOf[ends[0]])) for (const w of ends) joined.join(ends[0], w);
  }

  // Each joined part: has it any floor in a space, how much is open to the sky, and what lies past its exit doors.
  const parts = new Map();
  for (let v = 0; v < n; v += 1) {
    if (!inside(v) || kinds[v] !== KIND_FLOOR) continue;
    const r = joined.find(v);
    let p = parts.get(r);
    if (!p) parts.set(r, (p = { storey: storeyOf[v], spaced: 0, size: 0, sky: 0, oneSided: 0, twoSided: 0 }));
    p.size += 1;
    if (!flagged?.[v]) p.spaced += 1;
    if (openAir?.[v]) p.sky += 1;
  }
  for (const d of exitSet) {
    if (!(d >= 0) || storeyOf[d] < 0) continue;
    const sides = new Set();
    for (let k = indptr[d]; k < indptr[d + 1]; k += 1) {
      const w = neighbours[k];
      if (!open(k)) continue;
      if (inside(w) && parts.has(joined.find(w))) sides.add(joined.find(w));
    }
    for (const r of sides) {
      if (sides.size > 1) parts.get(r).twoSided += 1;
      else parts.get(r).oneSided += 1;
    }
  }

  let anyUnsure = false;
  const mark = (test, out) => {
    for (let v = 0; v < n; v += 1) if (inside(v) && kinds[v] === KIND_FLOOR && test(v)) {
      out[v] = 1;
      if (out === unsure) anyUnsure = true;
    }
  };
  if (hasFlags) {
    const verdict = new Map();
    for (const [r, p] of parts) {
      if (p.size === p.spaced) continue;
      const street = discharge.has(p.storey);
      if (p.spaced) verdict.set(r, street ? "in" : "unsure");
      else if (p.twoSided && !p.oneSided) verdict.set(r, "out");
      else verdict.set(r, street && p.oneSided && !p.twoSided ? "in" : "unsure");
    }
    const said = (what) => (v) => flagged[v] && verdict.get(joined.find(v)) === what;
    // `unsure` first: marking `outdoor` changes what `inside` answers.
    mark(said("unsure"), unsure);
    mark(said("out"), outdoor);
    return { outdoor, unsure, anyUnsure };
  }

  // No node is flagged, as in a model with no IfcSpaces: paving then looks like one more room.
  const pavedOut = new Set(), maybe = new Set();
  for (const [r, p] of parts) {
    if (!discharge.has(p.storey) || p.oneSided || !p.twoSided) continue;
    if (openAir) {
      if (p.sky * 2 >= p.size) pavedOut.add(r);
    } else if (p.twoSided >= 2) maybe.add(r);
  }
  if (!pavedOut.size && !maybe.size) return none;
  mark((v) => maybe.has(joined.find(v)), unsure);
  mark((v) => pavedOut.has(joined.find(v)), outdoor);
  return { outdoor, unsure, anyUnsure };
}
