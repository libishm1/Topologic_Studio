/**
 * The edges of a mesh as line segments, where its faces meet at more than 30
 * degrees or a face ends: what three.js's EdgesGeometry(geometry, 30) gives,
 * value for value and in the same order. That one writes a text key for every
 * corner and edge of every triangle, which froze the page for up to a second
 * on a large model; here the keys are whole numbers in one table that every
 * mesh reuses.
 */
const FLAT = Math.cos((Math.PI / 180) * 30);
/** Corners closer than this, 1/m, are one: 0.1 mm, as EdgesGeometry rounds them. */
const PER_METRE = 1e4;

/** An open-addressed table of numbers that is emptied by raising its stamp. */
class Table {
  constructor() {
    this.stamp = 0;
    this.grow(1024);
  }

  grow(size) {
    this.stamps = new Int32Array(size);
    this.keys = new Float64Array(size);
    this.values = new Int32Array(size);
    this.stamp = 0;
  }

  /** Empty, with room for `count` entries at half full. */
  reset(count) {
    let size = this.stamps.length;
    while (size < count * 2) size *= 2;
    if (size > this.stamps.length) this.grow(size);
    this.mask = this.stamps.length - 1;
    this.stamp += 1;
  }
}

const corners = new Table();
const links = new Table();

const linkSlot = (key) => {
  let h = Math.imul(key % 4294967296 | 0, 2654435761 | 0) ^ Math.imul((key / 4294967296) | 0, 40503);
  h = (h ^ (h >>> 16)) & links.mask;
  while (links.stamps[h] === links.stamp && links.keys[h] !== key) h = (h + 1) & links.mask;
  return h;
};

/**
 * Add one mesh's edges to `out`, six numbers each.
 *
 * @param {Float32Array} positions
 * @param {Uint32Array} indices
 * @param {number[]} out
 */
export function addOutline(positions, indices, out) {
  const P = positions, I = indices;
  const n = P.length / 3, m = I.length;
  corners.reset(n);
  links.reset(m);
  const { stamps, values, mask, stamp } = corners;
  const rounded = new Float64Array(n * 3);
  for (let i = 0; i < n * 3; i += 1) rounded[i] = Math.round(P[i] * PER_METRE);
  // Corners at one place share the number of the first.
  const same = new Int32Array(n);
  for (let v = 0; v < n; v += 1) {
    const x = rounded[v * 3], y = rounded[v * 3 + 1], z = rounded[v * 3 + 2];
    let h = Math.imul(x | 0, 73856093) ^ Math.imul(y | 0, 19349663) ^ Math.imul(z | 0, 83492791);
    h = (h ^ (h >>> 15)) & mask;
    for (;;) {
      if (stamps[h] !== stamp) {
        stamps[h] = stamp;
        values[h] = v;
        same[v] = v;
        break;
      }
      const w = values[h];
      if (rounded[w * 3] === x && rounded[w * 3 + 1] === y && rounded[w * 3 + 2] === z) {
        same[v] = w;
        break;
      }
      h = (h + 1) & mask;
    }
  }
  const line = (a, b) => out.push(P[a * 3], P[a * 3 + 1], P[a * 3 + 2], P[b * 3], P[b * 3 + 1], P[b * 3 + 2]);
  // Each edge at its first face: its ends, that face's normal, and whether the face beyond it is still to come.
  const from = [], to = [], normal = [], open = [];
  const corner = [0, 0, 0];
  for (let t = 0; t < m; t += 3) {
    corner[0] = I[t];
    corner[1] = I[t + 1];
    corner[2] = I[t + 2];
    const h0 = same[corner[0]], h1 = same[corner[1]], h2 = same[corner[2]];
    if (h0 === h1 || h1 === h2 || h2 === h0) continue;
    // The normal as Triangle.getNormal works it out.
    const a = corner[0] * 3, b = corner[1] * 3, c = corner[2] * 3;
    const abx = P[a] - P[b], aby = P[a + 1] - P[b + 1], abz = P[a + 2] - P[b + 2];
    const cbx = P[c] - P[b], cby = P[c + 1] - P[b + 1], cbz = P[c + 2] - P[b + 2];
    let x = cby * abz - cbz * aby, y = cbz * abx - cbx * abz, z = cbx * aby - cby * abx;
    const long = x * x + y * y + z * z;
    const unit = long > 0 ? 1 / Math.sqrt(long) : 0;
    x *= unit;
    y *= unit;
    z *= unit;
    for (let j = 0; j < 3; j += 1) {
      const p = same[corner[j]], q = same[corner[(j + 1) % 3]];
      const back = linkSlot(q * n + p);
      const e = links.stamps[back] === links.stamp ? links.values[back] : -1;
      if (e >= 0 && open[e]) {
        if (x * normal[e * 3] + y * normal[e * 3 + 1] + z * normal[e * 3 + 2] <= FLAT) line(corner[j], corner[(j + 1) % 3]);
        open[e] = 0;
        continue;
      }
      const slot = linkSlot(p * n + q);
      if (links.stamps[slot] === links.stamp) continue;
      links.stamps[slot] = links.stamp;
      links.keys[slot] = p * n + q;
      links.values[slot] = from.length;
      from.push(corner[j]);
      to.push(corner[(j + 1) % 3]);
      normal.push(x, y, z);
      open.push(1);
    }
  }
  for (let e = 0; e < from.length; e += 1) if (open[e]) line(from[e], to[e]);
}
