/**
 * How wide a passage is, from the walls' own outlines that storeyRaster cuts
 * (R.outlines) and not from whole cells, which take up to three cells off it
 * and more in a building turned on the grid.
 */

/** The side of a square the outlines are kept by, m, and a square's key. */
const SQUARE = 0.75;
const keyOf = (i, j) => i * 1e6 + j;

/** The walls' outlines by squares ([x, y, dx, dy, length squared] a segment), made when first asked for; a wall is the same at most of the cuts, and kept once. */
function outlinesBySquare(R) {
  if (R.squares) return R.squares;
  const squares = new Map();
  const kept = new Set();
  for (const cut of R.outlines || []) {
    for (let s = 0; s < cut.length; s += 4) {
      const x = cut[s], y = cut[s + 1], dx = cut[s + 2] - x, dy = cut[s + 3] - y;
      const same = `${Math.round(x * 1000)},${Math.round(y * 1000)},${Math.round(cut[s + 2] * 1000)},${Math.round(cut[s + 3] * 1000)}`;
      if (kept.has(same)) continue;
      kept.add(same);
      const n = Math.max(1, Math.ceil(Math.hypot(dx, dy) / (SQUARE / 3)));
      let last = null;
      for (let q = 0; q <= n; q += 1) {
        const key = keyOf(Math.floor((x + (q / n) * dx) / SQUARE), Math.floor((y + (q / n) * dy) / SQUARE));
        if (key === last) continue;
        last = key;
        const list = squares.get(key);
        if (list) list.push(x, y, dx, dy, dx * dx + dy * dy);
        else squares.set(key, [x, y, dx, dy, dx * dx + dy * dy]);
      }
    }
  }
  return (R.squares = squares);
}

// The walls met by one gapAt: dx, dy and distance squared of each one's nearest point.
let met = new Float64Array(3 * 256);

/**
 * The gap (m) between the walls and rails either side of a plan point, from
 * their own outlines at this floor's cuts: {width, near, far} (`near` and `far`
 * as [dx, dy, distance]), or the nearest one alone, or null with none within
 * `reach`.
 */
export function gapAt(R, x, y, reach = 1) {
  const squares = outlinesBySquare(R);
  const reach2 = reach * reach;
  let count = 0, near = -1;
  // A segment is kept by the squares sampled along it: one corner cut off between two samples is at most a square's third away.
  const pad = reach + SQUARE / 3;
  const i1 = Math.floor((x + pad) / SQUARE), j0 = Math.floor((y - pad) / SQUARE), j1 = Math.floor((y + pad) / SQUARE);
  for (let i = Math.floor((x - pad) / SQUARE); i <= i1; i += 1) {
    for (let j = j0; j <= j1; j += 1) {
      const list = squares.get(keyOf(i, j));
      if (!list) continue;
      for (let s = 0; s < list.length; s += 5) {
        const ax = list[s] - x, ay = list[s + 1] - y, vx = list[s + 2], vy = list[s + 3], len2 = list[s + 4];
        const t = len2 > 0 ? Math.max(0, Math.min(1, -(ax * vx + ay * vy) / len2)) : 0;
        const dx = ax + t * vx, dy = ay + t * vy, d2 = dx * dx + dy * dy;
        if (d2 > reach2 || !(d2 > 0)) continue;
        if (count + 3 > met.length) {
          const more = new Float64Array(2 * met.length);
          more.set(met);
          met = more;
        }
        met[count] = dx;
        met[count + 1] = dy;
        met[count + 2] = d2;
        if (near < 0 || d2 < met[near + 2]) near = count;
        count += 3;
      }
    }
  }
  if (near < 0) return null;
  const nx = met[near], ny = met[near + 1], nd = Math.sqrt(met[near + 2]);
  let far = -1;
  for (let q = 0; q < count; q += 3) {
    if (far >= 0 && met[q + 2] >= met[far + 2]) continue;
    if (met[q] * nx + met[q + 1] * ny < -0.25 * Math.sqrt(met[q + 2]) * nd) far = q;
  }
  const fd = far < 0 ? Infinity : Math.sqrt(met[far + 2]);
  return { near: [nx, ny, nd], far: far < 0 ? null : [met[far], met[far + 1], fd], width: nd + fd };
}

/**
 * The width (m) of the passage a cell stands in. Null where there is no wall
 * within `reach` on both sides, where something the outlines do not hold (a
 * stair, the floor's edge) is nearer, or where it is not between `least` and
 * `most`.
 */
export function passageAt(R, k, reach = 1, least = 0, most = Infinity) {
  const { a0, b0, cell, w, h } = R;
  const x = a0 + ((k % w) + 0.5) * cell, y = b0 + (Math.floor(k / w) + 0.5) * cell;
  const { near, far, width } = gapAt(R, x, y, reach) || {};
  if (!far || width < least || width > most || R.clear[k] < near[2] - 1.25 * cell) return null;
  // A wall's own cells lie within 0.71 of a cell of it: one nearer than that on the far side is a stair or an edge.
  const free = far[2] - 0.75 * cell, n = Math.floor(free / cell), i = k % w, j = (k - i) / w;
  for (let dj = -n; dj <= n; dj += 1) {
    for (let di = -n; di <= n; di += 1) {
      const d = Math.hypot(di, dj);
      if (d * cell >= free || di * near[0] + dj * near[1] >= -0.25 * d * near[2]) continue;
      if (i + di < 0 || j + dj < 0 || i + di >= w || j + dj >= h || !R.walk[(j + dj) * w + i + di]) return null;
    }
  }
  return { width, side: near[2], facing: -(near[0] * far[0] + near[1] * far[1]) / (near[2] * far[2]) };
}

/** The cells a body `width` wide may stand on: clear by half of it, or in a passage its walls show to be that wide. */
export function wideEnough(R, width) {
  const { cell, w } = R;
  const N = w * R.h, half = width / 2;
  const out = new Uint8Array(N);
  // Open floor is passed over: in a passage this narrow one of the four lines through a cell is short.
  const lines = [[1, 1], [w, 1], [w + 1, Math.SQRT2], [w - 1, Math.SQRT2]].map(([d, len]) => [d, Math.ceil((1.1 * (width + 5 * cell)) / (len * cell)) + 2]);
  const enclosed = (k) => lines.some(([d, most]) => {
    let n = 1;
    for (let c = k + d; n <= most && R.walk[c]; c += d) n += 1;
    for (let c = k - d; n <= most && R.walk[c]; c -= d) n += 1;
    return n <= most;
  });
  const near = (k) => R.walk[k] && R.clear[k] < half - 1e-9 && R.clear[k] >= half - 2 * cell;
  const step = new Int8Array(N), queue = [];
  for (let k = 0; k < N; k += 1) {
    if (R.walk[k] && R.clear[k] >= half - 1e-9) out[k] = 1;
    else if (near(k) && enclosed(k)) {
      step[k] = 1;
      queue.push(k);
    }
  }
  for (let q = 0; q < queue.length; q += 1) {
    const k = queue[q];
    if (passageAt(R, k, width, width - 1e-3, width + 5 * cell)?.side >= half - 0.75 * cell) out[k] = 1;
    // And the few cells before its mouth, between the two corners.
    if (step[k] * cell < 0.6) for (const c of [k - 1, k + 1, k - w, k + w]) if (!step[c] && near(c)) {
      step[c] = step[k] + 1;
      queue.push(c);
    }
  }
  return out;
}
