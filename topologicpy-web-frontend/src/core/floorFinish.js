/** How far from a room's edge (m) a doorway reaches through its wall. */
const DOORWAY = 0.75;

/**
 * One floor level where the model gives two, by the graph's rule (lattice.js
 * carryFinish): a slab is often drawn bare while the rooms on it start at the
 * finished floor, so every doorway was a pit. A cell in no room takes the
 * height over the slab of the nearest cell that is in one, over the same slab
 * and through no wall. A doorway with no floor at all (`bare`) takes the
 * floor's beside it. A level the model does state is never changed.
 *
 * Further off than a doorway it is a guess: a hall with no room drawn on it may
 * have the finish of the rooms beside it, or a step up to them. Returns the
 * heights without that guess, or null where it changes nothing above `lip`.
 */
export function carryFinish(R, { height, slab, inRoom, solid, bare, maxFinish, lip = 0.013 }) {
  const { w, h } = R;
  const N = w * h;
  const seen = new Uint8Array(N);
  const spread = (queue, take) => {
    for (let q = 0; q < queue.length; q += 1) {
      const c = queue[q], i = c % w;
      for (const nc of [i > 0 ? c - 1 : -1, i < w - 1 ? c + 1 : -1, c - w, c + w]) {
        if (nc < 0 || nc >= N || seen[nc] || solid[nc] || !take(c, nc)) continue;
        seen[nc] = 1;
        queue.push(nc);
      }
    }
  };
  const rooms = []; // the rooms' edge cells: the finish spreads from there
  for (let k = 0; k < N; k += 1) {
    if (!inRoom[k] || solid[k] || (inRoom[k - 1] && inRoom[k + 1] && inRoom[k - w] && inRoom[k + w])) continue;
    const finish = height[k] - slab[k];
    if (finish >= 0 && finish <= maxFinish) rooms.push(k);
  }
  const steps = new Uint16Array(rooms.length ? N : 0), guessed = [];
  spread(rooms, (c, nc) => {
    // Floor of its own keeps its height: in a room, on a ramp, on another slab.
    if (inRoom[nc] || height[nc] !== slab[nc] || !(Math.abs(slab[nc] - slab[c]) <= 0.03)) return false;
    height[nc] = slab[nc] + (height[c] - slab[c]);
    steps[nc] = steps[c] + 1;
    if (steps[nc] * R.cell > DOORWAY && height[nc] - slab[nc] > lip) guessed.push(nc);
    return true;
  });
  if (bare.length) {
    const open = new Uint8Array(N);
    for (const k of bare) open[k] = 1;
    const beside = new Set();
    for (const k of bare) for (const nc of [k - 1, k + 1, k - w, k + w]) if (nc >= 0 && nc < N && !open[nc] && !solid[nc] && Number.isFinite(height[nc])) beside.add(nc);
    seen.fill(0);
    spread([...beside], (c, nc) => {
      if (!open[nc]) return false;
      height[nc] = height[c];
      return true;
    });
  }
  if (!guessed.length) return null;
  const drawn = height.slice();
  for (const k of guessed) drawn[k] = slab[k];
  return drawn;
}
