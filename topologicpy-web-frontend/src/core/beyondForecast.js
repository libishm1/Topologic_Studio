/**
 * What stops a later departure: the fire, or only the end of the forecast.
 *
 * The deadline map (deadline.js) lets no one arrive after the forecast ends,
 * so a short forecast gives early deadlines even with no fire at all. Here is
 * each place's deadline if the fire stayed as it is at the forecast's end.
 * Heat never falls in the forecast, so no longer one can give a later
 * deadline: a required start after `latest` fails whatever the length, and
 * one between the map's deadline and `latest` cannot be told from this one.
 *
 * Two searches give it for most places: closing times alone, by label setting
 * in whole steps of the map's own grid (escapeDeadlines' recursion), and the
 * least dose to an exit over the fire held as it is at the end. Where the dose
 * sets the map's deadline and leaves no way out at the end, a cleaner way may
 * still have been open between the two: only then is the map worked out once
 * more, past the end.
 */
import { doseDeadlineMap, gridSteps, mapStep } from "./deadline.js";
import { linkDose } from "./forecast.js";
import { Heap, csr, edgeLengths } from "./route.js";

/**
 * @param {object} opts  the map's own exits, forecast, speed, blocked, limit and standFrom,
 *                       and its `step` and `deadline`
 * @returns {{latest: Float64Array, walk: Float64Array}}  seconds; walk: how long the way out
 *          taken then needs on the grid of a longer forecast's map, which may be coarser
 *          (Infinity: none). A forecast of start + walk + two of this map's steps is long
 *          enough to tell, unless the fire grows on past this one's end.
 */
export function beyondForecast(graph, { exits, forecast, speed = 1.2, blocked = null, limit = 1, standFrom = null, step, deadline }) {
  const { indptr, neighbours, edgeIds, n } = csr(graph);
  const len = edgeLengths(graph);
  const { untenable, horizon, K, rate } = forecast;
  const stepsOf = (k) => gridSteps(len[edgeIds[k]] / speed, step);
  const later = Math.max(step, mapStep(graph, { horizon: Math.max(2 * horizon, horizon + 300), speed, blocked }).step);
  const walkOf = (k) => gridSteps(len[edgeIds[k]] / speed, later) * later;
  const out = exits.filter((x) => x >= 0 && x < n);

  // The last grid step before a closing time, with the map's margin; -1 for none.
  const last = (u) => {
    if (u === Infinity) return Infinity;
    let j = Math.ceil(u / step);
    while (j >= 0 && !(j * step + 1e-9 * Math.max(1, j * step) < u)) j -= 1;
    return j;
  };
  /** The latest step to leave by the closing times, and how long that way out takes. */
  const byClosing = (closes) => {
    const L = new Float64Array(n).fill(-1), far = new Float64Array(n).fill(Infinity), done = new Uint8Array(n);
    const heap = new Heap();
    // Latest first; among places never closed, the shortest walk first.
    const push = (v) => heap.push(L[v] === Infinity ? far[v] - 1e12 : -L[v], v);
    for (const x of out) {
      L[x] = last(closes[x]);
      if (L[x] < 0) continue;
      far[x] = 0;
      push(x);
    }
    while (heap.size) {
      const w = heap.pop();
      if (done[w]) continue;
      done[w] = 1;
      for (let k = indptr[w]; k < indptr[w + 1]; k += 1) {
        const v = neighbours[k];
        if (done[v] || blocked?.[edgeIds[k]]) continue;
        const j = Math.min(last(closes[v]), L[w] - stepsOf(k)), t = far[w] + walkOf(k);
        if (j < 0 || !(j > L[v] || (j === L[v] && t < far[v]))) continue;
        L[v] = j;
        far[v] = t;
        push(v);
      }
    }
    return { L, far };
  };
  const within = byClosing(forecast.closes).L, open = byClosing(untenable);

  // The least dose to an exit over the fire held at its end, and how long that way takes.
  const end = (K - 1) * n;
  const held = new Float64Array(n).fill(Infinity), far = new Float64Array(n), done = new Uint8Array(n);
  const heap = new Heap();
  let longest = 0;
  for (const x of out) {
    if (untenable[x] < Infinity) continue;
    held[x] = 0;
    heap.push(0, x);
  }
  while (heap.size) {
    const w = heap.pop();
    if (done[w]) continue;
    done[w] = 1;
    longest = Math.max(longest, far[w]);
    for (let k = indptr[w]; k < indptr[w + 1]; k += 1) {
      const v = neighbours[k];
      if (done[v] || blocked?.[edgeIds[k]] || untenable[v] < Infinity) continue;
      const t = stepsOf(k) * step, d = held[w] + t * Math.max(rate[end + v], rate[end + w]);
      if (d < held[v]) {
        held[v] = d;
        far[v] = far[w] + walkOf(k);
        heap.push(d, v);
      }
    }
  }

  const latest = new Float64Array(n), walk = new Float64Array(n);
  const wanted = new Uint8Array(n), rest = [];
  for (let v = 0; v < n; v += 1) {
    latest[v] = open.L[v] < 0 ? -Infinity : open.L[v] * step;
    walk[v] = open.far[v];
    if (!(latest[v] > deadline[v])) continue; // the fire closes it, or it has no way out
    const stood = held[v] < Infinity && standFrom !== null ? linkDose(forecast, v, v, standFrom, horizon) : 0;
    if (held[v] + stood <= limit) {
      // It can still leave after the end, until standing there has taken what the walk leaves of the limit.
      if (standFrom !== null && rate[end + v] > 0) latest[v] = horizon + (limit - held[v] - stood) / rate[end + v];
      walk[v] = far[v];
      continue;
    }
    // No way out within the limit once the forecast has ended. Which way there
    // was before, these searches do not say: none of them ends later than this.
    latest[v] = Math.min(latest[v], horizon);
    walk[v] = horizon + longest - Math.max(0, deadline[v]);
    if (deadline[v] < (within[v] < 0 ? -Infinity : within[v] * step)) {
      wanted[v] = 1;
      rest.push(v);
    }
  }
  if (rest.length) {
    const after = doseDeadlineMap(graph, { exits, forecast: { ...forecast, closes: untenable }, limit, speed, blocked, step, standFrom, after: { held, wanted } }).deadline;
    for (const v of rest) latest[v] = Math.max(deadline[v], after[v]);
  }
  // The check adds two of this map's steps: the longer map's own.
  for (let v = 0; v < n; v += 1) walk[v] += 2 * (later - step);
  return { latest, walk };
}
