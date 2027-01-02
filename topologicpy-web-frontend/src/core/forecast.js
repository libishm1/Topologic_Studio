/**
 * Planning against the fire forecast (gap analysis 2026-10-27, gaps LG1 and
 * LG2: wiki/research/gap-analysis-2026-10-27/gap-matrix.json).
 *
 * Rerouting during the simulation re-solves on the fire as it is now. Here the
 * fire model is run to its last step first, and the routers read each node's
 * state at the moment the evacuee would actually be there.
 *
 * Clock. Fire step k covers [k dt, (k + 1) dt) seconds; dt is a modelling
 * choice of the caller (the models count steps, not seconds). Walking a link
 * of length l takes l / speed seconds. The forecast ends at H = K dt: nothing
 * is known after it, so every node counts as closed from H on.
 *
 * Forecast. The model's heat at every node and step, stored as the running
 * maximum over time. Studio's three models never cool a node (diffusion only
 * heats; a burning node stays burning), so the maximum changes nothing for
 * them; for any other forecast it is the conservative choice, and it is what
 * makes both routers exact: heat that never falls gives FIFO links and doses
 * that never fall with the departure time.
 *
 * Untenability. A node closes at c(v) = min(u(v), H), where u(v) is the start
 * of the first step at which its heat reaches the threshold. A walk is safe if
 * it reaches every node strictly before that node closes.
 *
 * 1. earliestArrival: time-dependent Dijkstra (Dreyfus 1969). Each link's
 *    arrival function A(t) = t + l / speed, or closed if that is not before
 *    c(head), is FIFO and never earlier than t (Forecast.arr_fifo, arr_ge),
 *    so the first exit settled carries the earliest safe arrival over all
 *    exits, and none settled means no safe route (Forecast.earliestArrival_
 *    exact, _none, built on TimeDependent.td_dijkstra_correct).
 * 2. doseFront: fractional effective dose of convective heat (ISO 13571,
 *    Purser): rate 1 / t_I with t_I = 5e7 T^-3.4 min, T in degrees C,
 *    accumulated over the walk; a link takes the hotter of its two ends. The
 *    search keeps, per node, every label (arrival, dose) that no other label
 *    beats on both; because heat never falls, a label that arrives no later
 *    with no more dose stays at least as good along every continuation
 *    (Forecast.dominance_preserved), and waiting never helps (Forecast.
 *    waiting_never_helps; on a whole-step clock MinDose.no_holdover, via
 *    Forecast.dp_no_holdover). So the labels that reach an exit are the exact
 *    time-dose trade-off: its first point is the earliest safe arrival, its
 *    last the least-dose route, and no point is beaten on both counts
 *    (Forecast.front_complete, front_sound, front_head_earliest,
 *    front_last_leastDose, front_minimal with the tie filter below).
 *
 * The heat is the model's index, not a measured gas temperature (Methods), so
 * the dose ranks routes under the model; it is not a measured FED.
 */
import { Heap, csr, edgeLengths } from "./route.js";
import { DOSE_ISO, FED_CRIT, asphyxiantRate, heatRate } from "./tenability.js";
import { AMBIENT, FIRE, floodTimeline, radialTimeline, temperatureSteps } from "./fire.js";

/** Convective-heat FED per second at T degrees C: 1 / (5e7 T^-3.4 min). */
export function convectiveDoseRate(T) {
  return T > 0 ? Math.pow(T, 3.4) / (5e7 * 60) : 0;
}

/** Above this many node-steps the forecast is coarsened in time (conservatively). */
export const MAX_CELLS = 16_000_000;

/**
 * Run the fire model to its horizon and keep, per step and node, the FED rate
 * of the running maximum of its heat.
 *
 * @param {object} opts  model: "temperature" | "flood" | "radial"; seed: the
 *                       fire's node; steps: fire steps; dt: seconds per step;
 *                       threshold: heat at which a node is untenable (model
 *                       degrees C; flood and radial nodes are at FIRE once
 *                       burning); blocked: per-edge flags (walls).
 */
export function buildForecast(graph, { model = "temperature", seed, steps = 60, dt = 5, threshold = FIRE, blocked = null }) {
  const n = graph.nodes.length / 3;
  const K0 = Math.max(1, Math.floor(steps));
  // Coarsening keeps one frame per `stride` steps, holding the hottest state
  // of its window (its last, since heat never falls): never optimistic.
  const stride = Math.max(1, Math.ceil((K0 * n) / MAX_CELLS));
  const K = Math.ceil(K0 / stride);
  const rate = new Float32Array(K * n);
  const untenable = new Float64Array(n).fill(Infinity);
  const peak = new Float64Array(n).fill(-Infinity);

  const take = (k0, field) => {
    // field(v) -> heat at fire step k0.
    for (let v = 0; v < n; v += 1) {
      const T = field(v);
      if (T > peak[v]) peak[v] = T;
      if (untenable[v] === Infinity && peak[v] >= threshold) untenable[v] = k0 * dt;
    }
    if ((k0 + 1) % stride === 0 || k0 === K0 - 1) {
      const row = Math.floor(k0 / stride) * n;
      for (let v = 0; v < n; v += 1) rate[row + v] = convectiveDoseRate(peak[v]);
    }
  };

  if (model === "temperature") {
    let k0 = 0;
    for (const frame of temperatureSteps(graph, seed, { maxSteps: K0, blocked })) {
      take(k0, (v) => frame[v]);
      k0 += 1;
    }
  } else {
    const timeline = model === "flood" ? floodTimeline(graph, seed, K0, blocked) : radialTimeline(graph, seed, K0);
    const ignite = new Int32Array(n).fill(-1);
    timeline.forEach((nodes, k) => nodes.forEach((v) => (ignite[v] = k)));
    for (let k0 = 0; k0 < K0; k0 += 1) take(k0, (v) => (ignite[v] >= 0 && ignite[v] <= k0 ? FIRE : AMBIENT));
  }

  const horizon = K0 * dt;
  const closes = new Float64Array(n);
  for (let v = 0; v < n; v += 1) closes[v] = Math.min(untenable[v], horizon);
  return { n, K, stride, dt, frameSeconds: stride * dt, horizon, rate, untenable, closes, threshold };
}

/**
 * FED accrued walking from v to w, leaving at t0 and arriving at t1 (t1 is
 * before the horizon): the integral of the hotter end's rate.
 */
export function linkDose(forecast, v, w, t0, t1) {
  const { rate, n, K, frameSeconds: f } = forecast;
  // Before time 0 the fire is in its first state, and past the last frame in
  // its last; a negative departure used to read a frame that does not exist.
  const k0 = Math.min(K - 1, Math.max(0, Math.floor(t0 / f)));
  const k1 = Math.max(k0, Math.min(K - 1, Math.floor(t1 / f)));
  let dose = 0;
  for (let k = k0; k <= k1; k += 1) {
    const a = k === k0 ? t0 : k * f;
    const b = k === k1 ? t1 : (k + 1) * f;
    if (b > a) dose += (b - a) * Math.max(rate[k * n + v], rate[k * n + w]);
  }
  return dose;
}

function exitFlags(n, exits) {
  const isExit = new Uint8Array(n);
  for (const x of exits) if (x >= 0 && x < n) isExit[x] = 1;
  return isExit;
}

/**
 * Earliest safe arrival from `start` leaving at `depart`: time-dependent
 * Dijkstra, stopping at the first exit settled.
 *
 * @returns {{exit: number, arrive: Float64Array, parent: Int32Array}}  exit is
 *          -1 when no exit can be reached safely. With `all` the search goes
 *          on to every node, so `arrive` holds each one's earliest safe time.
 */
export function earliestArrival(graph, start, depart, { exits, closes, speed = 1.2, blocked = null, all = false }) {
  const { indptr, neighbours, edgeIds, n } = csr(graph);
  const len = edgeLengths(graph);
  const arrive = new Float64Array(n).fill(Infinity);
  const parent = new Int32Array(n).fill(-1);
  if (!(depart < closes[start])) return { exit: -1, arrive, parent };
  const isExit = exitFlags(n, exits);
  const done = new Uint8Array(n);
  let first = -1;
  arrive[start] = depart;
  const heap = new Heap();
  heap.push(depart, start);
  while (heap.size) {
    const v = heap.pop();
    if (done[v]) continue;
    done[v] = 1;
    if (isExit[v]) {
      if (!all) return { exit: v, arrive, parent };
      if (first < 0) first = v;
    }
    for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
      const e = edgeIds[k];
      if (blocked?.[e]) continue;
      const w = neighbours[k];
      const t = arrive[v] + len[e] / speed;
      if (t < closes[w] && t < arrive[w]) {
        arrive[w] = t;
        parent[w] = v;
        heap.push(t, w);
      }
    }
  }
  return { exit: first, arrive, parent };
}

/** Node path from a parent array, ending at `end`. */
function unwind(parent, end) {
  const nodes = [end];
  for (let c = parent[end]; c >= 0; c = parent[c]) nodes.push(c);
  return nodes.reverse();
}

/**
 * The least dose still to come from each node to an exit, whenever it is
 * reached: heat never falls, so a link costs at least its rate at the earliest
 * time anyone from this start can be on it (`arrive`, earliestArrival's times
 * for every node; Infinity where no safe walk leads). Never above the true
 * remaining dose, so a label that breaks the bound with it added can go.
 */
function leastDoseToGo(graph, arrive, { exits, forecast, speed, blocked }) {
  const { indptr, neighbours, edgeIds, n } = csr(graph);
  const len = edgeLengths(graph);
  const { rate, K, frameSeconds } = forecast;
  const togo = new Float64Array(n).fill(Infinity);
  const done = new Uint8Array(n);
  const heap = new Heap();
  for (const x of exits) {
    if (x < 0 || x >= n || !(arrive[x] < Infinity) || togo[x] === 0) continue;
    togo[x] = 0;
    heap.push(0, x);
  }
  while (heap.size) {
    const w = heap.pop();
    if (done[w]) continue;
    done[w] = 1;
    for (let k = indptr[w]; k < indptr[w + 1]; k += 1) {
      const e = edgeIds[k], v = neighbours[k];
      if (done[v] || blocked?.[e] || !(arrive[v] < Infinity)) continue;
      const row = Math.min(K - 1, Math.max(0, Math.floor(arrive[v] / frameSeconds))) * n;
      const d = togo[w] + (len[e] / speed) * Math.max(rate[row + v], rate[row + w]);
      if (d < togo[v]) {
        togo[v] = d;
        heap.push(d, v);
      }
    }
  }
  return togo;
}

/**
 * The time-dose trade-off of safe routes from `start` to any exit.
 *
 * @returns {{front: Array<{nodes: number[], times: number[], doses: number[], arrival: number, dose: number}>,
 *            labels: number, truncated: boolean}}
 *          front is ordered by arrival (dose strictly falling); empty when no
 *          exit can be reached safely. truncated: the label budget ran out, so
 *          the front may be incomplete; it still starts with the earliest route.
 *
 * `enough`: only whether some route's dose is at most this is wanted. The
 * front is then one such route, or empty.
 *
 * `coarse`: a route must save this much dose at a place to be kept there. Zero
 * (the default) is exact. When the exact search runs out of labels it is run
 * once more with a two-hundredth of the earliest route's dose: every route it
 * gives is safe and has the dose given, but a slightly better one may exist,
 * so `truncated` stays true.
 */
export function doseFront(graph, start, { exits, forecast, depart = 0, speed = 1.2, blocked = null, maxLabels = 3_000_000, standFrom = null, enough = null, coarse = 0 }) {
  const { indptr, neighbours, edgeIds, n } = csr(graph);
  const len = edgeLengths(graph);
  const closes = forecast.closes;
  const isExit = exitFlags(n, exits);
  let cap = 1024;
  let node = new Int32Array(cap), parent = new Int32Array(cap);
  let time = new Float64Array(cap), dose = new Float64Array(cap);
  let count = 0;
  const add = (v, t, d, p) => {
    if (count === cap) {
      cap *= 2;
      const grow = (a, T) => {
        const b = new T(cap);
        b.set(a);
        return b;
      };
      node = grow(node, Int32Array);
      parent = grow(parent, Int32Array);
      time = grow(time, Float64Array);
      dose = grow(dose, Float64Array);
    }
    node[count] = v;
    time[count] = t;
    dose[count] = d;
    parent[count] = p;
    return count++;
  };

  const front = [];
  let truncated = false;
  // The earliest route and its dose: the front's first point, and a bound for
  // every other, which must have less. Often it answers `enough` by itself.
  const seek = (all) => earliestArrival(graph, start, depart, { exits, closes, speed, blocked, all });
  const first = seek(enough === null);
  const stood = standFrom !== null && depart > standFrom ? linkDose(forecast, start, start, standFrom, depart) : 0;
  let earliest = null;
  if (first.exit >= 0) {
    const nodes = unwind(first.parent, first.exit), times = nodes.map((v) => first.arrive[v]), doses = [stood];
    for (let i = 1; i < nodes.length; i += 1) doses.push(doses[i - 1] + linkDose(forecast, nodes[i - 1], nodes[i], times[i - 1], times[i]));
    earliest = { nodes, times, doses, arrival: times[times.length - 1], dose: doses[doses.length - 1] };
    if (enough !== null && earliest.dose <= enough) return { front: [earliest], labels: 0, truncated: false };
    const { arrive } = enough === null ? first : seek(true);
    const togo = leastDoseToGo(graph, arrive, { exits, forecast, speed, blocked });
    // Past this a label is on no front (or over the dose asked about). A hair over, for rounding in the sums.
    const most = (enough !== null ? Math.min(enough, earliest.dose) : earliest.dose) * (1 + 1e-9);
    // Least dose among labels settled so far at each node: labels pop in time
    // order, so a new label is beaten on both counts exactly when its dose is
    // not below this.
    const best = new Float64Array(n).fill(Infinity);
    let bestExit = Infinity;
    const heap = new Heap();
    // With the dose taken standing at the start before leaving (from standFrom; null for none).
    heap.push(depart, add(start, depart, stood, -1));
    while (heap.size) {
      const L = heap.pop();
      const v = node[L], D = dose[L];
      if (!(D < best[v] - coarse) || !(D < bestExit)) continue;
      best[v] = D;
      if (isExit[v]) {
        front.push(L);
        bestExit = D;
        if (enough !== null && D <= enough) break;
        continue;
      }
      const t = time[L];
      for (let k = indptr[v]; k < indptr[v + 1]; k += 1) {
        const e = edgeIds[k];
        if (blocked?.[e]) continue;
        const w = neighbours[k];
        const t2 = t + len[e] / speed;
        if (!(t2 < closes[w])) continue;
        const D2 = D + linkDose(forecast, v, w, t, t2);
        if (!(D2 < best[w] - coarse) || !(D2 < bestExit) || D2 + togo[w] > most) continue;
        if (count >= maxLabels) {
          truncated = true;
          break;
        }
        heap.push(t2, add(w, t2, D2, L));
      }
      if (truncated) break;
    }
  }

  // The heap orders labels by time only, so two exit labels tied in time can
  // settle in either dose order and both pass the tests above. Each accepted
  // one has less dose than the one before, and a front point can be beaten
  // only by a later point tied with it in time (Forecast.front_minimal), so of
  // a tie only the last is kept. Without this the "fastest" route could be
  // beaten on dose at the same arrival (Forecast.tie_counterexample).
  const kept = [];
  for (const L of front) {
    const last = kept[kept.length - 1];
    if (last !== undefined && Math.abs(time[L] - time[last]) <= 1e-9 * Math.max(1, Math.abs(time[L]))) kept.pop();
    kept.push(L);
  }
  let routes = kept.map((L) => {
    const chain = [];
    for (let c = L; c >= 0; c = parent[c]) chain.push(c);
    chain.reverse();
    return {
      nodes: chain.map((c) => node[c]),
      times: chain.map((c) => time[c]),
      doses: chain.map((c) => dose[c]),
      arrival: time[L],
      dose: dose[L],
    };
  });
  if (truncated && !coarse) {
    const near = doseFront(graph, start, { exits, forecast, depart, speed, blocked, maxLabels, standFrom, enough, coarse: earliest.dose / 200 || 1e-12 });
    return { front: near.front, labels: count + near.labels, truncated };
  }
  // The rougher search can lose the earliest route to another as early with
  // more dose; it is known all the same, and the front starts with it.
  if (coarse && enough === null && !(routes[0]?.arrival <= earliest.arrival * (1 + 1e-9))) routes = [earliest, ...routes.filter((r) => r.dose < earliest.dose)];
  return { front: routes, labels: count, truncated };
}

/**
 * Walk a fixed node route from `depart` and report what the forecast says
 * about it: arrival times, the dose, and the first node it reaches at or after
 * that node closes (-1 if none).
 */
export function walkRoute(graph, nodes, { forecast, depart = 0, speed = 1.2 }) {
  const P = graph.nodes;
  const times = [depart];
  let dose = 0;
  let firstUnsafe = depart < forecast.closes[nodes[0]] ? -1 : 0;
  for (let i = 1; i < nodes.length; i += 1) {
    const a = nodes[i - 1] * 3, b = nodes[i] * 3;
    const t0 = times[i - 1];
    const t1 = t0 + Math.hypot(P[b] - P[a], P[b + 1] - P[a + 1], P[b + 2] - P[a + 2]) / speed;
    times.push(t1);
    if (firstUnsafe < 0 && !(t1 < forecast.closes[nodes[i]])) firstUnsafe = i;
    if (t1 < forecast.horizon) dose += linkDose(forecast, nodes[i - 1], nodes[i], t0, t1);
  }
  return { times, dose, firstUnsafe };
}

/**
 * Everything the "Plan with the forecast" card shows, for one start, one or
 * more exits and a departure time. `standFrom` as in doseFront. `limit`, the
 * dose limit, matters only where the trade-off ran out of labels with nothing
 * within it: whether some route is within it is then asked by itself, which is
 * the quicker question, and `unsure` says that even that was cut short.
 */
export function planWithForecast(graph, { start, exits, forecast, depart = 0, speed = 1.2, blocked = null, standFrom = null, limit = null, maxLabels = undefined }) {
  const t0 = performance.now();
  const ea = earliestArrival(graph, start, depart, { exits, closes: forecast.closes, speed, blocked });
  const earliest = ea.exit >= 0 ? (() => {
    const nodes = unwind(ea.parent, ea.exit);
    return { nodes, times: nodes.map((v) => ea.arrive[v]), arrival: ea.arrive[ea.exit], ...margin(nodes, ea.arrive, forecast) };
  })() : null;
  const tEarliest = performance.now();
  const o = { exits, forecast, depart, speed, blocked, standFrom, maxLabels };
  const { front: whole, labels, truncated } = doseFront(graph, start, o);
  let front = whole, unsure = false;
  if (truncated && limit !== null && front.length && !(front[front.length - 1].dose <= limit)) {
    const { front: [within], truncated: cut } = doseFront(graph, start, { ...o, enough: limit });
    if (within) front = [...front.filter((r) => r.arrival < within.arrival), within];
    else unsure = cut;
  }
  const tDose = performance.now();

  // A route planned once on the fire as it stands at departure: the nodes
  // already untenable are closed, the rest are open whatever comes later.
  let snapshot = null;
  if (exits.length) {
    const m = graph.edges.length / 2;
    const closedNow = new Uint8Array(m);
    for (let e = 0; e < m; e += 1) {
      if (blocked?.[e]) closedNow[e] = 1;
      else if (!(depart < forecast.untenable[graph.edges[e * 2]]) || !(depart < forecast.untenable[graph.edges[e * 2 + 1]])) closedNow[e] = 1;
    }
    // One search to the nearest exit by walking distance, whatever the number
    // of exits (one A* per exit took 3 s on a model with 1,125 of them).
    const open = new Float64Array(graph.nodes.length / 3).fill(Infinity);
    const near = earliestArrival(graph, start, depart, { exits, closes: open, speed, blocked: closedNow });
    const bestPlan = near.exit >= 0 ? { nodes: unwind(near.parent, near.exit) } : null;
    if (bestPlan) {
      const walked = walkRoute(graph, bestPlan.nodes, { forecast, depart, speed });
      const i = walked.firstUnsafe;
      snapshot = {
        nodes: bestPlan.nodes,
        arrival: walked.times[walked.times.length - 1],
        safe: i < 0,
        // How late it reaches the first node that has closed by then.
        unsafeAt: i < 0 ? null : walked.times[i],
        lateBy: i < 0 ? null : walked.times[i] - forecast.closes[bestPlan.nodes[i]],
        beyondForecast: i >= 0 && forecast.untenable[bestPlan.nodes[i]] === Infinity,
      };
    }
  }
  return {
    earliest,
    leastDose: front.length ? front[front.length - 1] : null,
    fastest: front.length ? front[0] : null,
    front: front.map(({ arrival, dose }) => ({ arrival, dose })),
    labels,
    truncated,
    unsure,
    snapshot,
    ms: { earliest: tEarliest - t0, dose: tDose - tEarliest },
  };
}

/** The tightest gap between reaching a node of the route and that node closing. */
function margin(nodes, arrive, forecast) {
  let slack = Infinity, at = -1;
  for (const v of nodes) {
    const s = forecast.untenable[v] - arrive[v];
    if (s < slack) {
      slack = s;
      at = v;
    }
  }
  return { slack, slackNode: at };
}

// ---------------------------------------------------- forecast from frames

/** CO needed for an FED of 1, ppm min (ISO 13571). */
export const CO_LIMIT = 35000;

/** CO FED per second at `ppm` (ISO 13571: ppm / 35000 per minute). */
export function coDoseRate(ppm) {
  return ppm > 0 ? ppm / (CO_LIMIT * 60) : 0;
}

/**
 * The planners' forecast from stacked frames (see the header): a running
 * maximum FED rate per node and frame, and each node's untenable time.
 *
 * A node is untenable from the first frame at which any criterion of the
 * tenability index (core/tenability.js, after ISO 13571) is reached: gas
 * temperature at the threshold, visibility below the limit (with `smoke`),
 * or, with `doses`, its asphyxiant or convected-heat dose so far at
 * `fedCrit`. The rate is the convected-heat FED rate plus the asphyxiant FED
 * rate: CO, times CO2's hyperventilation factor and plus the low-O2 dose
 * when the frames carry CO2 and O2 (they reduce to ISO's CO term without).
 * With `doseForm` "purser" the asphyxiant rate is the one FDS integrates
 * (tenability.js purserRate, at `activity`); ISO 13571's is the default.
 */
export function forecastFromFrames(frames, { threshold = 60, smoke = true, visibilityLimit = 10, doses = true, fedCrit = FED_CRIT, doseForm = DOSE_ISO, activity = "light" } = {}) {
  const { n, K: K0, frameSeconds, T, vis, co, co2 = null, o2 = null } = frames;
  const stride = Math.max(1, Math.ceil((K0 * n) / MAX_CELLS));
  const K = Math.ceil(K0 / stride);
  const rate = new Float32Array(K * n);
  const untenable = new Float64Array(n).fill(Infinity);
  const peak = new Float64Array(n);
  const fedGas = new Float64Array(n);
  const fedHeat = new Float64Array(n);
  const minutes = frameSeconds / 60;
  for (let k0 = 0; k0 < K0; k0 += 1) {
    const row = k0 * n;
    for (let v = 0; v < n; v += 1) {
      const gas = asphyxiantRate(co[row + v], co2 ? co2[row + v] : null, o2 ? o2[row + v] : null, doseForm, activity);
      const heat = heatRate(T[row + v]);
      const r = (heat + gas) / 60;
      if (r > peak[v]) peak[v] = r;
      fedGas[v] += gas * minutes;
      fedHeat[v] += heat * minutes;
      if (
        untenable[v] === Infinity &&
        (T[row + v] >= threshold || (smoke && vis[row + v] < visibilityLimit) || (doses && (fedGas[v] >= fedCrit || fedHeat[v] >= fedCrit)))
      ) {
        untenable[v] = k0 * frameSeconds;
      }
    }
    if ((k0 + 1) % stride === 0 || k0 === K0 - 1) {
      const out = Math.floor(k0 / stride) * n;
      for (let v = 0; v < n; v += 1) rate[out + v] = peak[v];
    }
  }
  const horizon = K0 * frameSeconds;
  const closes = new Float64Array(n);
  for (let v = 0; v < n; v += 1) closes[v] = Math.min(untenable[v], horizon);
  return { n, K, stride, dt: frameSeconds, frameSeconds: stride * frameSeconds, horizon, rate, untenable, closes, threshold, model: "flamescapes" };
}

// ------------------------------------------------------- repeat runs, a range

/**
 * A run's frames as the page keeps them, one object a frame, stacked as
 * forecastFromFrames reads them: T, vis and CO for `n` nodes, and CO2 and O2
 * when every frame carries them.
 */
export function stackFrames(list, n) {
  const K = list.length;
  const gases = K > 0 && list.every((f) => f.co2 && f.o2);
  const T = new Float32Array(K * n), vis = new Float32Array(K * n), co = new Float32Array(K * n);
  const co2 = gases ? new Float32Array(K * n) : null, o2 = gases ? new Float32Array(K * n) : null;
  list.forEach((f, k) => {
    T.set(f.T, k * n);
    vis.set(f.vis, k * n);
    co.set(f.co, k * n);
    if (gases) {
      co2.set(f.co2, k * n);
      o2.set(f.o2, k * n);
    }
  });
  return { n, K, T, vis, co, ...(gases ? { co2, o2 } : {}) };
}

/**
 * What one run of a repeat set reports for the range (runRange): the energy
 * released (MJ), the peak heat release (kW), how many nodes become untenable
 * within the horizon by the planners' own rule (forecastFromFrames, doses
 * included) and the first time one does (s, null when none does). `frames`
 * are stacked, with the run's `frameSeconds`, `hrr` (kW a frame) and
 * `stats.released` (J).
 */
export function runSummary(frames, { threshold = 60, smoke = true, visibilityLimit = 10, fedCrit = FED_CRIT, doseForm = DOSE_ISO, activity = "light" } = {}) {
  const forecast = forecastFromFrames(frames, { threshold, smoke, visibilityLimit, fedCrit, doseForm, activity });
  let untenable = 0;
  let first = Infinity;
  for (let v = 0; v < forecast.n; v += 1) {
    const t = forecast.untenable[v];
    if (t < forecast.horizon) {
      untenable += 1;
      if (t < first) first = t;
    }
  }
  let peak = 0;
  for (const h of frames.hrr) if (h > peak) peak = h;
  return { releasedMJ: frames.stats.released / 1e6, peakKw: peak, untenable, firstUntenable: first === Infinity ? null : first };
}

/** The median, least and most of the numbers in a list (nulls left out); null when there are none. */
function spread(values) {
  const v = values.filter((x) => x !== null && x !== undefined && Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return null;
  const mid = v.length >> 1;
  return { median: v.length % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2, min: v[0], max: v.at(-1) };
}

/**
 * The range over a repeat set's runs (runSummary each): each measure's
 * median, least and most, and how many runs left every node tenable.
 */
export function runRange(members) {
  return {
    runs: members.length,
    untenable: spread(members.map((m) => m.untenable)),
    firstUntenable: spread(members.map((m) => m.firstUntenable)),
    noneUntenable: members.filter((m) => m.firstUntenable === null).length,
    peakKw: spread(members.map((m) => m.peakKw)),
    releasedMJ: spread(members.map((m) => m.releasedMJ)),
  };
}

/** Optical density per metre at which C/VM2 has a smoke detector respond (Table 3.2.2.2). */
export const DETECTOR_OPTICAL_DENSITY = 0.097;
/** The same as visibility of light-reflecting signs, C / (OD ln 10) with C = 3: 13.4 m. */
export const DETECTOR_VISIBILITY = 3 / (DETECTOR_OPTICAL_DENSITY * Math.LN10);

/** When the first of a frame list's ceiling detectors responds (s), null if none does or none was read. */
export function firstDetection(frameList) {
  for (const f of frameList) if (f.detectors?.some((s) => s <= DETECTOR_VISIBILITY)) return f.time;
  return null;
}

/**
 * When the frames' smoke would set off a smoke detector: the end of the
 * first frame in which any node's visibility is at or below C / (OD ln 10),
 * the extinction of an optical density OD per metre, with C = 3 as the
 * visibility was read (flamescapesRun.js SIGN_CONSTANT); 13.4 m at C/VM2's
 * 0.097 per metre, 25.7 mg/m^3 of soot. Null if none is within the frames.
 * Nodes are read at head height, below the ceiling where a detector sits,
 * and the frame's end is taken, so the time is never earlier than the
 * frames show: on the safe side for an escape time.
 */
export function smokeDetection(frames, { opticalDensity = DETECTOR_OPTICAL_DENSITY, signConstant = 3 } = {}) {
  const { n, K, frameSeconds, vis } = frames;
  const limit = signConstant / (opticalDensity * Math.LN10);
  for (let k = 0; k < K; k += 1) {
    const row = k * n;
    for (let v = 0; v < n; v += 1) if (vis[row + v] <= limit) return (k + 1) * frameSeconds;
  }
  return null;
}

/**
 * Detection at the run's virtual ceiling detectors (flamescapesRun.js
 * ceilingDetectors: 7.0 m from the fire under the ceiling, or at a nearer
 * wall), at the same optical density: `first`, the end of the first frame
 * in which any detector reaches it, and `slowest`, when the last one does,
 * the detector in the direction the smoke reaches last, which stands in for
 * the first detector failing (Singapore SFEG 2025, sensitivity test 6).
 * Each is null if not within the frames. Null when the frames carry no
 * detectors (a run kept before they were read); then smokeDetection.
 *
 * @param {object} frames  detectors: Float32Array(K D) of visibility (m), detectorCount D
 */
export function ceilingDetection(frames, { opticalDensity = DETECTOR_OPTICAL_DENSITY, signConstant = 3 } = {}) {
  const { detectors, detectorCount: D, K, frameSeconds } = frames;
  if (!detectors || !(D > 0)) return null;
  const limit = signConstant / (opticalDensity * Math.LN10);
  const when = new Float64Array(D).fill(Infinity);
  for (let k = 0; k < K; k += 1) {
    for (let d = 0; d < D; d += 1) if (when[d] === Infinity && detectors[k * D + d] <= limit) when[d] = (k + 1) * frameSeconds;
  }
  let first = Infinity, slowest = -Infinity, responded = 0;
  for (const t of when) {
    first = Math.min(first, t);
    slowest = Math.max(slowest, t);
    if (t < Infinity) responded += 1;
  }
  return { first: first < Infinity ? first : null, slowest: slowest < Infinity ? slowest : null, count: D, responded };
}
