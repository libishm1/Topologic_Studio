/**
 * Screening many fire scenarios with few expensive runs: successive halving
 * (Jamieson and Talwalkar 2016, "Non-stochastic best arm identification and
 * hyperparameter optimization", AISTATS) and Hyperband (Li, Jamieson,
 * DeSalvo, Rostamizadeh and Talwalkar 2018, JMLR 18(185)).
 *
 * An arm is one scenario (fire origin, doors, contents seed, ...). A rung is
 * one fidelity (the zone model, a coarse Flamescapes grid for a short
 * horizon, ... the finest grid). Every arm is scored at the cheapest rung,
 * the worst share goes on to the next, and so on; only a few reach the
 * dearest. A score is a number, LOWER IS WORSE (the time left to set off,
 * scenarioScore below), and the screen looks for the worst arms.
 *
 * What differs from the textbook versions, for these solvers:
 *   - Replicates. The same fire differs a lot between contents layouts, so a
 *     rung may run several seeds of an arm; the arm's score is its worst.
 *   - A band at each cut. An arm within `band` of the cutoff is kept too
 *     ("auto": the rung's median spread between an arm's seeds), so noise
 *     alone does not eliminate.
 *   - Protected arms (the code's design fires, sensitivity cases) skip the
 *     screen and join at the last rung.
 *   - A run that fails keeps its arm: what is not known is not eliminated.
 *   - Everything eliminated is listed with its rung and score. A screen is a
 *     heuristic: it never shows that the worst fire was found.
 *
 * The scheduler knows nothing of fires: `run(arm, rung, seed)` does the
 * work. Runs are kept in `cache` (a Map), so Hyperband's brackets and a
 * replay share them.
 */
import { beyondForecast } from "./beyondForecast.js";
import { doseDeadlineMap } from "./deadline.js";
import { seeded } from "./doorStates.js";
import { performanceCheck, walkTree } from "./performanceCheck.js";

const keyOf = (arm, rung, seed) => `${arm.id}|${rung.id}|${seed}`;
const median = (list) => {
  const v = [...list].sort((a, b) => a - b);
  return v.length ? (v.length % 2 ? v[v.length >> 1] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2) : 0;
};

/** One arm at one rung: its seeds' scores and their worst. A failed run scores -Infinity (kept). */
async function evaluate(arm, rung, run, state) {
  const seeds = Math.max(1, rung.seeds | 0 || 1);
  const scores = [];
  const details = [];
  let failed = false;
  for (let s = 0; s < seeds; s += 1) {
    const key = keyOf(arm, rung, s);
    let entry = state.cache.get(key);
    if (!entry) {
      try {
        const out = await run(arm, rung, s);
        entry = typeof out === "number" ? { score: out } : { ...out };
        if (!(typeof entry.score === "number") || Number.isNaN(entry.score)) entry = { ...entry, score: -Infinity, failed: entry.error || "the run gave no score" };
      } catch (error) {
        entry = { score: -Infinity, failed: error?.message || String(error) };
      }
      state.cache.set(key, entry);
      state.runs += 1;
      state.cost += rung.cost || 0;
      await state.onRun?.({ arm, rung, seed: s, ...entry });
    }
    if (entry.failed) failed = true;
    scores.push(entry.score);
    details.push(entry);
  }
  return { id: arm.id, score: Math.min(...scores), scores, failed, details };
}

/** The spread between an arm's seeds, as the median over the arms that have one. */
function seedBand(evaluated) {
  const spreads = evaluated
    .map((e) => e.scores.filter(Number.isFinite))
    .filter((s) => s.length > 1)
    .map((s) => Math.max(...s) - Math.min(...s));
  return median(spreads);
}

/**
 * Successive halving.
 *
 * @param {Array<{id, protected?}>} arms
 * @param {Array<{id, seeds?, cost?}>} rungs  cheapest first; cost in any unit, per run
 * @param {(arm, rung, seed: number) => number|{score: number}|Promise} run  lower score is worse
 * @param {object} opts
 *   eta      keep the worst 1/eta at each cut (default 3)
 *   keep     survivors after each rung but the last, instead of eta ([27, 9, 3])
 *   band     a score width kept beyond the cutoff: a number, or "auto" (default 0)
 *   cache    Map of runs to share; onRun: called after every new run
 * @returns {{rungs, ranking, eliminated, runs, cost}}
 *   rungs: per rung {id, evaluated, cutoff, band, kept, cut}; ranking: the
 *   last rung's arms, worst first; eliminated: [{id, rung, score}].
 */
export async function successiveHalving(arms, rungs, run, { eta = 3, keep = null, band = 0, cache = new Map(), onRun = null } = {}) {
  if (!rungs.length) throw new Error("A screen needs at least one rung.");
  const ids = new Set(arms.map((a) => a.id));
  if (ids.size !== arms.length) throw new Error("Arm ids must be unique.");
  const state = { cache, onRun, runs: 0, cost: 0 };
  const held = arms.filter((a) => a.protected);
  let alive = arms.filter((a) => !a.protected);
  const report = [];
  const eliminated = [];
  for (let r = 0; r < rungs.length; r += 1) {
    const rung = rungs[r];
    const last = r === rungs.length - 1;
    if (last) alive = [...alive, ...held];
    const evaluated = [];
    for (const arm of alive) evaluated.push(await evaluate(arm, rung, run, state));
    evaluated.sort((a, b) => a.score - b.score || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
    const row = { id: rung.id, evaluated, cutoff: null, band: 0, kept: evaluated.map((e) => e.id), cut: [] };
    // A failed run says nothing of its fire: it goes on beside the places, and
    // takes none of them (its score of -Infinity made a few failures push out
    // every fire that was scored, the worst one too).
    const scored = evaluated.filter((e) => !e.failed);
    if (!last && scored.length) {
      const want = Math.max(1, Math.min(scored.length, keep?.[r] ?? Math.ceil(scored.length / eta)));
      row.cutoff = scored[want - 1].score;
      row.band = band === "auto" ? seedBand(scored) : Number(band) || 0;
      // Ties with the cutoff, and arms within the band of it, go on too.
      const stay = new Set(evaluated.filter((e) => e.score <= row.cutoff + row.band).map((e) => e.id));
      row.kept = evaluated.filter((e) => stay.has(e.id)).map((e) => e.id);
      row.cut = evaluated.filter((e) => !stay.has(e.id)).map((e) => e.id);
      for (const e of evaluated) if (!stay.has(e.id)) eliminated.push({ id: e.id, rung: rung.id, score: e.score });
      alive = alive.filter((a) => stay.has(a.id));
    }
    report.push(row);
  }
  const ranking = report.at(-1).evaluated.map((e) => ({ id: e.id, score: e.score, scores: e.scores, failed: e.failed }));
  return { rungs: report, ranking, eliminated, runs: state.runs, cost: state.cost };
}

/**
 * Hyperband's brackets for a finite pool: bracket s starts at rung s with
 * final * eta^(R - 1 - s) arms (the pool at most), so the first screens many
 * arms from the cheapest rung and the last runs `final` arms at the dearest
 * alone, which is also the audit of the cuts.
 */
export function hyperbandBrackets(rungCount, { eta = 3, final = eta, pool = Infinity } = {}) {
  return Array.from({ length: rungCount }, (_, s) => ({ start: s, arms: Math.min(pool, Math.round(final * eta ** (rungCount - 1 - s))) }));
}

/** `count` arms from the pool, drawn in turn from each stratum (arm.stratum), in a seeded order. */
export function sampleArms(arms, count, seed = 1) {
  const next = seeded(seed);
  const groups = new Map();
  for (const arm of arms) {
    const k = arm.stratum ?? "";
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(arm);
  }
  const lists = [...groups.keys()].sort().map((k) => {
    const list = groups.get(k);
    for (let i = list.length - 1; i > 0; i -= 1) {
      const j = Math.floor(next() * (i + 1));
      [list[i], list[j]] = [list[j], list[i]];
    }
    return list;
  });
  const out = [];
  for (let i = 0; out.length < Math.min(count, arms.length); i += 1) {
    for (const list of lists) if (i < list.length && out.length < count) out.push(list[i]);
  }
  return out;
}

/**
 * Hyperband over a finite pool of arms: successive halving in each bracket
 * of hyperbandBrackets, on arms drawn per bracket (sampleArms), the runs
 * shared. Protected arms run at the last rung once.
 *
 * @returns {{brackets, ranking, misses, eliminated, runs, cost}}
 *   ranking: every arm that reached the last rung in any bracket, worst
 *   first; misses: arms among the worst `final` of that ranking that some
 *   bracket eliminated at a lower rung, the cuts' known mistakes;
 *   eliminated: arms cut somewhere and never run at the last rung.
 */
export async function hyperband(arms, rungs, run, { eta = 3, final = eta, band = 0, seed = 1, cache = new Map(), onRun = null } = {}) {
  const pool = arms.filter((a) => !a.protected);
  const held = arms.filter((a) => a.protected);
  const plan = hyperbandBrackets(rungs.length, { eta, final, pool: pool.length });
  const brackets = [];
  let runs = 0, cost = 0;
  const top = new Map();
  const cuts = new Map();
  for (const b of plan) {
    const drawn = sampleArms(pool, b.arms, seed + b.start);
    const res = await successiveHalving(b.start === 0 ? [...drawn, ...held] : drawn, rungs.slice(b.start), run, { eta, band, cache, onRun });
    runs += res.runs;
    cost += res.cost;
    for (const e of res.ranking) top.set(e.id, e);
    for (const e of res.eliminated) if (!cuts.has(e.id)) cuts.set(e.id, { ...e, bracket: b.start });
    brackets.push({ ...b, drawn: drawn.map((a) => a.id), ...res });
  }
  const ranking = [...top.values()].sort((a, b) => a.score - b.score || (a.id < b.id ? -1 : 1));
  const misses = ranking.slice(0, final).filter((e) => cuts.has(e.id)).map((e) => ({ ...cuts.get(e.id), top: e.score }));
  const eliminated = [...cuts.values()].filter((e) => !top.has(e.id));
  return { brackets, ranking, misses, eliminated, runs, cost };
}

// ---- how well a cheap rung predicts a dear one (the pilot's questions)

/** Ranks from 1, ties sharing their mean rank. */
export function ranks(values) {
  const order = values.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
  const out = new Float64Array(values.length);
  for (let i = 0; i < order.length; ) {
    let j = i;
    while (j + 1 < order.length && order[j + 1][0] === order[i][0]) j += 1;
    for (let k = i; k <= j; k += 1) out[order[k][1]] = (i + j) / 2 + 1;
    i = j + 1;
  }
  return out;
}

/** Spearman's rank correlation; NaN when either side is constant or shorter than two. */
export function spearman(a, b) {
  const n = Math.min(a.length, b.length);
  if (n < 2) return NaN;
  const ra = ranks(Array.from(a).slice(0, n)), rb = ranks(Array.from(b).slice(0, n));
  const mean = (n + 1) / 2;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i += 1) {
    sab += (ra[i] - mean) * (rb[i] - mean);
    saa += (ra[i] - mean) ** 2;
    sbb += (rb[i] - mean) ** 2;
  }
  return saa > 0 && sbb > 0 ? sab / Math.sqrt(saa * sbb) : NaN;
}

/**
 * Would a cut at the cheap rung have kept the arms that matter? Of the `k`
 * worst arms by the dear rung's scores (ties with the k-th included), the
 * share a cut keeping the worst `keep` by the cheap rung's scores (ties and
 * `band` included, as successiveHalving cuts) lets through.
 *
 * @returns {{share: number, kept: number, of: number, lost: number[], passed: number}}
 *          lost: the indices of the worst arms the cut drops; passed: how many arms the cut keeps in all
 */
export function cutSurvival(cheap, dear, { keep, k = 3, band = 0 } = {}) {
  const n = Math.min(cheap.length, dear.length);
  if (!n) return { share: NaN, kept: 0, of: 0, lost: [], passed: 0 };
  const sortedDear = Array.from(dear).slice(0, n).sort((a, b) => a - b);
  const worstLine = sortedDear[Math.min(n, Math.max(1, k)) - 1];
  const sortedCheap = Array.from(cheap).slice(0, n).sort((a, b) => a - b);
  const cutoff = sortedCheap[Math.min(n, Math.max(1, keep ?? Math.ceil(n / 3))) - 1] + band;
  const lost = [];
  let of = 0, kept = 0, passed = 0;
  for (let i = 0; i < n; i += 1) {
    const through = cheap[i] <= cutoff;
    if (through) passed += 1;
    if (dear[i] > worstLine) continue;
    of += 1;
    if (through) kept += 1;
    else lost.push(i);
  }
  return { share: kept / of, kept, of, lost, passed };
}

// ---- the score of one fire

/** A margin of "no safe departure at all" as a finite number, so JSON and ranks work. */
export const NO_ESCAPE = -1e6;

/**
 * One fire's score from its forecast (forecast.js forecastFromFrames,
 * zone.js buildZoneForecast, ...): the time left to set off, in seconds,
 * averaged over the places that can walk to an exit. A place's time is its
 * dose-limited deadline (deadline.js doseDeadlineMap), nothing where no
 * departure is safe, and at most the run's length less the walk where the
 * fire never stops it. Lower is worse.
 *
 * Why not the performance check's worst margin: it is the worst place's,
 * and nearly every fire leaves some place beside it with no safe departure
 * at all, so nearly every fire scores the same. And any score with RSET in
 * it needs a run longer than detection, alarm and pre-movement together
 * (minutes) before it tells fires apart. The mean deadline needs neither:
 * it falls as the fire closes more places, sooner, and falls furthest when
 * the fire stands between many places and their exits. The check's own
 * figures are returned beside it, with the detection time GIVEN (the same
 * for every fire and rung).
 *
 * @param {object} graph     nodes, edges, blocked, kinds
 * @param {object} forecast  untenable, closes, horizon, rate, ...
 * @param {object} opts      exits; levels; speed; limit (the dose limit);
 *                           detection, alarm, pre1, pre99 (performanceCheck)
 * @returns {{score, places, trapped, untenable, exposure, margin, share, status, censored}}
 *          places: those that reach an exit; trapped: of them, with no safe
 *          departure; untenable: nodes untenable within the horizon;
 *          exposure: the share of node-seconds untenable; margin, share,
 *          status: the check's worst margin (NO_ESCAPE at least), the share
 *          of occupants who start in time (places weighted) and its verdict;
 *          censored: the fire stopped no place within the run
 */
export function scenarioScore(graph, forecast, { exits, levels = [], speed = 1.2, limit = 0.3, detection = 60, alarm = 30, pre1 = 60, pre99 = 180 } = {}) {
  const n = graph.nodes.length / 3;
  const H = forecast.horizon;
  let lost = 0, untenable = 0;
  for (let v = 0; v < n; v += 1) {
    const t = forecast.untenable[v];
    if (t < H) {
      untenable += 1;
      lost += H - t;
    }
  }
  const exposure = n && H > 0 ? lost / (n * H) : 0;
  const walk = walkTree(graph, exits || [], { speed, blocked: graph.blocked }).time;
  const map = doseDeadlineMap(graph, { exits, forecast, limit, speed, blocked: graph.blocked, standFrom: 0 });
  let places = 0, trapped = 0, sum = 0;
  for (let v = 0; v < n; v += 1) {
    if (!(walk[v] < Infinity)) continue;
    places += 1;
    const d = map.deadline[v];
    if (d === -Infinity) trapped += 1;
    else sum += Math.min(H, Math.max(0, d));
  }
  if (!places) return { score: NaN, places, trapped, untenable, exposure, margin: null, share: null, status: "cannot tell", censored: true, error: "no place reaches an exit on the graph" };
  const beyond = beyondForecast(graph, { exits, forecast, limit, speed, blocked: graph.blocked, standFrom: 0, step: map.step, deadline: map.deadline });
  const check = performanceCheck(graph, map.deadline, { levels, exits, horizon: H, step: map.step, beyond, speed, detection, alarm, pre1, pre99 });
  let margin = Infinity, judged = 0, started = 0;
  for (const s of check.storeys) {
    if (!s.judged) continue;
    margin = Math.min(margin, s.worstMargin);
    judged += s.judged;
    started += s.share * s.judged;
  }
  // Beside a storey the forecast is too short to tell, another's margin is not the worst.
  if (check.status === "cannot tell" && check.storeys.some((s) => s.open)) margin = Infinity;
  return {
    score: sum / places,
    places,
    trapped,
    untenable,
    exposure,
    margin: margin === Infinity ? null : Math.max(NO_ESCAPE, margin),
    share: judged ? started / judged : null,
    status: check.status,
    censored: untenable === 0,
  };
}
