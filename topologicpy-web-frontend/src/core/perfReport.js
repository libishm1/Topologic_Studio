/**
 * Several fire scenarios in one report, for the performance-based check
 * (performanceCheck.js; the user's request of 2026-11-07 and
 * wiki/research/rset-components-2026-11-07.md 7.2).
 *
 * Each fire planned and checked adds an entry: its base case under the
 * criterion chosen and, when the plan has them, two sensitivity cases under
 * the sensitivity criterion (ASET / RSET at least 1.2, Singapore SFEG 2025
 * Table 10.4):
 * - the exit nearest the fire blocked (SFEG 2025 sensitivity test 5; PD
 *   7974-6 discounts the largest exit), from the plan's second deadline map;
 * - the first detector failing (SFEG 2025 test 6): detection when the smoke
 *   reaches the last of the ceiling detectors round the fire.
 * The report passes only if every case of every fire passes (PreMovement.lean,
 * report_pass_iff, on the worst margins).
 */

/** The worst of a list of statuses: fail, then cannot tell, then pass. */
export function worstStatus(list) {
  return list.includes("fail") ? "fail" : list.includes("cannot tell") ? "cannot tell" : list.length ? "pass" : "cannot tell";
}

/**
 * Detection as the performance check takes it, so the extinguisher attempt
 * can take the same: the plan's smoke detection (a Flamescapes run's
 * ceiling detectors, or head height for a run kept from before them) when
 * `fromRun` and the plan has one, else `typed`. `from` says which: "ceiling"
 * or "run" from the run, else "set", "not in the run" (the smoke never
 * reached a detector), "no run" (a plan of another fire model) or "no plan".
 * @returns {{seconds: number, from: string}}
 */
export function planDetection(plan, { fromRun, typed }) {
  if (!fromRun) return { seconds: typed, from: "set" };
  if (!plan) return { seconds: typed, from: "no plan" };
  if (Number.isFinite(plan.detection)) return { seconds: plan.detection, from: plan.detectionAt === "ceiling" ? "ceiling" : "run" };
  return { seconds: typed, from: /^flamescapes/.test(plan.model ?? "") ? "not in the run" : "no run" };
}

/**
 * A case checked without the doors that may lead out or may not, and again with
 * them as exits, as the code check judges them (exitEvidence.js): a storey that
 * fails only without them cannot be told, and says why.
 */
function unsettled(first, more, why) {
  const eased = (a, b) => (a === "fail" && b && b !== "fail" ? "cannot tell" : a);
  const storeys = first.storeys.map((s) => {
    const other = more.storeys.find((o) => o.index === s.index);
    const status = eased(s.status, other?.status);
    const measured = s.measured && { ...s.measured, status: eased(s.measured.status, other?.measured?.status) };
    return { ...s, status, measured, text: status === s.status ? s.text : `${s.text}; cannot tell: ${why}` };
  });
  const measured = first.measured && { ...first.measured, status: worstStatus(storeys.map((s) => s.measured.status)) };
  return { ...first, status: worstStatus(storeys.map((s) => s.status)), storeys, measured };
}

/**
 * The cases one plan gives.
 * @param {Function} check   performanceCheck
 * @param {object} graph
 * @param {object} plan      the forecast worker's result: deadlines, deadlinesBlocked, exitsLeft, blockedExit, detectionSlowest
 * @param {object} opts      performanceCheck's options for the base case (exits, detection, ...), and
 *                           criterion, sensitivity (rsetPresets.js RSET_CRITERIA entries), fromCeiling,
 *                           blockedAsked (the user asked for the case with an exit blocked), pickedOnly
 *                           (the plan leads to one exit picked of several), unsure (the doors that may lead
 *                           out or may not: {nodes, why}, or null; the plan then holds deadlinesMaybe)
 */
export function planCases(check, graph, plan, { criterion, sensitivity, fromCeiling = false, blockedAsked = false, pickedOnly = false, unsure = null, ...common }) {
  const judge = (deadlines, maybe, { beyondMaybe = null, ...opts }) => {
    // Each map with its own bound: that of the sure exits says nothing of a walk to the others.
    const first = check(graph, deadlines, opts);
    return first.status === "fail" && maybe && unsure ? unsettled(first, check(graph, maybe, { ...opts, beyond: beyondMaybe, exits: [...opts.exits, ...unsure.nodes] }), unsure.why) : first;
  };
  const cases = [
    {
      id: "base",
      label: "Base case",
      criterion: criterion.label,
      detection: common.detection,
      result: judge(plan.deadlines, plan.deadlinesMaybe, { ...common, beyond: plan.beyond, beyondMaybe: plan.beyondMaybe, factor: criterion.factor, margin: criterion.margin }),
    },
  ];
  if (plan.deadlinesBlocked && plan.exitsLeft?.length) {
    cases.push({
      id: "exit-blocked",
      label: "The exit nearest the fire blocked (SFEG 2025 test 5)",
      criterion: sensitivity.label,
      detection: common.detection,
      result: judge(plan.deadlinesBlocked, plan.deadlinesBlockedMaybe, { ...common, beyond: plan.beyondBlocked, beyondMaybe: plan.beyondBlockedMaybe, exits: plan.exitsLeft, exitsBefore: common.exits, factor: sensitivity.factor, margin: sensitivity.margin }),
    });
  } else if (blockedAsked && (plan.noOtherExit || common.exits?.length === 1)) {
    // The case has nothing to work out, and is not one to leave out: nobody has another way.
    cases.push({
      id: "exit-blocked",
      label: "The exit nearest the fire blocked (SFEG 2025 test 5)",
      criterion: sensitivity.label,
      detection: common.detection,
      result: null,
      status: pickedOnly || unsure ? "cannot tell" : "fail",
      note: pickedOnly
        ? "the plan leads to the exit you picked only: plan with every exit out of the building to judge this case"
        : unsure
          ? `one exit is sure, and with it blocked the only way out would be a door the model does not settle: ${unsure.why}`
          : "the building has one exit: with it blocked nobody has a way out",
    });
  }
  if (fromCeiling) {
    const slowest = plan.detectionSlowest;
    const label = "The first detector fails: the ceiling detector the smoke reaches last (SFEG 2025 test 6)";
    if (Number.isFinite(slowest)) {
      cases.push({
        id: "detector",
        label,
        criterion: sensitivity.label,
        detection: slowest,
        result: judge(plan.deadlines, plan.deadlinesMaybe, { ...common, beyond: plan.beyond, beyondMaybe: plan.beyondMaybe, detection: slowest, factor: sensitivity.factor, margin: sensitivity.margin }),
      });
    } else {
      cases.push({ id: "detector", label, criterion: sensitivity.label, detection: null, result: null, note: "not every ceiling detector responded within the run: plan a longer one" });
    }
  }
  return cases;
}

/** A case's status: its result's, else its own, or cannot tell when it has neither. */
export const caseStatus = (c) => c.result?.status ?? c.status ?? "cannot tell";

/** The report's verdict over every case of every fire. */
export function reportStatus(entries) {
  return worstStatus(entries.flatMap((e) => e.cases.map(caseStatus)));
}

/** One case in figures: the worst over its storeys. */
export function caseFigures(c) {
  const storeys = c.result?.storeys ?? [];
  const min = (key) => storeys.reduce((m, s) => Math.min(m, s[key]), Infinity);
  // Beside a storey the forecast is too short to tell, another's margin is not the worst.
  const worst = (key) => (c.result?.status === "cannot tell" && storeys.some((s) => s.open) ? Infinity : min(key));
  const max = (key) => storeys.reduce((m, s) => Math.max(m, s[key] ?? 0), 0);
  return {
    worstMargin: storeys.length ? worst("worstMargin") : null,
    worstRatio: storeys.length ? worst("worstRatio") : null,
    share: storeys.length ? min("share") : null,
    worstWait: c.result?.queues ? max("worstWait") : null,
    measured: c.result?.measured?.status ?? null,
  };
}

const escape = (text) => String(text).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
const seconds = (x) => (x === null || x === undefined ? "" : x === -Infinity ? "no safe time" : Number.isFinite(x) ? `${Math.round(x)} s` : "");
const ratio = (x) => (Number.isFinite(x) ? x.toFixed(2) : "");
const percent = (x) => (Number.isFinite(x) ? `${(100 * x).toFixed(1)} %` : "");
const VERDICT = { pass: "Pass", fail: "Fail", "cannot tell": "Cannot tell" };

/**
 * A check's inputs with their sources, as the report lists them: worked out
 * when the check is made and kept with its entry, so that the page describes
 * what was checked and not the settings as they read at the download.
 * @param {object} settings  the page's settings at the check
 * @param {object} presets   core/rsetPresets.js
 * @param {object} plan      what the plan was made with (walkSpeed, doseLimit, doseForm), and the
 *                           check's door flow (doorFlow, persons/(s m)) and default door width (doorWidth, m), and
 *                           the exits it leads to: {picked (one picked by hand), of (exits out of the building), source,
 *                           unsure (doors left out because they may lead out or may not, in words, or null)}
 */
export function checkInputs(settings, presets, { walkSpeed, doseLimit, doseForm, doorFlow, doorWidth, exits = null }) {
  const preset = presets.presetOf(settings.perfOccupancy);
  const criterion = presets.criterionOf(settings.perfCriterion);
  const sensitivity = presets.criterionOf("sensitivity");
  const measured = presets.measuredOf(settings.perfMeasured);
  const detection = settings.perfDetectionFromRun
    ? "From a PlumeGraph run: virtual smoke detectors under the ceiling, 7.0 m from the fire or as far as its room allows, at an optical density of 0.097 per metre (at head height where the run has none: no ceiling over the fire on its grid, or an FDS replay); with other fire models the time set, " + `${settings.perfDetection} s after ignition`
    : `${settings.perfDetection} s after ignition, as set`;
  return [
    ["Occupants", preset.label, preset.source],
    ["Occupant load", `${settings.perfOccupantArea} m² of walkable floor per occupant`, preset.load],
    ...(exits
      ? [["Exits", `${exits.picked ? `The exit picked${exits.of > 1 ? `, of ${exits.of} out of the building` : ""}` : `${exits.of} exit${exits.of === 1 ? "" : "s"} out of the building`}${exits.unsure ? `. Not counted: ${exits.unsure}` : ""}`, exits.source]]
      : []),
    ["Detection", detection, "NZ C/VM2 2nd edition (2025) Table 3.2.2.2"],
    ["Alarm", `${settings.perfAlarm} s after detection`, "C/VM2 3.3.1.1 and ABCB FSVM 1.1.3 (30 s); SFEG 2025 4.2 (120 s for a staged alarm)"],
    ["Pre-movement, design", `${settings.perfPre1} s and ${settings.perfPre99} s at the 1st and 99th percentiles, a log-normal through both`, preset.source],
    ["Pre-movement, measured (beside)", measured ? `${measured.label}: a Weibull of scale ${measured.scale} s and shape ${measured.shape}` : "none", measured?.source || ""],
    ["Never respond", `${settings.perfNoResponse} %`, presets.NO_RESPONSE_SOURCE],
    [
      "Queues at doors",
      settings.perfQueues
        ? `On: ${doorFlow.toFixed(2)} persons a second per metre of effective width (the clear width less 0.15 m a side); doors with no width in the IFC at ${doorWidth} m; everyone walks to the nearest exit with no fire`
        : "Off",
      "C/VM2 3.5.3, after the SFPE hydraulic model",
    ],
    ["Criterion", criterion.label, criterion.source],
    ["Sensitivity cases", sensitivity.label, sensitivity.source],
    ["Tenability", `ISO 13571 fractional effective dose up to ${doseLimit}${doseForm === "purser" ? " (with a PlumeGraph fire, the asphyxiant dose in the form FDS uses, after Purser)" : ""}; walking at ${walkSpeed} m/s`, "The forecast's settings (Simulate step)"],
  ];
}

/** The entries' inputs, one group for each set that differs: [{inputs, fires: [1-based numbers]}]; `meta.inputs` for entries that keep none. */
export function inputGroups(entries, fallback = []) {
  const groups = new Map();
  entries.forEach((e, i) => {
    const inputs = e.inputs ?? fallback;
    const key = JSON.stringify(inputs);
    if (!groups.has(key)) groups.set(key, { inputs, fires: [] });
    groups.get(key).fires.push(i + 1);
  });
  return [...groups.values()];
}

/**
 * The report as a standalone HTML page.
 * @param {Array} entries  {label, model, detectionFrom, cases, coverage (what the fire run left out, in words, or null),
 *                         inputs (checkInputs, as they were for this fire)}
 * @param {object} meta    title, model (file name), date (text), limits: [text]; inputs for entries that keep none
 */
export function reportHtml(entries, meta) {
  const verdict = reportStatus(entries);
  const groups = inputGroups(entries, meta.inputs);
  const number = (i) => (groups.length > 1 ? `${i + 1}. ` : "");
  const rows = entries
    .flatMap((e, i) =>
      e.cases.map((c, k) => {
        const f = caseFigures(c);
        return `<tr><td>${k === 0 ? `${number(i)}${escape(e.label)}` : ""}</td><td>${escape(c.label)}<br><small>${escape(c.criterion)}</small></td><td>${seconds(c.detection)}</td><td class="${caseStatus(c).replace(" ", "-")}">${VERDICT[caseStatus(c)]}${c.note ? `<br><small>${escape(c.note)}</small>` : ""}</td><td>${seconds(f.worstMargin)}</td><td>${ratio(f.worstRatio)}</td><td>${percent(f.share)}</td><td>${f.worstWait === null ? "" : seconds(f.worstWait)}</td><td>${f.measured ? VERDICT[f.measured] : ""}</td></tr>`;
      }),
    )
    .join("\n");
  const details = entries
    .map((e) => {
      const parts = e.cases
        .filter((c) => c.result)
        .map((c) => {
          const items = c.result.storeys
            .map((s) => {
              const m = s.measured ? ` Measured spread: ${VERDICT[s.measured.status]}, ${percent(s.measured.share)} start in time.` : "";
              const q = s.worstWait !== null ? ` Queues: ${Math.round(s.occupants)} occupants; the last to start waits up to ${seconds(s.worstWait)} at doors.` : "";
              return `<li><strong>${escape(s.name)}</strong>: ${VERDICT[s.status]}. ${escape(s.text)}.${escape(m)}${escape(q)}</li>`;
            })
            .join("");
          return `<h4>${escape(c.label)}</h4><p>Occupants must be able to set off up to ${seconds(c.result.start)} after ignition (detection at ${seconds(c.detection)}, the alarm at ${seconds(c.result.cue)}). ${escape(c.criterion)}.</p><ul>${items}</ul>`;
        })
        .join("");
      const unsolved = e.cases.filter((c) => !c.result && c.note).map((c) => `<h4>${escape(c.label)}</h4><p>${VERDICT[caseStatus(c)]}: ${escape(c.note)}.</p>`).join("");
      const covered = e.coverage ? `<p>${escape(e.coverage)}.</p>` : "";
      return `<section><h3>${escape(e.label)}</h3><p>${escape(e.model)}; detection ${escape(e.detectionFrom)}.</p>${covered}${parts}${unsolved}</section>`;
    })
    .join("\n");
  const inputs = groups
    .map((g) => {
      const rows = g.inputs.map(([name, value, source]) => `<tr><th>${escape(name)}</th><td>${escape(value)}</td><td><small>${escape(source || "")}</small></td></tr>`).join("\n");
      // Fires checked under different settings: a table for each, by the fires' numbers.
      const whose = groups.length > 1 ? `<h3>Fire${g.fires.length === 1 ? "" : "s"} ${g.fires.join(", ")}</h3>\n` : "";
      return `${whose}<table><tbody>\n${rows}\n</tbody></table>`;
    })
    .join("\n");
  const mixed = groups.length > 1 ? `<p>These fires were checked with ${groups.length} different sets of inputs, listed below: the verdict covers each fire under its own.</p>` : "";
  const limits = meta.limits.map((t) => `<li>${escape(t)}</li>`).join("");
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escape(meta.title)}</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1b1f24;background:#fff}
table{border-collapse:collapse;width:100%;margin:1rem 0}th,td{border:1px solid #ccd3db;padding:.35rem .5rem;text-align:left;vertical-align:top}
th{background:#f2f4f7}small{color:#55606e}.fail{color:#a1260d;font-weight:600}.cannot-tell{color:#7a5a00;font-weight:600}.pass{color:#1c6b33;font-weight:600}
h1{font-size:1.5rem}h2{font-size:1.2rem;margin-top:2rem}h3{font-size:1.05rem}h4{font-size:.95rem;margin-bottom:.2rem}
</style></head><body>
<h1>${escape(meta.title)}</h1>
<p>${escape(meta.model)}. ${escape(meta.date)}. Verdict over ${entries.length} fire${entries.length === 1 ? "" : "s"}: <span class="${verdict.replace(" ", "-")}">${VERDICT[verdict]}</span>.</p>
<p>Performance-based egress check (ASET against RSET) from Topologic Studio's fire forecast: evidence for an alternative method under SBC 801-CR-2018 104.9, beside the prescriptive code check, not a replacement for it.</p>
${mixed}
<h2>Scenarios</h2>
<table><thead><tr><th>Fire</th><th>Case and criterion</th><th>Detection</th><th>Verdict</th><th>Worst margin</th><th>Least ASET / RSET</th><th>Start in time (least storey)</th><th>Longest queue</th><th>Measured spread</th></tr></thead>
<tbody>
${rows}
</tbody></table>
<h2>Inputs and sources</h2>
${inputs}
<h2>Each fire, storey by storey</h2>
${details}
<h2>What the check does not show</h2>
<ul>${limits}</ul>
</body></html>
`;
}
