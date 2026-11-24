/**
 * Plan section 16.55's quantities from results files (lib/tenability-species.mjs).
 *
 *   node tools/calibration/tenability-species.mjs o2 <results.json>... [--json out.json]
 *       O2 split by the analyser's height, from the pairs the suite already
 *       makes: head height (1.5 to 2.0 m) and low, UL FSRI and the chairs
 *       each alone, and NIST/NRC's low analyser beside them. It reads no
 *       stored series.
 *
 *   node tools/calibration/tenability-species.mjs pairs <stored.json> <saved.json>
 *       The check 16.55 asks first of every storing run: its pairs beside
 *       the saved file of its arm and cell. Exit code 1 if they differ.
 *
 *   node tools/calibration/tenability-species.mjs reduce <stored.json> --saved <saved.json> [--json out.json]
 *       CO, the asphyxiant dose, the time to a visibility of 10 m and the
 *       model-only report at 1.8 m, from a storing run. It runs the pairs
 *       check first and reads nothing stored if the pairs differ.
 *
 * Nothing is run and no file is changed but --json's.
 */
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as R from "./lib/tenability-species.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const flag = (name, fallback = null) => {
  const i = args.indexOf(name);
  return i >= 0 ? args.splice(i, 2)[1] : fallback;
};
const jsonOut = flag("--json");
const savedFile = flag("--saved");
const [command, ...files] = args;
const read = (f) => JSON.parse(readFileSync(f, "utf8"));
const name = (f) => f.split("\\").join("/").split("/").pop();
const data = {};
const testOf = (dataset, id) => {
  if (!data[dataset]) data[dataset] = Object.fromEntries(read(path.join(HERE, "data", `${dataset}.json`)).tests.map((T) => [T.id, T]));
  return data[dataset][id] || null;
};
const f = (x, d = 2) => (x == null || !Number.isFinite(x) ? "-" : x.toFixed(d));
const stat = (s) => (s ? `${String(s.n ?? "-").padStart(4)} ${f(s.delta).padStart(6)} ${f(s.sigmaM).padStart(6)}` : "   -      -      -");
const out = { generated: new Date().toISOString(), tool: "tools/calibration/tenability-species.mjs", plan: "wiki/research/fire-calibration-plan-2026-11-11.md, section 16.55", command, files: {} };

function valueLines(label, read, below) {
  for (const [h, v] of Object.entries(read)) {
    console.log(`${label.padEnd(34)} ${String(h).padEnd(5)} ${String(below ?? "").padStart(5)} | pooled ${stat(v.every.pooled)} | 10 bins ${stat(v.every.weighted)} | series alike ${stat(v.seriesAlike)} | rule ${stat(v.rule?.pooled)} | in band ${v.seriesInBand.length}/${Object.keys(v.series).length} | ${v.strictest}`);
  }
}

if (command === "o2") {
  console.log("O2 by height (plan 16.55). Columns: reading, cell, pairs below the reading's threshold | n, delta, sigma_M pooled | with the guide's 10 bins | each series alike | with the 2026-11-12 rule | series in band | the strictest word");
  for (const file of files) {
    const report = read(file);
    const rows = R.o2Rows(report.runs, testOf);
    const here = (out.files[name(file)] = {});
    console.log(`\n## ${name(file)}`);
    const sets = [["fsri", "head"], ["fsri", "low"], ["fsri-chairs", "head"], ["fsri-chairs", "low"], ["nistnrc", "low"]];
    for (const [dataset, height] of sets) {
      if (!rows.some((r) => r.dataset === dataset && r.height === height)) continue;
      const res = R.readO2(rows, report.runs, height, [dataset]);
      here[`${dataset} ${height}`] = res;
      const z = [...new Set(rows.filter((r) => r.dataset === dataset && r.height === height).map((r) => r.z))].join(", ");
      console.log(`${dataset}, ${height} (${z} m): ${res.pairs} pairs`);
      for (const [reading, v] of Object.entries(res.readings)) valueLines(`  ${reading}`, v.read, v.below);
      console.log(`  decides: ${Object.entries(res.decides).map(([h, w]) => `${h} m ${w}`).join("; ") || "no pairs"}`);
    }
  }
} else if (command === "pairs") {
  const res = R.comparePairs(read(files[0]), read(files[1]));
  out.files[name(files[0])] = { saved: name(files[1]), ...res };
  console.log(`${name(files[0])} beside ${name(files[1])}: ${res.runs} runs, ${res.pairs} pairs, ${res.differences.length} differences: ${res.agree ? "they agree" : "THEY DIFFER"}`);
  for (const d of res.differences.slice(0, 40)) console.log(`  ${d.run}: ${d.what}${d.pair ? ` (${d.pair})` : ""}${d.stored ? ` stored ${JSON.stringify(d.stored)} saved ${JSON.stringify(d.saved)}` : ""}`);
  if (res.differences.length > 40) console.log(`  and ${res.differences.length - 40} more`);
  if (!res.agree) process.exitCode = 1;
} else if (command === "reduce") {
  if (!savedFile) throw new Error("reduce needs --saved <the saved file of the same arm and cell>: plan 16.55 asks the pairs check first");
  const report = read(files[0]);
  const check = R.comparePairs(report, read(savedFile));
  console.log(`${name(files[0])} beside ${name(savedFile)}: ${check.runs} runs, ${check.pairs} pairs, ${check.differences.length} differences`);
  if (!check.agree) {
    console.log("The pairs differ: nothing stored is read (plan 16.55). Run the pairs command for the list.");
    process.exit(1);
  }
  const runs = report.runs;
  const each = (fn) => runs.flatMap((run) => {
    const T = testOf(run.dataset, run.test);
    return T ? fn(run, T) : [];
  });
  const co = each(R.coRows), dose = each(R.doseRows), vis = each(R.visibilityRows), alone = each(R.modelOnly);
  const readCO = R.readCO(co, runs), readDose = R.readDose(dose, runs);
  const visOk = vis.filter((r) => r.status === "ok");
  const readVis = visOk.length ? R.readTimes(vis, "time", runs) : {};
  out.files[name(files[0])] = { saved: name(savedFile), pairsCheck: { runs: check.runs, pairs: check.pairs }, co: { rows: co, read: readCO }, dose: { rows: dose, read: readDose }, visibility: { rows: vis, read: readVis }, modelOnly: alone };
  console.log(`\nCO, peak volume fraction (sigma_E ${R.SIGMA_E.co}): ${readCO.devices} devices, ${readCO.zero} with a measured peak of zero or less; status ${JSON.stringify(readCO.status)}`);
  for (const [reading, v] of Object.entries(readCO.readings)) {
    valueLines(`  ${reading}, wet`, v.wet, v.below);
    valueLines(`  ${reading}, dry`, v.dry, v.below);
  }
  console.log(`  decides: ${JSON.stringify(readCO.decides)}`);
  console.log(`\nAsphyxiant dose (sigma_E ${R.SIGMA_E.dose} for the ratio, ${R.SIGMA_E.time} for the time): ${readDose.points} points, ${readDose.coZero} with a measured CO of zero throughout; status ${JSON.stringify(readDose.status)}`);
  for (const [reading, v] of Object.entries(readDose.ratio)) {
    valueLines(`  ratio, ${reading.slice(0, 14)}, wet`, v.wet, v.below);
    valueLines(`  ratio, ${reading.slice(0, 14)}, dry`, v.dry, v.below);
  }
  const timeLines = (label, read) => {
    for (const [h, v] of Object.entries(read)) {
      const e = v.every;
      console.log(`${label.padEnd(34)} ${String(h).padEnd(5)} pair ${e.counts.pair} unresolved ${e.counts.unresolved} early ${e.counts.early} miss ${e.counts.miss} neither ${e.counts.neither} | misses ${e.missShare == null ? "-" : (100 * e.missShare).toFixed(1) + " %"} | pooled ${stat(e.unweighted)} | 10 bins ${stat(e.binWeighted)} | series alike ${stat(e.seriesAlike)} | ${v.strictest}`);
    }
  };
  for (const [reading, v] of Object.entries(readDose.time)) {
    timeLines(`  time to 0.3, ${reading.slice(0, 14)}, wet`, v.wet);
    timeLines(`  time to 0.3, ${reading.slice(0, 14)}, dry`, v.dry);
  }
  console.log(`  decides: ${JSON.stringify(readDose.decides)}`);
  const visStatus = {};
  for (const r of vis) visStatus[`${r.dataset} ${r.kind}: ${r.status}`] = (visStatus[`${r.dataset} ${r.kind}: ${r.status}`] || 0) + 1;
  console.log(`\nTime to a visibility of 10 m (K ${R.K_LIMIT} per metre, obscuration ${R.OBSCURATION_LIMIT.toFixed(2)} %/m; sigma_E ${R.SIGMA_E.time}): ${JSON.stringify(visStatus)}`);
  timeLines("  time to 10 m", readVis);
  const firsts = {};
  for (const a of alone) firsts[a.first.join("+") || "none in the run"] = (firsts[a.first.join("+") || "none in the run"] || 0) + 1;
  console.log(`\nThe model alone at each tree's 1.8 m cell: ${alone.length} cells; which closure comes first: ${JSON.stringify(firsts)}`);
  const med = (k) => {
    const v = alone.map((a) => a[k]).filter((x) => x != null).sort((a, b) => a - b);
    return `${v.length} of ${alone.length}${v.length ? `, median ${v[v.length >> 1]} s` : ""}`;
  };
  for (const k of ["closes", "temperature", "visibility", "asphyxiantDose", "heatDose", "co2TwoPercent"]) console.log(`  ${k}: ${med(k)}`);
} else {
  console.error("usage: node tools/calibration/tenability-species.mjs o2 <results.json>... | pairs <stored.json> <saved.json> | reduce <stored.json> --saved <saved.json>   [--json out.json]");
  process.exit(2);
}
if (jsonOut) {
  writeFileSync(jsonOut, `${JSON.stringify(out, null, 1)}\n`);
  console.log(`\nwrote ${jsonOut}`);
}
