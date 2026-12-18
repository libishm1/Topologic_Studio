/**
 * The app's calibration table (topologicpy-web-frontend/src/core/calibrationStatus.js
 * VALIDATION) from a validation-suite report (audit 2026-12-18 A.8): each quantity's
 * strictest verdict per tested cell, the cells calibrated from one laboratory only, and
 * the pooled figures where calibrated. Prints what differs from the app's table; with
 * --json FILE also writes the generated rows. The notes stay hand-written.
 *
 *   node tools/calibration/calibration-status.mjs REPORT.json [MORE.json ...] [--json OUT.json]
 * Several reports (one per cell size) merge; a cell in none of them is left out.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL, fileURLToPath } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const { VALIDATION, TESTED_CELLS } = await import(pathToFileURL(path.join(here, "../../topologicpy-web-frontend/src/core/calibrationStatus.js")).href);

/** The suite's quantity names against the app table's ids. */
export const SUITE_TO_APP = { hglDepth: "layerDepth", hglTemperature: "layerTemperature", ceilingJet: "ceilingJet", headTemperature: "headTemperature", co2: "co2", o2: "o2", doorVelocity: "doorFlow", neutralPlane: "neutralPlane", smoke: "visibility" };

export function generate(reports) {
  const merged = {};
  for (const report of [].concat(reports)) {
    const stats = report.statsRule ?? report.stats;
    if (!stats?.byQuantity) { console.warn("skipped: a report with no byQuantity (an older format)"); continue; }
    for (const [q, byCell] of Object.entries(stats.byQuantity)) Object.assign((merged[q] ??= {}), byCell);
  }
  const rows = {};
  for (const [q, byCell] of Object.entries(merged)) {
    const id = SUITE_TO_APP[q];
    if (!id) continue;
    const row = { id, status: {}, oneLab: [], figures: {} };
    for (const cell of TESTED_CELLS) {
      const v = byCell[cell] ?? byCell[String(cell)];
      if (!v) continue;
      row.status[cell] = v.final;
      if (v.fromOneLab && v.final !== "not calibrated") row.oneLab.push(cell);
      if (v.final === "calibrated") row.figures[cell] = `bias ${v.pooled.delta.toFixed(2)}, scatter ${v.pooled.sigmaM.toFixed(2)}, in band in ${v.datasetsInBand.length} of ${v.datasets.length} series`;
    }
    rows[id] = row;
  }
  return rows;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const j = process.argv.indexOf("--json");
  const files = process.argv.slice(2).filter((a, q) => a !== "--json" && (j < 0 || q + 2 !== j + 1));
  if (!files.length) throw new Error("usage: calibration-status.mjs REPORT.json [MORE.json ...] [--json OUT.json]");
  const rows = generate(files.map((f) => JSON.parse(readFileSync(f, "utf8"))));
  let differs = 0;
  for (const entry of VALIDATION) {
    const row = rows[entry.id];
    if (!row) { console.log(`${entry.id}: not in the report`); continue; }
    for (const cell of TESTED_CELLS) {
      const was = entry.status?.[cell], now = row.status[cell];
      if (now === undefined) continue;
      if (was !== now) { differs += 1; console.log(`${entry.id} @ ${cell} m: app "${was}", suite "${now}"`); }
    }
  }
  console.log(differs ? `${differs} cells differ: update VALIDATION in calibrationStatus.js` : "the app's table matches the report");
  if (j > 0) writeFileSync(process.argv[j + 1], JSON.stringify(rows, null, 2));
}
