#!/usr/bin/env node
/**
 * The verification suite of calibration plan 16.61, "Items 2 and 7": runs the
 * ten analytical cases of tools/verification/lib/cases.mjs, prints a table
 * (case, expected, got, error, pass, fail or recorded) and writes the results.
 * Tests only: nothing in the solver is changed.
 *
 *   node tools/verification/verification-suite.mjs [--only 1,2,3] [--json out.json]
 *
 * Without --json and without --only it writes
 * benchmark/results/2026-11-25-verification-suite.json.
 */
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { CASES } from "./lib/cases.mjs";

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : fallback;
};
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const only = flag("--only", null)?.split(",").map(Number) ?? null;
const jsonOut = flag("--json", only ? null : path.join(root, "benchmark", "results", "2026-11-25-verification-suite.json"));

const solverFile = "topologicpy-web-frontend/src/core/flamescapes.js";
const solverSha256 = createHash("sha256").update(await readFile(path.join(root, solverFile))).digest("hex");

const results = [];
for (const run of CASES) {
  const id = CASES.indexOf(run) + 1;
  if (only && !only.includes(id)) continue;
  const t0 = performance.now();
  const r = run();
  r.wallSeconds = Number(((performance.now() - t0) / 1000).toFixed(1));
  results.push(r);
  console.log(`case ${r.id} (${r.wallSeconds} s): ${r.verdict}`);
}

const cell = (x) => String(x ?? "").replace(/\|/g, "/");
console.log("");
console.log("| Case | Expected | Got | Error | Verdict |");
console.log("| --- | --- | --- | --- | --- |");
for (const r of results) {
  const unit = r.unit ? ` ${r.unit}` : "";
  console.log(`| ${r.id}. ${cell(r.name)} | ${cell(r.expected)}${typeof r.expected === "number" ? unit : ""} | ${cell(r.got)}${typeof r.got === "number" ? unit : ""} | ${cell(r.error)}${typeof r.error === "number" ? unit : ""} | ${r.verdict} |`);
}
const count = (v) => results.filter((r) => r.verdict === v).length;
console.log("");
console.log(`${count("pass")} pass, ${count("fail")} fail, ${count("recorded")} recorded, of ${results.length}`);

if (jsonOut) {
  const out = {
    suite: "verification suite, calibration plan 16.61, items 2 and 7",
    generated: new Date().toISOString(),
    node: process.version,
    solver: { file: solverFile, sha256: solverSha256 },
    summary: { pass: count("pass"), fail: count("fail"), recorded: count("recorded") },
    results,
  };
  await writeFile(path.resolve(jsonOut), `${JSON.stringify(out, null, 1)}\n`);
  console.log(`wrote ${path.relative(root, path.resolve(jsonOut)).split(path.sep).join("/")}`);
}
