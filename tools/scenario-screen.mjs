/**
 * Screening fire scenarios with successive halving and Hyperband
 * (src/core/scenarioScreen.js), and the pilot that says whether to trust it.
 *
 * A scenario is a fire origin (the middle of each room) with a door state;
 * a seed is one layout of the contents. A rung is a fidelity:
 *
 *   zone            the two-zone room model (src/core/zone.js), milliseconds;
 *                   it knows neither doors nor seeds
 *   30000@60        Flamescapes on a grid of at most 30,000 cells for 60 s
 *   300000@180      ... of at most 300,000 cells for 180 s
 *
 * A run's score is scenarioScore: the time left to set off, in seconds,
 * averaged over the places that reach an exit (lower is worse).
 *
 *   --mode pilot      (default) every sampled scenario at EVERY rung and
 *                     seed. Then, for each rung against the last: Spearman's
 *                     rank correlation, whether a cut there keeps the worst
 *                     --k scenarios of the last rung, the spread between
 *                     seeds, and the time a run takes. Then successive
 *                     halving and Hyperband are replayed on the table with
 *                     the measured times as costs: what each would have
 *                     found, missed and cost. This is the evidence for or
 *                     against the ladder.
 *   --mode halving    successive halving on the whole pool (or --scenarios)
 *   --mode hyperband  Hyperband on it
 *
 *   node tools/scenario-screen.mjs [model.ifc] [--mode pilot] [--backend gpu|cpu]
 *        [--scenarios 30] [--seeds 3] [--rungs zone,30000@60,30000@180,90000@180,300000@180]
 *        [--doors open,closed] [--class A] [--detection 60] [--preset office]
 *        [--eta 3] [--band auto] [--k 3] [--pool-seed 1] [--protect id,id]
 *        [--out file.json] [--fresh] [--chrome path] [--headed] [--swiftshader]
 *
 * Backends: gpu runs the Flamescapes rungs in Chrome on the WebGPU adapter
 * (as tools/flamescapes-gpu-check.mjs; --swiftshader for the software
 * adapter, which checks the path and times nothing); cpu runs them in Node
 * on one core, about ten times slower at 30,000 cells and not practical
 * much above. The zone rung always runs in Node.
 *
 * Every run is written to <out>.runs.json as it finishes and read back on
 * the next start with the same model and options, so a stopped pilot goes on
 * where it was; --fresh starts again. Without a model, the Duplex example.
 */
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { extract } from "./ifc-extract.mjs";
import { encode, runArm, setup } from "./scenario-run.mjs";
import { cutSurvival, hyperband, sampleArms, spearman, successiveHalving } from "../topologicpy-web-frontend/src/core/scenarioScreen.js";
import { presetOf } from "../topologicpy-web-frontend/src/core/rsetPresets.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..");
const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
};
const MODE = flag("--mode", "pilot");
const BACKEND = flag("--backend", "gpu");
const SEEDS = Math.max(1, Number(flag("--seeds", 3)));
const ETA = Number(flag("--eta", 3));
const K = Number(flag("--k", 3));
const BAND = flag("--band", "auto") === "auto" ? "auto" : Number(flag("--band", 0));
const POOL_SEED = Number(flag("--pool-seed", 1));
const DOORS = flag("--doors", "open,closed").split(",");
const FIRE_CLASS = flag("--class", "A");
const DETECTION = Number(flag("--detection", 60));
const preset = presetOf(flag("--preset", "office"));
const PROTECT = new Set(flag("--protect", "").split(",").filter(Boolean));
const file = args.find((a) => a.toLowerCase().endsWith(".ifc")) || path.join(ROOT, "topologicpy-web-frontend/public/examples/duplex-apartment.ifc");
if (!["pilot", "halving", "hyperband"].includes(MODE)) throw new Error(`--mode ${MODE}: pilot, halving or hyperband`);
if (!["gpu", "cpu"].includes(BACKEND)) throw new Error(`--backend ${BACKEND}: gpu or cpu`);

/** "zone" or "<cells>@<seconds>"; the zone rung takes the longest horizon of the others. */
function parseRungs(text) {
  const parts = text.split(",").map((s) => s.trim()).filter(Boolean);
  const horizons = parts.filter((p) => p !== "zone").map((p) => Number(p.split("@")[1]));
  return parts.map((p) => {
    if (p === "zone") return { id: "zone", model: "zone", horizon: Math.max(60, ...horizons), seeds: 1 };
    const [cells, horizon] = p.split("@").map(Number);
    if (!(cells > 0) || !(horizon > 0)) throw new Error(`--rungs: "${p}" is neither "zone" nor "<cells>@<seconds>"`);
    return { id: `fs${Math.round(cells / 1000)}k-${horizon}s`, model: "flamescapes", cells, horizon, seeds: SEEDS };
  });
}
const rungs = parseRungs(flag("--rungs", "zone,30000@60,30000@180,90000@180,300000@180"));

// ---- the model, the graph and the pool
const name = path.basename(file);
console.log(`${name}: reading`);
const geo = await extract(file, { withDoorFlags: true });
const setupOptions = { doors: DOORS, fireClass: FIRE_CLASS, score: { detection: DETECTION, alarm: preset.values.perfAlarm, pre1: preset.values.perfPre1, pre99: preset.values.perfPre99 } };
const ctx = setup(geo, setupOptions);
if (!ctx.exits.length) throw new Error("The graph has no exits; a margin cannot be scored.");
if (!ctx.arms.length) throw new Error("The model gives no fire origins.");
if (!ctx.roomGraph && rungs.some((r) => r.model === "zone")) {
  console.log("  no rooms: the zone rung is left out");
  rungs.splice(0, rungs.length, ...rungs.filter((r) => r.model !== "zone"));
}
const wanted = Number(flag("--scenarios", MODE === "pilot" ? 30 : ctx.arms.length));
const arms = sampleArms(ctx.arms, wanted, POOL_SEED).map((a) => ({ ...a, protected: PROTECT.has(a.id) }));
console.log(`  ${ctx.graph.nodes.length / 3} nodes, ${ctx.exits.length} exits, ${ctx.roomGraph?.rooms.length ?? 0} rooms, ${ctx.leaves.length} door leaves; pool ${ctx.arms.length} scenarios, ${arms.length} taken`);
console.log(`  rungs ${rungs.map((r) => r.id).join(", ")}; ${SEEDS} seed${SEEDS > 1 ? "s" : ""}; backend ${BACKEND}; detection ${DETECTION} s, ${preset.label}`);

// ---- kept runs
const out = flag("--out", path.join(ROOT, `benchmark/results/${new Date().toISOString().slice(0, 10)}-screen-${MODE}.json`));
const runsFile = `${out}.runs.json`;
const signature = JSON.stringify({ name, backend: BACKEND, doors: DOORS, fireClass: FIRE_CLASS, score: setupOptions.score });
const cache = new Map();
if (!args.includes("--fresh") && existsSync(runsFile)) {
  try {
    const kept = JSON.parse(await readFile(runsFile, "utf8"));
    if (kept.signature === signature) for (const [k, v] of kept.runs) cache.set(k, v);
    if (cache.size) console.log(`  ${cache.size} runs read back from ${path.relative(process.cwd(), runsFile)}`);
  } catch {
    // An unreadable file: start again.
  }
}
await mkdir(path.dirname(out), { recursive: true });
// JSON has no Infinity or NaN; null stands for a failed run's score.
const plain = (key, v) => (typeof v === "number" && !Number.isFinite(v) ? null : v);
const restore = (entry) => (entry.score === null ? { ...entry, score: -Infinity } : entry);
for (const [k, v] of cache) cache.set(k, restore(v));
const saveRuns = () => writeFile(runsFile, JSON.stringify({ signature, runs: [...cache] }, plain));

// ---- the GPU backend: Chrome, on a server of this repository's sources
let browser = null, server = null, page = null, adapter = null;
if (BACKEND === "gpu" && rungs.some((r) => r.model === "flamescapes")) {
  const require = createRequire(import.meta.url);
  let chromium = null;
  for (const pkg of ["playwright-core", "playwright"]) {
    try {
      ({ chromium } = require(pkg));
      break;
    } catch {
      // The next one.
    }
  }
  if (!chromium) throw new Error("The gpu backend needs playwright-core (or playwright); --backend cpu runs without.");
  const TYPES = { ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".html": "text/html" };
  const payload = encode({ geo, options: setupOptions });
  server = http.createServer(async (req, res) => {
    const url = new URL(req.url, "http://x");
    if (url.pathname === "/") return res.writeHead(200, { "content-type": "text/html" }).end("<!doctype html><meta charset=utf-8><title>Scenario screen</title>");
    if (url.pathname === "/__model") return res.writeHead(200, { "content-type": "application/json" }).end(payload);
    const target = path.resolve(ROOT, "." + decodeURIComponent(url.pathname));
    const allowed = [path.join(ROOT, "tools") + path.sep, path.join(ROOT, "topologicpy-web-frontend", "src") + path.sep];
    if (!allowed.some((dir) => target.startsWith(dir))) return res.writeHead(403).end();
    try {
      res.writeHead(200, { "content-type": TYPES[path.extname(target)] || "application/octet-stream", "cache-control": "no-store" }).end(await readFile(target));
    } catch {
      res.writeHead(404).end();
    }
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;
  const chrome = flag("--chrome", process.platform === "win32" ? "C:/Program Files/Google/Chrome/Application/chrome.exe" : null);
  const launchArgs = args.includes("--swiftshader") ? ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"] : [];
  browser = await chromium.launch({ ...(chrome ? { executablePath: chrome } : {}), headless: !args.includes("--headed"), args: launchArgs });
  page = await browser.newPage();
  page.on("pageerror", (error) => console.log(`  [pageerror] ${error.message}`));
  page.on("console", (msg) => { if (msg.type() === "error") console.log(`  [page error] ${msg.text()}`); });
  await page.goto(`${origin}/`);
  adapter = await page.evaluate(async () => {
    const M = await import("/tools/scenario-run.mjs");
    const G = await import("/topologicpy-web-frontend/src/core/flamescapesGpu.js");
    const got = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
    if (!got) return { error: "This Chrome offers no WebGPU adapter." };
    const gpu = await G.createGpuRunner(got);
    if (!gpu) return { error: "The GPU solver did not start on this adapter (a missing limit, or its kernels did not compile)." };
    const { geo: g, options } = M.decode(await (await fetch("/__model")).text());
    const c = M.setup(g, options);
    globalThis.__screen = { run: (arm, rung, seed) => M.runArm(c, arm, rung, seed, gpu) };
    const info = got.info || {};
    return { name: [info.vendor, info.architecture, info.description].filter(Boolean).join(" ") || "WebGPU device", fallback: Boolean(got.isFallbackAdapter || info.isFallbackAdapter), arms: c.arms.length, nodes: c.graph.nodes.length / 3 };
  });
  if (adapter.error) {
    await browser.close();
    server.close();
    throw new Error(`${adapter.error} Use --backend cpu, or --swiftshader to check the path.`);
  }
  if (adapter.arms !== ctx.arms.length || adapter.nodes !== ctx.graph.nodes.length / 3) throw new Error("The page built a different graph from Node; the runs would not be the same scenarios.");
  console.log(`  adapter: ${adapter.name}${adapter.fallback ? " (a software adapter: its times mean nothing)" : ""}`);
}

const slim = (arm) => ({ id: arm.id, node: arm.node, fire: arm.fire, doors: arm.doors });
let done = 0;
const startedAt = Date.now();
async function run(arm, rung, seed) {
  if (rung.model === "zone" || !page) return runArm(ctx, arm, rung, seed, null);
  return page.evaluate(({ a, r, s }) => globalThis.__screen.run(a, r, s), { a: slim(arm), r: rung, s: seed });
}
const onRun = async (r) => {
  done += 1;
  if (r.rung.model !== "zone" || done % 50 === 0) {
    const what = r.failed ? `failed: ${r.failed}` : `score ${r.score.toFixed(1)} s${r.censored ? " (nothing untenable in the run)" : ""}, ${r.untenable} nodes untenable, ${r.trapped} places with no safe departure`;
    console.log(`  ${String(done).padStart(4)}  ${r.rung.id.padEnd(12)} ${r.arm.id.padEnd(16)} seed ${r.seed}  ${what}${r.ms ? `  ${(r.ms / 1000).toFixed(1)} s` : ""}`);
  }
  if (r.rung.model !== "zone") await saveRuns();
};

// ---- helpers for the report
const median = (list) => {
  const v = list.filter(Number.isFinite).sort((a, b) => a - b);
  return v.length ? (v.length % 2 ? v[v.length >> 1] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2) : NaN;
};
const f = (x, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : x === -Infinity ? "failed" : "-");
/** The median time of a rung's runs (ms), from the kept runs. */
const rungMs = (rung) => median([...cache].filter(([k]) => k.split("|")[1] === rung.id).map(([, v]) => v.ms));
const report = {
  date: new Date().toISOString(),
  machine: { cpu: os.cpus()[0]?.model, cores: os.cpus().length, node: process.version, platform: process.platform },
  adapter,
  model: name,
  mode: MODE,
  options: { backend: BACKEND, seeds: SEEDS, eta: ETA, band: BAND, k: K, doors: DOORS, fireClass: FIRE_CLASS, detection: DETECTION, preset: preset.id, poolSeed: POOL_SEED, rungs },
  pool: ctx.arms.length,
  arms: arms.map((a) => ({ id: a.id, node: a.node, fire: a.fire, doors: a.doors, stratum: a.stratum, protected: a.protected })),
};

try {
  if (MODE === "pilot") {
    // Every arm at every rung: halving that cuts nothing.
    const table = await successiveHalving(arms.map((a) => ({ ...a, protected: false })), rungs, run, { keep: rungs.map(() => arms.length), cache, onRun });
    await saveRuns();
    const scoreOf = (r) => new Map(table.rungs[r].evaluated.map((e) => [e.id, e]));
    const top = scoreOf(rungs.length - 1);
    const ids = arms.map((a) => a.id);
    const topScores = ids.map((id) => top.get(id).score);
    const keepN = Math.max(1, Math.ceil(arms.length / ETA));
    report.rungs = rungs.map((rung, r) => {
      const at = scoreOf(r);
      const scores = ids.map((id) => at.get(id).score);
      const spreads = ids.map((id) => at.get(id).scores.filter(Number.isFinite)).filter((s) => s.length > 1).map((s) => Math.max(...s) - Math.min(...s));
      const band = BAND === "auto" ? median(spreads) || 0 : BAND;
      const cut = cutSurvival(scores, topScores, { keep: keepN, k: K, band });
      const details = ids.flatMap((id) => at.get(id).details);
      return {
        id: rung.id,
        msPerRun: median(details.map((d) => d.ms)),
        failed: details.filter((d) => d.failed).length,
        censored: details.filter((d) => d.censored).length,
        runs: details.length,
        distinct: new Set(scores).size,
        spearman: spearman(scores, topScores),
        seedSpread: median(spreads),
        scoreRange: [Math.min(...scores.filter(Number.isFinite)), Math.max(...scores.filter(Number.isFinite))],
        cut: { keep: keepN, band, passed: cut.passed, worstKept: cut.kept, worstOf: cut.of, lost: cut.lost.map((i) => ids[i]) },
        cells: median(details.map((d) => d.cells)),
        cell: median(details.map((d) => d.cell)),
      };
    });
    report.table = ids.map((id) => ({ id, ...Object.fromEntries(rungs.map((rung, r) => [rung.id, scoreOf(r).get(id).scores])) }));
    report.worst = [...ids].sort((a, b) => top.get(a).score - top.get(b).score).slice(0, Math.max(K, 5)).map((id) => ({ id, score: top.get(id).score }));

    // Replays on the table: no new runs, the measured times as costs.
    const costed = rungs.map((rung) => ({ ...rung, cost: rungMs(rung) / 1000 }));
    const lookup = (arm, rung, seed) => cache.get(`${arm.id}|${rung.id}|${seed}`);
    const worstIds = new Set(topScores.map((s, i) => [s, ids[i]]).sort((a, b) => a[0] - b[0]).slice(0, K).map((x) => x[1]));
    const all = arms.length * costed.at(-1).cost * costed.at(-1).seeds;
    const sh = await successiveHalving(arms, costed, lookup, { eta: ETA, band: BAND });
    const hb = await hyperband(arms, costed, lookup, { eta: ETA, band: BAND, seed: POOL_SEED });
    const found = (ranking) => ranking.filter((e) => worstIds.has(e.id)).length;
    report.replay = {
      allAtTheLastRung: { seconds: all },
      halving: { seconds: sh.cost, runs: sh.runs, perRung: sh.rungs.map((r) => r.evaluated.length), foundOfWorst: found(sh.ranking), of: worstIds.size, eliminated: sh.eliminated },
      hyperband: { seconds: hb.cost, runs: hb.runs, brackets: hb.brackets.map((b) => ({ start: rungs[b.start].id, arms: b.drawn.length })), foundOfWorst: found(hb.ranking), of: worstIds.size, misses: hb.misses },
    };

    console.log(`\nPilot: ${arms.length} scenarios at ${rungs.length} rungs, against the last (${rungs.at(-1).id})`);
    console.log("  rung          s a run   cells (cell m)    Spearman  distinct  seed spread s  a cut keeping the worst " + keepN + " lets through   of the worst " + K + " it keeps");
    for (const r of report.rungs) {
      console.log(`  ${r.id.padEnd(12)} ${f(r.msPerRun / 1000, 2).padStart(8)}   ${Number.isFinite(r.cells) ? `${Math.round(r.cells)} (${f(r.cell, 2)})`.padEnd(16) : "-".padEnd(16)}  ${f(r.spearman, 2).padStart(7)}  ${String(r.distinct).padStart(8)}  ${f(r.seedSpread).padStart(13)}  ${String(r.cut.passed).padStart(4)} of ${arms.length}${" ".repeat(34)}${r.cut.worstKept} of ${r.cut.worstOf}${r.cut.lost.length ? `  (loses ${r.cut.lost.join(", ")})` : ""}${r.failed ? `  [${r.failed} runs failed]` : ""}`);
    }
    console.log(`\n  The worst at ${rungs.at(-1).id}: ${report.worst.map((w) => `${w.id} ${f(w.score)}`).join(", ")}`);
    const censoredTop = report.rungs.at(-1).censored;
    if (censoredTop) console.log(`  ${censoredTop} of ${report.rungs.at(-1).runs} runs at the last rung made no place untenable within the run: those fires differ only by the walk to the exits. A longer horizon would tell them apart.`);
    console.log("\n  Replayed on this table, with the measured times:");
    console.log(`    all ${arms.length} at the last rung    ${f(all / 60)} min`);
    console.log(`    successive halving          ${f(sh.cost / 60)} min, ${sh.runs} runs (${report.replay.halving.perRung.join(" > ")}), finds ${report.replay.halving.foundOfWorst} of the worst ${worstIds.size}`);
    console.log(`    Hyperband                   ${f(hb.cost / 60)} min, ${hb.runs} runs, finds ${report.replay.hyperband.foundOfWorst} of the worst ${worstIds.size}${hb.misses.length ? `; cuts that missed: ${hb.misses.map((m) => `${m.id} at ${m.rung}`).join(", ")}` : ""}`);
    if (arms.length < 20) console.log("  Fewer than 20 scenarios: these shares are anecdotes, not rates.");
  } else {
    const screen = MODE === "halving" ? successiveHalving : hyperband;
    const res = await screen(arms, rungs, run, { eta: ETA, band: BAND, cache, onRun, ...(MODE === "hyperband" ? { seed: POOL_SEED } : {}) });
    await saveRuns();
    report.result = res;
    console.log(`\n${MODE === "halving" ? "Successive halving" : "Hyperband"}: ${res.runs} new runs in ${f((Date.now() - startedAt) / 60000)} min`);
    for (const r of MODE === "halving" ? res.rungs : []) console.log(`  ${r.id.padEnd(12)} ${r.evaluated.length} scenarios${r.cutoff === null ? "" : `, cutoff ${f(r.cutoff)} s with a band of ${f(r.band)} s: ${r.kept.length} go on`}`);
    for (const b of MODE === "hyperband" ? res.brackets : []) console.log(`  bracket from ${rungs[b.start].id.padEnd(12)} ${b.drawn.length} scenarios, ${b.runs} new runs`);
    console.log(`  The worst at ${rungs.at(-1).id} (not "the worst fire": ${res.eliminated.length} scenarios were cut at cheaper rungs and never run there):`);
    for (const e of res.ranking.slice(0, 10)) console.log(`    ${e.id.padEnd(18)} ${f(e.score)} s${e.failed ? "  [a run failed]" : ""}`);
    if (res.misses?.length) console.log(`  Cuts that missed: ${res.misses.map((m) => `${m.id} cut at ${m.rung}, ${f(m.top)} s at the last rung`).join("; ")}`);
  }
} finally {
  await browser?.close();
  server?.close();
}

await writeFile(out, JSON.stringify(report, plain, 1));
console.log(`\nwritten ${path.relative(process.cwd(), out)} (runs kept in ${path.basename(runsFile)}); ${f((Date.now() - startedAt) / 60000)} min`);
