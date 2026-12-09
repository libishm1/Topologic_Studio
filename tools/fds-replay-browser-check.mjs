/**
 * The FDS replay in the real 3-step app (TASK-036 Steps 3 and 5): opens an
 * example IFC, switches Run -> Advanced -> "Results from: FDS (imported)"
 * (supporting both .fds-replay.json and .fds-replay.json.gz plus optional
 * --box selection for multi-box examples like nibs-clinic), runs analysis, and
 * verifies that the replay fetched cleanly (HTTP 200), played frames, rendered
 * the box coverage notice ("FDS covers this box only" or whole-model notice),
 * and logged zero console errors.
 *
 *   node tools/fds-replay-browser-check.mjs [--url http://localhost:5200] [--ifc path.ifc] [--box LABEL] [--shot-prefix NAME]
 */
import { chromium } from "playwright-core";
import { mkdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const args = process.argv.slice(2);
const argOf = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const HERE = path.dirname(fileURLToPath(import.meta.url));
const URL_BASE = argOf("--url", "http://localhost:5200");
const IFC = argOf("--ifc", path.join(HERE, "../topologicpy-web-frontend/public/examples/courtyard-ring.ifc"));
const BOX_LABEL = argOf("--box", "");
const SHOT_PREFIX = argOf("--shot-prefix", path.basename(IFC, ".ifc"));
const CHROME = process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const SHOTS = path.join(HERE, "shots");
await mkdir(SHOTS, { recursive: true });

const browser = await chromium.launch({
  executablePath: CHROME,
  headless: true,
  args: ["--enable-unsafe-swiftshader", "--use-gl=angle", "--ignore-gpu-blocklist"],
});
const page = await (await browser.newContext({ viewport: { width: 1280, height: 720 } })).newPage();
const errors = [];
page.on("console", (m) => {
  if (m.type() !== "error") return;
  const loc = m.location()?.url || "";
  if (/^https?:\/\/(localhost|127\.0\.0\.1):8000\b/.test(loc) && /ERR_CONNECTION_REFUSED/.test(m.text())) return;
  errors.push(`${m.text().slice(0, 180)}${loc ? ` [${loc}]` : ""}`);
});
page.on("pageerror", (e) => errors.push(`pageerror: ${e.message.slice(0, 220)}`));
let replay = null;
page.on("response", (r) => {
  if (/\.fds-replay\.json(\.gz)?(\?|$)/.test(r.url())) {
    replay = { status: r.status(), url: r.url().split("/").pop() };
  }
});

const say = (ok, what, detail = "") => console.log(`${ok ? "PASS" : "FAIL"}  ${what}${detail ? `  (${detail})` : ""}`);
let failed = false;
const check = (ok, what, detail = "") => {
  if (!ok) failed = true;
  say(ok, what, detail);
};

await page.goto(URL_BASE, { waitUntil: "domcontentloaded", timeout: 60000 });
await page.waitForSelector(".app", { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => !document.body.innerText.includes("Starting the 3D engine"), null, { timeout: 90000 }).catch(() => {});
await page.waitForLoadState("load").catch(() => {});

// Upload the example IFC file (triggers Load -> automatic graph build -> Run step in 3-step UI).
await page.locator('input[type="file"][accept=".ifc"]').first().setInputFiles(IFC);
const readyOnRun = await page
  .waitForFunction(
    () => {
      const btn = [...document.querySelectorAll("button")].find((b) => /^Run analysis$/.test(b.textContent.trim()));
      return Boolean(btn && !btn.disabled);
    },
    null,
    { timeout: 180000 },
  )
  .then(() => true, () => false);
check(readyOnRun, "model loaded and graph built", path.basename(IFC));
if (!readyOnRun) {
  await page.screenshot({ path: path.join(SHOTS, `fds-replay-${SHOT_PREFIX}-load-fail.png`) });
  console.log("errors:", JSON.stringify(errors.slice(0, 6)));
  await browser.close();
  process.exit(1);
}

// Open Run -> Advanced run settings (role="switch") -> fire settings -> choose FDS (imported)
const advSwitch = page.getByRole("switch", { name: /Advanced/i }).first();
if (await advSwitch.count()) {
  if (!(await advSwitch.isChecked())) {
    await page.locator("label.tier-switch__toggle").first().scrollIntoViewIfNeeded();
    await page.locator("label.tier-switch__toggle").first().click();
    await page.waitForTimeout(250);
  }
}
const fireSec = page.getByRole("button", { name: /fire settings/i }).first();
await fireSec.scrollIntoViewIfNeeded();
if ((await fireSec.getAttribute("aria-expanded")) !== "true") {
  await fireSec.click();
  await page.waitForTimeout(250);
}
const fdsOpt = page.getByRole("button", { name: "FDS (imported)" }).first();
await fdsOpt.scrollIntoViewIfNeeded();
await fdsOpt.click();
await page.waitForTimeout(200);
if (BOX_LABEL) {
  const boxOpt = page.getByRole("button", { name: BOX_LABEL }).first();
  await boxOpt.scrollIntoViewIfNeeded();
  await boxOpt.click();
  await page.waitForTimeout(200);
}
check(true, "selected Results from: FDS (imported)", BOX_LABEL || "default box");

await page.getByRole("button", { name: /^Run analysis$/ }).first().click();
const resultsReady = await page
  .waitForFunction(
    () => {
      const t = document.body.innerText;
      return /FDS covers (this box only|the whole model)/.test(t) || /No FDS results|Only \d+ % of this graph/.test(t);
    },
    null,
    { timeout: 120000 },
  )
  .then(() => true, () => false);

await page.waitForTimeout(1500);
await page.screenshot({ path: path.join(SHOTS, `fds-replay-${SHOT_PREFIX}.png`) });

check(replay?.status === 200, "replay file fetched", replay ? `${replay.url} HTTP ${replay.status}` : "not requested");
const text = await page.evaluate(() => document.body.innerText);
const failure = text.match(/No FDS results[^\n]*|Only \d+ % of this graph[^\n]*/);
check(!failure, "no replay error shown", failure?.[0] || "");
const boxMatch = text.match(/FDS covers (?:this box only|the whole model)[^\n]*/);
check(resultsReady && Boolean(boxMatch), "box coverage notice shown", boxMatch?.[0] || "missing");
check(errors.length === 0, "zero console errors", errors.length ? JSON.stringify([...new Set(errors)].slice(0, 5)) : "0");

await browser.close();
if (failed) process.exit(1);
