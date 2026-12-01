/**
 * The FDS replay in the real app (2026-12-01): opens an example with
 * "Results from: FDS (imported)", builds the graph, places the fire, starts it
 * and reports whether the replay was fetched and played, with screenshots in
 * tools/shots/fds-replay-*.png and any console errors.
 *
 *   node tools/fds-replay-browser-check.mjs [--url http://localhost:5173] [--ifc path.ifc]
 */
import { chromium } from "playwright-core";
import { mkdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const args = process.argv.slice(2);
const argOf = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const HERE = path.dirname(fileURLToPath(import.meta.url));
const URL_BASE = argOf("--url", "http://localhost:5173");
const IFC = argOf("--ifc", path.join(HERE, "../topologicpy-web-frontend/public/examples/office-two-storey.ifc"));
const CHROME = process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const SHOTS = path.join(HERE, "shots");
await mkdir(SHOTS, { recursive: true });

const browser = await chromium.launch({ executablePath: CHROME, headless: true, args: ["--enable-unsafe-swiftshader", "--use-gl=angle", "--ignore-gpu-blocklist"] });
const page = await (await browser.newContext({ viewport: { width: 1600, height: 950 } })).newPage();
const errors = [];
page.on("console", (m) => { if (m.text().startsWith("FDSDEBUG")) console.log(m.text()); else if (m.type() === "error") errors.push(m.text().slice(0, 200)); });
page.on("pageerror", (e) => errors.push(`pageerror: ${e.message.slice(0, 200)}`));
let replay = null;
page.on("response", (r) => r.url().includes("fds-replay.json") && (replay = { status: r.status(), url: r.url().split("/").pop() }));
await page.addInitScript(() => {
  const s = JSON.parse(localStorage.getItem("ts.settings") || "{}");
  localStorage.setItem("ts.settings", JSON.stringify({ ...s, fireModel: "flamescapes", flamescapesSource: "fds" }));
});
const say = (ok, what, detail = "") => console.log(`${ok ? "PASS" : "FAIL"}  ${what}${detail ? `  (${detail})` : ""}`);

await page.goto(URL_BASE, { waitUntil: "domcontentloaded", timeout: 60000 });
await page.waitForSelector(".app", { timeout: 20000 }).catch(() => {});
await page.waitForFunction(() => !document.body.innerText.includes("Starting the 3D engine"), null, { timeout: 90000 }).catch(() => {});
await page.waitForLoadState("load").catch(() => {});
await page.locator('input[type="file"][accept=".ifc"]').first().setInputFiles(IFC);
const loaded = await page.waitForFunction(() => [...document.querySelectorAll("button")].some((b) => /Build egress graph|Rebuild graph/.test(b.textContent) && !b.disabled), null, { timeout: 180000 }).then(() => true, () => false);
say(loaded, "model loaded", path.basename(IFC));
if (!loaded) {
  await page.screenshot({ path: path.join(SHOTS, "fds-replay-0-load.png") });
  console.log("page:", (await page.evaluate(() => document.body.innerText)).replace(/\s+/g, " ").slice(0, 600));
  console.log("errors:", JSON.stringify(errors.slice(0, 6), null, 1));
  await browser.close();
  process.exit(1);
}

await page.getByRole("tab", { name: /^Graph/ }).click();
await page.getByRole("button", { name: /Build egress graph|Rebuild graph/ }).first().click();
const built = await page.waitForFunction(() => document.querySelector('[role="tab"][aria-selected="true"]')?.dataset.step === "route", null, { timeout: 180000 }).then(() => true, () => false);
say(built, "graph built");

await page.getByRole("tab", { name: /^Simulate/ }).click();
await page.waitForTimeout(500);
// The fire model and the results' source, through the panel itself.
await page.getByLabel("How the fire spreads").selectOption({ label: "Flamescapes: fire and smoke" });
await page.waitForTimeout(300);
await page.getByText("Flamescapes settings", { exact: true }).click();
await page.waitForTimeout(300);
const fdsButton = page.getByRole("radio", { name: "FDS (imported)" }).or(page.getByRole("button", { name: "FDS (imported)" })).first();
await fdsButton.scrollIntoViewIfNeeded();
await fdsButton.click();
say(true, "fire model Flamescapes, results from FDS (imported)");
const picker = page.locator(".picker", { hasText: /Fire/i });
let placed = false;
if (await picker.count()) {
  await picker.getByRole("button").first().click();
  await page.waitForTimeout(200);
  const canvas = page.locator(".viewport__canvas canvas").first();
  const box = await canvas.boundingBox();
  await page.mouse.click(box.x + box.width * 0.5, box.y + box.height * 0.5);
  await page.waitForTimeout(500);
  placed = await page.getByRole("button", { name: /^Start fire$/ }).isEnabled();
}
say(placed, "fire origin placed");

if (placed) {
  await page.getByRole("button", { name: /^Start fire$/ }).click();
  await page.waitForTimeout(15000);
  await page.screenshot({ path: path.join(SHOTS, "fds-replay-1-started.png") });
  await page.waitForTimeout(20000);
  await page.screenshot({ path: path.join(SHOTS, "fds-replay-2-later.png") });
}
say(replay?.status === 200, "replay file fetched", replay ? `${replay.url} ${replay.status}` : "not requested");
const text = await page.evaluate(() => document.body.innerText);
const failure = text.match(/No FDS results[^\n]*|Only \d+ % of this graph[^\n]*/);
say(!failure, "no replay error shown", failure?.[0] || "");
const card = text.split("\n").filter((l) => /FDS|replay|kW|frame|step/i.test(l)).slice(0, 8);
console.log("card lines:", JSON.stringify(card));
console.log(`console errors: ${errors.length}`, JSON.stringify([...new Set(errors.map((e) => e.slice(0, 90)))]));
await browser.close();
