/**
 * Stage M1 (bottlenecks and corridors) trajectory reducer for the Forschungszentrum
 * Julich Pedestrian Dynamics Data Archive (CC BY 4.0):
 *   - Calibration: Bottleneck, Caserne 2006 (doi:10.34735/ped.2006.2; 13 runs, 25 fps)
 *   - Held out: HERMES wide bottleneck 2009 (doi:10.34735/ped.2009.6; 5 widths 2.4-5.0 m, 16 fps)
 *   - Held out: Unidirectional corridor 2009, closed (doi:10.34735/ped.2009.13; 24 runs, 16 fps)
 *               and open (doi:10.34735/ped.2009.14; 29 runs, 16 fps)
 *
 * Reads the raw trajectory archives from EGRESS_DATA_DIR (default
 * %LOCALAPPDATA%/egress-data on Windows or ~/.local/share/egress-data on POSIX)
 * and writes ONLY the small reduced summary JSON to
 * tools/validation/data/m1-juelich-bands.json (raw trajectory files are never
 * committed to git).
 *
 *   node tools/validation/m1-juelich-reduce.mjs
 */
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT_FILE = path.join(HERE, "data", "m1-juelich-bands.json");

export const JUELICH_LICENSE =
  "Forschungszentrum Julich, Pedestrian Dynamics Data Archive (https://ped.fz-juelich.de/da/), licensed under Creative Commons Attribution 4.0 International (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/deed.en).";

export function egressDataDir() {
  return (
    process.env.EGRESS_DATA_DIR ||
    (process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, "egress-data") : path.join(os.homedir(), ".local", "share", "egress-data"))
  );
}

export function quantile(arr, p) {
  const s = arr.filter(Number.isFinite).slice().sort((a, b) => a - b);
  if (!s.length) return null;
  const i = p * (s.length - 1);
  const lo = Math.floor(i), hi = Math.ceil(i);
  return lo === hi ? s[lo] : s[lo] + (i - lo) * (s[hi] - s[lo]);
}

const r3 = (x) => (Number.isFinite(x) ? +x.toFixed(3) : null);

/** Parse a Julich whitespace-delimited trajectory file (id frame x_cm y_cm [z_cm]) to metres. */
function parseTraj(filePath) {
  const lines = readFileSync(filePath, "utf8").split(/\r?\n/);
  const byPed = new Map();
  for (const l of lines) {
    if (!l || l[0] === "#") continue;
    const p = l.trim().split(/\s+/);
    if (p.length < 4) continue;
    const id = Number(p[0]), fr = Number(p[1]), x = Number(p[2]) / 100, y = Number(p[3]) / 100;
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    let arr = byPed.get(id);
    if (!arr) (arr = []), byPed.set(id, arr);
    arr.push([fr, x, y]);
  }
  return byPed;
}

/**
 * Compute bottleneck total flow J (persons/s), specific flow Js = J/w (persons/(s*m)),
 * and the 10 to 90 % steady-state specific-flow band from crossing times across y = yCross.
 * Steady core trims the first 10 % and last 10 % of crossings; the 10-90 % band is computed
 * over sliding dN = 10 person crossing windows inside the steady core (with 5 s sliding time
 * windows recorded alongside as a cross-check).
 */
function reduceBottleneckRun(filePath, widthM, fps, dirSign, yCross = 0) {
  const byPed = parseTraj(filePath);
  const crossings = [];
  for (const pts of byPed.values()) {
    pts.sort((a, b) => a[0] - b[0]);
    for (let i = 1; i < pts.length; i += 1) {
      const d0 = (pts[i - 1][2] - yCross) * dirSign;
      const d1 = (pts[i][2] - yCross) * dirSign;
      if (d0 <= 0 && d1 > 0) {
        const frac = -d0 / (d1 - d0);
        const fr = pts[i - 1][0] + frac * (pts[i][0] - pts[i - 1][0]);
        crossings.push(fr / fps);
        break;
      }
    }
  }
  crossings.sort((a, b) => a - b);
  const N = crossings.length;
  const lo = Math.floor(0.1 * N);
  const hi = Math.ceil(0.9 * N) - 1;
  const dur = crossings[hi] - crossings[lo];
  const J = (hi - lo) / dur;
  const Js = J / widthM;

  const dN = Math.min(10, Math.max(5, Math.floor((hi - lo) / 5)));
  const jsN = [];
  for (let k = lo; k + dN <= hi; k += 1) {
    const dt = crossings[k + dN] - crossings[k];
    if (dt > 0) jsN.push(dN / (dt * widthM));
  }
  const jsT = [];
  for (let t0 = crossings[lo]; t0 + 5 <= crossings[hi]; t0 += 0.5) {
    let c = 0;
    for (let k = lo; k <= hi; k += 1) if (crossings[k] >= t0 && crossings[k] < t0 + 5) c += 1;
    jsT.push(c / (5 * widthM));
  }
  return {
    people: N,
    steadyPeople: hi - lo + 1,
    steadyDurationS: r3(dur),
    flowPerS: r3(J),
    specificFlow: r3(Js),
    band10to90: [r3(quantile(jsN, 0.1)), r3(quantile(jsN, 0.9))],
    medianFlowWindow: r3(quantile(jsN, 0.5)),
    windowMethod: `sliding dN=${dN} crossings in middle 80 % steady core`,
    band5sCheck: [r3(quantile(jsT, 0.1)), r3(quantile(jsT, 0.9))],
  };
}

/**
 * Compute corridor density-speed bins (0.25 persons/m2 wide up to 3.5 persons/m2) inside the
 * straight measurement section x in [0, w], y in [-2.0, +2.0] m, sampled every 0.5 s (8 frames
 * at 16 fps) with central 1.0 s forward velocity (-y). For closed-loop runs, trims the first
 * and last 15 % of active frames to exclude pre-whistle standstill and post-halt frames.
 */
function reduceCorridor(rootDir, metaFile, { fps = 16, yBox = [-2.0, 2.0], trimEnds = false } = {}) {
  const m = JSON.parse(readFileSync(path.join(rootDir, metaFile), "utf8")).experiment.run;
  const tdir = path.join(rootDir, "trajectories");
  const avail = new Set(readdirSync(tdir));
  const pairs = [];
  const runsUsed = [];
  for (const r of m) {
    const fn = `${r.run_name}.txt`;
    if (!avail.has(fn)) continue;
    const rawW = r.parameter["b_Corridor [m]"] || r.parameter["corridor_width [m]"];
    const w = parseFloat(String(rawW).replace(/m/i, ""));
    if (!Number.isFinite(w) || w <= 0) continue;
    const byPed = parseTraj(path.join(tdir, fn));
    const byFrame = new Map();
    let fMin = Infinity, fMax = -Infinity;
    for (const pts of byPed.values()) {
      pts.sort((a, b) => a[0] - b[0]);
      const frMap = new Map(pts.map((p) => [p[0], p]));
      for (const [fr, x, y] of pts) {
        if (x < 0 || x > w || y < yBox[0] || y > yBox[1]) continue;
        if (fr < fMin) fMin = fr;
        if (fr > fMax) fMax = fr;
        const prev = frMap.get(fr - 8), next = frMap.get(fr + 8);
        const v = prev && next ? (prev[2] - next[2]) / 1.0 : NaN;
        let list = byFrame.get(fr);
        if (!list) (list = []), byFrame.set(fr, list);
        list.push(v);
      }
    }
    if (!byFrame.size) continue;
    const cutLo = trimEnds ? fMin + 0.15 * (fMax - fMin) : fMin;
    const cutHi = trimEnds ? fMax - 0.15 * (fMax - fMin) : fMax;
    const area = w * (yBox[1] - yBox[0]);
    let samples = 0;
    for (const [fr, vsAll] of byFrame) {
      if (fr % 8 !== 0 || fr < cutLo || fr > cutHi) continue;
      const rho = vsAll.length / area;
      const vs = vsAll.filter((v) => Number.isFinite(v) && v >= -0.2 && v <= 3.0);
      if (!vs.length) continue;
      const vMean = vs.reduce((a, b) => a + b, 0) / vs.length;
      pairs.push([rho, vMean]);
      samples += 1;
    }
    runsUsed.push({ run: r.run_name, widthM: w, samples });
  }
  const bins = [];
  for (let lo = 0; lo < 3.5 - 1e-9; lo += 0.25) {
    const hi = +(lo + 0.25).toFixed(2);
    const vs = pairs.filter(([r]) => r >= lo && r < hi).map(([, v]) => v);
    if (!vs.length) continue;
    const mean = vs.reduce((a, b) => a + b, 0) / vs.length;
    bins.push({
      densityRange: [+lo.toFixed(2), hi],
      densityMid: +((lo + hi) / 2).toFixed(3),
      n: vs.length,
      p10: r3(quantile(vs, 0.1)),
      median: r3(quantile(vs, 0.5)),
      p90: r3(quantile(vs, 0.9)),
      mean: r3(mean),
    });
  }
  return { runsUsed: runsUsed.length, totalSamples: pairs.length, widthsM: [...new Set(runsUsed.map((r) => r.widthM))].sort((a, b) => a - b), bins, rawPairs: pairs };
}

function readManifest(dir) {
  const p = path.join(dir, "MANIFEST.json");
  if (!existsSync(p)) return null;
  const m = JSON.parse(readFileSync(p, "utf8"));
  return { title: m.title, doi: m.doi, landing: m.landing, files: (m.files || []).map((f) => ({ name: f.name, bytes: f.bytes, sha256: f.sha256 })) };
}

export function reduceAll(baseDir = egressDataDir()) {
  // 1. Caserne 2006 (calibration)
  const cDir = path.join(baseDir, "bottleneck-caserne-2006");
  const cMeta = JSON.parse(readFileSync(path.join(cDir, "2006bottleneck2_metadata.json"), "utf8")).experiment.parameters;
  const caserneRuns = [];
  for (const r of cMeta) {
    const f = path.join(cDir, "trajectories", `${r.run_name}.txt`);
    if (!existsSync(f)) continue;
    const w = Number(r.parameters.bottleneck_width);
    const L = Number(r.parameters.bottleneck_length);
    caserneRuns.push({
      run: r.run_name,
      series: r.run_name.startsWith("b") ? "width" : "length",
      widthM: w,
      lengthM: L,
      ...reduceBottleneckRun(f, w, 25, +1, 0),
    });
  }

  // 2. HERMES 2009 wide bottleneck (held out)
  const hDir = path.join(baseDir, "bottleneck-hermes-2009");
  const hMeta = JSON.parse(readFileSync(path.join(hDir, "2009bottleneck_metadata.json"), "utf8")).experiment.run;
  const hermesRuns = [];
  for (const r of hMeta) {
    const f = path.join(hDir, "trajectories", `${r.run_name}.txt`);
    if (!existsSync(f)) continue;
    const w = Number(r.parameter["b_Exit [m]"]);
    hermesRuns.push({
      run: r.run_name,
      series: "width",
      widthM: w,
      lengthM: 1.0,
      ...reduceBottleneckRun(f, w, 16, -1, 0),
    });
  }

  // 3. Corridor 2009 closed & open (held out)
  const ccDir = path.join(baseDir, "corridor-unidir-closed-2009");
  const coDir = path.join(baseDir, "corridor-unidir-open-2009");
  const closed = reduceCorridor(ccDir, "2009unidirectional_closed_metadata.json", { fps: 16, yBox: [-2.0, 2.0], trimEnds: true });
  const open = reduceCorridor(coDir, "2009unidirectional_open_metadata.json", { fps: 16, yBox: [-2.0, 2.0], trimEnds: false });

  // Combined corridor bins (open + closed)
  const allPairs = [...open.rawPairs, ...closed.rawPairs];
  const combinedBins = [];
  for (let lo = 0; lo < 3.5 - 1e-9; lo += 0.25) {
    const hi = +(lo + 0.25).toFixed(2);
    const vs = allPairs.filter(([r]) => r >= lo && r < hi).map(([, v]) => v);
    if (!vs.length) continue;
    const mean = vs.reduce((a, b) => a + b, 0) / vs.length;
    combinedBins.push({
      densityRange: [+lo.toFixed(2), hi],
      densityMid: +((lo + hi) / 2).toFixed(3),
      n: vs.length,
      p10: r3(quantile(vs, 0.1)),
      median: r3(quantile(vs, 0.5)),
      p90: r3(quantile(vs, 0.9)),
      mean: r3(mean),
    });
  }
  delete closed.rawPairs;
  delete open.rawPairs;

  return {
    generated: new Date().toISOString().slice(0, 10),
    tool: "tools/validation/m1-juelich-reduce.mjs",
    plan: "wiki/research/egress-calibration-plan-2026-12-06.md, Stage M1 and Addendum 1",
    license: JUELICH_LICENSE,
    bottlenecks: {
      caserne2006: {
        role: "calibration",
        doi: "10.34735/ped.2006.2",
        fps: 25,
        crossingPlaneY: 0,
        direction: "+y",
        manifest: readManifest(cDir),
        runs: caserneRuns,
      },
      hermes2009: {
        role: "held-out",
        doi: "10.34735/ped.2009.6",
        fps: 16,
        crossingPlaneY: 0,
        direction: "-y",
        manifest: readManifest(hDir),
        runs: hermesRuns,
      },
    },
    corridors: {
      role: "held-out",
      measurementBoxY: [-2.0, 2.0],
      velocityDeltaT: 1.0,
      open2009: { doi: "10.34735/ped.2009.14", fps: 16, manifest: readManifest(coDir), ...open },
      closed2009: { doi: "10.34735/ped.2009.13", fps: 16, trimEndsPct: 15, manifest: readManifest(ccDir), ...closed },
      combined: { totalSamples: allPairs.length, bins: combinedBins },
    },
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const doc = reduceAll();
  mkdirSync(path.dirname(OUT_FILE), { recursive: true });
  writeFileSync(OUT_FILE, JSON.stringify(doc, null, 2) + "\n");
  console.log(`wrote ${OUT_FILE} (${(readFileSync(OUT_FILE).length / 1024).toFixed(1)} kB)`);
  console.log("Caserne 2006 runs:", doc.bottlenecks.caserne2006.runs.length);
  console.log("HERMES 2009 runs:", doc.bottlenecks.hermes2009.runs.length);
  console.log("Corridor 2009 open samples:", doc.corridors.open2009.totalSamples, "closed samples:", doc.corridors.closed2009.totalSamples);
  console.log("\nClosed 2009 (15% trimmed) speed-density medians:");
  for (const b of doc.corridors.closed2009.bins) {
    if (b.densityMid <= 3.0) console.log(`  [${b.densityRange[0].toFixed(2)}, ${b.densityRange[1].toFixed(2)}) n=${String(b.n).padStart(4)} p10=${b.p10.toFixed(2)} med=${b.median.toFixed(2)} p90=${b.p90.toFixed(2)}`);
  }
}
