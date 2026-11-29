#!/usr/bin/env node
/**
 * Item 19's diagnosis (wiki/research/fire-calibration-plan-2026-11-11.md, the
 * item 19 draft; 16.29 part 1 and 16.30): why the O2 that reaches the first
 * item's gas cell, and so the contents' heat release, depends on the step.
 * A diagnosis tool: it changes no solver file and judges nothing.
 *
 * It copies topologicpy-web-frontend/src/core into the system's temporary
 * folder and patches the copy's flamescapes.js with counters only: the
 * transport's face fluxes at one watched cell, the solids' oxidation (and
 * whether its O2 cap bound) and the gas phase's heat, and an export of the
 * stage list, so that the copy can be stepped one stage at a time and the
 * watched cell read between stages. No counter changes a value the solver
 * computes; with --compare the branch's own solver is stepped beside the copy
 * and the tool prints whether their heat released is the same. Every run is
 * on the CPU, at one fixed step throughout (no step cut at a frame's end,
 * unless --frame says so), and repeats exactly.
 *
 *   node tools/step-convergence-diag.mjs --part trace [--scene nextdoor|pilot] [--dt 0.1] [--horizon 30]
 *        [--window 5] [--pv 0.5] [--compare] [--json out.json]
 *   node tools/step-convergence-diag.mjs --part design [--dt 0.1] [--horizon 200] [--window 20]
 *        [--frame 5] [--compare] [--json out.json]
 *   either part: [--opts '{"porousRate":1}'] for further solver options
 *
 * trace: the first item's cell, per window: the O2 its gas holds at the
 *   chemistry stage, the O2 each stage adds or takes, the transport's inflow
 *   and outflow through its faces (cell volumes, O2, the face and donor
 *   values), each face's velocity after the projection split into the porous
 *   factor times the velocity the projection received and the pressure's part,
 *   buoyancy's, the confinement's and the advection's increments, and D dt.
 *   nextdoor: the free fire of suppressionSystems.test.mjs's next-door test
 *   (as tools/vapour-swing-diag.mjs builds it); pilot: the pilot room of
 *   tools/flamescapes-fingerprint.mjs. --pv sets porousVelocity (a diagnosis
 *   variant, not a method).
 * design: tools/flamescapes-fingerprint.mjs's design-fire room: per window, the
 *   contents' heat (oxidation, the share capped by the cell's O2, and the gas
 *   phase), the porous fuel cells above 600 K and the flow through their faces,
 *   and the clamped faces. --frame cuts each step at the end of frames of that
 *   many seconds, as tools/vapour-swing-diag.mjs's byFrames does.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const CORE = path.resolve(HERE, "../topologicpy-web-frontend/src/core");
const args = process.argv.slice(2);
const flag = (n, d) => {
  const i = args.indexOf(n);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : d;
};
const PART = flag("--part", "trace");
const SCENE = flag("--scene", "nextdoor");
const DT = Number(flag("--dt", "0.1"));
const HOR = Number(flag("--horizon", PART === "design" ? "200" : "30"));
const WIN = Number(flag("--window", PART === "design" ? "20" : "5"));
const PV = flag("--pv", null);
const FRAME = Number(flag("--frame", "0"));
const COMPARE = args.includes("--compare");
const JSON_OUT = flag("--json", null);
// --opts '{"porousRate":1}': further solver options (item 19's build reports the trace with the item on, plan 16.31 (g)4).
const EXTRA = JSON.parse(flag("--opts", "{}"));
if (!["trace", "design"].includes(PART) || !["nextdoor", "pilot"].includes(SCENE)) throw new Error("--part trace|design, --scene nextdoor|pilot");

// ---- the patched copy
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "step-convergence-diag-"));
fs.cpSync(CORE, tmp, { recursive: true });
process.on("exit", () => fs.rmSync(tmp, { recursive: true, force: true }));
const file = path.join(tmp, "flamescapes.js");
let text = fs.readFileSync(file, "utf8");
const EOL = text.includes("\r\n") ? "\r\n" : "\n";
const patch = (from, to) => {
  from = from.split("\n").join(EOL);
  to = to.split("\n").join(EOL);
  const at = text.indexOf(from);
  if (at < 0 || text.indexOf(from, at + 1) >= 0) throw new Error(`patch: the text to patch is not found once: ${from.slice(0, 80)}`);
  text = text.replace(from, to);
};
patch("const STAGES = [", "export const STAGES = [");
// The transport's face fluxes at the watched cell.
patch(
  "        if (from >= 0) {\n          dm[from] -= m;",
  "        if (sim.diag?.t && (from === sim.diag.watch || to === sim.diag.watch)) { const dg = sim.diag.t; const yd = from === -1 ? yA[1] : Y[from * NS + 1]; if (to === sim.diag.watch) { dg.inMass += m; dg.inO2 += fy[1]; dg.inC += courant; dg.inDonorO2 += m * yd; dg.inFaces += 1; dg.inRhoD += courant * rd; } else { dg.outMass += m; dg.outO2 += fy[1]; dg.outC += courant; } }\n        if (from >= 0) {\n          dm[from] -= m;",
);
patch(
  "      const before = rho[c];\n      let after = before + dm[c] + rho0[c] * dd[c];",
  "      const before = rho[c];\n      let after = before + dm[c] + rho0[c] * dd[c];\n      if (sim.diag?.t && c === sim.diag.watch) { sim.diag.t.ddO2 += ry0[c * NS + 1] * dd[c]; sim.diag.t.dd += dd[c]; }",
);
// The solids' oxidation, whether its O2 cap bound, and the gas phase's heat.
patch("      dOx = Math.min(dOx, o2 / st.o2);", "      const diagKinetic = dOx;\n      dOx = Math.min(dOx, o2 / st.o2);\n      const diagCapped = diagKinetic > dOx;");
patch("        released += heat;\n        burnt += dOx;", "        released += heat;\n        if (sim.diag) { sim.diag.ox += heat; if (diagCapped) sim.diag.oxCapped += heat; }\n        burnt += dOx;");
patch("          released += heat;\n          burnt += dF;", "          released += heat;\n          if (sim.diag) sim.diag.gas += heat;\n          burnt += dF;");
fs.writeFileSync(file, text);
const imp = (dir, f) => import(pathToFileURL(path.join(dir, f)).href);
const V = await imp(tmp, "voxelize.js");
const F = await imp(tmp, "flamescapes.js");
const R = await imp(tmp, "flamescapesRun.js");
const FC = await imp(tmp, "fireClasses.js");
const Fb = COMPARE ? await imp(CORE, "flamescapes.js") : null;

// ---- the scenes
function box(x0, y0, z0, x1, y1, z1) {
  const p = [x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
  return { positions: Float32Array.from(p), indices: Uint32Array.from(f), material: V.MATERIAL.STONE };
}
const { contentsFuel, ignitionFuel, item } = FC.fuelsFor("A");
const t = 0.2, W = 5, D = 4, H = 2.7;
let scene;
if (PART === "trace" && SCENE === "nextdoor") {
  // suppressionSystems.test.mjs's two rooms and its fire next door (as tools/vapour-swing-diag.mjs builds them).
  const W2 = 9.2;
  const geometry = {
    walls: [box(-t, 0, -t, W2 + t, H, 0), box(-t, 0, D, W2 + t, H, D + t), box(-t, 0, 0, 0, H, D), box(W2, 0, 0, W2 + t, H, D), box(W, 0, 0, W + t, H, 1.5), box(W, 0, 2.4, W + t, H, D), box(W, 2.0, 1.5, W + t, H, 2.4)],
    floors: [box(-t, -t, -t, W2 + t, 0, D + t)], roofs: [box(-t, H, -t, W2 + t, H + t, D + t)], stairs: [], obstacles: [],
  };
  scene = R.buildScene(geometry, { fire: [7.2, 0.75, 2], maxCells: 30000, minCell: 0.35, maxCell: 0.35, contentsFuel, ignitionFuel, item });
} else {
  // tools/flamescapes-fingerprint.mjs's room.
  const geometry = {
    floors: [box(-t, -t, -t, W + t, 0, D + t)], roofs: [box(-t, H, -t, W + t, H + t, D + t)],
    walls: [box(-t, 0, -t, W + t, H, 0), box(-t, 0, D, W + t, H, D + t), box(-t, 0, 0, 0, H, D), box(W, 0, 0, W + t, H, 1.5), box(W, 0, 2.4, W + t, H, D), box(W, 2.0, 1.5, W + t, H, 2.4)],
    stairs: [], obstacles: [],
  };
  if (PART === "trace") {
    scene = R.buildScene(geometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 30000, contentsFuel, ignitionFuel, item, designFire: null, fireLoad: 780e6, seed: 1 });
    scene.pilot = { ...scene.pilot, power: 200000, temperature: undefined, duration: 60 };
  } else {
    scene = R.buildScene(geometry, { upAxis: "y", fire: [2.5, 0, 2.0], maxCells: 30000, contentsFuel, ignitionFuel, item, designFire: FC.designFireFor("A", "class"), fireLoad: 780e6, seed: 1 });
  }
}
const opts = { contentsFuel: scene.fuels.contentsFuel, ignitionFuel: scene.fuels.ignitionFuel, embers: false, dt: DT, seed: 1, ...(PV !== null ? { porousVelocity: Number(PV) } : {}), ...EXTRA };
const sim = F.createSolver(scene, opts);
const base = COMPARE ? Fb.createSolver(scene, opts) : null;
const g = sim.grid, h = g.h, Vc = sim.V, NS = F.NS, O2 = F.SPECIES.O2, N = sim.N;
const at = (i, j, k) => i + g.nx * (j + g.ny * k);
const ijk = (c) => [c % g.nx, Math.floor(c / g.nx) % g.ny, Math.floor(c / (g.nx * g.ny))];
const uA = (a, b, c) => a + (g.nx + 1) * (b + g.ny * c), vA = (a, b, c) => a + g.nx * (b + (g.ny + 1) * c), wA = (a, b, c) => a + g.nx * (b + g.ny * c);
/** A cell's six faces: [array, index, sign of outward flow]. */
const facesOf = (c) => {
  const [i, j, k] = ijk(c);
  return [[sim.u, uA(i, j, k), -1], [sim.u, uA(i + 1, j, k), 1], [sim.v, vA(i, j, k), -1], [sim.v, vA(i, j + 1, k), 1], [sim.w, wA(i, j, k), -1], [sim.w, wA(i, j, k + 1), 1]];
};
const o2Of = (c) => sim.Y[c * NS + O2] * sim.rho[c] * Vc;
const watch = PART === "trace" ? scene.ignition.cell : -1;
sim.diag = { watch, t: null, ox: 0, oxCapped: 0, gas: 0 };
const FACES = ["x-", "x+", "y-", "y+", "z-", "z+"];
const kindAt = ([i, j, k]) => (i < 0 || j < 0 || k < 0 || i >= g.nx || j >= g.ny || k >= g.nz ? -1 : sim.kind[at(i, j, k)]);
let nb = [], fw = [];
if (watch >= 0) {
  const [wi, wj, wk] = ijk(watch);
  nb = [[wi - 1, wj, wk], [wi + 1, wj, wk], [wi, wj - 1, wk], [wi, wj + 1, wk], [wi, wj, wk - 1], [wi, wj, wk + 1]];
  const pv = sim.P.porousVelocity;
  const pf = (n) => (kindAt(n) === F.POROUS ? pv : 1);
  fw = nb.map((n) => (sim.kind[watch] === F.POROUS ? pv : 1) * pf(n));
  console.log(`${SCENE}, h ${h} m, grid ${g.nx}x${g.ny}x${g.nz}; the first item's cell ${watch} at (${wi},${wj},${wk}), kind ${sim.kind[watch]}, fuel ${sim.fuelMass[watch].toFixed(2)} kg, area ${sim.area[watch].toFixed(3)} m2; its faces' weights ${FACES.map((f, q) => `${f} ${fw[q]}`).join(", ")}; dt ${DT}${PV !== null ? `, porousVelocity ${PV}` : ""}`);
}
const outward = () => facesOf(watch).map(([a, f, s]) => a[f] * s);
const zero6 = () => [0, 0, 0, 0, 0, 0];
const newT = () => ({ inMass: 0, inO2: 0, inC: 0, inDonorO2: 0, inFaces: 0, inRhoD: 0, outMass: 0, outO2: 0, outC: 0, ddO2: 0, dd: 0 });
const newRow = () => ({ steps: 0, chemO2: 0, chemGas: 0, chemT: 0, Ts: 0, capped: 0, stage: {}, t: newT(), faceAfter: zero6(), faceMem: zero6(), facePress: zero6(), faceBuoy: zero6(), faceVort: zero6(), faceAdv: zero6(), inVol: 0, outVol: 0, Ddt: 0, hotSteps: 0, hotIn: 0, hotOut: 0, hotTs: 0 });
let row = newRow();

function step(dt) {
  if (sim.P.pressureZones > 0 && sim.zones === undefined) F.zoneState(sim);
  sim.diag.t = watch >= 0 ? row.t : null;
  const pre = {};
  for (const [name, fn] of F.STAGES) {
    const o0 = watch >= 0 ? o2Of(watch) : 0;
    if (watch >= 0) {
      if (name === "chemistry") {
        const o2 = o2Of(watch);
        row.chemO2 += o2;
        row.chemGas += sim.rho[watch] * Vc;
        row.chemT += sim.T[watch];
        row.Ts += sim.Ts[watch];
        const st = sim.stoich[sim.fuelKind[watch]];
        const ko = F.arrhenius(sim.P.oxidationA, sim.P.oxidationE, sim.Ts[watch]) * (sim.Y[watch * NS + O2] / F.Y_O2_AIR);
        if (F.skinMass(sim, watch) * (1 - F.survives(ko, dt)) >= o2 / st.o2) row.capped += 1;
      }
      if (["advect", "buoyancy", "vorticity", "project"].includes(name)) pre[name] = outward();
    }
    if (PART === "design" && name === "advect") {
      for (let c = 0; c < N; c += 1) {
        if (!(sim.kind[c] === F.POROUS && sim.fuelMass[c] > 0 && sim.Ts[c] > 600)) continue;
        row.hotSteps += 1;
        row.hotTs += sim.Ts[c];
        for (const [a, f, s] of facesOf(c)) {
          const cn = (Math.abs(a[f]) * dt) / h;
          if (a[f] * s < 0) row.hotIn += cn;
          else row.hotOut += cn;
        }
      }
    }
    fn(sim, dt);
    if (watch < 0) continue;
    row.stage[name] = (row.stage[name] || 0) + o2Of(watch) - o0;
    const after = ["advect", "buoyancy", "vorticity", "project"].includes(name) ? outward() : null;
    if (name === "advect") for (let q = 0; q < 6; q += 1) row.faceAdv[q] += after[q] - pre.advect[q];
    if (name === "buoyancy") for (let q = 0; q < 6; q += 1) row.faceBuoy[q] += after[q] - pre.buoyancy[q];
    if (name === "vorticity") for (let q = 0; q < 6; q += 1) row.faceVort[q] += after[q] - pre.vorticity[q];
    if (name === "expansionEnd" && sim.work.expand) row.Ddt += sim.work.expand[watch] * dt;
    if (name === "project") {
      for (let q = 0; q < 6; q += 1) {
        row.faceAfter[q] += after[q];
        row.faceMem[q] += fw[q] * pre.project[q];
        row.facePress[q] += after[q] - fw[q] * pre.project[q];
        const cn = (Math.abs(after[q]) * dt) / h;
        if (after[q] < 0) row.inVol += cn;
        else row.outVol += cn;
      }
    }
  }
  let maxT = sim.P.ambient;
  for (let c = 0; c < N; c += 1) if (sim.kind[c] !== F.SOLID && sim.T[c] > maxT) maxT = sim.T[c];
  sim.stats.maxT = maxT;
  sim.time += dt;
  sim.steps += 1;
  row.steps += 1;
  if (base) Fb.step(base, dt);
}

const rows = [];
let prev = { released: 0, burner: 0, ox: 0, oxCapped: 0, gas: 0, clamped: 0 };
const closeWindow = (from, to) => {
  const now = { released: sim.stats.released, burner: sim.burner?.released || 0, ox: sim.diag.ox, oxCapped: sim.diag.oxCapped, gas: sim.diag.gas, clamped: sim.stats.courantClamped };
  const d = {};
  for (const k of Object.keys(prev)) d[k] = now[k] - prev[k];
  prev = now;
  let hot = 0;
  for (let c = 0; c < N; c += 1) if (sim.kind[c] === F.POROUS && sim.fuelMass[c] > 0 && sim.Ts[c] > 600) hot += 1;
  rows.push({ from, to, ...row, ...d, hotCells: hot });
  row = newRow();
};
let next = WIN, fEnd = FRAME;
for (let s = 0; sim.time < HOR - 1e-9; s += 1) {
  if (FRAME > 0) {
    if (sim.time >= fEnd - 1e-9) fEnd += FRAME;
    step(Math.min(DT, fEnd - sim.time));
  } else step(DT);
  if (sim.time >= next - 1e-9) {
    closeWindow(next - WIN, next);
    next += WIN;
  }
}

// ---- report
const f3 = (x) => x.toFixed(3), g3 = (x) => (x * 1e3).toFixed(3), MJ = (x) => (x / 1e6).toFixed(4);
const check = base ? `; the branch's own solver ${MJ(base.stats.released)} MJ, ${base.stats.released === sim.stats.released ? "the same" : "DIFFERENT: the counters changed the run"}` : "";
console.log(`released ${MJ(sim.stats.released)} MJ in ${HOR} s${sim.burner ? ` (the design fire ${MJ(sim.burner.released)} MJ, the contents ${MJ(sim.stats.released - sim.burner.released)} MJ)` : ""}; the solids' oxidation ${MJ(sim.diag.ox)} MJ, of it capped by the cell's O2 ${MJ(sim.diag.oxCapped)} MJ; the gas phase ${MJ(sim.diag.gas)} MJ; courantClamped ${sim.stats.courantClamped}${check}`);
for (const r of rows) {
  const s = Math.max(1, r.steps), per = (x) => x / s, rate = (x) => x / (s * DT);
  if (PART === "design") {
    const hs = Math.max(1, r.hotSteps);
    console.log(`  ${r.from} to ${r.to} s: contents ${MJ(r.released - r.burner)} MJ (oxidation ${MJ(r.ox)}, capped ${MJ(r.oxCapped)}; gas phase ${MJ(r.gas)}), design fire ${MJ(r.burner)} MJ; porous fuel cells above 600 K at the end ${r.hotCells} (${r.hotSteps} cell-steps in the window, mean Ts ${(r.hotTs / hs).toFixed(0)} K, their faces in ${(r.hotIn / hs / DT).toFixed(3)} and out ${(r.hotOut / hs / DT).toFixed(3)} cell volumes a second); clamped face-steps ${r.clamped}`);
    continue;
  }
  const st = Object.entries(r.stage).filter(([, v]) => v !== 0).map(([k, v]) => `${k} ${g3(rate(v))}`).join(", ");
  console.log(`  ${r.from} to ${r.to} s: released ${(r.released / (WIN * 1e3)).toFixed(1)} kW; O2 at chemistry ${g3(per(r.chemO2))} g a step, ${g3(rate(r.chemO2))} g/s (gas ${g3(per(r.chemGas))} g, T ${f3(per(r.chemT))} K, Ts ${f3(per(r.Ts))} K); the cap bound in ${((100 * r.capped) / s).toFixed(0)} % of steps`);
  console.log(`    O2 by stage, g/s: ${st}`);
  const tt = r.t;
  console.log(`    transport: in ${f3(per(tt.inC))} cell volumes a step through ${(tt.inFaces / s).toFixed(2)} face-sweeps, out ${f3(per(tt.outC))}; O2 in ${g3(rate(tt.inO2 * Vc))} g/s, out ${g3(rate(tt.outO2 * Vc))} g/s; the inflow's face Y_O2 ${f3(tt.inO2 / Math.max(tt.inMass, 1e-30))} against its donor's ${f3(tt.inDonorO2 / Math.max(tt.inMass, 1e-30))}, face rho ${f3(tt.inMass / Math.max(tt.inC, 1e-30))} against ${f3(tt.inRhoD / Math.max(tt.inC, 1e-30))}`);
  console.log(`    faces after the projection, outward m/s: ${FACES.map((fn, q) => `${fn} ${f3(per(r.faceAfter[q]))} (weight ${fw[q]}: weight x received ${f3(per(r.faceMem[q]))}, pressure ${f3(per(r.facePress[q]))}; buoyancy ${f3(per(r.faceBuoy[q]))}, confinement ${f3(per(r.faceVort[q]))}, advection ${f3(per(r.faceAdv[q]))} a step)`).join("; ")}`);
  console.log(`    in through its faces ${f3(r.inVol / (s * DT))} cell volumes a second, out ${f3(r.outVol / (s * DT))}; D dt ${f3(per(r.Ddt))}, D ${f3(rate(r.Ddt))} /s`);
}
if (JSON_OUT) fs.writeFileSync(JSON_OUT, JSON.stringify({ part: PART, scene: SCENE, dt: DT, pv: PV, frame: FRAME, rows, released: sim.stats.released, burner: sim.burner?.released ?? null, diag: { ox: sim.diag.ox, oxCapped: sim.diag.oxCapped, gas: sim.diag.gas } }, null, 1));
