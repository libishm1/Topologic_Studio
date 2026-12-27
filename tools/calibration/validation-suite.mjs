/**
 * The fire calibration's held-out validation suite (wiki/research/fire-calibration-plan-2026-11-11.md,
 * section 12): the Flamescapes solver, as the app runs it, against measured
 * full-scale tests it was never fitted to, on the app's cells, CPU. Rerun it
 * after each change to the solver; the acceptance rule is fixed in the plan
 * and below (VERDICT), and nothing here tunes the solver.
 *
 * Datasets (tools/calibration/data/<name>.json, made by validation-data.mjs
 * from NIST's firemodels/exp and firemodels/fds at fixed commits):
 *   steckler  Steckler, Quintiere and Rinkinen (1982): 55 steady tests in a
 *             2.8 x 2.8 x 2.13 m room, door and window widths and sills,
 *             burner positions and 31.6 to 158 kW varied. Room tree's layer
 *             (Janssens and Tran), door centreline peak outflow and neutral plane.
 *   nbs       NBS multi-room tests 100A, 100O, 100Z (Peacock, Davis and
 *             Babrauskas 1991): 110 kW in a burn room off a 12 m corridor.
 *             Layer temperature and depth at four trees.
 *   nistnrc   NIST/NRC tests (Hamins et al. 2006): 0.4 to 2.3 MW heptane in a
 *             21.7 x 7.04 x 3.82 m compartment, door open or shut. Layer at six
 *             trees, ceiling-jet thermocouples, O2 and CO2.
 *   wtc       NIST WTC phase 1 (NCSTAR 1-5B): 2 to 3.2 MW heptane in a
 *             7.0 x 3.6 x 3.82 m compartment with two openings. Layer at two
 *             trees, two ceiling-jet thermocouples, O2 and CO2.
 *
 * Each test becomes a scene through the FDS input's geometry (lib/fds.mjs:
 * meshes, obstructions less holes, open vents), voxelised by the app's own
 * voxelize.js; the fire is the app's design-fire burner (flamescapesRun.js
 * itemBurner: the open cells over the burner's area a layer at a time up to
 * the ceiling, Heskestad's flame height choosing the layers each step, the
 * class A fuel's soot, radiant fraction 0), its heat release the test's
 * (validation-data.mjs), its CO2 yield set to the test fuel's CO2 per unit
 * heat (CO2 is a passive tracer of the heat here). The solver's ambient is the
 * test's. Each second the run is checked as the app checks it
 * (flamescapes.js healthReadings, healthVerdict) and its steps are cut as the
 * app cuts them (substepsFor); a run that fails stops and its readings are set
 * aside.
 *
 * Compared, as rises above ambient (the FDS Validation Guide's way):
 *   hglTemperature  each tree's upper layer (Janssens and Tran), its largest
 *                   rise over the window (steady: the 200 to 300 s mean);
 *   hglDepth        each tree's layer depth, ceiling less the interface, its
 *                   largest over the window (steady: the mean);
 *   ceilingJet      each ceiling thermocouple's largest rise over the window;
 *   o2, co2         each analyser's largest drop of O2 and rise of CO2 (volume fractions);
 *   doorVelocity    Steckler: the door centreline's peak outflow (steady);
 *   neutralPlane    Steckler: the door centreline's flow reversal height (steady);
 *   doorVelocity    (13.2 items 4, 5) each opening probe's largest speed, either
 *                   way (the guide's maxabs); lib/probes.mjs;
 *   neutralPlane    (13.2 item 5) each probe column's reversal height, mean
 *                   profile over the window; doorMassFlow the door's largest
 *                   inflow and outflow (kg/s); lib/probes.mjs;
 *   headTemperature each tree's thermocouples 1.5 to 2.0 m over its floor, out
 *                   of the burner's plume: the peak rise over the run (steady:
 *                   the 200 to 300 s mean); lib/head.mjs (plan 13.2 item 1).
 * The model is read in the open cells (a tree: its column's open cells, the
 * open top as its ceiling; a point: its cell, or the nearest open one) at
 * the measurement's own times, each a mean of the model's 1 s readings over
 * the measurement's interval.
 *
 *   node tools/calibration/validation-suite.mjs [--datasets steckler,nbs,nistnrc,wtc]
 *        [--cells 0.20,0.27,0.34] [--solver vorticity=6,cfl=1] [--jobs N (default 4)]
 *        [--shift dx,dy] [--tests REGEX] [--json out.json] [--summary out.json]
 *
 * --tests filters "dataset/test" ids (e.g. "steckler/(14|410|610)$");
 * --summary file.json recomputes and prints the statistics of an earlier
 * run (--write saves them back into it); --walls stone runs the solver's
 * stone walls instead of each test's (a diagnostic); --all-cells runs the
 * datasets the plan skips on 0.20 m cells; --horizon-cap S shortens every
 * run (a smoke test only).
 *
 * --solver-rev REV (added 2026-11-12, plan 13.5) takes the solver's modules
 * (every src/core/*.js) from git at REV instead of the working tree, so a run
 * of 13.A keeps d3c5751's solver while 13.B's changes are merged:
 * --solver-rev d3c5751. The voxeliser that the sealed-door rule uses comes
 * from the same snapshot. --wall-layers (added 2026-11-12, for 13.B) passes
 * each wall material's layers (thickness, rho, c, k, as lib/fds.mjs
 * surfaceMaterial returns them) to the solver's inert option beside the
 * lumped values; without it (13.A) only the lumped values go. --leakage
 * (added 2026-11-12, plan 13.11 item 7, for 13.B) passes each test's leakage
 * from its FDS input (validation-data.mjs, lib/fds.mjs leakageOf) to the
 * solver as `leakage: [{area_m2, ...}]`, one entry per leak; 13.A runs
 * without it. A test whose input states no leak is passed an empty list,
 * which the solver takes as no leak (plan 13.11; until 2026-11-13 the option
 * was left out there, and the solver's default construction leak applied:
 * plan 13.16).
 *
 * --snap nearest (added 2026-11-13, plan 13.21, item 9) builds each grid with
 * the voxeliser's nearest-plane rule (voxelize.js snapNearest: every face to
 * its nearest cell plane, as FDS snaps an obstruction); the default, seal, is
 * the rule as before. It needs a voxeliser that has the rule: a --solver-rev
 * older than the item stops the suite at its start. The sealed-door rule
 * (lib/represented.mjs) builds each run's grid with the run's own rule.
 * Trees (added 2026-11-13, plan 13.22): a tree ends below its first pocket,
 * an open cell none of whose four horizontal neighbours is open
 * (lib/fds.mjs treeCells); each run lists, per tree, the cells dropped, where
 * the tree now ends and its column's snapped ceiling. --pockets keep reads
 * the trees as before 13.22 (for 13.22's check (a) and the control runs).
 *
 * --surface-ray-start (added 2026-11-13, plan 13.25, physics
 * item 10) starts a surface's rays on its emitting face (the solver's
 * surfaceRayStart: 1, off by default), and the ledger then records, beside
 * `radiated`, what the radiation stage's rays carry out of the grid
 * (radiatedOut) and the surface rays and the cells they cross (surfaceRays,
 * surfaceCrossings); null for a solver without them.
 *
 * --surface-emit-floor (added 2026-11-14, plan 13.26, physics item 11) lets a
 * surface emit from just above ambient (the solver's surfaceEmitFloor: 1, off
 * by default). It acts only with item 10, so the suite refuses it without
 * --surface-ray-start, and stops at its start if the solver at --solver-rev
 * has no item 11. The ledger then records, beside `radiated`, what surfaces
 * between ambient and their floor would have emitted (surfaceFloor), what the
 * cap held back (surfaceCapped) and the radiation stage's float32 round-off
 * in the emitting cells' own temperatures and in its deposits (radRoundoff:
 * own, deposits), in MJ to six significant figures (plan 13.26, decision 7).
 *
 * --burner-flame-rays (added 2026-11-15, plan 16.10, physics item 12) lets the
 * burner's radiant part leave from its flame (the solver's burnerFlameRays: 1,
 * off by default): each ray from a cell where its fuel burnt that step, in a
 * uniform direction, to the first surface or out of the grid. The suite stops
 * at its start if the solver at --solver-rev has no item 12. The ledger then
 * records, beside its entries, what the burner's rays carried out of the grid
 * (burnerRadiatedOut, MJ; plan 16.12, decision 6) and the burner's rays and
 * the cells they crossed (burnerRays, burnerCrossings). It enters no statistic.
 *
 * --flame-radiant-once (added 2026-11-15, plan 16.14, physics item 14) lets
 * the burner's flame radiate its radiant fraction once (the solver's
 * flameRadiantOnce: 1, off by default): the cells where its fuel burnt that
 * step emit nothing by Eq. 17, and its rays cross them without loss. Alone or
 * with --burner-flame-rays. The suite stops at its start if the solver at
 * --solver-rev has no item 14. The ledger then records, beside `radiated`,
 * what the flame's cells would have emitted (flameSilenced) and what their
 * soot would have taken of the burner's rays (flameCleared), in MJ to six
 * significant figures, and what the burner's rays carried out of the grid
 * (burnerRadiatedOut, MJ). It enters no statistic (plan 16.14, point 8; 16.15).
 *
 * --source-expansion (added 2026-11-16, plan 16.19, physics item 16) lets the
 * gas a source adds push out the gas it displaces (the solver's
 * sourceExpansion: 1, off by default; it acts with the solver's expansion),
 * and stops the suite at its start if the solver at --solver-rev has no item
 * 16. The ledger then records, beside `released`, the item's two tallies
 * (16.19 point 7): the moles the sources' changes added (sourceMoles, mol)
 * and the volume their moles asked the flow to carry out of open regions
 * (sourceVolume, m^3), and (plan 16.24 point 14) the volume of those moles
 * that the logarithm leaves to the density reset (sourceShortfall, m^3), to
 * six significant figures. They enter no statistic.
 *
 * --burnout-heat (added 2026-11-16, plan 16.33, physics item 18) gives the
 * heat of a call that burns a porous cell out to the cell's own gas, and
 * keeps a solid of no capacity from feeding the flame front (the solver's
 * burnoutHeat: 1, off by default). It stops at its start if the solver at
 * --solver-rev has no item 18. The ledger then records that heat
 * (burnoutHeat, MJ to six significant figures) and the cells that turned gas
 * (burnouts). No validation scene holds a porous cell, so it acts in none.
 *
 * --store-bead (added 2026-11-25, plan 16.61, item 3) stores what a
 * thermocouple bead's reading needs, for tools/calibration/bead-reading.mjs:
 * each second, at every cell of every tree and at every temperature point's
 * cell, the gas temperature, the gas speed at the cell's centre (from its six
 * faces) and the temperature of the nearest wall surface (run.series.bead;
 * beadStore below). It reads the state after each second and changes none:
 * every pair and every other entry is as without it, and without it the
 * output has no trace of it.
 *
 * --pressure-stats (added 2026-11-25, plan 16.61, item 1) records, per run,
 * what the pressure step did (run.pressure; lib/pressure.mjs): its two
 * settings as the solver holds them, the sweeps it used each step (mean,
 * largest, and the steps that used all it is allowed), and the largest
 * divergence error it left, max |div u - D| over the open cells in 1/s, D
 * being the expansion the step asked of the flow (the solver's expandUsed),
 * read from the solver's state after each step. It reads and changes
 * nothing, and enters no statistic; without the flag nothing is computed and
 * the output is as before. The settings themselves go through --solver, for
 * example --solver projection=500,projectionTolerance=1e-5. A grid with
 * porous cells, whose projection weights its faces, is given no divergence
 * (null).
 *
 * --store-species (added 2026-11-24, plan 16.54, the scope the user set that
 * evening) keeps in each run, under series.species, the model's gas
 * temperature (K), soot density (kg/m3), and CO, CO2, O2 and water vapour
 * (mass fractions, with the gas's moles per kg beside them for a wet or a
 * dry volume fraction), each
 * second, at each tree's head-height cells (the cells series.head keeps and
 * the cell the app reads at 1.8 m over the tree's floor) and at each gas
 * analyser's and smoke meter's own cells (a meter's path: the cells along
 * it), with the analysers a data file lists under `species` for storing only
 * (lib/species.mjs). It stores and judges nothing: no pair, statistic or
 * verdict comes of it, and without it the suite's output is as before.
 *
 * --gas-radiation (added 2026-11-16, plan 16.43, physics item 8, second
 * attempt) lets the gas's CO2 and H2O radiate (the solver's gasRadiation: 1,
 * off by default; CPU only). It needs --surface-ray-start and
 * --flame-radiant-once, and the gas radiation tables' file: the
 * repository's own (public/gas-radiation/gas-radiation-tables.f32; plan
 * 16.44, decision 7 as the user changed it), or --gas-tables FILE, or the
 * environment variable FLAMESCAPES_GAS_TABLES (tools/gas-radiation-tables.mjs
 * builds it). The suite stops at its start if any is missing or the solver
 * at --solver-rev has no such item. The ledger then records, beside
 * `radiated` and radiatedOut, the item's tallies, in MJ to six significant
 * figures but the counts (plan 16.43, point 19; check (k) 2): radFloor,
 * radCapped, radNegative, radShareNegative, gasRays, gasCrossings,
 * gasEmitters, surfaceFloor, surfaceCapped, flameSilenced, burnerRadiatedOut
 * and radRoundoff (own, deposits, burner). None enters a statistic.
 *
 * --oxygen-limit (added 2026-11-25, plan 16.61, item 4) puts an oxygen limit
 * in gas combustion (the solver's oxygenLimit: 1, off by default; CPU only):
 * no burning in a cell whose oxygen is under FDS's limit for the fuel at the
 * cell's temperature. The burner's fuel then carries the test fuel's name
 * (fdsFuel), so that the solver takes that fuel's constants. The suite stops
 * at its start if the solver at --solver-rev has no such item. Without the
 * flag the suite's output is as before.
 *
 * --two-step-co (added 2026-11-25, plan 16.61, item 5) burns the burner's
 * fuel in two steps (the solver's twoStepCO: 1, off by default; CPU only):
 * first to CO, soot and water, then the CO and soot beyond the fuel's final
 * yields to CO2 with the oxygen left. The solver's CO and soot fields hold
 * the intermediate products' CO and soot with the rest, so every reading of
 * them (the soot points, the smoke meters, a stored CO) includes them. Each
 * run then records, under burner, the heat step 2 gave (stepTwoMJ) and the
 * radiant part of it that left with the burner's rays (lateRadiantMJ). The
 * suite stops at its start if the solver at --solver-rev has no such item.
 * Without the flag the suite's output is as before.
 */
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../..");
const CORE = path.join(ROOT, "topologicpy-web-frontend/src/core");

/**
 * Per dataset, fixed before the baseline (plan section 12): the run's
 * length, the cells it is run on by default, and whether it is steady.
 *   - steckler: 300 s, the 200 to 300 s mean against the tests' steady state
 *     (as steckler-checks.mjs; the tests ran 30 min);
 *   - nbs: 900 s, the burner's whole steady burn (FDS's windows 0 to 900 s
 *     for the layer temperature, 300 to 900 s for its depth);
 *   - nistnrc: 600 s (the tests ran 20 to 25 min at full heat release; a
 *     1500 s run on 0.20 m cells would take over an hour), so its windows end
 *     at 600 s; not run on 0.20 m cells by default (about 90,000 cells:
 *     about 50 min a test);
 *   - wtc: 600 s, or the burner's end plus 30 s if sooner; not run on 0.20 m
 *     cells by default (2 to 3.2 MW on about 21,000 cells: about 60 min a test).
 */
export const PLAN = Object.freeze({
  steckler: { horizon: () => 300, steadyFrom: 200 },
  nbs: { horizon: () => 900 },
  nistnrc: { horizon: () => 600, skipCells: [0.2] },
  wtc: { horizon: (t) => Math.min(600, Math.ceil(lastBurning(t.burner.hrrW)) + 30), skipCells: [0.2] },
  // Added 2026-11-12 (plan section 12.9): 600 s; about 78,000 cells on 0.20 m, so not run there by default.
  atf: { horizon: () => 600, skipCells: [0.2] },
  // Added 2026-11-12 (plan 13.2 item 3): each test's own run, ignition to the first of Burner Off, a door or
  // fan event, the file's end and 900 s (validation-data.mjs fsri).
  fsri: { horizon: (t) => t.horizon },
  // Added 2026-11-12 (plan 13.2 item 6): each fire's first interval, to its end (validation-data.mjs ulnist).
  ulnist: { horizon: (t) => t.horizon },
  // Added 2026-11-12 (plan 13.2 item 8): to the end of the guide's first window (validation-data.mjs fse).
  fse: { horizon: (t) => t.horizon },
  // Added 2026-11-13 (plan 15.4; prepared, held out, not yet run): fsri's run with Suppression in Burner Off's
  // place (validation-data.mjs fsriChairs); its data file lists the choices to record in the plan before a run.
  "fsri-chairs": { horizon: (t) => t.horizon },
  // Added 2026-12-08 (egress-calibration-plan-2026-12-06.md, Addendum 1, Stage V smoke):
  "fm-datacenter": { horizon: (t) => t.horizon ?? 1000, skipCells: [0.2] },
  hasenheide: { horizon: (t) => t.horizon ?? 600, skipCells: [0.2] },
  "faa-cargo": { horizon: (t) => t.horizon ?? 180 },
});

/** The independent test series and what makes each independent (plan section 12). */
export const SERIES = Object.freeze({
  steckler: "NBS 1980 to 1981, Steckler, Quintiere, Rinkinen; small room doorway flows",
  nbs: "NBS 1985, Peacock, Davis, Babrauskas; three-room suite with a corridor",
  nistnrc: "NIST 2003, Hamins et al. for the US NRC; large compartment (shares NIST's large fire laboratory and lead with wtc)",
  wtc: "NIST 2004, Hamins et al. for the WTC investigation; spray-burner compartment (shares the laboratory and lead with nistnrc)",
  atf: "ATF Fire Research Laboratory 2008, Sheppard; two corridors joined by a stairwell (a federal laboratory other than NIST)",
  fsri: "UL FSRI 2018, Willi et al.; gas burners in a 3.66 m room with one door (a laboratory other than NIST and ATF; a box scene, no FDS input)",
  ulnist: "NIST at UL 2012, Opert; gas fires in a 6.1 x 4.3 m room with a door and ceiling vents, first interval (NIST's fire fighting group; UL's building)",
  fse: "NIST 2008, Lock et al.; an ISO 9705 room, the tests with doors of 0.4 m or more, first window",
  "fsri-chairs": "UL FSRI 2018, Willi et al.; one upholstered chair or sofa in fsri's room, door open, its measured heat release prescribed (fsri's laboratory and room: a series, no new laboratory; plan 15.4)",
  "fm-datacenter": "FM Global / FPRF 2014; 4 propylene fires in a 78/265 ACH forced-airflow data center mockup (Stage V calibration; physical caveats in data file)",
  hasenheide: "BCL/VIB Leipzig 2025-2026, Osburg et al.; 14 heptane fires in a three-room apartment, 2.3 m LEM paths (Stage V held out; CC BY 4.0)",
  "faa-cargo": "FAA 2003-2008, Blake and Suo-Anttila; 3 mixed-polymer fires in a B707 cargo hold, 6 transmission paths (Stage V second held-out set)",
});

/**
 * The laboratory of each series (plan section 13.1): NBS and NIST count as
 * one. The verdict counts series (12.6); the laboratories of the in-band
 * series are reported beside it.
 */
export const LAB = Object.freeze({ steckler: "NBS/NIST", nbs: "NBS/NIST", nistnrc: "NBS/NIST", wtc: "NBS/NIST", atf: "ATF", fsri: "UL FSRI", ulnist: "NBS/NIST", delco: "NBS/NIST", fse: "NBS/NIST", "fsri-chairs": "UL FSRI", "fm-datacenter": "FM Global", hasenheide: "BCL/VIB", "faa-cargo": "FAA" });

/** Laboratories a "calibrated" needs among its in-band series (2026-12-18; before, series were counted). */
export const GRID_RULE = process.env.SUITE_GRID_RULE !== "0";
export const WET_SPECIES = process.env.SUITE_WET_SPECIES === "1";
export const MIN_LABS = Number(process.env.SUITE_MIN_LABS ?? 2);

/** Which sigma_E (lib/stats.mjs SIGMA_E) each quantity takes. */
// doorMassFlow takes the velocity's 0.08: the guide gives none for a mass flow (this project's assumption, 2026-11-12).
// soot (a mass fraction) takes the smoke's 0.12: the guide gives none for it (this project's assumption, 2026-11-12).
const SIGMA_KEY = { hglTemperature: "hglTemperature", hglDepth: "hglDepth", ceilingJet: "ceilingJet", o2: "o2", co2: "co2", smoke: "smoke", doorVelocity: "velocity", doorVelocityCell: "velocity", neutralPlane: "neutralPlane", headTemperature: "headTemperature", doorMassFlow: "velocity", soot: "smoke" };

/**
 * The verdict, fixed before the baseline (plan section 12): per quantity and
 * cell, a dataset is "in band" when its own statistics (its tests and
 * devices) lie within this project's calibrated band (the 2026-11-08 plan's,
 * on the FDS Validation Guide's statistics; the guide defines no band) and none of its runs at that cell
 * stopped; the quantity is "calibrated" on that cell when at least three
 * datasets are in band and all datasets pooled lie within the band too;
 * "indicative" when the pooled statistics lie within the indicative band;
 * otherwise "not calibrated".
 */
export const VERDICT = "calibrated on a cell: at least three independent datasets each within this project's calibrated band (2026-11-08 plan, section 8, on the FDS Validation Guide's statistics: 0.8 <= delta <= 1.25, sigmaM <= 0.35) with none of their runs stopped, and the pooled pairs within that band too; indicative: pooled within 0.67 <= delta <= 1.5, sigmaM <= 0.5; otherwise not calibrated";

/**
 * The claim rule of wiki/research/fire-calibration-claim-protocol-2026-11-12.md,
 * section 4 (written before the held-out results), reported beside VERDICT:
 * calibrated when within the calibrated band in at least three datasets that
 * measure the quantity and outside the indicative band in none; indicative
 * when within the indicative band in at least two; otherwise not calibrated
 * (or when fewer than two datasets measure it). A dataset with a stopped run
 * on that cell counts as outside the indicative band (this suite's reading).
 */
export const CLAIM = "claim protocol 2026-11-12, section 4: calibrated if in the calibrated band in >= 3 datasets and outside the indicative band in none; indicative if in the indicative band (or better) in >= 2; else not calibrated; a dataset with a stopped run counts as outside";

const lastBurning = (table) => {
  let t = 0;
  for (const [s, q] of table) if (q > 0) t = s;
  return Math.min(t, 1e5);
};

// ================================================================ worker

async function runCase(c) {
  // The solver as snapshot at the suite's start (main: snapshotCore), so every run uses the same code.
  const core = c.core || CORE;
  const F = await import(pathToFileURL(path.join(core, "flamescapes.js")).href);
  const R = await import(pathToFileURL(path.join(core, "flamescapesRun.js")).href);
  const FC = await import(pathToFileURL(path.join(core, "fireClasses.js")).href);
  const VX = await import(pathToFileURL(path.join(core, "voxelize.js")).href);
  const L = await import("./lib/fds.mjs");
  const S = await import("./lib/stats.mjs");
  const t0 = performance.now();
  const { test: T, h, horizon, dataset } = c;
  const geo = { ...T.geometry, fire: [] };
  const G = L.gridFor(geo, h, VX, { snap: c.snap, ...(c.shift ? { shift: c.shift } : {}), ...(c.strictSeal ? { strictSeal: true } : {}) });
  const { grid, solid } = G;
  const KELVIN = 273.15;
  const Ta = T.ambientC + KELVIN;

  // The walls (plan section 12): each solid cell takes its slot of the test's own surfaces
  // (validation-data.mjs materialsOf), and each slot the surface's areal heat capacity over
  // the cell (rho = sum rho L / h), its exposed layer's conductivity and emissivity.
  let inert = null, wallCells = null;
  if (c.walls !== "stone" && T.materials) {
    const M = VX.MATERIALS;
    const slots = T.materials.slots;
    wallCells = [0, 0, 0];
    for (let k = 0; k < grid.nz; k += 1) for (let j = 0; j < grid.ny; j += 1) for (let i = 0; i < grid.nx; i += 1) {
      const cc = G.at(i, j, k);
      const f = G.fraction[cc * M];
      if (!(f > 0)) continue;
      const [x, y, z] = G.centre(i, j, k);
      let slot = 0;
      for (const r of T.materials.rules) {
        const inBox = !r.xb || (x >= r.xb[0] - h && x <= r.xb[1] + h && y >= r.xb[2] - h && y <= r.xb[3] + h && z >= r.xb[4] - h && z <= r.xb[5] + h);
        if (inBox && (!r.floor || z < G.bbox[4])) {
          slot = r.slot;
          break;
        }
      }
      if (slot) {
        G.fraction[cc * M] = 0;
        G.fraction[cc * M + slot] += f;
      }
      if (solid[cc]) wallCells[slot] += 1;
    }
    inert = [0, 1, 2].map((q) => {
      const m = slots[q] || slots[0];
      const lumped = { rho: m.arealMass / h, c: m.c, k: m.k, eps: m.eps };
      // --wall-layers (13.B): the wall's real layers too, exposed layer first, for a solver that conducts through them.
      return c.wallLayers && m.layers?.length ? { ...lumped, layers: m.layers.map((l) => ({ thickness: l.thickness, rho: l.rho, c: l.c, k: l.k })) } : lumped;
    });
  }

  // The burner: the app's design-fire burner over the test's burner area.
  // The burner's base column: over its centre, or the nearest open one on its footprint (lib/fds.mjs burnerBase).
  const base = L.burnerBase(G, T.burner, c.strictSeal ? { strictSeal: true } : undefined);
  if (!base.cells.length) throw new Error(`${c.id}: no open cell over the burner`);
  const cell0 = base.cells[0].c;
  const A = FC.fuelsFor("A").ignitionFuel;
  // The test fuel's heat of combustion and yields (plan 12.9); --fuel app keeps the class A fuel with its
  // CO2 yield set to the test fuel's CO2 per joule (the rule of the runs before 2026-11-12, 12.3).
  const fuel = c.fuelRule !== "app" && T.fuel
    ? { heatOfCombustion: T.fuel.heatOfCombustion, yields: { co2: T.fuel.yields.co2, co: T.fuel.yields.co ?? 0, soot: T.fuel.yields.soot ?? 0 }, embers: false, ignitionTemperature: A.ignitionTemperature, ...(c.oxygenLimit && T.fuel.name ? { fdsFuel: T.fuel.name } : {}) }
    : T.co2PerJ ? { ...A, yields: { ...A.yields, co2: T.co2PerJ * A.heatOfCombustion } } : A;
  const spec = R.itemBurner(grid, solid, cell0, { alpha: 0.0117, item: { area: T.burner.area, mass: 1 }, fuel });
  spec.hrr = T.burner.hrrW;
  spec.design = null;
  // The test's radiant fraction along the burner's rays (plan 12.9, amendment 8): the FDS input's, or
  // FDS's default for its fuel. --fuel app keeps the app's design-fire burner (radiant fraction 0).
  if (c.fuelRule !== "app" && T.burner.radiantFraction != null) {
    spec.radiantFraction = T.burner.radiantFraction;
    spec.rays = 16;
  }
  const INERT_FUEL = { heatOfCombustion: 17.5e6, yields: { co2: 1.27, co: 0.004, soot: 0.015 }, embers: false, ignitionTemperature: 300 };
  const scene = { grid, fraction: G.fraction, solid, contents: { cells: [], masses: [] }, ignition: null, pilot: null, burner: spec, fuels: { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL } };
  // --leakage (13.B): each leak the FDS input states, one entry each (the option's name is provisional).
  // An input that states none gives an empty list, so the room has no leak (plan 13.11 and 13.16).
  const leakage = !c.leakage
    ? null
    : !T.leakage
    ? []
    : [
        ...T.leakage.zones.map((z) => ({ area_m2: z.area_m2, referencePressure_Pa: z.referencePressure_Pa, pressureExponent: z.pressureExponent, toZone: z.to, source: "ZONE LEAK_AREA" })),
        ...T.leakage.hvac.filter((v) => v.area_m2 != null).map((v) => ({ area_m2: v.area_m2, ventXb: v.ventXb, to: v.vent2, source: `HVAC ${v.type || "leak"} '${v.id}'` })),
      ];
  // --surface-ray-start (plan 13.25, item 10): a surface's rays start on its emitting face.
  const surfaceRayStart = c.surfaceRayStart ? { surfaceRayStart: 1 } : {};
  // --surface-emit-floor (plan 13.26, item 11): with item 10, surfaces emit from just above ambient.
  const surfaceEmitFloor = c.surfaceEmitFloor ? { surfaceEmitFloor: 1 } : {};
  // --burner-flame-rays (plan 16.10, item 12): the burner's radiant part leaves from its flame.
  const burnerFlameRays = c.burnerFlameRays ? { burnerFlameRays: 1 } : {};
  // --flame-radiant-once (plan 16.14, item 14): the flame radiates its radiant fraction once.
  const flameRadiantOnce = c.flameRadiantOnce ? { flameRadiantOnce: 1 } : {};
  // --source-expansion (plan 16.19, item 16): the gas a source adds pushes out the gas it displaces.
  const sourceExpansion = c.sourceExpansion ? { sourceExpansion: 1 } : {};
  // --burnout-heat (plan 16.33, item 18): burn-out's last heat to the cell's gas.
  const burnoutHeat = c.burnoutHeat ? { burnoutHeat: 1 } : {};
  // --gas-radiation (plan 16.43, item 8, second attempt): the gas's CO2 and H2O radiate; the tables are read only then.
  const gasRadiation = c.gasRadiation ? { gasRadiation: 1 } : {};
  // --burner-vapour (FDS work list, 2026-12-01): the burner's unburnt fuel becomes vapour in its cells.
  const burnerVapour = c.burnerVapour ? { burnerVapour: 1 } : {};
  // --vapour-mixing (2026-12-02): with --burner-vapour, the vapour burns at least at FDS's mixing rate.
  const vapourMixing = c.vapourMixing ? { vapourMixing: 1 } : {};
  // --oxygen-limit (plan 16.61, item 4): no gas fuel burns under its oxygen limit.
  const oxygenLimit = c.oxygenLimit ? { oxygenLimit: 1 } : {};
  // --two-step-co (plan 16.61, item 5): the burner's fuel burns to CO first, then to its final yields.
  const twoStepCO = c.twoStepCO ? { twoStepCO: 1 } : {};
  const gasTables = c.gasRadiation ? { gasTables: (await import(pathToFileURL(path.join(core, "gasRadiation.js")).href)).gasTablesFrom(readFileSync(c.gasTables)) } : {};
  const sim = F.createSolver(scene, { contentsFuel: INERT_FUEL, ignitionFuel: INERT_FUEL, seed: 1, ambient: Ta, ...(inert ? { inert } : {}), ...(leakage ? { leakage } : {}), ...surfaceRayStart, ...surfaceEmitFloor, ...burnerFlameRays, ...flameRadiantOnce, ...gasRadiation, ...gasTables, ...sourceExpansion, ...burnoutHeat, ...oxygenLimit, ...twoStepCO, ...burnerVapour, ...vapourMixing, ...c.solver });
  // Whether the solver took the walls' materials (a solver without options.inert keeps its stone).
  let wallCheck = null;
  if (inert) {
    const wc = solid.findIndex((s0) => s0 === 1);
    const f = Array.from({ length: VX.MATERIALS }, (_, m) => G.fraction[wc * VX.MATERIALS + m]);
    const expect = f.reduce((a, x, m) => a + (m < 3 ? x * inert[m].rho * inert[m].c * h ** 3 : 0), 0);
    wallCheck = { honoured: Math.abs(sim.inertC[wc] - expect) <= 1e-6 * expect, cellHeatCapacity: +sim.inertC[wc].toFixed(1), expected: +expect.toFixed(1) };
  }

  // The instruments on the grid; after the first second they keep only cells of the fire's
  // connected gas (the solver's regions): the solver can seal a thin element's straddled row
  // and leave open pockets the hot gas never reaches (steckler-checks.mjs, 2026-11-12).
  // A tree reads every open cell of its column below the test's nominal ceiling, skipping solid
  // ones (lib/fds.mjs treeCells; fixed 2026-11-12 after WTC's west tree on 0.27 m cells stopped at a
  // bracket sealed into two cells at 2.97 m, 0.8 m under the ceiling).
  // A tree ends below its first pocket (plan 13.22; --pockets keep for the trees as before): `all` is its kept cells.
  let trees = (T.trees || []).map((tr) => {
    const t = L.treeCells(G, tr.x, tr.y, (tr.z0 ?? 0) + tr.H, tr.z0 ?? null, { pockets: c.pockets });
    return { ...tr, all: t.cells, pocket: { dropped: t.dropped, midTree: t.midTree, ceiling: L.column(G, tr.x, tr.y, tr.z0 ?? null).top } };
  });
  let points = (T.points || []).map((p) => ({ ...p, cell: null }));
  let door = T.door ? { col: L.column(G, T.door.x, T.door.y, null) } : null;
  const uAt = (i, j, k) => i + (grid.nx + 1) * (j + grid.ny * k);
  // Opening probes (13.2 items 4, 5): the connected open cell nearest each; FDS x, y, z are the solver's i, k, j.
  let probes = (T.probes || []).map((p) => ({ ...p, cell: null }));
  const vAt = (i, j, k) => i + grid.nx * (j + (grid.ny + 1) * k);
  const wAt = (i, j, k) => i + grid.nx * (j + grid.ny * k);
  const along = (axis, { i, j, k }) =>
    axis === "x" ? 0.5 * (sim.u[uAt(i, j, k)] + sim.u[uAt(i + 1, j, k)]) : axis === "z" ? 0.5 * (sim.v[vAt(i, j, k)] + sim.v[vAt(i, j + 1, k)]) : 0.5 * (sim.w[wAt(i, j, k)] + sim.w[wAt(i, j, k + 1)]);
  // The door's faces (13.2 item 5): the x faces nearest its plane whose cells' centres lie in the opening.
  let doorFlow = null;
  let region = null;
  // The connected open cells test of connect(), kept for --store-species (plan 16.54).
  let connected = null;
  // --store-bead (plan 16.61, item 3): the temperature devices' cells, each with its nearest wall surface.
  // A wall surface is a solid cell's face onto a connected open cell; its distance from a device is from the
  // device's cell centre to the face's centre; the nearest faces (those within 1 mm of the least distance)
  // are kept, and their mean temperature is read each second. A face's temperature is the solver's own
  // (flamescapes.js surfaceTemperature): the one-dimensional wall's end node when the face is on the wall's
  // normal, else the solid cell's Ts. With no such face in the grid the device has none (wall: NaN).
  let bead = null;
  // FLAMESCAPES_DIAG=<room box x0,x1,y0,y1,z0,z1 in FDS m> (diagnostic, 2026-11-30, uncommitted): the walls
  // facing the room (layered or lumped, how thick), every open face between the room box and the outside,
  // the heat through each, and the door's profile at set times. Written to <json>.diag.json.
  const DIAG_BOX = process.env.FLAMESCAPES_DIAG ? process.env.FLAMESCAPES_DIAG.split(",").map(Number) : null;
  let diag = null;
  let lineDiag = null;
  const DIRS6 = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  const ijk = (cc) => [cc % grid.nx, Math.floor(cc / grid.nx) % grid.ny, Math.floor(cc / (grid.nx * grid.ny))];
  const beadStore = (ok) => {
    const faces = [];
    for (let n = 0; n < sim.N; n += 1) {
      if (sim.kind[n] !== F.SOLID) continue;
      const [a, b, e] = ijk(n);
      for (let d = 0; d < 6; d += 1) {
        const ii = a + DIRS6[d][0], jj = b + DIRS6[d][1], kk = e + DIRS6[d][2];
        if (ii < 0 || jj < 0 || kk < 0 || ii >= grid.nx || jj >= grid.ny || kk >= grid.nz) continue;
        if (!ok(G.at(ii, jj, kk))) continue;
        // From the open cell the solid lies in direction d ^ 1: the wall's node on that side, if d is its normal.
        const W = sim.wall, w = W?.index ? W.index[n] : -1;
        const g = d ^ 1;
        const node = w >= 0 && g >> 1 === (W.meta[w] & 3) ? w * W.n + (g & 1 ? W.n - 1 : 0) : -1;
        faces.push({ n, node, x: a + 0.5 * DIRS6[d][0], y: b + 0.5 * DIRS6[d][1], z: e + 0.5 * DIRS6[d][2] });
      }
    }
    const device = (cc) => {
      const [i, j, k] = ijk(cc);
      let least = Infinity;
      const dist = faces.map((f) => {
        const r = h * Math.hypot(f.x - i, f.y - j, f.z - k);
        if (r < least) least = r;
        return r;
      });
      const near = faces.filter((_, q) => dist[q] <= least + 1e-3);
      return { c: cc, i, j, k, near, distance: near.length ? +least.toFixed(3) : null, T: [], speed: [], wall: [] };
    };
    return {
      trees: trees.map((tr) => ({ id: tr.id, z: Array.from(tr.z), modelH: tr.modelH, end: tr.end, cells: tr.cells.map(device) })),
      points: points.filter((p) => p.cell && !["o2", "co2", "smoke", "soot"].includes(p.quantity)).map((p) => ({ id: p.id, quantity: p.quantity, cells: [device(p.cell.c)] })),
    };
  };
  const beadRead = () => {
    for (const dev of [...bead.trees, ...bead.points]) {
      for (const q of dev.cells) {
        const us = 0.5 * (sim.u[uAt(q.i, q.j, q.k)] + sim.u[uAt(q.i + 1, q.j, q.k)]);
        const vs = 0.5 * (sim.v[vAt(q.i, q.j, q.k)] + sim.v[vAt(q.i, q.j + 1, q.k)]);
        const ws = 0.5 * (sim.w[wAt(q.i, q.j, q.k)] + sim.w[wAt(q.i, q.j, q.k + 1)]);
        let sum = 0;
        for (const f of q.near) sum += f.node >= 0 ? sim.wall.T[f.node] : sim.Ts[f.n];
        q.T.push(sim.T[q.c]);
        q.speed.push(Math.hypot(us, vs, ws));
        q.wall.push(q.near.length ? sum / q.near.length : NaN);
      }
    }
  };
  const connect = () => {
    const home = cell0;
    const reg = sim.topo?.region;
    let inHome;
    if (reg && reg.length === sim.N) inHome = (cc) => reg[cc] === reg[home];
    else {
      // The open cells joined to the burner through open faces (if the solver keeps no regions).
      const seen = new Uint8Array(sim.N);
      const stack = [home];
      seen[home] = 1;
      while (stack.length) {
        const cc = stack.pop();
        const i = cc % grid.nx, j = Math.floor(cc / grid.nx) % grid.ny, k = Math.floor(cc / (grid.nx * grid.ny));
        for (const [a, b, e] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
          const ii = i + a, jj = j + b, kk = k + e;
          if (ii < 0 || jj < 0 || kk < 0 || ii >= grid.nx || jj >= grid.ny || kk >= grid.nz) continue;
          const n = G.at(ii, jj, kk);
          if (!seen[n] && sim.kind[n] !== F.SOLID) (seen[n] = 1), stack.push(n);
        }
      }
      inHome = (cc) => seen[cc] === 1;
    }
    const ok = (cc) => sim.kind[cc] !== F.SOLID && inHome(cc);
    connected = ok;
    trees = trees.map((tr) => {
      const kept = tr.all.filter((q) => ok(q.c));
      const floor = kept.length ? kept[0].z - h / 2 : 0;
      const top = kept.length ? kept[kept.length - 1].z + h / 2 : 0;
      // Where the tree ends when a pocket was dropped (plan 13.22), over the model floor: a head-height device above it is compared with nothing.
      const end = tr.pocket.dropped.length && tr.all.length ? tr.all[tr.all.length - 1].z + h / 2 - floor : null;
      return { ...tr, dropped: tr.all.length - kept.length, modelH: top - floor, z: kept.map((q) => q.z - floor), cells: kept.map((q) => q.c), end };
    });
    points = points.map((p) => {
      const cell = L.deviceCell(G, p.x, p.y, p.z, ok);
      if (!p.path) return { ...p, cell };
      // A light path: the connected open cells it crosses, sampled at nine points along it.
      const cells = new Set();
      for (let q = 0; q <= 8; q += 1) {
        const [a, b] = p.path;
        const d = L.deviceCell(G, a[0] + ((b[0] - a[0]) * q) / 8, a[1] + ((b[1] - a[1]) * q) / 8, a[2] + ((b[2] - a[2]) * q) / 8, ok);
        if (d) cells.add(d.c);
      }
      return { ...p, cell, pathCells: [...cells] };
    });
    if (door) {
      const d = door.col;
      const kept = d.cells.filter((q) => ok(q.c));
      door.faces = kept.map((q) => [uAt(d.i, q.j, d.k), uAt(d.i + 1, q.j, d.k)]);
      // Heights over the room's floor (a window's column starts at its sill).
      door.z = kept.map((q) => q.z - G.bbox[4]);
      door.sill = kept.length ? kept[0].z - h / 2 - G.bbox[4] : null;
      door.soffit = kept.length ? kept[kept.length - 1].z + h / 2 - G.bbox[4] : null;
      // The opening's modelled width: the connected open cells across it at its middle height.
      const jm = kept.length ? kept[kept.length >> 1].j : 0;
      let w = 0;
      for (let k = 0; k < grid.nz; k += 1) if (ok(G.at(d.i, jm, k))) w += 1;
      door.width = w * h;
    }
    probes = probes.map((p) => ({ ...p, cell: L.deviceCell(G, p.x, p.y, p.z, ok) }));
    if (T.doorFlow) {
      const f = T.doorFlow;
      const faces = [];
      if (f.axis === "y") {
        // A door in a wall facing FDS y (diagnostic, 2026-11-30): the solver's k faces (FDS y is the solver's k).
        const kF = Math.round((f.plane - grid.origin[2]) / h);
        for (let j = 0; j < grid.ny; j += 1) for (let i = 0; i < grid.nx; i += 1) {
          const [x, , z] = G.centre(i, j, kF);
          if (x < f.x[0] || x > f.x[1] || z < f.z[0] || z > f.z[1] || kF < 1 || kF >= grid.nz) continue;
          const a = G.at(i, j, kF - 1), b = G.at(i, j, kF);
          if (!ok(a) || !ok(b)) continue;
          faces.push({ w: wAt(i, j, kF), outside: f.inward > 0 ? a : b, inside: f.inward > 0 ? b : a });
        }
        doorFlow = { faces, inward: f.inward, area: faces.length * h * h, plane: grid.origin[2] + kF * h, axis: "y" };
      } else {
        const iF = Math.round((f.plane - grid.origin[0]) / h);
        for (let k = 0; k < grid.nz; k += 1) for (let j = 0; j < grid.ny; j += 1) {
          const [, y, z] = G.centre(iF, j, k);
          if (y < f.y[0] || y > f.y[1] || z < f.z[0] || z > f.z[1] || iF < 1 || iF >= grid.nx) continue;
          const a = G.at(iF - 1, j, k), b = G.at(iF, j, k);
          if (!ok(a) || !ok(b)) continue;
          // inward +1: +x leads into the room, so the cell at iF - 1 is outside.
          faces.push({ u: uAt(iF, j, k), outside: f.inward > 0 ? a : b, inside: f.inward > 0 ? b : a });
        }
        doorFlow = { faces, inward: f.inward, area: faces.length * h * h, plane: grid.origin[0] + iF * h };
      }
    }
    if (DIAG_BOX) {
      const [bx0, bx1, by0, by1, bz0, bz1] = DIAG_BOX;
      const inBox = (cc) => {
        const [x, y, z] = G.centre(...ijk(cc));
        return x > bx0 && x < bx1 && y > by0 && y < by1 && z > bz0 && z < bz1;
      };
      // FDS-axis name of a solver direction d: solver i, j, k are FDS x, z, y.
      const NAME = ["+x", "-x", "+z", "-z", "+y", "-y"];
      const walls = {}, openings = [];
      for (let cc = 0; cc < sim.N; cc += 1) {
        if (!ok(cc) || !inBox(cc)) continue;
        const [a0, b0, e0] = ijk(cc);
        for (let d = 0; d < 6; d += 1) {
          const ii = a0 + DIRS6[d][0], jj = b0 + DIRS6[d][1], kk = e0 + DIRS6[d][2];
          if (ii < 0 || jj < 0 || kk < 0 || ii >= grid.nx || jj >= grid.ny || kk >= grid.nz) { openings.push({ dir: NAME[d], cell: cc, edge: true }); continue; }
          const n = G.at(ii, jj, kk);
          if (sim.kind[n] === F.SOLID) {
            let thick = 0;
            for (let q = 1; q < 50; q += 1) {
              const i2 = a0 + q * DIRS6[d][0], j2 = b0 + q * DIRS6[d][1], k2 = e0 + q * DIRS6[d][2];
              if (i2 < 0 || j2 < 0 || k2 < 0 || i2 >= grid.nx || j2 >= grid.ny || k2 >= grid.nz) { thick = `${thick}+edge`; break; }
              if (sim.kind[G.at(i2, j2, k2)] !== F.SOLID) break;
              thick += 1;
            }
            const W = sim.wall, w = W?.index ? W.index[n] : -1;
            const layered = w >= 0 && d >> 1 === (W.meta[w] & 3);
            const key = `${NAME[d]} thick ${thick} ${layered ? "layered" : "lumped"}`;
            walls[key] = (walls[key] || 0) + 1;
          } else if (!inBox(n)) {
            const [x, y, z] = G.centre(ii, jj, kk);
            openings.push({ dir: NAME[d], inside: cc, outside: n, d, at: [+x.toFixed(2), +y.toFixed(2), +z.toFixed(2)], heatMJ: 0, massKg: 0 });
          }
        }
      }
      diag = { box: DIAG_BOX, wallFaces: walls, openings, door: {} };
      // Where the burner may burn its fuel: its breadth-first reach, the cells outside the room box, by distance.
      const B = sim.burner;
      if (B && B.reach) diag.reachOutside = Array.from(B.reach).map((cc, q) => ({ cc, d: B.reachDist[q] })).filter(({ cc }) => !inBox(cc)).map(({ cc, d }) => ({ d, at: G.centre(...ijk(cc)).map((v) => +v.toFixed(2)) }));
      if (B) diag.burner = { cells: B.cells?.length, reach: B.reach?.length, h: B.h, diameterUsed: B.diameterUsed };
    }
    if (c.storeBead) bead = beadStore(ok);
    let n = 0;
    for (let cc = 0; cc < sim.N; cc += 1) if (ok(cc)) n += 1;
    region = { source: reg && reg.length === sim.N ? "solver regions" : "flood fill", openCells: n };
  };
  const MOLAR = F.MOLAR, NS = F.NS, SP = F.SPECIES, MN2 = 0.028014;
  const moleFraction = (c0, s) => {
    let inv = 0, rest = 1;
    for (let q = 0; q < NS; q += 1) {
      const y = sim.Y[c0 * NS + q];
      inv += y / MOLAR[q];
      rest -= y;
    }
    inv += Math.max(0, rest) / MN2;
    return sim.Y[c0 * NS + s] / MOLAR[s] / inv;
  };
  // Audit D.1: gas analysers sample through a dryer, so O2 and CO2 compare on a dry basis,
  // x / (1 - x_H2O), unless a point is marked wet or SUITE_WET_SPECIES=1 restores the wet reading.
  const dryFraction = (c0, s, p) => {
    const x = moleFraction(c0, s);
    if (p.wet || WET_SPECIES) return x;
    return x / Math.max(1e-6, 1 - moleFraction(c0, SP.H2O));
  };
  const x0O2 = (() => {
    const y = 0.232;
    return y / 0.032 / (y / 0.032 + (1 - y) / MN2);
  })();

  // --store-species (plan 16.54): lib/species.mjs, loaded only then; `species` stays null without the switch.
  const SPC = c.storeSpecies ? await import("./lib/species.mjs") : null;
  let species = null;
  // Each second's readings, from the end of the first second (when the devices are connected).
  const seconds = [];
  let treeT = [], pointV = [], probeV = [];
  const flowIn = [], flowOut = [], flowHeatOut = [];
  const doorU = [];
  let speed = 0, mostSubsteps = 1, health = null, peakSpeed = 0;
  // Where the fire's heat is, about ten times a run (MJ; the model's own, no measurement, for the diagnosis
  // of plan 13.15): released by the burner, radiated, held by the gas above ambient (the health guard's
  // sum over the whole grid), held by the inert solids (their capacity by their mean rise), carried out
  // of the grid's sides, and leaked from sealed regions (kg, and MJ at the gas's own temperature). With
  // a surface's rays starting on its face (plan 13.25, item 10), also what the radiation stage's rays
  // carried out of the grid (radiatedOut) and the surface rays and the cells they crossed. With
  // surfaces emitting from just above ambient (plan 13.26, item 11), also beside `radiated` what
  // surfaces below their floor would have emitted, what the cap held back, and the stage's float32
  // round-off (MJ to six significant figures). With the burner's rays from its flame (plan 16.10, item 12),
  // also what they carried out of the grid (burnerRadiatedOut) and the burner's rays and the cells they
  // crossed. With the flame radiating its radiant fraction once (plan 16.14, item 14), also beside `radiated`
  // what the flame's cells would have emitted (flameSilenced) and what their soot would have taken of the
  // burner's rays (flameCleared), MJ to six significant figures, and burnerRadiatedOut.
  // With the gas a source adds pushing out the gas it
  // displaces (plan 16.19, item 16), also beside `released` the moles the sources added (mol), the
  // volume their moles asked of the flow in open regions (m^3) and the volume the logarithm leaves to
  // the density reset (m^3, plan 16.24 point 14), to six significant figures. With the gas's
  // radiation (plan 16.43, item 8, second attempt), also the item's tallies (gasTallies below). It reads
  // the state after a step and changes none;
  // null where the pinned solver keeps no such count.
  const ledger = [];
  const ledgerEvery = Math.max(1, Math.round(horizon / 10));
  const MJ = (x) => (Number.isFinite(x) ? +(x / 1e6).toFixed(4) : null);
  const MJs = (x) => (Number.isFinite(x) ? +(x / 1e6).toPrecision(6) : null);
  const dt = sim.P.dt;
  // --pressure-stats (plan 16.61, item 1): the pressure step's sweeps and the divergence error it leaves, read
  // after each step (the projection is the step's last stage, so the flow and expandUsed are as it left them).
  const pstat = c.pressureStats ? (await import("./lib/pressure.mjs")).pressureRecorder(sim, grid, h, F) : null;
  const built = performance.now();
  for (let k = 0; k < horizon; k += 1) {
    const end = k + 1;
    const substeps = F.substepsFor(sim.P, h, speed, dt);
    mostSubsteps = Math.max(mostSubsteps, substeps);
    while (sim.time < end - 1e-9) {
      F.step(sim, Math.min(dt / substeps, end - sim.time));
      if (pstat) pstat.read();
    }
    const reading = F.healthReadings(sim, grid, sim.P, sim.V);
    speed = reading.maxSpeed;
    peakSpeed = Math.max(peakSpeed, speed);
    const verdict = F.healthVerdict(reading, sim.stats.released + sim.stats.pilotHeat);
    if (!verdict.ok) {
      health = { ok: false, reason: verdict.reason, time: end, value: Number.isFinite(verdict.value) ? +verdict.value.toFixed(1) : null };
      break;
    }
    if (end % ledgerEvery === 0 || end === horizon) {
      try {
        let walls = 0;
        for (let cc = 0; cc < sim.N; cc += 1) if (sim.inertC[cc] > 0) walls += sim.inertC[cc] * (sim.Ts[cc] - Ta);
        const st = sim.stats;
        const floorTallies = c.surfaceEmitFloor ? { surfaceFloor: MJs(st.surfaceFloor), surfaceCapped: MJs(st.surfaceCapped), radRoundoff: st.radRoundoff ? { own: MJs(st.radRoundoff.own), deposits: MJs(st.radRoundoff.deposits) } : null } : {};
        const burnerTallies = c.burnerFlameRays ? { burnerRadiatedOut: MJ(st.burnerRadiatedOut), burnerRays: Number.isFinite(st.burnerRays) ? st.burnerRays : null, burnerCrossings: Number.isFinite(st.burnerCrossings) ? st.burnerCrossings : null } : {};
        const onceTallies = c.flameRadiantOnce ? { flameSilenced: MJs(st.flameSilenced), flameCleared: MJs(st.flameCleared), burnerRadiatedOut: MJ(st.burnerRadiatedOut) } : {};
        const sourceTallies = c.sourceExpansion ? { sourceMoles: Number.isFinite(st.sourceMoles) ? +st.sourceMoles.toPrecision(6) : null, sourceVolume: Number.isFinite(st.sourceVolume) ? +st.sourceVolume.toPrecision(6) : null, sourceShortfall: Number.isFinite(st.sourceShortfall) ? +st.sourceShortfall.toPrecision(6) : null } : {};
        const burnoutTallies = c.burnoutHeat ? { burnoutHeat: MJs(st.burnoutHeat), burnouts: Number.isFinite(st.burnouts) ? st.burnouts : null } : {};
        const count = (x) => (Number.isFinite(x) ? x : null);
        const gasTallies = c.gasRadiation
          ? { flameSilenced: MJs(st.flameSilenced), burnerRadiatedOut: MJ(st.burnerRadiatedOut), radFloor: MJs(st.radFloor), radCapped: MJs(st.radCapped), radNegative: MJs(st.radNegative), radShareNegative: MJs(st.radShareNegative), gasRays: count(st.gasRays), gasCrossings: count(st.gasCrossings), gasEmitters: count(st.gasEmitters), surfaceFloor: MJs(st.surfaceFloor), surfaceCapped: MJs(st.surfaceCapped), radRoundoff: st.radRoundoff ? { own: MJs(st.radRoundoff.own), deposits: MJs(st.radRoundoff.deposits), burner: MJs(st.radRoundoff.burner) } : null }
          : {};
        ledger.push({ t: end, released: MJ(st.released), ...sourceTallies, radiated: MJ(st.radiated), ...onceTallies, ...floorTallies, ...gasTallies, ...burnoutTallies, gas: MJ(reading.gasHeat), walls: MJ(walls), shell: MJ(st.shellHeat), leakKg: Number.isFinite(st.leakMass) ? +st.leakMass.toFixed(4) : null, leak: MJ(st.leakHeat ?? st.leakEnthalpy), leakAbs: MJ(st.leakEnthalpy), radiatedOut: MJ(st.radiatedOut), surfaceRays: Number.isFinite(st.surfaceRays) ? st.surfaceRays : null, surfaceCrossings: Number.isFinite(st.surfaceCrossings) ? st.surfaceCrossings : null, ...burnerTallies });
      } catch {
        // A diagnosis only: a run is never lost to it.
      }
    }
    if (k === 0) {
      connect();
      treeT = trees.map(() => []);
      pointV = points.map(() => []);
      probeV = probes.map(() => []);
      // --store-species (plan 16.54): the sites and their recorder, once the devices are connected. The analysers
      // a data file lists for storing only (T.species) take their cells here, as a point takes its own.
      if (c.storeSpecies) {
        const extra = (T.species || []).map((p) => ({ ...p, stored: "for storing only: the suite compares nothing here", cell: L.deviceCell(G, p.x, p.y, p.z, connected) }));
        const placed = SPC.speciesSites(trees, [...points, ...extra], h);
        species = { ...placed, rec: SPC.recorder(sim, placed.cells, { NS, SP, MOLAR, MN2 }) };
      }
    }
    if (species) species.rec.read();
    seconds.push(end);
    trees.forEach((tr, q) => treeT[q].push(Float32Array.from(tr.cells, (cc) => sim.T[cc])));
    // FLAMESCAPES_LINE=<x0,x1,y,z,t0,t1 in FDS m and s> (diagnostic, 2026-12-02): the mean gas temperature and x velocity
    // from t0 to t1 along x at (y, z), in the first open cell at or below z; written to FLAMESCAPES_LINE_OUT.
    if (process.env.FLAMESCAPES_LINE && process.env.FLAMESCAPES_LINE_OUT) {
      const [lx0, lx1, ly, lz, lt0, lt1] = process.env.FLAMESCAPES_LINE.split(",").map(Number);
      if (!lineDiag) {
        lineDiag = { x: [], cells: [], sum: [], u: [], ceil: [], side: [], sCeil: [], sSide: [], n: 0 };
        for (let x = lx0 + h / 2; x < lx1; x += h) {
          let [i, j, k] = G.toCell(x, ly, lz);
          while (j > 0 && G.solid[G.at(i, j, k)]) j -= 1;
          lineDiag.x.push(+x.toFixed(3));
          lineDiag.cells.push(G.at(i, j, k));
          lineDiag.sum.push(0);
          lineDiag.u.push(0);
          // The solid over the cell (the ceiling) and the first solid toward FDS y = 0 (the side wall).
          let up = j + 1, kk = k;
          while (up < grid.ny - 1 && !G.solid[G.at(i, up, k)]) up += 1;
          while (kk > 0 && !G.solid[G.at(i, j, kk)]) kk -= 1;
          lineDiag.ceil.push(G.at(i, up, k));
          lineDiag.side.push(G.at(i, j, kk));
          lineDiag.sCeil.push(0);
          lineDiag.sSide.push(0);
        }
      }
      if (end >= lt0 && end <= lt1) {
        lineDiag.cells.forEach((cc, q) => {
          lineDiag.sum[q] += sim.T[cc] - KELVIN;
          // The cell-centred x velocity, from its two x faces.
          const ci = cc % grid.nx, rest = (cc - ci) / grid.nx;
          lineDiag.u[q] += (sim.u[ci + (grid.nx + 1) * rest] + sim.u[ci + 1 + (grid.nx + 1) * rest]) / 2;
          // A solid's face temperature: its 1-D wall's first or last node toward the gas (--wall-layers), else the lumped cell.
          const surface = (sc, toward) => {
            const W = sim.wall, w = W ? W.index[sc] : -1;
            return (w >= 0 ? W.T[w * W.n + (toward ? W.n - 1 : 0)] : sim.Ts[sc]) - KELVIN;
          };
          lineDiag.sCeil[q] += surface(lineDiag.ceil[q], false);
          lineDiag.sSide[q] += surface(lineDiag.side[q], true);
        });
        lineDiag.n += 1;
      }
    }
    if (bead) beadRead();
    points.forEach((p, q) => {
      if (!p.cell) return pointV[q].push(NaN);
      const cc = p.cell.c;
      if (p.quantity === "smoke") {
        // The obscuration per metre (%) from the soot along the path: K = Km rho Y_soot (Mulholland and
        // Croarkin's Km, flamescapesRun.js SOOT_EXTINCTION, as the app's visibility 3 / K uses it).
        const list = p.pathCells?.length ? p.pathCells : [cc];
        let rs = 0;
        for (const c1 of list) rs += sim.rho[c1] * sim.Y[c1 * NS + SP.SOOT];
        const K = R.SOOT_EXTINCTION * (rs / list.length);
        return pointV[q].push(100 * (1 - Math.exp(-K)));
      }
      pointV[q].push(p.quantity === "o2" ? dryFraction(cc, SP.O2, p) : p.quantity === "co2" ? dryFraction(cc, SP.CO2, p) : p.quantity === "soot" ? sim.Y[cc * NS + SP.SOOT] : sim.T[cc]);
    });
    if (door) doorU.push(Float32Array.from(door.faces, ([a, b]) => 0.5 * (sim.u[a] + sim.u[b])));
    probes.forEach((p, q) => probeV[q].push(p.cell ? +(p.sign * along(p.axis, p.cell)).toFixed(3) : null));
    if (diag) {
      // Heat and mass out through each opening face over this second (the state after it, times 1 s).
      for (const o of diag.openings) {
        if (o.edge) continue;
        const [a0, b0, e0] = ijk(o.inside), dd = DIRS6[o.d];
        const face = dd[0] ? uAt(a0 + (dd[0] > 0 ? 1 : 0), b0, e0) : dd[1] ? vAt(a0, b0 + (dd[1] > 0 ? 1 : 0), e0) : wAt(a0, b0, e0 + (dd[2] > 0 ? 1 : 0));
        const vel = (dd[0] ? sim.u : dd[1] ? sim.v : sim.w)[face] * (dd[0] || dd[1] || dd[2]);
        const from = vel > 0 ? o.inside : o.outside;
        o.massKg += vel * sim.rho[from] * h * h;
        o.heatMJ += (vel * sim.rho[from] * h * h * 1005 * (sim.T[from] - Ta)) / 1e6;
      }
      if (doorFlow && [100, 150, 200, 250, 300, 400, 500, 590].includes(end)) {
        diag.door[end] = doorFlow.faces.map((fc) => {
          const [, , z] = G.centre(...ijk(fc.inside));
          return { z: +z.toFixed(2), wIn: +(doorFlow.inward * sim.w[fc.w]).toFixed(3), Tin: +(sim.T[fc.inside] - KELVIN).toFixed(0), Tout: +(sim.T[fc.outside] - KELVIN).toFixed(0), rhoIn: +sim.rho[fc.inside].toFixed(3) };
        });
      }
    }
    if (doorFlow) {
      let fin = 0, fout = 0, hout = 0;
      for (const fc of doorFlow.faces) {
        const un = doorFlow.inward * (fc.w != null ? sim.w[fc.w] : sim.u[fc.u]);
        if (un > 0) fin += un * sim.rho[fc.outside] * h * h;
        else {
          fout -= un * sim.rho[fc.inside] * h * h;
          // The heat the outflow carries above ambient, kW (cp 1005 J/(kg K); diagnostic, 2026-11-30).
          hout -= (un * sim.rho[fc.inside] * h * h * 1005 * (sim.T[fc.inside] - Ta)) / 1000;
        }
      }
      flowIn.push(+fin.toFixed(4));
      flowOut.push(+fout.toFixed(4));
      flowHeatOut.push(+hout.toFixed(2));
    }
  }
  const ran = performance.now();
  if (lineDiag && lineDiag.n) writeFileSync(process.env.FLAMESCAPES_LINE_OUT, JSON.stringify({ line: process.env.FLAMESCAPES_LINE, h, x: lineDiag.x, T: lineDiag.sum.map((v) => +(v / lineDiag.n).toFixed(2)), u: lineDiag.u.map((v) => +(v / lineDiag.n).toFixed(3)), ceilingSurface: lineDiag.sCeil.map((v) => +(v / lineDiag.n).toFixed(2)), sideSurface: lineDiag.sSide.map((v) => +(v / lineDiag.n).toFixed(2)), wallConvection: sim.P.wallConvection, samples: lineDiag.n }) + String.fromCharCode(10));
  if (diag && process.env.FLAMESCAPES_DIAG_OUT) {
    const opens = {};
    for (const o of diag.openings) {
      const key = o.edge ? `${o.dir} grid edge` : `${o.dir} to (${o.at.join(", ")})`;
      const r = (opens[key] ||= { faces: 0, heatMJ: 0, massKg: 0 });
      r.faces += 1;
      r.heatMJ += o.heatMJ || 0;
      r.massKg += o.massKg || 0;
    }
    writeFileSync(process.env.FLAMESCAPES_DIAG_OUT, JSON.stringify({ box: diag.box, wallFaces: diag.wallFaces, openings: opens, door: diag.door, burner: diag.burner, reachOutside: diag.reachOutside }, null, 1) + "\n");
  }
  health ||= { ok: true, maxSpeed: +peakSpeed.toFixed(2), substeps: mostSubsteps };
  // Each tree's open cells around head height (centres 1.5 - h to 2.0 + h over the column's model floor),
  // their 1 s temperatures (K, from 1 s on), kept so that head-height temperature (plan 13.2 item 1) is
  // a reducer on the stored runs (added 2026-11-12: the runs before kept no series).
  const headSeries = {};
  trees.forEach((tr, q) => {
    if (!tr.z) return;
    const pick = tr.z.map((z, i) => (z >= 1.5 - h && z <= 2.0 + h ? i : -1)).filter((i) => i >= 0);
    if (!pick.length) return;
    headSeries[tr.id] = { z: pick.map((i) => +tr.z[i].toFixed(3)), T: pick.map((i) => treeT[q].map((row) => +row[i].toFixed(2))), ...(tr.end != null ? { end: +tr.end.toFixed(3) } : {}) };
  });

  // ------------------------------------------------ comparisons
  const pairs = [];
  const push = (quantity, device, model, measured, extra = {}) => pairs.push({ dataset, test: T.id, cell: h, quantity, device, model: Number.isFinite(model) ? +model.toFixed(4) : null, measured: Number.isFinite(measured) ? +measured.toFixed(4) : null, ...extra });
  const mean = (rows) => {
    const out = new Float64Array(rows[0].length);
    for (const r of rows) for (let q = 0; q < r.length; q += 1) out[q] += r[q] / rows.length;
    return out;
  };
  if (health.ok) {
    if (T.steady) {
      const from = c.steadyFrom;
      const pick = seconds.map((s, q) => (s > from ? q : -1)).filter((q) => q >= 0);
      if (!pick.length) throw new Error(`${c.id}: no readings after ${from} s (horizon ${horizon} s)`);
      trees.forEach((tr, q) => {
        const prof = mean(pick.map((p) => treeT[q][p]));
        const jt = S.janssensTran(tr.z, Array.from(prof), tr.modelH);
        const m = T.measured.trees[tr.id];
        push("hglTemperature", tr.id, jt.upper - Ta, m.Tu - T.ambientC);
        push("hglDepth", tr.id, tr.modelH - jt.height, m.H - m.zi);
      });
      if (door && T.measured.door.z.length) {
        const u = mean(pick.map((p) => doorU[p]));
        const z = door.z.slice().reverse(), v = Array.from(u).reverse();
        const md = T.measured.door;
        push("doorVelocity", "door", Math.max(...v), Math.max(...md.V));
        // doorVelocityCell (2026-12-06, beside the pre-registered doorVelocity): the measured profile averaged over
        // each of the model's door cells (its height h about each cell centre, read by straight lines between the
        // probes), so a point peak is set against what a model of perfect cell means would give.
        const mz = md.z.map((zz, q) => [zz, md.V[q]]).sort((a, b) => a[0] - b[0]);
        const at = (zz) => {
          if (zz <= mz[0][0]) return mz[0][1];
          for (let q = 1; q < mz.length; q += 1) if (zz <= mz[q][0]) return mz[q - 1][1] + ((zz - mz[q - 1][0]) / (mz[q][0] - mz[q - 1][0])) * (mz[q][1] - mz[q - 1][1]);
          return mz[mz.length - 1][1];
        };
        const cellMean = (zc) => { let a = 0; for (let q = 0; q < 20; q += 1) a += at(zc - h / 2 + ((q + 0.5) * h) / 20); return a / 20; };
        const zTop = mz[mz.length - 1][0];
        const cellsIn = door.z.filter((zc) => zc - h / 2 < zTop);
        if (cellsIn.length) push("doorVelocityCell", "door", Math.max(...v), Math.max(...cellsIn.map(cellMean)));
        push("neutralPlane", "door", S.crossing(z, v), S.crossing(md.z, md.V));
      }
    } else {
      const M = T.measured;
      const dts = M.times.slice(1).map((t, q) => t - M.times[q]).sort((a, b) => a - b);
      const spacing = dts[dts.length >> 1] || 1;
      // The model at a measured time: the mean of its 1 s readings within half the measured interval of it.
      const at = (t, series) => {
        const lo = t - spacing / 2, hi = t + spacing / 2;
        const rows = [];
        for (let q = 0; q < seconds.length; q += 1) if (seconds[q] > lo && seconds[q] <= hi) rows.push(series[q]);
        return rows.length ? rows : null;
      };
      const inWindow = (w) => M.times.map((t, q) => [t, q]).filter(([t]) => t >= Math.max(1, w[0]) && t <= Math.min(w[1], horizon));
      trees.forEach((tr, q) => {
        const m = M.trees[tr.id];
        for (const quantity of ["hglTemperature", "hglDepth"]) {
          const w = T.windows[quantity];
          let best = null, bestM = null;
          for (const [t, iq] of inWindow(w)) {
            const rows = at(t, treeT[q]);
            const meas = quantity === "hglTemperature" ? m.Tu[iq] : m.zi[iq];
            if (!rows || meas == null) continue;
            const jt = S.janssensTran(tr.z, Array.from(mean(rows)), tr.modelH);
            const mv = quantity === "hglTemperature" ? jt.upper - Ta : tr.modelH - jt.height;
            const ev = quantity === "hglTemperature" ? meas - T.ambientC : m.H - meas;
            best = best == null ? mv : Math.max(best, mv);
            bestM = bestM == null ? ev : Math.max(bestM, ev);
          }
          push(quantity, tr.id, best, bestM);
        }
      });
      points.forEach((p, q) => {
        const series = M.points[p.id];
        if (!p.cell || !series) return;
        const pre = M.times.map((t, iq) => (t <= 0 && series[iq] != null && series[iq] > 0.01 ? series[iq] : null)).filter((x) => x != null);
        const x0 = pre.length ? pre.reduce((a, b) => a + b, 0) / pre.length : p.quantity === "o2" ? 0.209 : 0;
        let best = null, bestM = null, sum = 0, sumM = 0, count = 0;
        for (const [t, iq] of inWindow(T.windows[p.quantity])) {
          const rows = at(t, pointV[q].map((x) => [x]));
          const meas = series[iq];
          if (!rows || meas == null || (p.quantity === "o2" && meas < 0.01)) continue;
          const mv = mean(rows)[0];
          const model = p.quantity === "o2" ? x0O2 - mv : p.quantity === "co2" || p.quantity === "smoke" || p.quantity === "soot" ? mv : mv - Ta;
          const measured = p.quantity === "o2" ? x0 - meas : p.quantity === "co2" || p.quantity === "smoke" || p.quantity === "soot" ? meas - x0 : meas - T.ambientC;
          if (p.metric === "mean") {
            sum += model;
            sumM += measured;
            count += 1;
          } else {
            best = best == null ? model : Math.max(best, model);
            bestM = bestM == null ? measured : Math.max(bestM, measured);
          }
        }
        const mVal = p.metric === "mean" ? (count ? sum / count : null) : best;
        const eVal = p.metric === "mean" ? (count ? sumM / count : null) : bestM;
        push(p.quantity, p.id, mVal, eVal, { moved: p.cell.moved });
      });
    }
  }
  // Head-height temperature (plan 13.2 item 1): the same reducer as on stored runs (lib/head.mjs).
  const HD = await import("./lib/head.mjs");
  const head = HD.headPairs({ dataset, cell: h, horizon, health, series: { from: 1, step: 1, head: headSeries } }, T, c.steadyFrom);
  pairs.push(...head.pairs);
  // Opening probes, neutral planes and door mass flow (13.2 items 4, 5): lib/probes.mjs, as on stored runs.
  const probeSeries = Object.fromEntries(probes.map((p, q) => [p.id, probeV[q] || []]));
  const flowSeries = doorFlow ? { in: flowIn, out: flowOut, heatOut: flowHeatOut, faces: doorFlow.faces.length, plane: doorFlow.plane } : null;
  const PR = await import("./lib/probes.mjs");
  const probed = PR.probePairs({ dataset, cell: h, horizon, health, series: { from: 1, step: 1, probes: probeSeries, doorFlow: flowSeries } }, T);
  pairs.push(...probed.pairs);
  const Qpeak = Math.max(...T.burner.hrrW.map((r) => r[1]));
  return {
    id: c.id,
    dataset,
    test: T.id,
    cell: h,
    horizon,
    // The voxeliser's rule (plan 13.21) and the trees' (plan 13.22).
    snap: c.snap ?? "seal",
    pockets: c.pockets ?? "drop",
    ...(c.shift ? { shift: c.shift } : {}),
    ...(c.strictSeal ? { strictSeal: true } : {}),
    grid: [grid.nx, grid.ny, grid.nz],
    cells: grid.cells,
    openCells: solid.reduce((a, s) => a + (s ? 0 : 1), 0),
    plumeIndex: +S.plumeIndex(Qpeak, h).toFixed(2),
    peakKW: Math.round(Qpeak / 1000),
    burner: { baseMoved: base.moved, cells: spec.layers.reduce((a, l) => a + l.length, 0), columns: spec.layers[0]?.length ?? 0, layers: spec.layers.length, radiantFraction: spec.radiantFraction, radiantMJ: +((sim.burner?.radiant ?? 0) / 1e6).toFixed(3), ...(c.twoStepCO ? { stepTwoMJ: +((sim.stats.stepTwoHeat ?? 0) / 1e6).toFixed(3), lateRadiantMJ: +((sim.burner?.lateRadiated ?? 0) / 1e6).toFixed(3) } : {}), released: +(sim.stats.released / 1e6).toFixed(3), expectedMJ: +(burnerIntegral(T.burner.hrrW, health.ok ? horizon : health.time) / 1e6).toFixed(3) },
    trees: trees.map((tr) => ({ id: tr.id, modelCeiling: tr.modelH != null ? +tr.modelH.toFixed(3) : null, nominal: tr.H, cells: tr.cells ? tr.cells.length : null, droppedCells: tr.dropped ?? null, pockets: { dropped: tr.pocket.dropped.map((q) => ({ z: +q.z.toFixed(3), j: q.j, c: q.c, ...(q.pocket ? { pocket: true } : {}) })), midTree: tr.pocket.midTree, endsAt: tr.all.length ? +(tr.all[tr.all.length - 1].z + h / 2).toFixed(3) : null, snappedCeiling: tr.pocket.ceiling != null ? +tr.pocket.ceiling.toFixed(3) : null } })),
    points: points.map((p) => ({ id: p.id, moved: p.cell ? p.cell.moved : null, ...(p.pathCells ? { pathCells: p.pathCells.length } : {}) })),
    fuel: { heatOfCombustion: fuel.heatOfCombustion, yields: fuel.yields, rule: c.fuelRule !== "app" && T.fuel ? "the test fuel's" : T.co2PerJ ? "class A, CO2 per joule matched" : "class A as the app has it" },
    solverOptions: { ambient: Ta, ...(inert ? { inert } : {}), ...(leakage ? { leakage } : {}), ...surfaceRayStart, ...surfaceEmitFloor, ...burnerFlameRays, ...flameRadiantOnce, ...gasRadiation, ...sourceExpansion, ...burnoutHeat, ...oxygenLimit, ...twoStepCO, ...c.solver },
    door: door && door.z ? { cells: door.z.length, width: +door.width.toFixed(3), sill: door.sill != null ? +door.sill.toFixed(3) : null, soffit: door.soffit != null ? +door.soffit.toFixed(3) : null, measured: { width: T.opening?.[0]?.width ?? null, sill: T.door.sill, soffit: T.door.soffit } } : null,
    region,
    walls: inert ? { slots: T.materials.slots.map((m) => m.surface), rhoModel: inert.map((m) => +m.rho.toFixed(2)), solidCells: wallCells, check: wallCheck } : "the solver's stone",
    health,
    ledger,
    series: { from: 1, step: 1, head: headSeries, ...(probes.length ? { probes: probeSeries } : {}), ...(flowSeries ? { doorFlow: flowSeries } : {}), ...(bead ? { bead: beadSeries(bead) } : {}), ...(species ? { species: SPC.speciesSeries(species.rec, species.cells, species.sites) } : {}) },
    head: { excluded: head.excluded, missing: head.missing },
    ...(probes.length ? { probes: { cells: probes.map((p) => ({ id: p.id, moved: p.cell ? p.cell.moved : null })), notes: probed.notes } } : {}),
    ...(doorFlow ? { doorFlow: { faces: doorFlow.faces.length, area: +doorFlow.area.toFixed(3), plane: +doorFlow.plane.toFixed(3), measuredArea: T.doorFlow.area ?? null } } : {}),
    ...(pstat ? { pressure: pstat.result() } : {}),
    wallSeconds: +((ran - built) / 1000).toFixed(1),
    buildSeconds: +((built - t0) / 1000).toFixed(1),
    pairs,
  };
}

/**
 * --store-bead's record (plan 16.61, item 3): per tree its cells' heights over the model floor, its model
 * ceiling and where it ends (as the reducers take them, unrounded), and per cell
 * (a point has one) the gas temperature (K), the gas speed (m/s) and the nearest wall surface's temperature
 * (K; NaN where the grid has none), one value a second from `from`, each series the base64 of its float32
 * values (little-endian), so the temperatures are the solver's own to the last bit. `wallDistance` is from the
 * cell's centre to the nearest wall face's centre (m; null: none) and `wallFaces` the faces averaged.
 */
function beadSeries(bead) {
  const b64 = (list) => Buffer.from(Float32Array.from(list).buffer).toString("base64");
  const one = (dev) => ({
    ...(dev.z ? { z: dev.z, modelH: dev.modelH, end: dev.end } : { quantity: dev.quantity }),
    T: dev.cells.map((q) => b64(q.T)),
    speed: dev.cells.map((q) => b64(q.speed)),
    wall: dev.cells.map((q) => b64(q.wall)),
    wallDistance: dev.cells.map((q) => q.distance),
    wallFaces: dev.cells.map((q) => q.near.length),
  });
  return {
    encoding: "each series: base64 of little-endian float32, one value a second from series.from; T and wall in K, speed in m/s",
    trees: Object.fromEntries(bead.trees.map((d) => [d.id, one(d)])),
    points: Object.fromEntries(bead.points.map((d) => [d.id, one(d)])),
  };
}

/** The integral of a [[t, W]] table over [0, t1], J. */
function burnerIntegral(table, t1) {
  let E = 0;
  for (let q = 1; q < table.length; q += 1) {
    const [a, qa] = table[q - 1], [b, qb] = table[q];
    if (a >= t1) break;
    const e = Math.min(b, t1);
    const qe = b > a ? qa + ((qb - qa) * (e - a)) / (b - a) : qb;
    E += 0.5 * (qa + qe) * (e - a);
  }
  // Past its last row the burner holds the last value (flamescapes.js burnerRate), so the record does too
  // (fixed 2026-11-12: before, ATF's tables, ending at 60 s, were integrated to 60 s only; plan 12.10).
  const [tl, ql] = table[table.length - 1];
  if (t1 > tl) E += ql * (t1 - tl);
  return E;
}

// ================================================================== main

/**
 * The statistics both ways (claim protocol addendum, 2026-11-12, 00:28):
 * as pre-registered, every run; and with the rule, the runs whose grid does
 * not represent their test's ventilation left out (lib/represented.mjs,
 * geometry only).
 */
export async function bothWays(report, S, measures, given = null, Rin = null) {
  // The sealed-door rule's module: the snapshot's (its voxeliser pinned with the solver) when a run passes it.
  const R = Rin || (await import("./lib/represented.mjs"));
  // A run passes the tests it read at its start (given); --summary reads the data files.
  const tests = given || {};
  if (!given) for (const d of new Set(report.runs.map((r) => r.dataset))) {
    const data = JSON.parse(readFileSync(path.join(HERE, "data", `${d}.json`), "utf8"));
    for (const T of data.tests) tests[`${d}/${T.id}`] = T;
  }
  const rep = R.representation(report.runs, tests);
  for (const r of report.runs) r.representation = rep[r.id];
  const kept = report.runs.filter((r) => rep[r.id].represented);
  report.stats = summarise(report.runs, S, measures);
  report.statsRule = summarise(kept, S, measures);
  report.notRepresented = report.runs.filter((r) => !rep[r.id].represented).map((r) => r.id).sort();
  report.settings = { ...report.settings, rule: "claim protocol addendum 2026-11-12 00:28: a run whose fire's gas cannot reach the open boundary, though its test had an opening, is left out and reported as not represented on this grid (lib/represented.mjs; sealed by design: " + JSON.stringify(R.SEALED_BY_DESIGN) + ")" };
}

export function summarise(runs, S, measures = {}) {
  const pairs = runs.flatMap((r) => r.pairs);
  const quantities = [...new Set(pairs.map((p) => p.quantity))];
  const cells = [...new Set(runs.map((r) => r.cell))].sort((a, b) => a - b);
  const datasets = [...new Set(runs.map((r) => r.dataset))];
  const byDataset = {}, byQuantity = {};
  for (const q of quantities) {
    const sE = S.SIGMA_E[SIGMA_KEY[q]];
    byQuantity[q] = {};
    for (const h of cells) {
      const per = {};
      for (const d of datasets) {
        const rs = runs.filter((r) => r.dataset === d && r.cell === h);
        if (!rs.length) continue;
        const ps = pairs.filter((p) => p.dataset === d && p.cell === h && p.quantity === q);
        if (!measures[d]?.has(q)) continue;
        const stopped = rs.filter((r) => !r.health.ok).length;
        const s = S.statistics(ps.map((p) => [p.model, p.measured]), sE);
        const t = S.tier(s);
        // The 10-bin weighted statistics (13.3), within the series.
        const sw = S.weightedStatistics(ps.map((p) => [p.model, p.measured]), sE);
        const tw = S.tier(sw);
        // A series whose model gave no usable value for over a tenth of its
        // pairs (null or not positive, stats.mjs `dropped`) is not in band.
        // Head-height devices with no model cell (headPairs' missing) count as dropped too (audit D.2).
        const missing = q === "headTemperature" ? rs.reduce((a, r) => a + (r.head?.missing?.length || 0), 0) : 0;
        const lost = (s.dropped || 0) + missing;
        const covered = lost <= 0.1 * ((s.n || 0) + lost);
        per[d] = { ...s, tier: t, weighted: { delta: sw.delta, sigmaM: sw.sigmaM, sigmaEUsed: sw.sigmaEUsed, tier: tw, inBand: tw === "within the calibrated band" && stopped === 0 && covered }, lab: LAB[d] || d, tests: new Set(ps.map((p) => p.test)).size, runs: rs.length, stopped, covered, missingDevices: missing, inBand: t === "within the calibrated band" && stopped === 0 && covered };
        ((byDataset[d] ||= {})[q] ||= {})[h] = per[d];
      }
      if (!Object.keys(per).length) continue;
      const all = pairs.filter((p) => p.cell === h && p.quantity === q && per[p.dataset]);
      const pooled = S.statistics(all.map((p) => [p.model, p.measured]), sE);
      const pooledTier = S.tier(pooled);
      const inBand = Object.entries(per).filter(([, v]) => v.inBand).map(([d]) => d);
      // Independent means laboratories, not series (audit 2026-12-18): at least
      // three series in band from at least MIN_LABS laboratories (LAB).
      const labCount = (ds) => new Set(ds.map((d) => LAB[d] || d)).size;
      const enough = (ds) => ds.length >= 3 && labCount(ds) >= MIN_LABS;
      const hasCovered = Object.values(per).some((v) => v.covered);
      const verdict = enough(inBand) && pooledTier === "within the calibrated band" ? "calibrated" : hasCovered && (pooledTier === "within the calibrated band" || pooledTier === "indicative") ? "indicative" : "not calibrated";
      // The claim protocol's rule (CLAIM), requiring series coverage (audit D.2 / P8W-01).
      const okIndicative = (v) => v.stopped === 0 && v.covered && (v.tier === "within the calibrated band" || v.tier === "indicative");
      const nIndicative = Object.values(per).filter(okIndicative).length;
      const outside = Object.values(per).filter((v) => !okIndicative(v)).length;
      const n = Object.keys(per).length;
      const claim = n >= 3 && enough(inBand) && outside === 0 ? "calibrated" : n >= 2 && nIndicative >= 2 ? "indicative" : "not calibrated";
      // Where the two rules differ, the stricter gives the verdict (plan 12.6; protocol addendum).
      const rank = { calibrated: 2, indicative: 1, "not calibrated": 0 };
      // The same two rules on the weighted statistics (13.3).
      const pooledW = S.weightedStatistics(all.map((p) => [p.model, p.measured]), sE);
      const pooledTierW = S.tier(pooledW);
      const inBandW = Object.entries(per).filter(([, v]) => v.weighted.inBand).map(([d]) => d);
      const verdictW = enough(inBandW) && pooledTierW === "within the calibrated band" ? "calibrated" : hasCovered && (pooledTierW === "within the calibrated band" || pooledTierW === "indicative") ? "indicative" : "not calibrated";
      const okIndicativeW = (v) => v.stopped === 0 && v.covered && (v.weighted.tier === "within the calibrated band" || v.weighted.tier === "indicative");
      const nIndicativeW = Object.values(per).filter(okIndicativeW).length;
      const outsideW = Object.values(per).filter((v) => !okIndicativeW(v)).length;
      const claimW = n >= 3 && enough(inBandW) && outsideW === 0 ? "calibrated" : n >= 2 && nIndicativeW >= 2 ? "indicative" : "not calibrated";
      // The strictest of the four decides (12.6, the protocol's section 4, each unweighted and weighted).
      const final = [verdict, claim, verdictW, claimW].reduce((a, b) => (rank[b] < rank[a] ? b : a));
      const labs = (ds) => [...new Set(ds.map((d) => LAB[d] || d))];
      byQuantity[q][h] = {
        pooled: { ...pooled, tier: pooledTier }, datasets: Object.keys(per), datasetsInBand: inBand, datasetsIndicativeOrBetter: Object.entries(per).filter(([, v]) => okIndicative(v)).map(([d]) => d), verdict, claim,
        weighted: { pooled: { ...pooledW, tier: pooledTierW }, datasetsInBand: inBandW, verdict: verdictW, claim: claimW },
        labs: labs(Object.keys(per)), labsInBand: labs(inBand), labsInBandWeighted: labs(inBandW),
        final, fromOneLab: labs(final === "calibrated" ? inBand : Object.keys(per)).length === 1,
      };
    }
    // Grid consistency (audit D.2): calibrated on one grid only where no other grid run finds the
    // quantity not calibrated; otherwise indicative. SUITE_GRID_RULE=0 leaves each grid alone.
    if (GRID_RULE) {
      const finals = Object.values(byQuantity[q]).map((v) => v.final);
      for (const v of Object.values(byQuantity[q])) {
        v.finalBeforeGrid = v.final;
        if (v.final === "calibrated" && finals.includes("not calibrated")) v.final = "indicative";
      }
    }
  }
  return { byDataset, byQuantity };
}

export function printTables(report) {
  printStats(report, report.stats, "as pre-registered (every test)");
  if (report.statsRule) {
    console.log(`\nNot represented on their grids (left out under the 2026-11-12 rule): ${report.notRepresented.join(", ") || "none"}`);
    printStats(report, report.statsRule, "with the 2026-11-12 rule (runs that do not represent their test left out)", true);
  }
}

function printStats(report, stats, title, brief = false) {
  console.log(`\n=== ${title}`);
  const f = (x, d = 2) => (x == null || !Number.isFinite(x) ? "-" : x.toFixed(d));
  if (!brief) console.log(`\nRuns: ${report.runs.length} (${report.jobs} at a time; ${report.wallSeconds.toFixed(0)} s wall)`);
  const groups = new Map();
  for (const r of report.runs) {
    const k = `${r.dataset} ${r.cell}`;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(r);
  }
  if (!brief) console.log("dataset   cell   runs stopped  cells(max)  D*/dx      run s (median, max)");
  for (const [k, rs] of brief ? [] : groups) {
    const ws = rs.map((r) => r.wallSeconds).sort((a, b) => a - b);
    const pi = rs.map((r) => r.plumeIndex);
    console.log(`${k.split(" ")[0].padEnd(9)} ${k.split(" ")[1].padEnd(6)} ${String(rs.length).padStart(4)} ${String(rs.filter((r) => !r.health.ok).length).padStart(7)}  ${String(Math.max(...rs.map((r) => r.cells))).padStart(10)}  ${f(Math.min(...pi), 1)}-${f(Math.max(...pi), 1)}`.padEnd(60) + `${f(ws[ws.length >> 1], 0)}, ${f(ws[ws.length - 1], 0)}`);
  }
  console.log("\nquantity        dataset    cell   n   delta  sigmaM  tier                       | weighted delta sigmaM tier                       | laboratory");
  for (const [d, qs] of Object.entries(stats.byDataset)) {
    for (const [q, hs] of Object.entries(qs)) {
      for (const [h, s] of Object.entries(hs)) {
        const w = s.weighted || {};
        console.log(`${q.padEnd(15)} ${d.padEnd(10)} ${String(h).padEnd(5)} ${String(s.n).padStart(3)}  ${f(s.delta).padStart(6)}  ${f(s.sigmaM).padStart(6)}  ${String(s.tier).padEnd(26)} | ${f(w.delta).padStart(14)} ${f(w.sigmaM).padStart(6)} ${String(w.tier ?? "-").padEnd(26)} | ${s.lab ?? "-"}${s.stopped ? ` (${s.stopped} of ${s.runs} runs stopped)` : ""}`);
      }
    }
  }
  console.log("\nquantity        cell   pooled n  delta  sigmaM | weighted delta sigmaM | series in band (labs)          plan 12.6 / protocol 4 | weighted            final (the strictest)");
  for (const [q, hs] of Object.entries(stats.byQuantity)) {
    for (const [h, v] of Object.entries(hs)) {
      const w = v.weighted || { pooled: {}, verdict: "-", claim: "-", datasetsInBand: [] };
      const labs = v.labsInBand ? ` (${v.labsInBand.length} lab${v.labsInBand.length === 1 ? "" : "s"})` : "";
      console.log(`${q.padEnd(15)} ${String(h).padEnd(5)} ${String(v.pooled.n).padStart(9)}  ${f(v.pooled.delta).padStart(5)}  ${f(v.pooled.sigmaM).padStart(6)} | ${f(w.pooled.delta).padStart(14)} ${f(w.pooled.sigmaM).padStart(6)} | ${`${v.datasetsInBand.length}/${v.datasets.length}${labs}; w ${w.datasetsInBand.length}`.padEnd(30)} ${`${v.verdict} / ${v.claim ?? "-"}`.padEnd(22)} | ${`${w.verdict} / ${w.claim}`.padEnd(19)} ${v.final ?? "-"}${v.fromOneLab ? " (one laboratory)" : ""}`);
    }
  }
}

/**
 * A copy of the solver's modules (src/core/*.js) in a temporary folder, made
 * when the suite starts: every run then uses the same code even if the
 * working tree changes during the suite. Returns the folder and the copies'
 * SHA-256 digests (the first 16 hex digits).
 */
function snapshotCore(rev = null) {
  const dir = mkdtempSync(path.join(os.tmpdir(), "flamescapes-core-"));
  // The repository's layout, so the harness's relative imports (lib/fds.mjs: voxelize.js) reach the copies.
  const core = path.join(dir, "topologicpy-web-frontend", "src", "core");
  mkdirSync(core, { recursive: true });
  const digests = {};
  // From git at rev (--solver-rev), else the working tree. Git's blobs have LF line endings and this working
  // tree CRLF (core.autocrlf), so a file's digest is also given with CRLF turned to LF (lfDigests): equal
  // lfDigests mean the same code.
  const lfDigests = {};
  let resolved = null;
  const files = rev
    ? execFileSync("git", ["ls-tree", "--name-only", rev, "topologicpy-web-frontend/src/core/"], { cwd: ROOT, encoding: "utf8" }).split("\n").map((p) => p.split("/").pop()).filter((f) => f.endsWith(".js"))
    : readdirSync(CORE).filter((f) => f.endsWith(".js"));
  if (rev) resolved = execFileSync("git", ["rev-parse", rev], { cwd: ROOT, encoding: "utf8" }).trim();
  for (const f of files) {
    const buf = rev ? execFileSync("git", ["show", `${rev}:topologicpy-web-frontend/src/core/${f}`], { cwd: ROOT, maxBuffer: 1 << 28 }) : readFileSync(path.join(CORE, f));
    writeFileSync(path.join(core, f), buf);
    digests[f] = createHash("sha256").update(buf).digest("hex").slice(0, 16);
    lfDigests[f] = createHash("sha256").update(Buffer.from(buf.toString("utf8").split("\r\n").join("\n"))).digest("hex").slice(0, 16);
  }
  writeFileSync(path.join(dir, "package.json"), JSON.stringify({ type: "module" }));
  // The harness too (this file and lib/*.mjs), so the workers run the code the suite started with even
  // if the harness is edited during a long run (added 2026-11-12: workers loaded the live file before).
  const harness = path.join(dir, "tools", "calibration");
  mkdirSync(path.join(harness, "lib"), { recursive: true });
  writeFileSync(path.join(harness, "validation-suite.mjs"), readFileSync(fileURLToPath(import.meta.url)));
  for (const f of readdirSync(path.join(HERE, "lib")).filter((f) => f.endsWith(".mjs"))) writeFileSync(path.join(harness, "lib", f), readFileSync(path.join(HERE, "lib", f)));
  return { dir, core, digests, lfDigests, rev: resolved, harness: path.join(harness, "validation-suite.mjs"), harnessDigests: harnessDigests() };
}

/**
 * SHA-256 (first 16 hex digits) of the harness: lib/*.mjs, this file and the
 * reduced data (data/*.json), recorded in every results file; --summary
 * --write refuses to rewrite a file made with a different harness.
 */
function harnessDigests() {
  const out = {};
  const add = (rel) => (out[rel] = createHash("sha256").update(readFileSync(path.join(HERE, rel))).digest("hex").slice(0, 16));
  add("validation-suite.mjs");
  for (const f of readdirSync(path.join(HERE, "lib")).filter((f) => f.endsWith(".mjs")).sort()) add(`lib/${f}`);
  for (const f of readdirSync(path.join(HERE, "data")).filter((f) => f.endsWith(".json")).sort()) add(`data/${f}`);
  return out;
}

function gitState() {
  const git = (...a) => {
    try {
      return execFileSync("git", a, { cwd: ROOT, encoding: "utf8" }).trim();
    } catch {
      return null;
    }
  };
  const files = ["flamescapes.js", "flamescapesRun.js", "flamescapesGpu.js", "voxelize.js", "fireClasses.js"];
  const digests = {};
  for (const f of files) {
    try {
      digests[f] = createHash("sha256").update(readFileSync(path.join(CORE, f))).digest("hex").slice(0, 16);
    } catch {
      digests[f] = null;
    }
  }
  return { head: git("rev-parse", "HEAD"), branch: git("rev-parse", "--abbrev-ref", "HEAD"), status: (git("status", "--porcelain") || "").split("\n").filter(Boolean), solverDiff: (git("diff", "--stat", "HEAD", "--", "topologicpy-web-frontend/src/core") || "").split("\n").filter(Boolean), solverDigests: digests };
}

async function main() {
  const args = process.argv.slice(2);
  const flag = (name, fallback) => {
    const i = args.indexOf(name);
    return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
  };
  const S = await import("./lib/stats.mjs");
  const rev = flag("--solver-rev", null);
  // For --merge and --summary with --solver-rev: the sealed-door rule's voxeliser from that revision.
  const pinnedR = async () => {
    if (!rev) return null;
    const snap = snapshotCore(rev);
    return import(pathToFileURL(path.join(path.dirname(snap.harness), "lib", "represented.mjs")).href);
  };
  if (args.includes("--merge")) {
    // Several results files as one (added 2026-11-12): a run in a later file replaces the same run (dataset/test@cell)
    // in an earlier one; the statistics are recomputed on the union, both ways. Each source's state is kept.
    const files = flag("--merge").split(",");
    const byId = new Map(), measures = {}, sources = [];
    for (const f of files) {
      const r = JSON.parse(readFileSync(f, "utf8"));
      sources.push({ file: f.split("\\").join("/").replace(/^.*benchmark\//, "benchmark/"), generated: r.generated, git: r.git, jobs: r.jobs, wallSeconds: r.wallSeconds, runs: r.runs.length });
      // A later file's run replaces an earlier one's pairs quantity by quantity: the quantities it has win, the
      // earlier run's other quantities stay (so head-temperature.mjs's head-only runs add to a full run).
      for (const run of r.runs) {
        const was = byId.get(run.id);
        if (!was) {
          byId.set(run.id, run);
          continue;
        }
        const has = new Set(run.pairs.map((p) => p.quantity));
        byId.set(run.id, { ...was, ...run, pairs: [...was.pairs.filter((p) => !has.has(p.quantity)), ...run.pairs] });
      }
      for (const [d, qs] of Object.entries(r.settings?.measures || {})) for (const q of qs) (measures[d] ||= new Set()).add(q);
    }
    const report = { generated: new Date().toISOString(), tool: "tools/calibration/validation-suite.mjs --merge", plan: "wiki/research/fire-calibration-plan-2026-11-11.md, sections 12 and 13", sources, solverRev: rev, jobs: "-", wallSeconds: 0, settings: { verdictRule: VERDICT, claimRule: CLAIM, sigmaE: S.SIGMA_E, measures: Object.fromEntries(Object.entries(measures).map(([d, q]) => [d, [...q]])) }, runs: [...byId.values()] };
    await bothWays(report, S, measures, null, await pinnedR());
    printTables(report);
    const out = flag("--json", null);
    if (out) {
      mkdirSync(path.dirname(path.resolve(out)), { recursive: true });
      writeFileSync(path.resolve(out), JSON.stringify(report, null, 1) + "\n");
      console.log(`\nwrote ${out}`);
    }
    return;
  }
  if (args.includes("--summary")) {
    const file = flag("--summary");
    const report = JSON.parse(readFileSync(file, "utf8"));
    const measures = {};
    const stored = report.settings?.measures;
    if (stored) for (const [d, qs] of Object.entries(stored)) measures[d] = new Set(qs);
    else for (const p of report.runs.flatMap((r) => r.pairs)) (measures[p.dataset] ||= new Set()).add(p.quantity);
    report.settings = { ...report.settings, verdictRule: VERDICT, claimRule: CLAIM };
    await bothWays(report, S, measures, null, await pinnedR());
    printTables(report);
    if (args.includes("--write")) {
      const was = report.git?.harnessDigests;
      const now = harnessDigests();
      const differ = was ? Object.keys({ ...was, ...now }).filter((k) => was[k] !== now[k]) : ["(no harness digests recorded)"];
      if (differ.length && !args.includes("--force")) {
        console.log(`\nnot rewritten: the harness differs from the one that made ${file}: ${differ.join(", ")} (--force to rewrite anyway)`);
        return;
      }
      writeFileSync(file, JSON.stringify(report, null, 1) + "\n");
      console.log(`\nrewrote the statistics of ${file}`);
    }
    return;
  }
  const datasets = flag("--datasets", "steckler,nbs,nistnrc,wtc,atf").split(",");
  const cellsArg = flag("--cells", "0.20,0.27,0.34").split(",").map(Number);
  const solver = Object.fromEntries((flag("--solver", "") || "").split(",").filter(Boolean).map((kv) => kv.split("=")).map(([k, v]) => [k, Number(v)]));
  const only = flag("--tests", null);
  const jsonOut = flag("--json", null);
  // --snap nearest (plan 13.21) and --pockets keep (plan 13.22): see the header.
  const snapRule = flag("--snap", "seal");
  const pocketRule = flag("--pockets", "drop");
  if (!["seal", "nearest", "holes"].includes(snapRule)) throw new Error(`--snap ${snapRule}: seal, nearest or holes`);
  if (!["drop", "keep"].includes(pocketRule)) throw new Error(`--pockets ${pocketRule}: drop or keep`);
  // --shift dx,dy (TASK-019): translate FDS geometry by (dx, dy) m against the grid planes (shifts grid origin by -dx, -dy mod h).
  const shiftRaw = flag("--shift", null);
  let shift = null;
  if (shiftRaw != null) {
    const parts = shiftRaw.split(",").map(Number);
    if (parts.length !== 2 || !parts.every(Number.isFinite)) throw new Error(`--shift ${shiftRaw}: expected dx,dy in metres (two finite numbers)`);
    if (parts[0] !== 0 || parts[1] !== 0) shift = parts;
  }
  // --surface-emit-floor (plan 13.26, item 11) acts only with item 10: refused without --surface-ray-start.
  const surfaceEmitFloorOn = args.includes("--surface-emit-floor");
  if (surfaceEmitFloorOn && !args.includes("--surface-ray-start")) throw new Error("--surface-emit-floor needs --surface-ray-start: item 11 acts only with item 10 (plan 13.26)");
  const snapshot = snapshotCore(rev);
  if (snapRule === "nearest" && !(await import(pathToFileURL(path.join(snapshot.core, "voxelize.js")).href)).snapNearest) {
    rmSync(snapshot.dir, { recursive: true, force: true });
    throw new Error(`--snap nearest: the solver's voxeliser${rev ? ` at ${rev}` : ""} has no snapNearest (plan 13.21)`);
  }
  const git = gitState();
  // The sealed-door rule's module from the snapshot, loaded now (its voxeliser is the snapshot's).
  const Rsnap = await import(pathToFileURL(path.join(path.dirname(snapshot.harness), "lib", "represented.mjs")).href);
  const wallLayers = args.includes("--wall-layers");
  const leakageOn = args.includes("--leakage");
  const surfaceRayStartOn = args.includes("--surface-ray-start");
  // --burner-flame-rays (plan 16.10, item 12).
  const burnerFlameRaysOn = args.includes("--burner-flame-rays");
  // --flame-radiant-once (plan 16.14, item 14).
  const flameRadiantOnceOn = args.includes("--flame-radiant-once");
  // --burnout-heat (plan 16.33, item 18).
  const burnoutHeatOn = args.includes("--burnout-heat");
  // --pressure-stats (plan 16.61, item 1): the pressure step's sweeps and the divergence error it leaves, per run.
  const pressureStatsOn = args.includes("--pressure-stats");
  // --store-species (plan 16.54): the head-height and analyser series of soot, CO, CO2, O2 and temperature.
  const storeSpeciesOn = args.includes("--store-species");
  // --gas-radiation (plan 16.43, item 8, second attempt), and the tables' file (plan 16.44, decision 7).
  const gasRadiationOn = args.includes("--gas-radiation");
  const gasTablesFile = gasRadiationOn ? flag("--gas-tables", process.env.FLAMESCAPES_GAS_TABLES || path.join(ROOT, "topologicpy-web-frontend/public/gas-radiation/gas-radiation-tables.f32")) : null;
  const F = await import(pathToFileURL(path.join(snapshot.core, "flamescapes.js")).href);
  if (gasRadiationOn) {
    const stop = (why) => {
      rmSync(snapshot.dir, { recursive: true, force: true });
      throw new Error(`--gas-radiation: ${why}`);
    };
    if (!("gasRadiation" in F.DEFAULTS)) stop(`the solver${rev ? ` at ${rev}` : ""} has no item 8 (plan 16.43)`);
    if (!surfaceRayStartOn || !flameRadiantOnceOn) stop("it needs --surface-ray-start and --flame-radiant-once (plan 16.43, points 18 and 21)");
    if (!gasTablesFile || !existsSync(gasTablesFile)) stop(`the gas radiation tables' file is missing: ${gasTablesFile} (--gas-tables FILE or FLAMESCAPES_GAS_TABLES; tools/gas-radiation-tables.mjs builds it)`);
  }
  if (burnerFlameRaysOn && typeof F.burnerFlameCell !== "function") {
    rmSync(snapshot.dir, { recursive: true, force: true });
    throw new Error(`--burner-flame-rays: the solver${rev ? ` at ${rev}` : ""} has no item 12 (plan 16.10)`);
  }
  if (flameRadiantOnceOn && !("flameRadiantOnce" in F.DEFAULTS)) {
    rmSync(snapshot.dir, { recursive: true, force: true });
    throw new Error(`--flame-radiant-once: the solver${rev ? ` at ${rev}` : ""} has no item 14 (plan 16.14)`);
  }
  if (burnoutHeatOn && !("burnoutHeat" in F.DEFAULTS)) {
    rmSync(snapshot.dir, { recursive: true, force: true });
    throw new Error(`--burnout-heat: the solver${rev ? ` at ${rev}` : ""} has no item 18 (plan 16.33)`);
  }
  if (surfaceEmitFloorOn && typeof F.surfaceFloorOf !== "function") {
    rmSync(snapshot.dir, { recursive: true, force: true });
    throw new Error(`--surface-emit-floor: the solver${rev ? ` at ${rev}` : ""} has no item 11 (plan 13.26)`);
  }
  // --source-expansion (plan 16.19, item 16): refused by a solver without it.
  const sourceExpansionOn = args.includes("--source-expansion");
  if (sourceExpansionOn && typeof F.moleChange !== "function") {
    rmSync(snapshot.dir, { recursive: true, force: true });
    throw new Error(`--source-expansion: the solver${rev ? ` at ${rev}` : ""} has no item 16 (plan 16.19)`);
  }
  // --oxygen-limit (plan 16.61, item 4).
  const oxygenLimitOn = args.includes("--oxygen-limit");
  // --burner-vapour (FDS work list, 2026-12-01).
  const burnerVapourOn = args.includes("--burner-vapour");
  const vapourMixingOn = args.includes("--vapour-mixing");
  // --strict-seal (TASK-040): 1-D normal-crest seal rule in voxelize.js occupancy + roof-bounded burnerBase (off by default).
  const strictSealOn = args.includes("--strict-seal");
  if (oxygenLimitOn && !("oxygenLimit" in F.DEFAULTS)) {
    rmSync(snapshot.dir, { recursive: true, force: true });
    throw new Error(`--oxygen-limit: the solver${rev ? ` at ${rev}` : ""} has no item 4 (plan 16.61)`);
  }
  // --two-step-co (plan 16.61, item 5).
  const twoStepCOOn = args.includes("--two-step-co");
  if (twoStepCOOn && !("twoStepCO" in F.DEFAULTS)) {
    rmSync(snapshot.dir, { recursive: true, force: true });
    throw new Error(`--two-step-co: the solver${rev ? ` at ${rev}` : ""} has no item 5 (plan 16.61)`);
  }
  const walls = flag("--walls", "test");
  const fuelRule = flag("--fuel", "test");
  // --store-bead (plan 16.61, item 3): what a bead's reading needs, stored each second; no pair changes.
  const storeBeadOn = args.includes("--store-bead");
  const cases = [];
  const skipped = [];
  for (const d of datasets) {
    const plan = PLAN[d];
    if (!plan) throw new Error(`unknown dataset ${d} (known: ${Object.keys(PLAN).join(", ")})`);
    const data = JSON.parse(readFileSync(path.join(HERE, "data", `${d}.json`), "utf8"));
    // A series prepared with choices still to be recorded in the plan (fsri-chairs, 15.4) says so before it runs.
    if (data.openChoices?.length) console.log(`${d}: its data file lists ${data.openChoices.length} choices to record in the plan before this run counts:\n  ${data.openChoices.join("\n  ")}`);
    for (const h of cellsArg) {
      if ((plan.skipCells || []).some((x) => Math.abs(x - h) < 1e-9) && !args.includes("--all-cells")) {
        skipped.push({ dataset: d, cell: h, why: "too slow on this cell for the suite's time budget (plan section 12); --all-cells runs it" });
        continue;
      }
      for (const T of data.tests) {
        const id = `${d}/${T.id}`;
        if (only && !new RegExp(only).test(id)) continue;
        // --horizon-cap shortens every run (a smoke test only: results are not comparable with the plan's).
        const horizon = Math.min(plan.horizon(T), Number(flag("--horizon-cap", Infinity)));
        // Cost estimate for the queue: the domain's cells (bounding box) x seconds x the fire's speed.
        const bb = T.geometry.meshes.reduce((a, m) => [Math.min(a[0], m[0]), Math.max(a[1], m[1]), Math.min(a[2], m[2]), Math.max(a[3], m[3]), Math.min(a[4], m[4]), Math.max(a[5], m[5])], [Infinity, -Infinity, Infinity, -Infinity, Infinity, -Infinity]);
        const vol = (bb[1] - bb[0] + 2 * h) * (bb[3] - bb[2] + 2 * h) * (bb[5] - bb[4] + 2 * h);
        const cost = (vol / h ** 3) * horizon * Math.max(2, Math.sqrt(T.burner.peakW / 1e5));
        cases.push({ id: `${id}@${h}`, dataset: d, test: T, h, horizon, solver, steadyFrom: plan.steadyFrom, cost, core: snapshot.core, walls, fuelRule, wallLayers, leakage: leakageOn, snap: snapRule, pockets: pocketRule, ...(shift ? { shift } : {}), ...(strictSealOn ? { strictSeal: true } : {}), surfaceRayStart: surfaceRayStartOn, surfaceEmitFloor: surfaceEmitFloorOn, burnerFlameRays: burnerFlameRaysOn, flameRadiantOnce: flameRadiantOnceOn, gasRadiation: gasRadiationOn, gasTables: gasTablesFile ? path.resolve(gasTablesFile) : null, sourceExpansion: sourceExpansionOn, burnoutHeat: burnoutHeatOn, ...(storeBeadOn ? { storeBead: true } : {}), ...(pressureStatsOn ? { pressureStats: true } : {}), ...(storeSpeciesOn ? { storeSpecies: true } : {}), ...(oxygenLimitOn ? { oxygenLimit: true } : {}), ...(twoStepCOOn ? { twoStepCO: true } : {}), ...(burnerVapourOn ? { burnerVapour: true } : {}), ...(vapourMixingOn ? { vapourMixing: true } : {}) });
      }
    }
  }
  cases.sort((a, b) => b.cost - a.cost);
  // What each dataset measures (so a stopped run counts against exactly those quantities).
  const measures = {};
  for (const cs of cases) {
    const m = (measures[cs.dataset] ||= new Set());
    if (cs.test.trees?.length) (m.add("hglTemperature"), m.add("hglDepth"));
    if (cs.test.trees?.some((tr) => tr.head?.length)) m.add("headTemperature");
    if (cs.test.probes?.length) m.add("doorVelocity");
    if (cs.test.profiles?.length) m.add("neutralPlane");
    if (cs.test.doorFlow) m.add("doorMassFlow");
    for (const p of cs.test.points || []) m.add(p.quantity);
    if (cs.test.door && cs.test.measured?.door?.z?.length) (m.add("doorVelocity"), m.add("doorVelocityCell"), m.add("neutralPlane"));
  }
  // Default 4: a NIST/NRC run on 0.27 m cells holds about 200 MB, and this PC often has 2 to 3 GB free.
  const jobs = Math.max(1, Math.min(Number(flag("--jobs", 4)), cases.length));
  console.log(`${cases.length} runs, ${jobs} at a time${skipped.length ? `; skipped: ${skipped.map((s) => `${s.dataset} at ${s.cell} m`).join(", ")}` : ""}`);
  const t0 = performance.now();
  const runs = new Array(cases.length);
  let next = 0, done = 0;
  await Promise.all(
    Array.from({ length: jobs }, async () => {
      while (next < cases.length) {
        const q = next;
        next += 1;
        runs[q] = await new Promise((resolve) => {
          const w = new Worker(snapshot.harness, { workerData: cases[q] });
          w.once("message", resolve);
          w.once("error", (e) => resolve({ id: cases[q].id, dataset: cases[q].dataset, test: cases[q].test.id, cell: cases[q].h, horizon: cases[q].horizon, health: { ok: false, reason: `error: ${e.message}` }, pairs: [], wallSeconds: 0, cells: 0, plumeIndex: null }));
        });
        done += 1;
        const r = runs[q];
        const brief = r.pairs.filter((p) => ["hglTemperature", "doorVelocity", "ceilingJet"].includes(p.quantity)).slice(0, 3).map((p) => `${p.quantity} ${p.device} ${p.model?.toFixed?.(1)}/${p.measured?.toFixed?.(1)}`).join("; ");
        console.log(`  [${done}/${cases.length}] ${r.id}: ${r.cells} cells, ${r.wallSeconds} s${r.health.ok ? "" : `, STOPPED (${r.health.reason} at ${r.health.time ?? "?"} s)`}; ${brief}${r.pressure ? `; sweeps mean ${r.pressure.sweepsMean}, max ${r.pressure.sweepsMax}, divergence left ${r.pressure.divergenceLeftMax} 1/s` : ""}`);
      }
    }),
  );
  const report = {
    generated: new Date().toISOString(),
    tool: "tools/calibration/validation-suite.mjs",
    plan: "wiki/research/fire-calibration-plan-2026-11-11.md, section 12 (pre-registered before the baseline)",
    node: process.version,
    cpu: os.cpus()[0]?.model?.trim(),
    jobs,
    wallSeconds: (performance.now() - t0) / 1000,
    git: { ...git, solverRev: snapshot.rev, snapshotDigests: snapshot.digests, snapshotLfDigests: snapshot.lfDigests, harnessDigests: snapshot.harnessDigests },
    solver: { overrides: solver, defaults: { ...F.DEFAULTS }, health: { ...F.HEALTH } },
    settings: { datasets, cells: cellsArg, tests: only, ...(shift ? { shift } : {}), ...(strictSealOn ? { strictSeal: "on: 1-D normal-crest seal rule in occupancy() and roof-bounded burnerBase (--strict-seal; TASK-040)" } : {}), snap: snapRule === "nearest" ? "nearest: every face to its nearest cell plane (plan 13.21)" : snapRule === "holes" ? "holes: the seal rule, then each HOLE and open vent to its nearest cell planes (snapHoles, 2026-12-01)" : "seal (the voxeliser's rule before plan 13.21)", pockets: pocketRule === "keep" ? "kept (the trees as before plan 13.22)" : "a tree ends below its first pocket (plan 13.22)", fuel: fuelRule === "app" ? "class A, CO2 per joule matched (diagnostic)" : "each test's own fuel: heat of combustion and yields (plan 12.9)", walls: walls === "stone" ? "the solver's stone (diagnostic)" : `each test's own surfaces from its FDS input, areal heat capacity matched over one cell${wallLayers ? "; and their layers passed to the solver (--wall-layers)" : " (lumped; no layers passed)"}`, surfaceRayStart: surfaceRayStartOn ? "on: a surface's rays start on its emitting face (--surface-ray-start; plan 13.25, item 10)" : "off", surfaceEmitFloor: surfaceEmitFloorOn ? "on: a surface emits from just above ambient (--surface-emit-floor; plan 13.26, item 11)" : "off", burnerFlameRays: burnerFlameRaysOn ? "on: the burner's radiant part leaves from its flame (--burner-flame-rays; plan 16.10, item 12)" : "off", flameRadiantOnce: flameRadiantOnceOn ? "on: the burner's flame radiates its radiant fraction once (--flame-radiant-once; plan 16.14, item 14)" : "off", ...(gasRadiationOn ? { gasRadiation: "on: the gas's CO2 and H2O radiate, on the CPU (--gas-radiation; plan 16.43, item 8, second attempt)" } : {}), sourceExpansion: sourceExpansionOn ? "on: the gas a source adds pushes out the gas it displaces (--source-expansion; plan 16.19, item 16)" : "off", ...(burnoutHeatOn ? { burnoutHeat: "on: burn-out's last heat to the cell's gas, and no flame front from a solid of no capacity (--burnout-heat; plan 16.33, item 18)" } : {}), ...(storeBeadOn ? { storeBead: "on: each temperature device's gas temperature, gas speed and nearest wall surface temperature stored each second (--store-bead; plan 16.61, item 3)" } : {}), ...(pressureStatsOn ? { pressureStats: "on: each run records the pressure step's sweeps and the divergence error it leaves (--pressure-stats; plan 16.61, item 1)" } : {}), ...(storeSpeciesOn ? { storeSpecies: "on: each run keeps series.species, the model's temperature, soot density, CO, CO2 and O2 each second at the head-height cells and at the analysers' and smoke meters' cells (--store-species; plan 16.54; lib/species.mjs); nothing stored is compared" } : {}), ...(oxygenLimitOn ? { oxygenLimit: "on: no gas fuel burns under FDS's oxygen limit for its fuel (--oxygen-limit; plan 16.61, item 4)" } : {}), ...(twoStepCOOn ? { twoStepCO: "on: the burner's fuel burns in two steps, to CO first (--two-step-co; plan 16.61, item 5)" } : {}), ...(burnerVapourOn ? { burnerVapour: "on: the burner's unburnt fuel becomes vapour in its cells, carried and burnt by the gas (--burner-vapour)" } : {}), ...(vapourMixingOn ? { vapourMixing: "on: the burner's vapour burns at least at FDS's mixing rate (--vapour-mixing)" } : {}), plan: Object.fromEntries(Object.entries(PLAN).map(([k, v]) => [k, { horizon: String(v.horizon), steadyFrom: v.steadyFrom ?? null, skipCells: v.skipCells ?? [] }])), skipped, series: SERIES, verdictRule: VERDICT, claimRule: CLAIM, sigmaE: S.SIGMA_E, measures: Object.fromEntries(Object.entries(measures).map(([d, q]) => [d, [...q]])) },
    runs,
  };
  await bothWays(report, S, measures, Object.fromEntries(cases.map((cs) => [`${cs.dataset}/${cs.test.id}`, cs.test])), Rsnap);
  rmSync(snapshot.dir, { recursive: true, force: true });
  printTables(report);
  if (jsonOut) {
    mkdirSync(path.dirname(path.resolve(jsonOut)), { recursive: true });
    writeFileSync(path.resolve(jsonOut), JSON.stringify(report, null, 1) + "\n");
    console.log(`\nwrote ${jsonOut}`);
  }
}

// Run only as a script (head-temperature.mjs imports the summary functions).
if (isMainThread && process.argv[1] && path.resolve(process.argv[1]).toLowerCase() === fileURLToPath(import.meta.url).toLowerCase()) await main();
else if (!isMainThread) parentPort.postMessage(await runCase(workerData));
