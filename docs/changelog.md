# Changelog

Chronological record of major changes to Topologic Studio, newest first. For an overview of the current tool, see [README.md](../README.md). For equations, solver details, and calibration status, see [Methods and verification](methods-and-verification.md).

## 2026-12-10

- **Concise UI text and research-tool disclaimer (PR #50, `82bcd0f`).** Shortened explanatory text across `139` UI blocks (`-63.2%` words, `9,251` to `3,405` words across `11` files) with no layout or behaviour changes in response to Wassim Jabi's review, and added a clear research-tool scope disclaimer directly below the Step 2 Run buttons, in the viewport status bar, and in both READMEs.
- **Unconditional PR unit-test gate and robust sprinkler speed test (PR #49, `8126dcc`).** Removed branch and path filters from `.github/workflows/test.yml` so `npm test`, `npm run lint`, and `npm run build` run on every pull request, and replaced fixed `100 ms` timing thresholds in `src/core/sprinklerObstructions.test.mjs` with baseline-calibrated ratios plus a `5,000`-obstruction `boxIndex` spatial culling check (passing `5` consecutive full test runs on a busy host).
- **13 direct solver and WebGPU audit fixes (PR #48, `7a10bfb`).** Landed `13` zero-default-change fixes (`F-02` to `F-05`, `F-08`, `F-10` to `F-13`, `F-15`, `F-17` to `F-19`) activating their regression tests in `src/core/auditFindings.test.mjs` (`851` pass, `0` fail, `6` switched findings remaining `todo` pending suite runs) while keeping default and validation-configuration outputs bit-identical.
- **Five single office rooms cross-checked against FDS 6.11.2 (code-to-code verification, default configuration).** Compared default PlumeGraph (`burnerVapour = 0`, `snapDoors = false`) against single-process FDS 6.11.2 across `5` single office rooms from `3` sample IFCs (`12.3` to `37.8 m^2`, `0.20` to `0.25 m` cells, matched linings, `527` walkable nodes; FDS cross-check proposed by Wassim Jabi and reinforced by Dr Abdulrahman). Passed all `4` physical comparison gates (`60 C` arrival pooled median `-15.0 s`, IQR `10.0 s`; `10 m` visibility `0.0 s`, IQR `10.0 s`; `120 s` off-plume layer height MAE `0.195 m`; peak upper-layer rise ratio `1.226`, `1.129` across `3` well-ventilated rooms), but **failed Gate 0** (`+-10%` frame-peak HRR parity) on `2` windowless rooms (`office2s_bay` `-35.0%` at `85.2%` combustion efficiency; `nibs_150_2door` `-17.7%` at `92.7%` efficiency) where FDS oxygen-limited extinction throttled late-stage burning past `240 s` while default `burnerVapour = 0` released full prescribed HRR unconditionally. Code-to-code verification only, not experimental validation.
- **WebGPU `burnerVapour` port, `strictSeal` switch, and public text alignment (PRs #44 to #47, `aae9218` to `f64bb1f`).** Ported `burnerVapour` and `vapourMixing` to WebGPU (PR #47, closing `F-01`; bit-identical off, `6/6` single-step parity, Duplex and Clinic within bands, with a disclosed pre-existing Office CPU/GPU run-parity gap `1.062` peak HRR / `1.118` untenable nodes queued for diagnosis); expanded unit and audit test coverage (PR #46); added the off-by-default `strictSeal` voxeliser switch curing `dy = +0.1 m` wall-clipping burner failures (PR #45); and aligned public text, Methods, and user guide pages with calibration reports (PR #44).

## 2026-12-09

- **PlumeGraph solver display name.** Renamed user-facing solver labels from Flamescapes to **PlumeGraph** across the UI, run cards, figures, Methods, and docs while preserving all internal settings keys (`flamescapes*`) and saved-file formats for backward compatibility, and crediting the Flamescapes paper (Wrede et al. 2026, doi:10.1145/3842518).
- **FDS 6.11.2 replays for all nine examples (gzipped, box coverage).** Added gzipped `.fds-replay.json.gz` replays decoded with `DecompressionStream("gzip")` for the remaining seven examples plus a second stair-route box on Medical clinic (NIBS), box coverage notices (`FDS covers this box only`) for clipped domains, and legacy `.json` compatibility.
- **Heat map figure exported directly from the run.** Built SVG and PNG heat map figures directly from the active run's frame on screen (even when viewing smoke, gases, or after Stop) with a title, colour bar, fire origin and hottest-node markers, legend, model north, and research disclaimer.
- **Smoke exhaust from the IFC (off by default, CPU only).** Added an Advanced switch under PlumeGraph fire settings (`Smoke exhaust (from the IFC)`) that extracts gas from ceiling or wall vent patches at IFC fan or smoke-extract air terminal positions. Uses `Pset_FanTypeCommon.NominalAirFlowRate` when present and requires an explicit user-entered flow rate otherwise (no default flow is invented). Failed the 40-run NFPA 92 (2021) analytical verification matrix (steady-layer MAE 1.68 m at 0.34 m and 1.93 m at 0.27 m, Q-monotonicity, plugholing dilution, and energy ledger closure) and remains off by default and unverified.
- **Smoke control notice on the run card.** Studio now inspects the loaded IFC and any linked MEP models for fans, fire or smoke dampers, and smoke-extract air terminals, and displays a one-line notice on the Run panel and Run card when smoke-control hardware is present but not simulated.
- **Floor-level gas burning switch (off by default).** Added `gasBurningFloor` behind a Research switch (off by default). The 316-run Stage 3a item-to-item spread study confirmed that flame-front spread between items remains not calibrated on both settings.
- **People movement and smoke speed evaluation (Stages M1 to M3).** Recorded held-out evaluations against Forschungszentrum Julich bottleneck and corridor data (Stage M1, fail), Geoerg et al. (2025) pre-movement distributions (Stage M2, fail), and digitised figures from Seike et al. (2017) for walking speed in smoke (Stage M3, pass in light smoke for normal walking only; emergency evacuation fails; dense smoke untested). Also recorded Stage V2/V3 smoke density evaluation on NIST/NRC, FAA Cargo, and held-out Hasenheide apartment fires (pooled smoke density remains not calibrated; held-out Hasenheide lands within the calibrated band at 0.34 m).
- **Layered walls from the IFC (off by default, CPU only).** Added `Layered walls (from the IFC)` under Advanced PlumeGraph fire settings (`thickWalls`). Reads multi-layer IFC wall, slab, and roof build-ups, maps matched materials to thermal properties, falls back to stone for unmatched names, and reports which layers read as stone on the Run card. Layered walls pass the 218-run validation suite for thermal layer quantities (doubling multi-lab calibrated thermal cells from 3 to 6); IFC material name mapping itself is not validated.

## 2026-12-08

- **People walk with the fire again; runner off by default.** Coupled people playback with the fire timeline by default and moved the looping single-runner marker behind an Advanced toggle (`Show a runner`, off by default).
- **FDS replays in Advanced.** Exposed `Results from: PlumeGraph / FDS (imported)` under Advanced PlumeGraph fire settings for examples that ship pre-computed FDS 6.11.2 replays (initially Duplex apartment and Office, two storeys; expanded to all nine examples on 2026-12-09).
- **Phone layout keeps the model in view.** Reworked narrow-screen layout (`~390 px`) into a bottom sheet so the 3D building stays visible above the controls.
- **State audit.** Confirmed that analysis runs read only settings exposed by the current interface and carry no hidden defaults from removed controls.

## 2026-12-07

- **Three-step workflow with progressive disclosure.** Replaced the four-step Model, Graph, Route, Simulate workflow with three steps (**Load**, **Run**, **Results**) backed by **Basic** (default), **Advanced**, and **Research** tiers.
- **Walkable graph and people fixes.** Kept roofs, canopies, and attic voids off the walkable graph, prevented people from spawning outside the building, removed agents on exit arrival, and listed exact reasons for spaces excluded from simulation.
- **Heat map export and accessibility fixes.** Fixed heat map SVG and PNG clipping and stale downloads, kept live status hints visible when Explain is off, restored keyboard focus rings, added switch ARIA roles, and added contrast fixes from the UI accessibility review.
- **Multi-layer wall conduction (`thickWalls`) and mass-conserving transport (`conserveMass`).** Added off-by-default solver options for layered wall heat conduction (with reversed outdoor face stacks) and low-Mach conservative mass and species transport, plus unit tests mirroring Lean 4 claims for `snapHoles`, `burnerVapour`, and corridor decay.

## 2026-12-06

- **Validation configuration baseline (`a18cd68`).** Enabled `confinementWallFree` and FDS natural wall convection by default and ported both to WebGPU, forming the validation configuration evaluated across the 218-run validation suite, the 174-run grid convergence study (`0.34 m`, `0.17 m`, `0.085 m`), and the 406-run horizontal grid-translation study (`0.34 m`).
- **Scenario screening pilot.** Added successive halving and Hyperband multi-fidelity screening tools (`tools/screen/`) for comparing worst-case ignition and door scenarios across coarse and fine grids.
- **Mutation test hardening.** Added targeted unit tests closing 18 surviving code mutations identified by an independent mutation check.

## 2026-12-01

- **FDS 6.11.2 exporter and replay importer.** Added FDS input generation (`tools/lib/example-scene.mjs`), PLOT3D smoke and gas extraction (`tools/fds-replay.mjs`), node-position matching (`src/core/fdsReplay.js`, refusing matches below 90%), and solver-vs-FDS comparison scripts (`tools/fds-vs-solver.mjs`).

## 2026-11-29

- **Verification suite and radiation/chemistry options.** Added 10 analytical and code-to-code verification cases from the FDS Verification Guide, thermocouple bead temperature readouts, head-height tenability times (60 C, heat FED 0.3, CO/O2 asphyxiant FED, 10 m visibility), and off-by-default CPU switches for gas radiation (`gasRadiation`), oxygen-limited combustion (`oxygenLimit`), two-step CO (`twoStepCO`), and timber linings.
- **CI test and lint gate.** Added unit test and ESLint checks gating pull requests and production deployments.

## 2026-11-24 to 2026-11-25

- **People leaving flow limits and tenability options.** Enabled corridor and stair passage flow limits by default, kept the floor speed from lifting smoke-slowed walkers above the smoke relation, fixed the evacuation clock display, and added off-by-default switches for Purser's asphyxiant dose form and Heskestad's 1.8 m detector entry lag.

## 2026-11-13

- **Calibration against measured compartment fires.** Rebuilt the PlumeGraph transport scheme (based on Flamescapes) and evaluated it against eight held-out compartment fire series (178 runs across Steckler, NBS multi-room, NIST/NRC, WTC, UL/NIST vents, ATF corridors, and UL FSRI burners and furniture). Added `src/core/calibrationStatus.js` and the Run card verdict stating what held-out measurements support on the chosen grid size.

## 2026-11-12

- **Sprinkler activation cross-validated against measured tests.** Checked the Alpert ceiling jet and Heskestad RTI sprinkler opening estimate against 29 measured compartment and open-ceiling sprinkler tests (71 measured heads across four data sets from NIST reports and Bittern 2004 via the FDS Validation Guide; median predicted-to-measured opening time 0.96 to 1.10 on 2026-11-24 with walls at 10 W/(m^2 K), around one tenth late in small closed rooms). Added a room-type check for IFC spaces and moved `Methods` to a dedicated readable dialog.

## 2026-11-11

- **Performance-based check and run records.** Added an optional ASET/RSET performance-based check (ISO 13571 tenability at head height, configurable safety factor and pre-movement delay, optional batch across likely ignition points), sprinkler layout and activation, and printable HTML/Markdown run records listing every assumed value.

## 2026-11-10

- **Fire service arrival runs and browser run cache.** Added the option to run PlumeGraph until smoke detection plus fire service response time (using UK, US, or custom response times), local browser caching of finished runs in IndexedDB, and per-node CSV export.

## 2026-11-08 to 2026-11-09

- **Guided runs, likely ignition points, and IFCNet material checks.** Added built-in guided walkthroughs, ignition-point ranking from residential and non-residential fire statistics, and on-device IFCNet classification for unnamed IFC geometry.
- **People leaving, fire growth by class, and multi-storey support.** Added crowd evacuation simulation with room-density occupancy and smoke-slowed walking, ISO 3941 fire classes and growth rates, multi-storey stair and ramp routing, linked MEP IFC federation, and initial Lean 4 proofs for core fire and egress equations.
