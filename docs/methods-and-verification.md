# Methods, calibration, and verification

Technical reference for Topologic Studio's three-step pipeline, fire and egress solvers, calibration and verification status, dataset attributions, Lean 4 proofs, server API, repository layout, and deployment. For a quick tour of the app, see [README.md](../README.md). For dated milestones, see [Changelog](changelog.md).

> **Research tool.** Topologic Studio is not for code compliance or life-safety design. Results apply only within the stated calibration scope below and in Methods.

---

## Three-step workflow and progressive disclosure

Studio organizes the browser workspace into three steps:

1. **Load.** Open an IFC 2x3 or IFC 4 model, a GeoJSON rooms file, or one of the nine built-in examples. Optionally link a second MEP IFC model to read sprinklers, beams, ducts, fans, and smoke dampers.
2. **Run.** Pick the fire origin, start point, and exit (or let Studio place defaults), choose what burns first, growth rate, doors, sprinklers, and occupant count, and click **Run analysis** or **Quick preview (coarse, 60 s)**.
3. **Results.** Inspect exit time, people cut off, hazard arrival, code travel checks, live smoke and temperature overlays, people walking with the fire, and figure or CSV exports.

Each step presents **Basic** controls by default, an **Advanced** toggle for engineering options (fire model selection, FDS replays, layered walls, smoke exhaust, walkable graph parameters, sprinkler options, performance-based ASET/RSET checks, and people settings), and a **Research** toggle under Settings for experimental switches, Q-learning, and solver comparison. Concise UI copy (`-63.2%` words across `139` interface text blocks in PR #50) pairs with a standing research-tool scope disclaimer directly beneath the Step 2 Run buttons, in the viewport status bar, and in both READMEs.

### Pipeline

```text
  IFC file (stays in the browser)
     |
     v
  web-ifc + That Open Engine  --->  3D model, storeys, spaces, doors, walls,
     |                              MEP elements, wall layers, smoke control
     v
  Walkable graph worker       --->  floor grid, door links, stairs, ramps,
     |                              reachable zones (excluding roofs and attics)
     v
  Fire and smoke worker       --->  PlumeGraph 3D solver (WebGPU or CPU),
     |                              optional Two-zone screening, or imported FDS
     v
  Routing and people          --->  A* routes, rerouting around fire, crowd
                                    movement with smoke slowing, code checks
```

### What runs where

- **In the browser (no server required):** IFC loading and linked MEP federation, walkable graph construction, A* shortest and hazard-weighted routes, PlumeGraph 3D fire and smoke simulation (WebGPU with CPU fallback), two-zone room-scale screening, FDS replay playback (including gzipped replays via `DecompressionStream`), sprinkler layout and activation, people evacuation, code travel and ASET/RSET checks, run-backed heat map SVG/PNG figure export, GIF capture, CSV export, and browser run caching (IndexedDB).
- **Optional Python backend (`topologicpy-web-backend`):** TopologicPy graph comparison (`Navigation` graph), server-side multi-route comparison, and TopologicPy JSON export interoperability. The site works without the backend running.

---

## Fire calibration and verification status

PlumeGraph is based on Flamescapes (Wrede, Wagner, Pałubicki, Michels and Pirk 2026, ACM Transactions on Graphics 45(6), Article 246, doi:10.1145/3842518). Every figure below comes directly from the repository's calibration and verification reports and validation suite JSON files.

### Pre-registered grading bands

Studio classifies predicted-to-measured ratios using two statistics from the FDS Validation Guide (bias `delta` and model relative standard deviation `sigma_M`) evaluated across independent laboratories:

- **Calibrated:** `0.80 <= delta <= 1.25` and `sigma_M <= 0.35`, confirmed across multiple independent laboratories (with no laboratory outside the indicative band).
- **Indicative:** `0.67 <= delta <= 1.50` and `sigma_M <= 0.50`, or within the calibrated band on one laboratory only.
- **Not calibrated:** outside the indicative band, or not evaluated against measurements.

### Validation configuration compartment fire baseline (0.34 m and 0.27 m grids)

The default PlumeGraph validation configuration (`a18cd68`, `--snap holes --burner-vapour`, `conserveMass = 0`) was evaluated across a 218-run validation suite covering five compartment fire series (Steckler, NBS multi-room, NIST/NRC, WTC, and ATF corridors), and earlier across eight held-out series (178 runs adding UL/NIST vents and UL FSRI burners and furniture).

| Quantity | Default lumped walls (`0.27 m`) | Default lumped walls (`0.34 m`) | Layered walls (`thickWalls = 1`, `0.27 m` / `0.34 m`) |
| --- | --- | --- | --- |
| Hot gas layer temperature (`hglTemperature`) | Calibrated (`delta = 0.963`, `sigma_M = 0.223`, 2 labs) | Indicative (`1.002`, `0.216`) | Calibrated at both `0.27 m` and `0.34 m` (2 labs) |
| Hot gas layer depth (`hglDepth`) | Calibrated (`delta = 0.978`, `sigma_M = 0.172`, 2 labs) | Calibrated (1 lab, `1.106`, `0.158`) | Calibrated at both `0.27 m` and `0.34 m` (2 labs) |
| Ceiling jet temperature (`ceilingJet`) | Indicative (`1.083`, `0.257`) | Calibrated (`delta = 1.104`, `sigma_M = 0.156`, 2 labs) | Calibrated at both `0.27 m` and `0.34 m` (2 labs) |
| Head-height temperature (`headTemperature`) | Calibrated (1 lab, `0.990`, `0.209`) | Indicative (`1.034`, `0.212`) | Calibrated at `0.27 m` (1 lab); indicative at `0.34 m` |
| O2, CO2, neutral plane | Indicative (`0.27 m`) | Indicative (`neutralPlane`, `0.912`, `0.065`, 1 lab), not calibrated (`o2`, `co2`) | Same bands as baseline |
| Smoke density (`smoke`), doorway velocity, doorway mass flow | Not calibrated | Not calibrated | Not calibrated |

In the live browser UI, `src/core/calibrationStatus.js` summarizes the earlier 8-series held-out check on the Run card (where layer depth is calibrated on `0.20`, `0.27`, and `0.34 m`; neutral plane is calibrated at `0.20 m` and indicative at `0.27 m`; layer temperature, ceiling jet, and CO2 are indicative; head temperature, O2, doorway flow, and visibility are not calibrated).

### Layered walls (`thickWalls`, off by default)

Switching **Layered walls (from the IFC)** on in Advanced runs multi-layer wall conduction on the CPU. Across the 218-run validation suite (`0` stopped runs, `0` drops), multi-laboratory calibrated cells double from `3` to `6`: `hglTemperature`, `hglDepth`, and `ceilingJet` all reach multi-lab calibrated status at both `0.27 m` and `0.34 m`. Note that IFC material name mapping itself (matching BIM layer names to thermal conductivity, density, and heat capacity, with stone fallback for unmatched names) is not validated; unmatched layers are disclosed on the Run card.

### Grid convergence and shift sensitivity (not grid independent)

A 174-run grid refinement study across `0.34 m`, `0.17 m`, and `0.085 m` cells and a 406-run horizontal grid-translation study at `0.34 m` on the Steckler and NBS multi-room series showed that calibration holds at `0.34 m` and is **not grid independent** or shift-invariant:

- On Steckler refinement (`0.34 m -> 0.17 m -> 0.085 m`), hot gas layer temperature bias shifts upward (`delta = 1.029 -> 1.292 -> 1.353`) and layer depth downward (`1.145 -> 0.776 -> 0.747`).
- On NBS multi-room refinement, the solver is not yet in an asymptotic grid-independent range between `0.34 m` and `0.085 m`, though higher plume resolution (`D*/dx` crossing `4.7` at `0.085 m`) brings NBS temperatures into band.
- Across 406 horizontal grid-translation runs (`0.1 m` and `0.2 m` shifts at `0.34 m`), non-clipping shifts produce `20.2%` median hot-layer temperature movement on Steckler (`20.6%` head-height temperature; `3.9%` layer depth) and `32.2%` to `38.7%` on NBS (`9.5%` layer depth), while `dy = +0.1 m` triggers wall-clipping failure on `3/3` NBS and `15/55` Steckler corner-burner runs. An off-by-default `strictSeal` voxeliser switch (PR #45, bit-identical when off) removes those `dy = +0.1 m` wall-clipping failures (`0` broken runs) and lowers Steckler hot-layer shift movement from `20%` to `10%`, while remaining off by default pending multi-laboratory decision.

### Smoke density and visibility (not calibrated)

Pooled smoke extinction evaluation across the calibration datasets (NIST/NRC and FAA Cargo Compartments, `n = 28`) gives **`not calibrated`** at both `0.27 m` (`delta = 1.812`, `sigma_M = 0.770`) and `0.34 m` (`delta = 1.821`, `sigma_M = 0.790`), with `0` of `2` laboratories in band. On the held-out BCL/VIB Hasenheide apartment series (14 heptane pool-fire runs, `n = 40` upper-layer 2.3 m light-extinction paths, 1 laboratory), predictions land within the calibrated band at `0.34 m` (`delta = 0.820`, `sigma_M = 0.158`; weighted `0.823`, `0.131`) and indicative unweighted at `0.27 m` (`0.795`, `0.305`). Forced-airflow FM/FPRF Data Center experiments (`n = 9`, 78 and 265 ACH) are diagnostic only and never pooled.

### Flame-front spread between items and embers (not calibrated)

A 316-run study of item-to-item flame-front spread (Stage 3a, testing both default `gasBurningFloor = 0` and off-by-default `gasBurningFloor = 1` at `0.27 m` and `0.34 m`) gives **`not calibrated`** (`FAIL`). Spreading between separate combustible items hits a ballistic percolation threshold (`flameSpeed * flameLifetime >= h`). Only pooled held-out peak heat release rate at `0.34 m` enters the band (`delta = 0.800 to 0.865`), capped at **indicative (one laboratory)** and never calibrated. Embers remain off by default and **not calibrated**.

### Smoke exhaust from the IFC (off by default, failed NFPA 92 verification)

**Smoke exhaust (from the IFC)** under Advanced extracts gas through ceiling or wall solid-face vent patches on the CPU using `Pset_FanTypeCommon.NominalAirFlowRate` (or a mandatory user-entered assumption shown on the Run card; no default flow is invented). Across the completed 40-run NFPA 92 (2021) verification matrix (`tools/verification/nfpa92-smoke-exhaust.mjs`, gating adiabatic set plus comparison gypsum set at `0.34 m` and `0.27 m`), it **failed verification (`NOT verified against NFPA 92`)**: steady-layer height `MAE` reached `1.68 m` (`0.34 m`) and `1.93 m` (`0.27 m`) with max errors of `3.47 m` and `3.56 m` (criterion `<= 1.50 m` / `<= 0.85 m`; secondary BRE BR 368 `1.73 / 1.99 m`, CIBSE Guide E `2.13 / 2.38 m`), heat-release monotonicity failed (`0/3` at `0.34 m`, `1/3` at `0.27 m`), centered-vent plugholing dilution inverted (`B3` exhaust-to-layer ratio `2.68 / 2.94` vs `B3-split` `1.69 / 1.75`), and adiabatic energy ledger residuals reached `0.264 to 0.410` (partly an omitted burner radiant term in the script ledger). It passed below-flame `C1` depth, four-inlet split lift (`+0.55 m` and `+1.42 m`), `0.27` vs `0.34 m` grid convergence (`0.145 m` median), and `20/20` adiabatic solver health. This check is analytical code-to-equation verification only, not experimental validation, and mechanical smoke exhaust remains off by default.

### FDS replays (code-to-code comparison)

All nine example buildings include pre-computed FDS 6.11.2 replay files: one whole-model replay (`buildingSMART sample scene`, `112/112` walkable nodes, `100.0%`) and eight clipped 30k-cell boxes (plain `.fds-replay.json` for `Duplex apartment` at `66.6%` and `Office, two storeys` at `45.2%`; gzipped `.fds-replay.json.gz` decoded with `DecompressionStream("gzip")` for the remaining examples, including two selectable boxes on `Medical clinic` covering `2.1%` centre and `5.1%` stair route). Switching **Results from** to **FDS (imported)** under Advanced PlumeGraph fire settings maps PLOT3D gas and soot fields onto graph nodes by 3D position (refusing matches below 90%) and labels clipped domains with `FDS covers this box only`. Wassim Jabi first proposed checking the fire solver against FDS; Dr Abdulrahman reinforced it. Comparing PlumeGraph against FDS is code-to-code verification, not experimental validation.

#### Five single office rooms vs FDS 6.11.2 (default configuration)

A pre-registered single-room code-to-code cross-check (ASTM E1355 and ISO 16730-1, not experimental validation) compared default PlumeGraph (`burnerVapour = 0`, `snapDoors = false`) against single-process FDS 6.11.2 across five single office rooms extracted from three sample IFCs (`kit-ac20-institute.ifc`, `nibs-office.ifc`, `office-two-storey.ifc`; floor areas `12.3` to `37.8 m^2`, cell sizes `0.20` to `0.25 m`, matched wall and slab linings, shared voxelised solid masks, burner-only `300 s`):

- **Passed (4 of 4 physical comparison gates, `527/527` walkable nodes paired, `0` stops):**
  - Head-height `60 C` arrival (`1.8 m`): pooled median `PlumeGraph - FDS = -15.0 s` (`IQR 10.0 s`, `5/5` rooms within `<= 45 s`, range `-15.0` to `-10.0 s`).
  - Head-height `10 m` visibility arrival (`1.8 m`, governing first tenability failure on every paired node): pooled median `0.0 s` (`IQR 10.0 s`, `5/5` rooms within `<= 35 s`, range `-5.0` to `+5.0 s`). Smoke visibility itself remains not calibrated against physical measurements.
  - Off-plume smoke-layer height at `120 s` (four corner trees per room, identical Janssens-Tran reduction): pooled MAE `0.195 m` (`bias +0.195 m`, `5/5` rooms within `<= 0.45 m`, range `+0.040` to `+0.343 m`).
  - Peak upper-layer temperature rise ratio (`0` to `300 s`): pooled geometric mean `1.226` (`4/5` rooms inside `[0.70, 1.35]`, `1.129` across the `3` well-ventilated rooms; outlier `office2s_bay` `1.501`).
- **Failed (Gate 0 frame-peak HRR parity within `+-10%`, overall frozen verdict: FAIL):**
  - All `5/5` FDS runs (`STOP: FDS completed successfully`) and `5/5` PlumeGraph runs completed `300 s`, and FDS injected the exact prescribed propane fuel mass. Past `240 s`, however, FDS oxygen-limited extinction throttled burning in the two windowless rooms (`office2s_bay`: `-35.0%` frame-peak HRR at `85.2%` combustion efficiency, `min O2 = 9.75%`; `nibs_150_2door`: `-17.7%` at `92.7%` efficiency, `min O2 = 9.40%`), where un-snapped doorways (`snapDoors = false`) also voxelised narrower than nominal width. Default `burnerVapour = 0` released `100%` of the prescribed ramp unconditionally (`+0.2%`), exposing an under-ventilated capability gap on shipped defaults. Evaluating the validation configuration (`burnerVapour = 1`, `snapDoors = true`) on these rooms is queued as a separate follow-up check.

### Solver audit fixes and WebGPU coverage

- **WebGPU `burnerVapour` port (PR #47, `f64bb1f`):** Ported the validation configuration's vapour burner (`burnerVapour = 1`) and `vapourMixing` to WebGPU (closing audit finding `F-01`). Off-state (`burnerVapour = 0`) stays bit-identical; with `burnerVapour = 1`, single-step CPU/GPU parity passes `6/6`, Duplex and Clinic run parity stays within pre-stated bands, and Vienna completes `180 s` on WebGPU. Disclosed open issue: the Office example fails the pre-stated CPU/GPU run-parity check (`1.062` peak HRR ratio, `1.118` untenable nodes), reproducing an existing discrepancy present with `burnerVapour = 0` that is queued for separate diagnosis.
- **13 direct solver and GPU audit fixes (PR #48, `7a10bfb`):** Landed `13` fixes (`F-02` to `F-05`, `F-08`, `F-10` to `F-13`, `F-15`, `F-17` to `F-19`) with active regression tests in `src/core/auditFindings.test.mjs`, covering WebGPU `supported(sim)` CPU-fallback guards for CPU-only switches, LES initialization and extinction temperature lookup, sprinkler vertical spray-column wrap, sealed-zone fan mass tracking, Class D metal-ash pyrolysis skip, ember ledger accounting, burner term in `stats.hrr`, conservative outer-shell outflow tallies, GPU `surfaceRayStart` fixed-point clamp, LES diffusive heat flux, and thin-grid GPU gas conduction. Default and validation-configuration outputs remain bit-identical (`6` remaining physics switches `F-06`, `F-07`, `F-09`, `F-14`, `F-16`, `F-20` remain `todo` behind off-by-default flags pending full suite evaluation).

### Sprinkler activation cross-validation

The Alpert ceiling jet and Heskestad RTI sprinkler opening estimate was cross-validated against 29 measured compartment and open-ceiling sprinkler tests (71 measured heads across four data sets: Vettori 1998, NISTIR 6253; Vettori 2003, NISTIR 7079; Bittern 2004 via the FDS Validation Guide; and UL/NFPRF 1998, NISTIR 6196-1; with Evans 1993, NISTIR 5254 used for suppression decay). In the 2026-11-24 check (walls at `10 W/(m^2 K)`), predicted first-head opening times sit at a median `0.96 to 1.10` of measured times (about one tenth late in small closed rooms); leaving each laboratory out in turn gives `0.98 to 1.03`. This is cross-validation rather than independent calibration because the `10 W/(m^2 K)` wall coefficient was first set on these tests (since 2026-12-06, PlumeGraph uses FDS natural wall convection by default). See [wiki/research/sprinkler-validation-data-2026-11-07.md](../wiki/research/sprinkler-validation-data-2026-11-07.md) and `benchmark/validation/sprinkler-tests.json`.

---

## People and crowd evacuation status

People movement and evacuation components were evaluated in three stages:

- **Stage M1 (bottlenecks and corridors): FAIL.** Calibrating passage flow capacity on Caserne (2006) reaches `13/13` in-band on the calibration set, but fails held-out HERMES (2009) (`0/5`) and Corridor (2009) (`2/11` open, `3/11` closed). Default passage parameters remain unchanged.
- **Stage M2 (pre-movement times): FAIL.** Fails held-out Geoerg et al. (2025) Table 4 (`err50 = -38.2%`, `err90 = -58.2%`; with reconciled ID 17: `err50 = +2.3%`, `err90 = -58.2%`) and diagnostic New Zealand hospital evacuation data.
- **Stage M3 (walking speed in smoke): PASS in light smoke only (compared with digitised figures from Seike et al. 2017).** Passes `3/3` normal-walking bins (`n = 40` each) at sign constant `C = 3` (`V = 3.09 to 9.58 m`; `frantzichNilsson` error `-10.7% to -14.5%`; `fridolf2019` error `-3.1% to -10.8%`). Fails at `C = 2` sensitivity (`2/3`), `akizukiDark` (`0/3`), and emergency evacuation (`0/3`). Dense smoke (`K > 1 /m`) remains untested.
- **Coupled fire + people runs (Stage C):** Treated as **model-to-model comparisons** only, not experimental validation.

---

## Performance-based check in detail

- **Presets.** Alarm, pre-movement, non-responder share, and occupant floor area presets for offices, classrooms, apartments, hotels, and assembly spaces draw on published engineering guidance (PD 7974-6, ISO/TR 16738, Australian FSVM data sheets, New Zealand C/VM2, and IBC 2021 Table 1004.5).
- **Detection.** With a PlumeGraph fire, smoke detection triggers when optical density reaches `0.097 /m` (C/VM2) at virtual ceiling detectors 7 m from the fire or as far as the room allows, with optional Heskestad 1.8 m chamber entry lag.
- **Tenability.** Evaluates head-height gas temperature (default 60 C), visibility (default 10 m), and ISO 13571 fractional effective dose (FED 0.3) for heat and asphyxiant gases (CO, CO2, and low O2, with optional Purser dose form).
- **Queues and margin.** Occupants route to the nearest exit and queue at IFC door widths (1.32 persons/s per metre of effective width, C/VM2 3.5.3). Reports list every assumed parameter and support multi-fire storey batches plus sensitivity cases (blocked nearest exit, failed first detector).

---

## Calibration and validation dataset attributions

All experimental datasets stored under `tools/calibration/data/` and `tools/validation/data/` retain their upstream attributions, DOIs, and licences:

| Dataset | Scope | Reference and DOI | Licence / notice |
| --- | --- | --- | --- |
| Steckler (`steckler.json`) | Compartment doorway flows | Steckler, Quintiere, and Rinkinen (1982), NBSIR 82-2520, [doi:10.6028/NBS.IR.82-2520](https://doi.org/10.6028/NBS.IR.82-2520) | NIST Experimental Database (`firemodels/exp`) and FDS inputs (`firemodels/fds`); US Government public-domain work |
| NBS multi-room (`nbs.json`) | Multi-room tests 100A, 100O, 100Z | Peacock, Davis, and Babrauskas (1991), J. Res. NIST 96(4), 411 to 462, [doi:10.6028/jres.096.022](https://doi.org/10.6028/jres.096.022) | NIST `firemodels/exp` and `firemodels/fds`; US Government public-domain work |
| NIST/NRC (`nistnrc.json`) | Compartment benchmark #3 | Hamins et al. (2006), NUREG/CR-6905 and NIST SP 1013-1, [doi:10.6028/NIST.SP.1013-1](https://doi.org/10.6028/NIST.SP.1013-1) | NIST `firemodels/exp` and `firemodels/fds`; US Government public-domain work |
| WTC Phase 1 (`wtc.json`) | Spray-burner compartment tests | Hamins et al. (2005), NIST NCSTAR 1-5B vol. 1, [doi:10.6028/NIST.NCSTAR.1-5Bv1](https://doi.org/10.6028/NIST.NCSTAR.1-5Bv1) | NIST `firemodels/exp` and `firemodels/fds`; US Government public-domain work |
| UL/NIST vents (`ulnist.json`) | Natural gas fires with ceiling vents | Opert (2012), M.S. thesis, Univ. of Maryland; FDS Validation Guide (NIST SP 1018-3) | NIST `firemodels/exp` and `firemodels/fds`; US Government public-domain work |
| ATF corridors (`atf.json`) | Two corridors joined by a stairwell | Sheppard (2008), ATF Fire Research Lab; FDS Validation Guide (NIST SP 1018-3) | NIST `firemodels/exp` and `firemodels/fds`; US Government public-domain work |
| NIST FSE 2008 (`fse.json`) | ISO 9705 full-scale enclosure | Lock et al. (2008); FDS Validation Guide (NIST SP 1018-3) | NIST `firemodels/exp` and `firemodels/fds`; US Government public-domain work |
| FAA Cargo (`faa-cargo.json`) | Mixed-polymer resin smoke paths | Blake and Suo-Anttila (2008), DOT/FAA/AR-03/49, AR-06/21, AR-07/27; NIST SP 1018-3 | NIST `firemodels/exp` and `firemodels/fds`; US Government public-domain work |
| FM/FPRF Data Center (`fm-datacenter.json`) | Forced-airflow propylene diagnostic | Mealy et al. / Floyd (2014); FDS Validation Guide (NIST SP 1018-3) | NIST `firemodels/exp` and `firemodels/fds`; US Government public-domain work |
| UL FSRI 2018 (`fsri.json`, `fsri-chairs.json`) | Gas burners and upholstered furniture | Willi, Madrzykowski, McKinnon, and Dow (2023), Data in Brief 47, 108934, [doi:10.1016/j.dib.2023.108934](https://doi.org/10.1016/j.dib.2023.108934); data [doi:10.5281/zenodo.5703475](https://doi.org/10.5281/zenodo.5703475) | MIT License (`github.com/ulfsri/fsri-compartments-2018`) |
| BCL/VIB Hasenheide (`hasenheide.json`) | 14 heptane multi-room smoke extinction runs | Osburg et al. (2026), Fire Safety Journal, [doi:10.1016/j.firesaf.2026.104997](https://doi.org/10.1016/j.firesaf.2026.104997); data v1.0.0 [doi:10.5281/zenodo.24054120](https://doi.org/10.5281/zenodo.24054120) | CC BY 4.0 (with stated extraction changes) |
| Julich Pedestrian Archive (`m1-juelich-bands.json`) | Bottlenecks and corridors (Stage M1) | Forschungszentrum Julich, Pedestrian Dynamics Data Archive (`ped.fz-juelich.de/da/`) | CC BY 4.0 |
| Seike et al. (2017) (`m3-seike2017-digitised.json`) | Walking speed in smoke (Stage M3) | Seike, Kawabata, and Hasegawa (2017), Fire Safety Journal 91, 901 to 907, [doi:10.1016/j.firesaf.2017.04.034](https://doi.org/10.1016/j.firesaf.2017.04.034) | Numeric values digitised from published figures; no text or figures redistributed |

---

## What is proved in Lean 4

[formal/fireegress/README.md](../formal/fireegress/README.md) catalogues 41 Lean 4 modules (Lean 4.34.1 with Mathlib: 38 modules in the 2026-11-08 full build plus `Physarum`, `Sixteen`, and `Transport`) checking Studio's routing, fire dynamics, suppression, and performance-check invariants. All theorems depend only on Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`) with no `sorry` (`formal/fireegress/axioms-all-2026-11-08.txt`). Key modules cover:

- **Routing and safe escape:** `AStar.lean` (least-cost optimality under consistent heuristics), `Heuristic.lean`, `Shaping.lean` (potential-based reward shaping with zero terminal potential), `SafeEscape.lean` (shielded earliest escape).
- **Fire dynamics and numerics:** `Dim.lean` (decidable SI dimensional analysis), `FireDynamics.lean`, `Tenability.lean`, `GraphNumerics.lean`, `FireX.lean`, `Flamescapes.lean`, `FlamescapesPort.lean` (with unit tests mirroring Lean claims for `snapHoles`, `burnerVapour`, and corridor decay).
- **Suppression and building checks:** `Sprinklers.lean`, `SprinklerActivation.lean`, `Suppression.lean`, `Obstructions.lean`, `Extinguishers.lean`, `Federation.lean`, `Wetting.lean`.
- **Performance check:** `Performance.lean`, `DoorQueue.lean`, `PreMovement.lean` (99th-percentile coverage, ASET/RSET safety margin, door-queue capacity and monotonicity).

---

## Optional server API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/ifc/graph/import` | Store a graph built in the browser |
| `POST` | `/api/ifc/graph` | Build a graph from a sampled point cloud |
| `GET`, `DELETE` | `/api/ifc/graph/{id}` | Fetch or drop a stored graph |
| `GET` | `/api/graphs` | List stored graphs |
| `POST` | `/api/ifc/path` | Compute shortest or heat-weighted route on either engine |
| `POST` | `/api/ifc/path/compare` | Compare browser engine and TopologicPy routes |
| `POST` | `/api/ifc/path/alternatives` | Up to `k` distinct-space or Yen k-shortest routes |
| `POST` | `/api/ifc/navigation-check` | Compare TopologicPy Navigation graph with Studio's graph |
| `POST` | `/api/fire/timeline`, `GET /api/fire/stream` | Server-side fire runs (browser runs fire locally) |
| `POST` | `/api/rl/train` | Server-side Q-learning |
| `GET` | `/health`, `/api/capabilities` | Server status and capabilities |

Legacy routes (`/ifc-egress-graph`, `/ifc-egress-path`, `/graph-meta`, `/upload-topology`, `/upload-ifc`) remain served with their original shapes.

---

## Repository layout

```text
Topologic_Studio/
├── topologicpy-web-frontend/   React + Vite app (That Open Engine, web-ifc)
│   ├── src/core/               routing, graph, fire, smoke control, sprinklers, checks, crowd, RL, unit tests
│   ├── src/workers/            IFC import, graph, PlumeGraph (`flamescapes.worker.js`), forecast, and RL workers
│   ├── src/viewer/             Three.js and That Open 3D viewer
│   ├── src/ui/                 three-step panels, Run card, viewport, Methods dialog
│   ├── public/examples/        nine example IFC models, FDS replays, and credits (index.json)
│   ├── public/docs/            in-site user guide
│   └── scripts/                asset sync and build-time example conversion
├── topologicpy-web-backend/    optional FastAPI + TopologicPy server
├── tools/                      calibration, validation, verification, FDS replay, GIF and screenshot helpers
├── benchmark/                  38-model benchmark, sprinkler validation data, and results
├── formal/fireegress/          Lean 4 proofs of routing, fire, suppression, and performance-check models
├── wiki/                       handoff notes, research reviews, calibration plans, and paper transcriptions
├── docs/                       README images, changelog, methods/verification reference, classic README
└── render.yaml                 Render deployment blueprint for the optional backend
```

## Deployment and CI

- **Pull-request CI gate (PR #49, `8126dcc`):** `.github/workflows/test.yml` runs `npm test`, `npm run lint`, and `npm run build` unconditionally on every pull request (no branch or path filters, preventing stuck required checks). Sprinkler obstruction performance tests (`src/core/sprinklerObstructions.test.mjs`) use baseline-calibrated ratios relative to plain layout plus a `5,000`-obstruction `boxIndex` culling check rather than fixed wall-clock thresholds.
- **Website (GitHub Pages):** Every push to `main` runs `.github/workflows/deploy-frontend.yml` (gated by unit tests and ESLint), builds with `BASE_PATH=/Topologic_Studio/` and `VITE_API_BASE`, and publishes both the app and `public/docs/`.
- **Optional backend (Render):** `topologicstudio-backend` runs the Docker image in `topologicpy-web-backend/` defined by `render.yaml`. `.github/workflows/backend-image.yml` builds and tests the image on pushes. The pre-overhaul release is tagged `classic-2026-10-27`.
