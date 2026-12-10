# Topologic Studio

Topologic Studio is a browser-based research tool for fire and egress analysis on IFC building models. Drop an IFC 2x3 or IFC 4 file (or pick one of nine bundled examples), build a walkable multi-storey graph, run a 3D fire and smoke simulation with people evacuating in sync, and inspect exit times, hazard arrival, code travel checks, and exportable figures without installing software or uploading the model to a server.

**Live site:** [libishm1.github.io/Topologic_Studio/](https://libishm1.github.io/Topologic_Studio/)
**User guide:** [libishm1.github.io/Topologic_Studio/docs/](https://libishm1.github.io/Topologic_Studio/docs/)

![Results step on Duplex apartment showing a PlumeGraph 3D fire run, egress and hazard-aware routes, and people walking to the exits in sync with the fire](docs/images/results-walk-with-fire.gif)

> **Research tool.** Not for code compliance or life-safety design. Results apply only within the stated calibration scope (see "What is calibrated and what is not" below and Methods in the app).

---

## Quick start (three steps)

Studio walks through three steps in the side panel, each starting in **Basic** mode with an **Advanced** toggle for engineering controls and a **Research** mode under Settings for experimental switches:

1. **Load.** Open an IFC file (2x3 or 4), a GeoJSON rooms file, or one of the built-in examples. Optionally link an MEP IFC model to read sprinklers, beams, ducts, fans, and smoke dampers.
2. **Run.** Set what burns first, fire growth, door states, sprinklers, and occupants, then click **Run analysis** (or **Quick preview** for a fast 60 s coarse run). Open **Advanced run settings** for fire model selection, FDS replays, layered walls, and IFC smoke exhaust.
3. **Results.** Read modelled exit time, people cut off, hazard arrival, code travel checks, and spaces not simulated. Play people leaving with the fire, switch between Heat, Smoke, Gases, and Tenability overlays, inspect the Run card, and export run-backed SVG/PNG heat map figures (with title, legend, and labels), GIF clips, or CSV tables.

---

## Visual tour

### 1. Load: welcome screen and loaded example

<table>
  <tr>
    <td width="50%"><img src="docs/images/load-welcome.png" alt="Welcome screen on step 1 Load with the three-step bar, example building cards, and IFC file drop zone in light theme"></td>
    <td width="50%"><img src="docs/images/load-duplex.png" alt="Loaded Duplex apartment example on step 1 Load showing the 3D building, storey and door counts, and Continue to Run button"></td>
  </tr>
  <tr>
    <td><strong>Welcome screen:</strong> start from an IFC file, a built-in example, or a guided run.</td>
    <td><strong>Loaded example:</strong> Duplex apartment with element counts, display modes, and one-click move to Run.</td>
  </tr>
</table>

### 2. Run: Advanced controls (fire model, layered walls, smoke exhaust)

<table>
  <tr>
    <td width="50%"><img src="docs/images/run-advanced-model.png" alt="Run panel with Advanced run settings enabled showing Screening model fire model selection and PlumeGraph Results from PlumeGraph or imported FDS"></td>
    <td width="50%"><img src="docs/images/run-advanced.png" alt="Run panel with Advanced PlumeGraph fire settings scrolled to Layered walls from the IFC and Smoke exhaust from the IFC switches"></td>
  </tr>
  <tr>
    <td><strong>Fire model and source:</strong> switch between PlumeGraph 3D combustion, two-zone screening (when rooms are present), or pre-computed FDS replays.</td>
    <td><strong>IFC walls and smoke exhaust:</strong> opt into CPU layered wall conduction or IFC smoke exhaust fans (both off by default).</td>
  </tr>
</table>

### 3. Results: FDS replay, Run card smoke control notice, phone layout, and Methods

The hero animation at the top of this README shows step 3 (**Results**) on the Duplex apartment with the PlumeGraph fire, egress and hazard-aware routes, and people walking with the fire.

<table>
  <tr>
    <td width="50%"><img src="docs/images/fds-replay.png" alt="FDS 6.11.2 imported replay on the two-storey Office example showing 3D smoke spread and FDS provenance in Fire run details"></td>
    <td width="50%"><img src="docs/images/runcard-smoke-control.png" alt="Run card and Results summary showing the one-line notice that detected IFC fans and smoke dampers are not simulated when smoke exhaust is off"></td>
  </tr>
  <tr>
    <td><strong>FDS replay (code-to-code comparison):</strong> replay pre-computed FDS 6.11.2 runs across all nine examples from Advanced, with clipped-box coverage notices where applicable.</td>
    <td><strong>Run card smoke control notice:</strong> reports detected IFC fans and smoke dampers (shown on Duplex with two test fans and three smoke dampers added, since no bundled example carries smoke-control devices).</td>
  </tr>
</table>

<table>
  <tr>
    <td width="36%"><img src="docs/images/phone-layout.png" alt="Phone layout at 390 px width on Duplex apartment keeping the 3D building visible above the Results bottom sheet"></td>
    <td width="64%"><img src="docs/images/methods.png" alt="Methods and verification dialog in light theme summarizing walkable graph, shortest route, code check, sprinklers, proofs, and limits"></td>
  </tr>
  <tr>
    <td><strong>Phone layout (390 px):</strong> bottom sheet keeps the 3D building in view while browsing steps and results.</td>
    <td><strong>Methods page:</strong> in-app summary of equations, machine-checked proofs, limits, and sources.</td>
  </tr>
</table>

---

## Recent updates

Major updates since the previous four-step release include the three-step **Load / Run / Results** interface with Basic, Advanced, and Research tiers, the **PlumeGraph** solver display name, gzipped FDS 6.11.2 replays across all nine examples (with clipped-box coverage notices and a second stair-route box on Medical clinic), run-backed heat map SVG/PNG figures with titles and legends, layered IFC walls (off by default), people walking in sync with the fire (single runner off by default), the smoke-control Run card notice, IFC smoke exhaust fans (off by default), the phone bottom-sheet layout, and the completed fire and egress calibration reports. For the full chronological history from 2026-11-08 to 2026-12-09, see [docs/changelog.md](docs/changelog.md).

---

## What is calibrated and what is not

Every number below is traceable to the repository's calibration reports and validation suite JSON files. Full tables, dataset DOIs, and solver details are in [docs/methods-and-verification.md](docs/methods-and-verification.md).

### Fire solver (PlumeGraph)

- **Validation configuration (`0.34 m` and `0.27 m` grids).** Under pre-registered bands (calibrated: bias `0.80 to 1.25` and scatter `sigma_M <= 0.35` across multiple independent laboratories; indicative: `0.67 to 1.50` and `<= 0.50`, or one laboratory only), the default lumped-wall validation configuration (doors snapped, vapour burner, non-conserving baseline) across the 218-run validation suite (Steckler, NBS multi-room, NIST/NRC, WTC, ATF corridors) reaches multi-lab **calibrated** status for hot gas layer temperature (`0.27 m`: `delta = 0.963`, `sigma_M = 0.223`), hot gas layer depth (`0.27 m`: `0.978`, `0.172`), and ceiling jet temperature (`0.34 m`: `1.104`, `0.156`). Head-height temperature is calibrated on one laboratory at `0.27 m` (`0.990`, `0.209`) and indicative at `0.34 m`. O2, CO2, and neutral plane are indicative at `0.27 m` (at `0.34 m`, neutral plane is indicative while O2 and CO2 are not calibrated). Doorway velocity and doorway mass flow are **not calibrated**.
- **Layered walls (`thickWalls`, off by default, CPU only).** Passes the full 218-run validation suite (`0` stopped runs) for thermal layer quantities and doubles multi-lab calibrated cells from `3` to `6`: hot gas layer temperature, layer depth, and ceiling jet all reach multi-lab calibrated status at both `0.27 m` and `0.34 m`. IFC material name mapping itself is **not validated**; unmatched layers fall back to stone and are listed on the Run card.
- **Grid convergence and shift sensitivity (not grid independent).** Across 174 refinement runs at `0.34 m`, `0.17 m`, and `0.085 m` on Steckler and NBS, calibration holds at `0.34 m` and is **not grid independent**: refining Steckler shifts hot gas layer temperature bias upward (`1.029 -> 1.292 -> 1.353`) and layer depth downward (`1.145 -> 0.776 -> 0.747`), and NBS has not reached an asymptotic grid-independent range at `0.085 m`. Across 406 horizontal grid-translation runs (`0.1 m` and `0.2 m` shifts at `0.34 m`), clean non-clipping shifts move temperatures by `20.2%` to `38.7%` median, and `dy = +0.1 m` triggers wall-clipping failure on `3/3` NBS and `15/55` Steckler runs.
- **Smoke density and visibility (not calibrated).** Pooled smoke extinction on NIST/NRC and FAA Cargo (`n = 28`) is **not calibrated** at `0.27 m` (`delta = 1.812`, `sigma_M = 0.770`) and `0.34 m` (`1.821`, `0.790`). On the held-out Hasenheide apartment series (14 heptane runs, `n = 40` upper-layer 2.3 m paths, 1 laboratory), predictions land within the calibrated band at `0.34 m` (`delta = 0.820`, `sigma_M = 0.158`) and indicative unweighted at `0.27 m` (`0.795`, `0.305`). Forced-airflow FM/FPRF Data Center runs (`n = 9`) are diagnostic only and never pooled.
- **Flame-front spread between items and embers (not calibrated).** A 316-run Stage 3a study (both default `gasBurningFloor = 0` and off-by-default `gasBurningFloor = 1`) failed item-to-item spread calibration at `0.27 m` and `0.34 m`. Pooled held-out peak heat release rate at `0.34 m` (`delta = 0.800 to 0.865`) is capped at **indicative (one laboratory)**. Embers remain off by default and **not calibrated**.
- **Sprinkler activation.** Cross-validated against 29 measured compartment and open-ceiling sprinkler tests (71 measured heads across four data sets: Vettori 1998, Vettori 2003, Bittern 2004 via the NIST FDS Validation Guide, and UL/NFPRF 1998; median predicted-to-measured first-head opening time `0.96 to 1.10` in the 2026-11-24 check with walls at `10 W/(m^2 K)`, around one tenth late in small closed rooms).

### People and crowd evacuation

- **Stage M1 (bottlenecks and corridors): FAIL.** Calibrating passage flow capacity on Caserne (2006) fits the calibration set (`13/13`), but fails held-out HERMES (2009) (`0/5`) and Corridor (2009) (`2/11` open, `3/11` closed). Default capacity settings are unchanged.
- **Stage M2 (pre-movement): FAIL.** Fails held-out Geoerg et al. (2025) Table 4 (`err50 = -38.2%`, `err90 = -58.2%`; reconciled ID 17: `+2.3%`, `-58.2%`) and diagnostic hospital data.
- **Stage M3 (walking speed in smoke): PASS in light smoke only.** Compared with digitised figures from Seike et al. (2017), normal walking passes `3/3` light-smoke bins (`C = 3`, visibility `3.09 to 9.58 m`; `frantzichNilsson` `-10.7% to -14.5%`, `fridolf2019` `-3.1% to -10.8%`). Emergency evacuation fails (`0/3`), `C = 2` sensitivity fails (`2/3`), `akizukiDark` fails (`0/3`), and dense smoke (`K > 1 /m`) is untested.
- **Coupled fire + people runs:** Model-to-model comparisons only, not experimental validation.

### Smoke exhaust from the IFC

- **Off by default; failed NFPA 92 (2021) verification (not verified).** Across a 40-run analytical verification matrix at `0.34 m` and `0.27 m`, mechanical smoke exhaust failed steady-layer height accuracy (MAE `1.68 m` and `1.93 m`, max error `3.47 m` and `3.56 m`), heat-release monotonicity (`0/3` and `1/3`), centered-vent plugholing dilution, and energy ledger closure (`0.264 to 0.410`, partly an omitted burner radiant term in the script ledger), while passing below-flame depth, four-inlet split lift (`+0.55 m` and `+1.42 m`), grid convergence (`0.145 m` median), and `20/20` adiabatic solver health. Runs on CPU using `Pset_FanTypeCommon.NominalAirFlowRate` or an explicit user-entered flow rate shown on the Run card (no silent default is invented). When off, detected IFC fans and smoke dampers trigger a one-line notice on the Run panel and Run card.

### Disclaimer

Topologic Studio is a **research tool**, **not for code compliance or life-safety design**. Results apply only within the stated calibration scope above and in Methods.

---

## The nine example buildings

| Example | What it shows | Source and licence |
| --- | --- | --- |
| **Duplex apartment** (2.3 MB) | Two mirror-image homes over two storeys, each with its own stair and front door. Clipped 30k-cell FDS 6.11.2 replay included (`1,026 / 1,540` walkable nodes, `66.6%`). | Common Building Information Model Files, NIBS buildingSMART alliance and U.S. Army ERDC, 2011 ([wbdg.org](https://www.wbdg.org/bim/cobie/common-bim-files)). No licence stated; shown with credit. |
| **Vienna apartment building (TU Wien)** (13.5 MB) | Real seven-level building in Vienna: 111 rooms, 81 doors (32 flagged as fire exits), one four-flight stairwell, and two ramps. | Fischer, S., Schranz, C., Urban, H., Pfeiffer, D., Flamm, L. (2024). Real-World Test Model for Escape Route Analysis in IFC format (2.0.0). TU Wien. [doi:10.48436/wzp90-dmf60](https://doi.org/10.48436/wzp90-dmf60). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); unchanged. |
| **Office building (NIBS)** (4.1 MB) | Two-storey office with 99 rooms (open offices, conference, server, telecom, electrical, and UPS rooms). | Office Building, Common Building Information Model Files, NIBS buildingSMART alliance and U.S. Army ERDC, 2011 (NBU_OfficeBuilding_Arch; [wbdg.org](https://www.wbdg.org/bim/cobie/common-bim-files)). No publisher licence stated (DURAARK lists CC0); shown with credit, removed on request; unchanged. |
| **Medical clinic (NIBS)** (13.0 MB) | Two-storey medical and dental clinic with 269 spaces (~25,700 walkable nodes). Includes two FDS replay boxes (centre and stair route). | BSI (2020) "Medical-Dental Test Files", buildingSMART International ([Community Sample Test Files](https://github.com/buildingsmart-community/Community-Sample-Test-Files)), from the NIBS Common BIM Files Clinic (2011). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); unchanged. |
| **Institute building (KIT)** (10.9 MB) | Five-level office test building from basement to attic: 82 spaces, 77 doors, and four stairs. | AC20-Institute-Var-2 ("Phantasy Office Building"), [KIT IFC Examples](https://www.ifcwiki.org/index.php?title=KIT_IFC_Examples), Institute for Automation and Applied Informatics (IAI), Karlsruhe Institute of Technology (KIT), 2017. Unrestricted use; credited as requested. |
| **Smiley West terraced houses (KIT)** (6.1 MB) | Terrace of houses from cellar to roof: 140 spaces, 170 doors (30 exterior), and 30 stairs. | AC-20-Smiley-West-10-Bldg, [KIT IFC Examples](https://www.ifcwiki.org/index.php?title=KIT_IFC_Examples), Institute for Automation and Applied Informatics (IAI), Karlsruhe Institute of Technology (KIT), 2017. Unrestricted use; credited as requested. |
| **buildingSMART sample scene** (224 KB) | Small IFC4 sample building: three slabs, four walls, two spaces. Whole-model FDS 6.11.2 replay included (`112 / 112` walkable nodes, `100.0%`). | "ifc silly sample scene", buildingSMART International, [Sample-Test-Files](https://github.com/buildingSMART/Sample-Test-Files). No licence file; shown with credit. |
| **Office, two storeys** (179 KB) | Corridor with ten rooms per floor, a stair and an exit at each end. Clipped 30k-cell FDS 6.11.2 replay included (`1,526 / 3,374` walkable nodes, `45.2%`). | Generated by `tools/make_example_ifcs.py`. CC0-1.0. |
| **Courtyard ring** (17 KB) | Corridor round a closed core with one exit, turned 30 degrees to test wall alignment. | Generated by `tools/make_example_ifcs.py`. CC0-1.0. |

All nine examples ship pre-computed FDS 6.11.2 replays (one whole-model replay on buildingSMART sample scene and eight clipped 30k-cell boxes with explicit coverage notices; code-to-code comparison only, not experimental validation). Full credits and provenance also live in `topologicpy-web-frontend/public/examples/index.json`.

---

## Running Studio locally

The browser app runs on its own (Node 20+):

```bash
cd topologicpy-web-frontend
npm install
npm run dev
```

Open `http://localhost:5173`. To build and preview the production bundle:

```bash
npm run build
npm run preview
```

Run the frontend unit tests (114 core test files via `npm test`; 115 test files under `src/`) and linter:

```bash
npm test
npm run lint
```

To run the optional TopologicPy backend (Python 3.11+):

```bash
cd topologicpy-web-backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

See [docs/methods-and-verification.md](docs/methods-and-verification.md) for the server API, repository layout, Lean 4 proofs, and GitHub Pages / Render deployment details.

---

## Further reading

- [User guide on the website](https://libishm1.github.io/Topologic_Studio/docs/): features, fire and suppression models, checks, and methods.
- [docs/methods-and-verification.md](docs/methods-and-verification.md): full calibration and verification tables, dataset DOIs and licences, Lean 4 proofs, server API, repository layout, and deployment.
- [docs/changelog.md](docs/changelog.md): dated release and feature history (2026-11-08 to 2026-12-09).
- [formal/fireegress/README.md](formal/fireegress/README.md): 41 Lean 4 modules proving routing, fire dynamics, suppression, and performance-check invariants.
- [benchmark/README.md](benchmark/README.md): routing speed and accuracy benchmark on 38 public IFC models.
- [wiki/HANDOFF.md](wiki/HANDOFF.md): current development state and open work.
- [docs/README-classic.md](docs/README-classic.md): the original four-step version and its deployment guide.

---

## Credits and licences

- **[TopologicPy](https://github.com/wassimj/topologicpy)** (LGPL-3.0-or-later) by Wassim Jabi and contributors, for the optional server graph engine and Navigation graph. The non-manifold topology and fire-egress approach follows Jabi et al. (2019), *The synergy of non-manifold topology and reinforcement learning for fire egress* ([doi:10.5151/proceedings-ecaadesigradi2019_671](https://doi.org/10.5151/proceedings-ecaadesigradi2019_671)).
- **[That Open Engine](https://github.com/ThatOpen)** (`@thatopen/components`, `@thatopen/fragments`, MIT), **[web-ifc](https://github.com/ThatOpen/engine_web-ifc)** (MPL-2.0), **[three.js](https://threejs.org/)**, **[React](https://react.dev/)**, and **[KaTeX](https://katex.org/)** (all MIT).
- **PlumeGraph, Flamescapes, and Fire-X:** PlumeGraph is based on Flamescapes (Wrede, Wagner, Pałubicki, Michels and Pirk 2026, ACM Transactions on Graphics 45(6), Article 246, [doi:10.1145/3842518](https://doi.org/10.1145/3842518); [project page](https://helgewrede.github.io/flamescapes/)) and *Fire-X: Extinguishing Fire with Stoichiometric Heat Release* (Wrede et al. 2025; [doi:10.1145/3763338](https://doi.org/10.1145/3763338)), both CC BY 4.0. Studio's solver is written independently from the papers; transcriptions and changes are in [wiki/sources/papers/](wiki/sources/papers/).
- **IFCNet:** *IFCNet: A Benchmark Dataset for IFC Entity Classification* (Emunds, Pauen, Richter, Frisch, van Treeck; EG-ICE 2021; [doi:10.48550/arXiv.2106.09712](https://doi.org/10.48550/arXiv.2106.09712); code MIT at [RWTH-E3D/ifcnet-models](https://github.com/RWTH-E3D/ifcnet-models)). Pruned DGCNN weights are shipped with credit ([NOTICE](topologicpy-web-frontend/public/models/NOTICE-ifcnet.md)) and run via [onnxruntime-web](https://github.com/microsoft/onnxruntime) (MIT).
- **Fire classes and sprinkler cross-validation:** Fire class values cite NFPA 10, ISO 3941:2026, and calorimetry literature in [fireClasses.js](topologicpy-web-frontend/src/core/fireClasses.js). Sprinkler activation cross-validation uses NIST reports (NISTIR 6253, 7079, 6196-1; US Government public-domain works) and NIST `firemodels` validation inputs (`benchmark/validation/sprinkler-tests.json`), with Evans (1993, NISTIR 5254) for suppression decay.
- **Calibration and validation datasets:** NIST Fire Research Division Experimental Database (`firemodels/exp`) and FDS validation inputs (`firemodels/fds`, US Government public-domain works, covering Steckler [doi:10.6028/NBS.IR.82-2520](https://doi.org/10.6028/NBS.IR.82-2520), NBS [doi:10.6028/jres.096.022](https://doi.org/10.6028/jres.096.022), NIST/NRC [doi:10.6028/NIST.SP.1013-1](https://doi.org/10.6028/NIST.SP.1013-1), WTC [doi:10.6028/NIST.NCSTAR.1-5Bv1](https://doi.org/10.6028/NIST.NCSTAR.1-5Bv1), UL/NIST vents, ATF corridors, NIST FSE 2008, FAA Cargo, and FM/FPRF Data Center); UL FSRI 2018 compartment fires (MIT, [doi:10.1016/j.dib.2023.108934](https://doi.org/10.1016/j.dib.2023.108934), data [doi:10.5281/zenodo.5703475](https://doi.org/10.5281/zenodo.5703475)); BCL/VIB Hasenheide apartment fires (Osburg et al. 2026, CC BY 4.0, [doi:10.1016/j.firesaf.2026.104997](https://doi.org/10.1016/j.firesaf.2026.104997), data [doi:10.5281/zenodo.24054120](https://doi.org/10.5281/zenodo.24054120)); Forschungszentrum Julich Pedestrian Dynamics Data Archive (CC BY 4.0); and digitised smoke-speed values from Seike et al. (2017) ([doi:10.1016/j.firesaf.2017.04.034](https://doi.org/10.1016/j.firesaf.2017.04.034)). Full dataset notices are in [docs/methods-and-verification.md](docs/methods-and-verification.md#calibration-and-validation-dataset-attributions).
- **FDS cross-check acknowledgement:** Wassim Jabi first proposed checking the fire solver against FDS; Dr Abdulrahman reinforced it.
- **Example buildings:** Credited in the table above and `topologicpy-web-frontend/public/examples/index.json`.

Project licence: see the [licence section in docs/README-classic.md](docs/README-classic.md#license-and-third-party-licenses).
