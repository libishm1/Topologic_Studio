/**
 * Methods and verification: what each result is, which properties are
 * machine-checked (formal/fireegress, Lean 4 + Mathlib), and where the models
 * stop being physics. The limits come from the literature review
 * (wiki/research/fire-egress-methods-2026-10-27.md, findings W2-W4) and are
 * stated plainly so a result is not read for more than it is.
 *
 * A modal page: focus moves into it on open and back on close, Escape and
 * the close button both close it, and Tab stays inside while it is open.
 */
import React, { useEffect, useMemo, useRef } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";

import { Badge, Button, Icon, KeyValue } from "./primitives.jsx";
import { PROOFS, leanUrl } from "./proofs.js";
import { validationBefore, validationSummary } from "../core/calibrationStatus.js";

/**
 * A display equation. The TeX is the app's own (proofs.js), never user
 * input, so injecting KaTeX's markup is safe. KaTeX also writes MathML, which
 * screen readers read; a wide equation scrolls inside its own box.
 */
function Equation({ tex }) {
  const html = useMemo(
    () => katex.renderToString(tex, { displayMode: true, throwOnError: false, output: "htmlAndMathml" }),
    [tex],
  );
  return <div className="equation" tabIndex={0} dangerouslySetInnerHTML={{ __html: html }} />;
}

const SHORTCUTS = [
  ["S", "Set the start"],
  ["E", "Set the exit"],
  ["F", "Set the fire origin"],
  ["G", "Show or hide the graph"],
  ["M", "Show or hide the building"],
  ["B", "Build or rebuild the graph"],
  ["Enter", "Find the route"],
  ["Esc", "Cancel picking; close this page"],
];

export function MethodsDialog({ open, onClose, studio }) {
  const sheetRef = useRef(null);
  const headingRef = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    const before = document.activeElement;
    headingRef.current?.focus();
    // Captured before the app's single-key shortcuts, which must not act on
    // the model behind the page.
    const onKey = (event) => {
      event.stopPropagation();
      if (event.key === "Escape") {
        onClose();
      } else if (event.key === "Tab") {
        const focusable = sheetRef.current?.querySelectorAll(
          'a[href], button:not([disabled]), [tabindex]:not([tabindex="-1"])',
        );
        if (!focusable?.length) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      }
    };
    document.addEventListener("keydown", onKey, true);
    return () => {
      document.removeEventListener("keydown", onKey, true);
      before?.focus?.();
    };
  }, [open, onClose]);

  if (!open) return null;
  const { capabilities, serverStatus } = studio;
  const topo = capabilities?.topologicpy || {};

  return (
    <div
      className="methods"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="methods__sheet" ref={sheetRef} role="dialog" aria-modal="true" aria-labelledby="methods-title">
        <div className="methods__bar">
          <strong>Topologic Studio</strong>
          <Button onClick={onClose}>
            <Icon name="close" size={16} />
            Close
          </Button>
        </div>
        <div className="methods__body">
          <nav className="methods__toc" aria-label="On this page">
            <ol>
              <li><a href="#methods-computes">What Studio computes</a></li>
              <li><a href="#methods-proved">What has been proved</a></li>
              <li><a href="#methods-limits">Limits to keep in mind</a></li>
              <li><a href="#methods-sources">Sources and credits</a></li>
              <li><a href="#methods-server">Server and shortcuts</a></li>
            </ol>
          </nav>

          <article className="methods__article">
            <div>
              <h2 id="methods-title" ref={headingRef} tabIndex={-1}>
                Methods and verification
              </h2>
              <p style={{ marginTop: 8, fontSize: 17 }}>
                How Studio computes results, what is proved in Lean 4, and the calibration scope and limits.
              </p>
            </div>

            <section id="methods-computes" aria-labelledby="h-computes">
              <h3 id="h-computes">What Studio computes</h3>
              <dl className="methods__cards">
                <div className="methods__card">
                  <dt>Walkable graph</dt>
                  <dd>
                    Wall-aligned 0.5 m floor grid with walls cut at 0.75 m height; links crossing walls are blocked while door links stay open. Stairs use tread centre lines (or an assumed dog-leg at 175 mm risers / 280 mm goings when treads are absent). Lifts are excluded unless enabled in graph settings.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Shortest route</dt>
                  <dd>
                    A* with Euclidean heuristic, straightened like TopologicPy <code>Wire.Straighten</code> while checking walls at quarter-step spacing. Multi-exit search targets street-level external doors and fire exits with no exterior walkable floor.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Code check and performance check</dt>
                  <dd>
                    Code check applies the stricter Group B office egress limit from SBC 801-CR-2018 and IBC 2021. Performance check compares forecast escape deadlines (ASET, ISO 13571 FED) against RSET (detection, alarm, PD 7974-6 log-normal 99th-percentile pre-movement, and door queues at 1.32 p/(s m) effective width, NZ C/VM2 3.5.3). PlumeGraph detection uses virtual ceiling detectors in the fire&apos;s own room, up to 7 m from it, at 0.097/m optical density. Base criterion requires ASET &ge; 2&times; RSET and +30 s margin; sensitivity cases (blocked exit, failed detector) use 1.2&times;. Proved in <code>Performance.lean</code>, <code>DoorQueue.lean</code>, and <code>PreMovement.lean</code>.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Sprinklers</dt>
                  <dd>
                    Off by default. Reads IFC heads or places heads per NFPA 13 (20.9 m² light hazard, 12.1 m² ordinary), checking beam and duct obstructions when an MEP/structural IFC is linked. Links integrate the RTI equation with conduction using Alpert&apos;s ceiling jet (estimate) and the top grid cell (late bound). Cross-validated on 29 tests (71 heads across Vettori 1998/2003, Bittern 2004, UL/NFPRF 1998; median first-head time 0.96 to 1.10x measured with 10 W/(m² K) walls; since 2026-12-06 default wall convection uses FDS natural correlations). Open heads wet fuel surfaces, apply Evans (1993) HRR decay, or evaporate 1 mm spray drops. Proved in <code>Sprinklers.lean</code> and <code>Suppression.lean</code>.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Extinguishers</dt>
                  <dd>
                    Off by default. Reads IFC units or places them by greedy cover within 22.86 m walk distance (SBC 801-CR-2018 / NFPA 10; 22.51 m graph pass). Estimates a single-person attack against fire HRR using rating ranges (0.2 to 0.45 MW per A unit times operator factor) as put out, not put out, or cannot tell; does not alter the fire simulation.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Systems by room use</dt>
                  <dd>
                    Off by default. Assigns water in Group R occupancies; elsewhere HFC-227ea clean agent (7%, NFPA 2001) in server/electrical rooms, foam-water (6.5 L/(min m²), NFPA 11) in generator/fuel rooms, and water elsewhere. Clean agent releases 30 s after dual-zone detection into a closed well-mixed room; foam suppresses pool evaporation over ~30 s (Back &amp; Farley 2020).
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>A second model</dt>
                  <dd>
                    Links an MEP or structural IFC via coordination matrices or <code>IfcMapConversion</code>, checking units, placement, storeys, and plan overlap. Supplies sprinklers, ducts, and beams to Step 2 (<code>Federation.lean</code>).
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Fire spread</dt>
                  <dd>
                    Research graph models: heat relaxation, link flood, or radial distance bands. Live runs reweight routes as fire spreads; forecast pre-computes arrival-time conditions.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>PlumeGraph fire and smoke</dt>
                  <dd>
                    Based on Flamescapes (Wrede et al. 2026, ACM TOG 45(6), doi:10.1145/3842518). Runs on a 0.2 to 0.45 m voxel grid from IFC geometry with buoyant low-Mach flow, Arrhenius solid pyrolysis/oxidation, Fire-X 417 kJ/mol O₂ combustion, soot radiation, and optional embers. Uses statistical room fire loads and NFPA 10 / ISO 3941 design-fire first items; samples temperature, visibility, and CO at 1.8 m height. Optional running ventilation mixes all <code>IfcAirTerminal</code> cells via one duct volume. Runs on WebGPU or single-core CPU.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Smoke, gases and the tenability index</dt>
                  <dd>
                    Computes extinction K (8.7 m²/g, Mulholland &amp; Croarkin), reflecting-sign visibility S = 3 / K (Jin), and optical density from soot. The tenability index tracks the highest fraction reached across gas temperature (60 °C), visibility (10 m / 5 m, PD 7974-6), asphyxiant FED (CO, CO₂ hyperventilation, Purser low-O₂), and convective heat FED (ISO 13571, 0.3 threshold). Untenable at 1. Excludes head-height radiation, HCN/irritants, and PM sizes.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>What the elements are</dt>
                  <dd>
                    Classifies elements by IFC class, then multilingual proxy name rules, then bounding box (86% accuracy on 6,066 typed elements). Optional IFCNet ONNX classifier (Emunds et al. 2021) overrides size guesses at &ge;90% confidence.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Learned escape</dt>
                  <dd>
                    Default shielded real-time search on (node, time) avoids fire-doomed states and stops once earliest escape is proved. Tabular Q-learning with distance shaping (Jabi et al. 2019) is included for comparison.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>People leaving</dt>
                  <dd>
                    Runs in sync with the fire by default (1 person per occupant area, 9 m² default) on a 1-agent-per-node grid (Burstedde et al. 2001) with SFPE hydraulic speeds (1.19 m/s flat, 0.92 m/s stairs, 1.32 p/(s m) doors; 28/29 RiMEA/NIST TN 1822 verification cases pass). Held-out calibration fails bottlenecks/corridors (Stage M1) and pre-movement (Stage M2), passes light-smoke normal walking only (Stage M3, Seike et al. 2017; emergency fails, dense smoke untested); coupled fire+crowd runs are model-to-model only. Supports locally quickest or nearest exit choice plus optional speed drift and floor-field step randomness.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>The slime mould (optional)</dt>
                  <dd>
                    Off by default. Jones (2010) Physarum agents sense 3 links ahead, deposit decaying trails, and follow exit distance gradients to highlight heavy escape corridors, desire lines, lambda-medial axes (Chazal &amp; Lieutier 2005), bottlenecks, and dead ends.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>The slime against the shortest walks</dt>
                  <dd>
                    Compares slime trails against Egress map shortest walks within 1 m (trail overlap, shortest-walk coverage, and exit-share divergence). On Duplex, NIBS Office, and Clinic, 54 to 70% of trail lay on shortest walks and exit shares diverged by 0.64 to 0.86 due to 3-link sensing and node crowding. Uncalibrated against human data.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>The egress map and the accessibility audit (optional)</dt>
                  <dd>
                    Off until requested. Computes multi-exit Dijkstra distances, single-exit and worst-first exit cascades (Poux 2026), common paths (Gromov product), IBC dead ends, and bridge doors (Tarjan 1974). Fine measurement uses a 5 cm storey raster (16-direction walk verified by Fast Marching, <code>Sixteen.lean</code>) for ICC A117.1 / 2010 ADA wheelchair reach and turning-circle checks.
                  </dd>
                </div>
              </dl>
            </section>

            <section id="methods-proved" aria-labelledby="h-proved">
              <h3 id="h-proved">What has been proved</h3>
              <p style={{ marginBottom: 12 }}>
                Over 1,600 Lean 4 + Mathlib theorems across 41 modules (<code>formal/fireegress</code>). Proofs cover idealised exact-arithmetic models, not floating-point rounding unless noted.
              </p>
              <ol className="proofs">
                {PROOFS.map((proof) => (
                  <li className="proof" key={proof.property}>
                    <h4 className="proof__title">{proof.property}</h4>
                    <p className="proof__meaning">{proof.meaning}</p>
                    <div className="proof__statement" role="group" aria-label={`Formal statement: ${proof.property}`}>
                      {proof.tex.map((tex) => (
                        <Equation key={tex} tex={tex} />
                      ))}
                    </div>
                    <p className="proof__meta">
                      <span className="pill pill--ok">{proof.status}</span>
                      <span>
                        Lean:{" "}
                        {proof.files.map((file, i) => (
                          <React.Fragment key={file}>
                            {i > 0 && ", "}
                            <a href={leanUrl(file)} target="_blank" rel="noreferrer">
                              {file}.lean
                            </a>
                          </React.Fragment>
                        ))}
                      </span>
                    </p>
                  </li>
                ))}
              </ol>
            </section>

            <section id="methods-limits" aria-labelledby="h-limits">
              <h3 id="h-limits">Limits to keep in mind</h3>
              <ul>
                <li>
                  <strong>Graph fire models are uncalibrated indices.</strong> Heat diffusion scales 20 to 120 °C as an index (not physical °C), steps convert to seconds by user settings, live reroutes start from the origin, and routes stay within one connected graph component.
                </li>
                <li>
                  <strong>Assumed stairs and lifts are approximate.</strong> Missing treads use an assumed dog-leg (1.0 to 1.4x real stair route length across 5 test models) without width/landing data; lift rides assume zero wait.
                </li>
                <li>
                  <strong>PlumeGraph calibration scope and grid sensitivity.</strong> Coarse 0.2 to 0.45 m cells and 0.1 s steps use prescribed t-squared first items (drawn flame uses cell gas temperature), statistical fire loads, non-burning walls/slabs, FDS natural wall convection by default, and non-conserving baseline transport (conserveMass off), which loses 60 to 90 % of the smoke of burning contents, batteries and metals (the run card says how much from 10 % on). On the 2026-12-06 218-run validation suite (Steckler, NBS, NIST/NRC, WTC, ATF), with each test's own wall materials taken from its FDS input, in the default one-cell walls with 1-D layered conduction (wallLayers 1), the solver reaches multi-lab calibrated status for hot gas layer temperature (0.27 m), layer depth (0.27 m), and ceiling jet (0.34 m). The app's default stone walls were not part of those tests, so these verdicts hold only for walls like the tested ones. Optional layered faces on thick walls and slabs (thickWalls, off by default; IFC material name mapping unvalidated) reach multi-lab calibrated status for all three at 0.27 m and 0.34 m. Calibration is not grid independent (174 refinement runs) and is sensitive to grid shifts (406 runs: 20.2 to 38.7% median temperature drift and wall-clipping failure at dy = +0.1 m). Pooled smoke density, doorway flow, item-to-item spread (316 runs), and embers are not calibrated. Run-card summary (2026-11-13 eight series): {validationSummary()} {validationBefore()} Compare runs on the same grid.
                </li>
                <li>
                  <strong>Natural ventilation only; IFC smoke exhaust is unverified.</strong> Calibration covers buoyancy-driven natural flow only. Running ventilation mixes terminals in one assumed 100 L/s duct volume. Optional CPU IFC smoke exhaust failed the 40-run NFPA 92 (2021) matrix (steady-layer MAE 1.68 m at 0.34 m, 1.93 m at 0.27 m) and remains off by default.
                </li>
                <li>
                  <strong>People leaving and slime mould are illustrative, not calibrated crowd models.</strong> Crowd animation uses a 10 s stagger and fails held-out bottleneck/corridor (Stage M1) and pre-movement (Stage M2) checks, passing light-smoke normal walking only (Stage M3; dense smoke untested). Coupled fire+crowd runs are model-to-model only. Slime mould uses one seed per run and is an uncalibrated traffic hypothesis.
                </li>
                <li>
                  <strong>Proxy classification is approximate.</strong> Name rules scored 55 to 60% on 159 hand-labelled proxies; IFCNet alone scored 41% overall (61% within its 20 classes).
                </li>
              </ul>
            </section>

            <section id="methods-sources" aria-labelledby="h-sources">
              <h3 id="h-sources">Sources and credits</h3>
              <ul style={{ fontSize: 14 }}>
                <li>
                  PlumeGraph is based on Flamescapes (Wrede, Wagner, Pałubicki, Michels and Pirk 2026, ACM
                  Transactions on Graphics 45(6), Article 246, doi:10.1145/3842518) (CC BY 4.0).{" "}
                  <a href="https://doi.org/10.1145/3842518" target="_blank" rel="noreferrer">
                    doi:10.1145/3842518
                  </a>{" "}
                  ·{" "}
                  <a href="https://helgewrede.github.io/flamescapes/" target="_blank" rel="noreferrer">
                    Project page
                  </a>
                </li>
                <li>
                  Wrede, Wagner, Mahfuz, Pałubicki, Michels and Pirk (2025). Fire-X: extinguishing fire with
                  stoichiometric heat release. ACM Transactions on Graphics 44(6), 268.{" "}
                  <a href="https://doi.org/10.1145/3763338" target="_blank" rel="noreferrer">
                    doi:10.1145/3763338
                  </a>
                </li>
                <li>
                  Huggett (1980). Estimation of rate of heat release by means of oxygen consumption measurements.
                  Fire and Materials 4, 61-65.{" "}
                  <a href="https://doi.org/10.1002/fam.810040202" target="_blank" rel="noreferrer">
                    doi:10.1002/fam.810040202
                  </a>
                </li>
                <li>
                  Mulholland and Croarkin (2000). Specific extinction coefficient of flame generated smoke. Fire
                  and Materials 24, 227-230.{" "}
                  <a href="https://doi.org/10.1002/1099-1018(200009/10)24:5<227::AID-FAM742>3.0.CO;2-9" target="_blank" rel="noreferrer">
                    doi:10.1002/1099-1018(200009/10)24:5&lt;227::AID-FAM742&gt;3.0.CO;2-9
                  </a>
                </li>
                <li>
                  Babrauskas (1983). Estimating large pool fire burning rates. Fire Technology 19(4), 251-261 (the
                  liquid pool&apos;s burning rate, through the SFPE Handbook table in NUREG-1805 Suppl. 1).{" "}
                  <a href="https://doi.org/10.1007/BF02380810" target="_blank" rel="noreferrer">
                    doi:10.1007/BF02380810
                  </a>
                </li>
                <li>
                  McCaffrey (1979). Purely buoyant diffusion flames: some experimental results. NBSIR 79-1910,
                  National Bureau of Standards (Table 1, plume temperature reference; current builds colour the
                  design-fire item&apos;s drawn flame by cell gas temperature).{" "}
                  <a href="https://doi.org/10.6028/NBS.IR.79-1910" target="_blank" rel="noreferrer">
                    doi:10.6028/NBS.IR.79-1910
                  </a>
                </li>
                <li>
                  Lyon and Quintiere (2007). Criteria for piloted ignition of combustible solids. Combustion and
                  Flame 151(4), 551-559 (the floor below which a heated solid is not counted as burning).{" "}
                  <a href="https://doi.org/10.1016/j.combustflame.2007.07.020" target="_blank" rel="noreferrer">
                    doi:10.1016/j.combustflame.2007.07.020
                  </a>
                </li>
                <li>
                  Emunds, Pauen, Richter, Frisch and van Treeck (2021). IFCNet: a benchmark dataset for IFC entity
                  classification. EG-ICE 2021. Code MIT (RWTH-E3D/ifcnet-models); the DGCNN weights from
                  ifcnet.e3d.rwth-aachen.de, converted and pruned, with no stated licence (see models/NOTICE-ifcnet.md).{" "}
                  <a href="https://doi.org/10.48550/arXiv.2106.09712" target="_blank" rel="noreferrer">
                    doi:10.48550/arXiv.2106.09712
                  </a>
                </li>
                <li>
                  Hart, Nilsson and Raphael (1968). A formal basis for the heuristic determination of minimum cost
                  paths. IEEE Trans. Systems Science and Cybernetics 4, 100-107.{" "}
                  <a href="https://doi.org/10.1109/TSSC.1968.300136" target="_blank" rel="noreferrer">
                    doi:10.1109/TSSC.1968.300136
                  </a>
                </li>
                <li>
                  Ng, Harada and Russell (1999). Policy invariance under reward transformations. ICML 1999,
                  278-287.
                </li>
                <li>
                  Korf (1990). Real-time heuristic search. Artificial Intelligence 42(2-3), 189-211.{" "}
                  <a href="https://doi.org/10.1016/0004-3702(90)90054-4" target="_blank" rel="noreferrer">
                    doi:10.1016/0004-3702(90)90054-4
                  </a>
                </li>
                <li>
                  Barto, Bradtke and Singh (1995). Learning to act using real-time dynamic programming. Artificial Intelligence 72(1-2), 81-138.{" "}
                  <a href="https://doi.org/10.1016/0004-3702(94)00011-O" target="_blank" rel="noreferrer">
                    doi:10.1016/0004-3702(94)00011-O
                  </a>
                </li>
                <li>
                  Alshiekh, Bloem, Ehlers, Könighofer, Niekum and Topcu (2018). Safe reinforcement learning via shielding. AAAI 2018.{" "}
                  <a href="https://doi.org/10.1609/aaai.v32i1.11797" target="_blank" rel="noreferrer">
                    doi:10.1609/aaai.v32i1.11797
                  </a>
                </li>
                <li>
                  Wiewiora (2003). Potential-based shaping and Q-value initialization are equivalent. Journal of Artificial Intelligence Research 19, 205-208.{" "}
                  <a href="https://doi.org/10.1613/jair.1190" target="_blank" rel="noreferrer">
                    doi:10.1613/jair.1190
                  </a>
                </li>
                <li>
                  Jabi et al. (2019). The synergy of non-manifold topology and reinforcement learning for fire
                  egress. eCAADe/SIGraDi 2019, 85-96.{" "}
                  <a href="https://doi.org/10.5151/proceedings-ecaadesigradi2019_671" target="_blank" rel="noreferrer">
                    doi:10.5151/proceedings-ecaadesigradi2019_671
                  </a>
                </li>
                <li>
                  ISO 13571:2007 and ISO 13571:2012. Life-threatening components of fire: guidelines for the estimation of time available
                  for escape (2007) and of time to compromised tenability (2012). The asphyxiant (Eq. 2-3) and convected-heat (Eq. 10-11)
                  doses, the FED threshold of 0.3 and the shortest-of-four-times rule.{" "}
                  <a href="https://www.iso.org/standard/56172.html" target="_blank" rel="noreferrer">
                    iso.org/standard/56172
                  </a>
                </li>
                <li>
                  McGrattan et al. Fire Dynamics Simulator User&apos;s Guide, NIST Special Publication 1019, sixth edition: section
                  &quot;Fractional Effective Dose (FED) and Fractional Irritant Concentration (FIC)&quot;, for Purser&apos;s low-oxygen dose
                  (read in the firemodels/fds repository on 2026-11-06).
                </li>
                <li>
                  Jin (1978). Visibility through fire smoke. Journal of Fire and Flammability 9, 135-155. The sign constant 3 for
                  light-reflecting signs.
                </li>
                <li>
                  BSI PD 7974-6:2019. Application of fire safety engineering principles to the design of buildings, part 6: human factors.
                  The visibility limits of 5 m (small rooms) and 10 m (large spaces).
                </li>
                <li>
                  Purser and McAllister (2016). Assessment of hazards to occupants from smoke, toxic gases, and
                  heat. SFPE Handbook of Fire Protection Engineering.{" "}
                  <a href="https://doi.org/10.1007/978-1-4939-2565-0_63" target="_blank" rel="noreferrer">
                    doi:10.1007/978-1-4939-2565-0_63
                  </a>
                </li>
                <li>
                  Gwynne and Rosenbaum (2016). Employing the hydraulic model in assessing emergency movement. SFPE Handbook
                  of Fire Protection Engineering, 5th ed., ch. 59 (people leaving&apos;s speeds and door flows).{" "}
                  <a href="https://doi.org/10.1007/978-1-4939-2565-0_59" target="_blank" rel="noreferrer">
                    doi:10.1007/978-1-4939-2565-0_59
                  </a>
                </li>
                <li>
                  Burstedde, Klauck, Schadschneider and Zittartz (2001). Simulation of pedestrian dynamics using a
                  two-dimensional cellular automaton. Physica A 295, 507-525.{" "}
                  <a href="https://doi.org/10.1016/S0378-4371(01)00141-8" target="_blank" rel="noreferrer">
                    doi:10.1016/S0378-4371(01)00141-8
                  </a>
                </li>
                <li>
                  Kirchner and Schadschneider (2002). Simulation of evacuation processes using a bionics-inspired cellular
                  automaton model for pedestrian dynamics. Physica A 312, 260-276.{" "}
                  <a href="https://doi.org/10.1016/S0378-4371(02)00857-9" target="_blank" rel="noreferrer">
                    doi:10.1016/S0378-4371(02)00857-9
                  </a>
                </li>
                <li>
                  Corbetta, Lee, Benzi, Muntean and Toschi (2017). Fluctuations around mean walking behaviors in diluted
                  pedestrian flows. Physical Review E 95, 032316.{" "}
                  <a href="https://doi.org/10.1103/PhysRevE.95.032316" target="_blank" rel="noreferrer">
                    doi:10.1103/PhysRevE.95.032316
                  </a>
                </li>
                <li>
                  Thunderhead Engineering. Pathfinder Technical Reference, Path Planning (the locally quickest door choice).
                </li>
                <li>
                  Jones (2010). Characteristics of pattern formation and evolution in approximations of Physarum transport
                  networks. Artificial Life 16(2), 127-153.{" "}
                  <a href="https://doi.org/10.1162/artl.2010.16.2.16202" target="_blank" rel="noreferrer">
                    doi:10.1162/artl.2010.16.2.16202
                  </a>
                </li>
                <li>
                  Jones and Saeed (2007). Image enhancement: an emergent pattern formation approach via decentralised
                  multi-agent systems. Multiagent and Grid Systems 3(1).{" "}
                  <a href="https://doi.org/10.3233/mgs-2007-3108" target="_blank" rel="noreferrer">
                    doi:10.3233/mgs-2007-3108
                  </a>
                </li>
                <li>
                  Chazal and Lieutier (2005). The lambda-medial axis. Graphical Models 67, 304-331.{" "}
                  <a href="https://doi.org/10.1016/j.gmod.2005.01.002" target="_blank" rel="noreferrer">
                    doi:10.1016/j.gmod.2005.01.002
                  </a>
                </li>
                <li>
                  TopologicPy (Wassim Jabi) for the TGraph route engine and the Navigation cross-check; Wassim Jabi first
                  proposed checking the fire solver against FDS and Dr Abdulrahman reinforced it; That Open Engine and
                  web-ifc for the viewer; onnxruntime-web (MIT) for the shape classifier.
                </li>
                <li>
                  Nine bundled example models (Duplex apartment, Vienna apartment building, NIBS Office, NIBS Medical
                  clinic, KIT Institute building, KIT Smiley West terraced houses, buildingSMART sample scene, and two
                  CC0 models made for Studio); full credits and licences are listed in <code>public/examples/index.json</code>.
                </li>
              </ul>
            </section>

            <section id="methods-server" aria-labelledby="h-server">
              <h3 id="h-server">Server and shortcuts</h3>
              <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 12 }}>
                <Badge
                  variant={
                    serverStatus === "online"
                      ? "success"
                      : serverStatus === "waking" || serverStatus === "checking"
                        ? "warning"
                        : "danger"
                  }
                >
                  {serverStatus === "online"
                    ? "Connected"
                    : serverStatus === "waking"
                      ? "Waking up"
                      : serverStatus === "checking"
                        ? "Checking"
                        : "Unreachable"}
                </Badge>
                {capabilities?.version && <span className="mono">v{capabilities.version}</span>}
              </div>
              <p style={{ marginBottom: 12 }}>
                Routing, fire, and RL run in your browser; the optional server adds TopologicPy routing, Navigation cross-check, and Topology JSON tools.
                {serverStatus === "waking" && " Free-tier servers may take up to a minute to wake."}
              </p>
              <KeyValue
                entries={[
                  ["API", import.meta.env.VITE_API_BASE || "http://localhost:8000"],
                  ["TopologicPy", topo.topologicpy || "not installed"],
                  ["topologic-core", topo.topologic_core || "not installed"],
                  ["Path engines", (capabilities?.engines || []).join(", ") || "-"],
                  ["IfcOpenShell", capabilities?.server_side_ifc ? "available" : "not installed"],
                ]}
              />
              <h4 style={{ margin: "20px 0 8px", fontSize: 15 }}>Keyboard</h4>
              <KeyValue entries={SHORTCUTS} />
            </section>
          </article>
        </div>
      </div>
    </div>
  );
}
