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
                How each result is computed, which properties are machine-checked, and where the models stop
                being physics.
              </p>
            </div>

            <section id="methods-computes" aria-labelledby="h-computes">
              <h3 id="h-computes">What Studio computes</h3>
              <dl className="methods__cards">
                <div className="methods__card">
                  <dt>Walkable graph</dt>
                  <dd>
                    One grid per building, turned to its walls, 0.5 m apart by default. Walls are cut 0.75 m
                    above each floor. A link is blocked where it crosses a wall outline, or where a point a
                    quarter, half or three quarters along it lies inside a wall; door links are never blocked.
                    A diagonal is blocked when both of its axis detours are. Each stair is its walking line, a
                    node per tread on the flight's centre line, joined to the floor once at each end; doors
                    join the rooms. A stair is read with the parts aggregated into it. A stair whose treads are
                    not in the model (an IfcStair with no steps, or a room named as a stair) is walked along an
                    assumed dog-leg line inside its footprint, with 175 mm risers and 280 mm goings. Lifts and
                    escalators (IfcTransportElement, or rooms and objects named as lifts) join the floors beside
                    them only when turned on in the graph settings.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Shortest route</dt>
                  <dd>
                    A* with the straight-line distance as its guide, then drawn straight as TopologicPy&apos;s
                    Wire.Straighten does, never longer than the grid route and checked against the walls at
                    points at most a quarter of a grid step apart. The nearest exit, rerouting, the forecast and
                    the agent use the exits out of the building: where the model says which doors are external,
                    those at street level and the fire exits that open onto no walkable floor, so a flat&apos;s
                    front door flagged as a fire exit, or a balcony door, is not one. Rerouting searches to the
                    cheapest of them at once (A* to several ends, guided by the nearest).
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Code check and performance check</dt>
                  <dd>
                    The code check takes, for each egress limit for offices, the stricter of the Saudi Fire Code SBC
                    801-CR-2018 and IBC 2021, so a pass meets both. The performance check compares each place&apos;s escape
                    deadline from the forecast (ASET, under the ISO 13571 dose limit) with detection, alarm and pre-movement
                    time (RSET; pre-movement a log-normal through its 1st and 99th percentiles, as PD 7974-6 tabulates,
                    with presets from PD 7974-6, ISO/TR 16738, the ABCB data sheets and C/VM2), plus any queue at the doors.
                    With a PlumeGraph fire, detection is when the smoke reaches 0.097 optical density per metre (C/VM2) at
                    virtual detectors under the ceiling, 7 m from the fire or as far as its room allows. Occupants at the area per
                    occupant walk to the nearest exit and pass each door at 1.32 persons a second per metre of effective
                    width (C/VM2 3.5.3), first come first served (Lindley&apos;s recursion on time bins); the wait counts in
                    RSET as in a hand calculation. The share who never respond (ABCB) is never counted as starting in time,
                    and a measured spread (Lovreglio et al. 2019, Weibull) is judged beside the design values. The base case
                    asks ASET at least twice RSET, and at least 30 s over it (SFEG 2025, the Italian fire code); the
                    sensitivity cases, the exit nearest the fire blocked and the first detector failing, 1.2 times. A pass at
                    the 99th percentile means at least 99 % of those who respond start in time, a pass on the deadline map is
                    a pass on the exact deadline, a door never passes more than its capacity, a later start never leaves a
                    door earlier, and the report of several fires passes only if every case does (Performance.lean,
                    DoorQueue.lean, PreMovement.lean).
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Sprinklers</dt>
                  <dd>
                    Off by default. The heads come from the IFC where it has them, else are placed per room by NFPA 13
                    (at most 20.9 m² and 4.6 m apart for light hazard, 12.1 m² for ordinary, half the spacing from a wall,
                    1.8 m apart), with a rule report and the codes&apos; requirement for sprinklers (SBC 801-CR-2018 903,
                    IBC 2021 where stricter). In a PlumeGraph run each link follows the RTI equation with conduction to its
                    mount, stepped exactly over each frame on the gas at the top cell of its column (a late bound: a coarse
                    cell reads the ceiling jet low) and, under the fire&apos;s own ceiling, on Alpert&apos;s jet for the
                    run&apos;s heat release (CFAST&apos;s hybrid, the estimate), at each head&apos;s own height over the fire and
                    distance from it. Cross-validated against 29 measured tests (71 measured heads across four data sets:
                    Vettori 1998 and 2003, Bittern 2004 via the NIST FDS Validation Guide, UL/NFPRF 1998):
                    the link itself reproduces Vettori&apos;s activations when given the measured gas (median 1.00, 0.81 to
                    1.18), and on the grid the estimate opens all 71 measured heads within twice the measured time, the first
                    head at medians of 0.96 to 1.10 of it by data set in the 2026-11-24 check (0.78 to 1.26 in the 2026-11-08
                    check; FDS on finer grids: 0.73 to 1.13); it stays about a tenth late in a small closed room, where the
                    coarse grid spreads the hot layer. Those 2026-11-08 and 2026-11-24 sprinkler checks used walls, slabs and
                    suspended ceilings at 10 W/(m² K) (with fuel at 200); since 2026-12-06 PlumeGraph uses FDS natural wall
                    convection by default (1.52 |dT|^(1/3) horizontal, 1.31 |dT|^(1/3) vertical, with optional CPU multi-layer
                    wall conduction in Advanced). An open head caps every fuel cell under it at
                    its rate when the head opened times exp(-(t - t_act)/tau), tau = 3.0 w&apos;&apos;^-1.85 s for the spray
                    density (Evans 1993, conservative), and with the spray evaporates part of its water on the way down
                    (Fire-X&apos;s energy-limited evaporation on the grid, 1 mm drops), the steam diluting the oxygen. In the
                    wetting mode there is no cap: the water reaching the fuel&apos;s top surface soaks in (52 %, fitted so
                    the test room burns as much as under Evans&apos;s cap at 0.068 mm/s), holding the surface near 100 C while it
                    lasts. With a structural or MEP model (step 1), beams and ducts are checked by NFPA 13&apos;s beam, three times
                    and wide-obstruction rules, heads are moved clear of them or added beneath ones wider than 1.2 m, and, when
                    asked, they are solid in the fire grid. Proved: the link stays between its own, the gas&apos;s and the
                    mount&apos;s temperatures, hotter gas never opens a head later, the cap never rises and lets through at
                    most r (tau + dt), and the spray keeps its water and the gas&apos;s energy and never raises the
                    oxygen&apos;s mole fraction (Sprinklers.lean, Suppression.lean).
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Extinguishers</dt>
                  <dd>
                    Off by default. Read from the IFC by name, or placed on the walking graph by greedy cover so that nowhere is
                    more than 22.86 m of walking from one (SBC 801-CR-2018 Table 906.3(1), NFPA 10 Table 6.2.1.1; the graph
                    passes at 22.51 m, as its nodes sample the floor), with the count rule per storey. After a fire, one person
                    near it sets off when they see it or after the alarm and pre-movement, walks to the nearest suitable unit,
                    readies it (13.4 s, 7.2 s if trained) and attacks from 1.8 m; the fire&apos;s heat release then is compared
                    with what the rating can put out (0.2 to 0.45 MW per A unit, times an operator factor of 0.2 to 1), so the
                    answer is put out, not put out, or cannot tell. A unit&apos;s effect on the fire itself is not yet in the run.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Systems by room use</dt>
                  <dd>
                    Off by default. Each room gets its system from its name and the occupancy: water throughout in apartments and
                    hotels (Group R, SBC 801-CR-2018 903.2.8); elsewhere a clean agent, HFC-227ea at NFPA 2001&apos;s class C design
                    concentration of 7 %, in server, telecom, electrical and battery rooms, which keep their sprinklers as NFPA 75
                    asks; foam-water sprinklers at 6.5 L/(min m²) (NFPA 11) in generator, fuel and flammable-liquid rooms; and water in
                    the rest. The agent&apos;s mass is W = (V / s) C / (100 - C), s = 0.1269 + 0.000513 t m³/kg. In a run, a clean agent
                    room is released 30 s after a detector in each of two zones under its ceiling responds, rises linearly to 7 % over
                    10 s and holds for 10 minutes. At or above 5.2 % (6.62 % over a liquid&apos;s vapour, the heptane cup-burner value)
                    gas combustion and the oxidation of solid fuel stop, while pyrolysis and evaporation go on. The room is a closed,
                    well-mixed volume: the agent is not carried by the flow, does not cool the gas or dilute its oxygen, and the release
                    does not close doors. Foam cuts a pool&apos;s evaporation linearly to a tenth at control and to nothing at
                    extinguishment (1.05 and 3.2 L/m² of solution delivered, Back and Farley 2020: about 10 and 30 s), and its water wets
                    class A fuel as the sprinklers&apos; does. The agent&apos;s 30 s delay is specification practice and the foam&apos;s
                    is assumed.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>A second model</dt>
                  <dd>
                    An MEP or structural IFC of the same building, drawn in the first one&apos;s frame through their coordination
                    matrices, or through both files&apos; IfcMapConversion when they have one, and checked as the buildingSMART
                    practice suggests: units, site placement, TrueNorth (metadata only), storeys matched by elevation, and how
                    much the two plans share. Its sprinklers, ducts and beams feed the sprinklers (Federation.lean: the link
                    puts each point where the first model draws it; a map conversion scales distances by its scale).
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Fire spread</dt>
                  <dd>
                    A heat index that relaxes toward its neighbours, a spread one link per step, or distance
                    bands. In the live simulation routes are reweighted by heat and recomputed as it grows; the
                    forecast runs the model to its end first and routes on the state each point will be in when
                    it is reached.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>PlumeGraph fire and smoke</dt>
                  <dd>
                    PlumeGraph is based on Flamescapes (Wrede, Wagner, Pałubicki, Michels and Pirk 2026, ACM Transactions on Graphics 45(6), Article 246, doi:10.1145/3842518). It runs in the browser on a grid of 0.2 to
                    0.45 m cells built from the IFC&apos;s walls, slabs, roofs and stairs: buoyant gas flow with
                    pressure projection, solid fuel that dries, pyrolyses and oxidises with the paper&apos;s Arrhenius
                    rates, gas combustion with the heat of Fire-X&apos;s 417 kJ per mol of oxygen, radiation by rays
                    absorbed by soot, flame-front particles and, in the second option, embers carried by the gas
                    that start spot fires. The room contents are the paper&apos;s statistical fire load; the first
                    item burns with the fuel of its fire class (NFPA 10: A, B, C, D, K; ISO 3941:2026: L, lithium-ion
                    batteries); a liquid (B, K) evaporates at most at its pool&apos;s burning rate. Read at head height
                    (1.8 m) at each graph node: gas temperature, visibility through the smoke (S = 3 / (8700 m²/kg
                    times soot density)) and CO. The smoke itself, the paper&apos;s residual species carried by the gas, is
                    drawn as a cloud: its soot density averaged over blocks of cells, each as opaque as light crossing
                    the block finds it. With the ventilation running, the model&apos;s air terminals (IfcAirTerminal) swap
                    gas each step with one well-mixed duct volume, carrying smoke to every room with a terminal (not
                    the paper&apos;s: Flamescapes models no ducts). The plan adds the CO dose of ISO 13571 to the heat dose. It runs on the GPU
                    through WebGPU where the browser offers it, otherwise on one CPU core.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Smoke, gases and the tenability index</dt>
                  <dd>
                    At each node and frame the solver also gives the soot density, CO₂ and O₂ (by volume). From the soot, by Bouguer&apos;s law
                    with 8.7 m²/g (Mulholland and Croarkin): the extinction coefficient K, the visibility of a reflecting sign S = 3 / K (Jin),
                    the light lost over one metre 1 − e<sup>−K</sup> and the optical density per metre K / ln 10. The tenability index is the
                    largest share of a limit reached, since ISO 13571 takes the time to compromised tenability as the shortest of the times for
                    each hazard: the gas temperature against the untenable temperature (60 °C by default); the visibility limit (10 m, or 5 m
                    in small rooms, PD 7974-6) over the visibility; the asphyxiant dose, the sum over minutes of CO / 35 000 ppm, times
                    exp(CO₂ / 5) above 2 % CO₂ (ISO 13571), plus Purser&apos;s low-oxygen dose 1 / exp(8.13 − 0.54 (20.9 − O₂)) (as in FDS),
                    against FED 0.3 (ISO 13571&apos;s threshold for general occupancies), or, as an option, the dose in the form FDS uses after
                    Purser, 2.764×10<sup>−5</sup> CO<sup>1.036</sup> per minute for light work times exp(0.1903 CO₂ + 2.0004) / 7.1, plus the
                    low-oxygen dose below 20 % O₂; and the convected-heat dose, the sum of T<sup>3.4</sup>{" "}
                    / 5×10<sup>7</sup> per minute, against the same 0.3. At 1 a place is untenable; the plan closes nodes on the same four.
                    Left out because the solver does not give them: radiant heat at head height, irritant gases and HCN, and particle sizes
                    (no PM2.5 or PM10). The inputs come from an uncalibrated simulation, so the index ranks places and times under the model;
                    it is not a measured exposure.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>What the elements are</dt>
                  <dd>
                    Each element by its IFC class where the exporter typed it; generic elements (IfcBuildingElementProxy
                    and the like) by their name, in English, German, Norwegian, Dutch, French, Spanish, Italian and a few
                    Arabic words, else by the size and height of their box. On request, IFCNet&apos;s DGCNN point-cloud
                    classifier (Emunds et al. 2021), converted to ONNX and run in a worker, looks at the shape of those the
                    name could not place, and its answer replaces the box&apos;s when it is at least 90% sure. With their
                    class hidden, the rules named 86% of 6,066 typed elements from 45 models correctly.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>Learned escape</dt>
                  <dd>
                    By default a shielded learner: learning real-time search on (node, time step), started from a
                    hop-distance bound and behind a shield from the exact escape-deadline map, so it never steps into
                    a node the fire will close before it can leave. It stops when its own bounds prove its route is the
                    earliest escape, by any exit door or the chosen one. Tabular Q-learning with distance-based reward
                    shaping, after Jabi et al. (2019), is kept for comparison, against the earliest escape found by
                    search and the best return within the step limit.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>People leaving</dt>
                  <dd>
                    Runs in sync with the fire by default in the three-step workflow (and can be switched off or run without
                    the fire). Everyone on the floors, one person per occupant area (9 m² by default, the performance
                    check&apos;s), walks out on the walkable graph, one person a node as a cell of a floor-field model holds one
                    (Burstedde et al. 2001), at the SFPE hydraulic model&apos;s speeds: 1.19 m/s unimpeded, k (1 - a D) with
                    a = 0.266 in a crowd, at most 0.92 m/s on a stair, and a door passing 1.32 persons a second per metre of
                    effective width (each door at its own width from the IFC, 0.9 m where it gives none; 28 of 29 RiMEA and
                    NIST TN 1822 verification cases pass as of 2026-11-24). Held-out calibration checks fail for bottlenecks
                    and corridors (Stage M1) and pre-movement (Stage M2), pass in light smoke for normal walking only
                    (Stage M3, compared with digitised figures from Seike et al. 2017; emergency evacuation fails and dense
                    smoke is untested), and coupled fire-and-people runs remain model-to-model comparisons only. By default each person takes the quickest exit: the walk there,
                    or the people ahead of them at the flow seen through its door, whichever is longer, looked at again every 2 s,
                    turning only where the ways part and when it saves 5 s and a fifth of their time, as Pathfinder&apos;s
                    locally quickest door choice weighs a door; the nearest exit is an option. With the fire, no one steps on to a
                    place it has made untenable, and anyone with no way out but through it stays put. Two kinds of randomness are
                    options: speeds that drift about each person&apos;s own, a Langevin equation in a double-well potential as
                    Corbetta et al. (2017) measured, and steps drawn by the floor field with weight exp(kS times the cells a step
                    brings nearer the exit) (Kirchner and Schadschneider 2002). Each draws from its own stream, so with both off a
                    run is exactly as before; with either on, the notice gives the range over several seeds.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>The slime mould (optional)</dt>
                  <dd>
                    Off by default. Jones&apos;s (2010) Physarum agents on the walkable graph: each senses three links ahead and 60
                    degrees to either side, turns towards the strongest trail (keeping its heading when ahead is strictly
                    strongest, left on a tie), steps where the node ahead is free and lays trail; the trail then becomes the mean
                    over the node and its eight neighbours less a share that fades, walls absorbing it. The exits are its food and
                    draw by the walk to them, the static floor field, the trail adding to it as a dynamic field does (Kirchner and
                    Schadschneider 2002). An agent that steps through an exit starts again at a random free place, so the trail,
                    averaged over the run&apos;s second half, measures the escape traffic each place carries. Held back by the
                    fire, the run keeps the fire&apos;s clock and a place&apos;s smoke repels the agents, fades their trail and
                    charges the way out, from 30 s before it becomes untenable or as a PlumeGraph run&apos;s visibility falls
                    from 30 m to 10 m; walled off, an untenable place is a wall, as a maze&apos;s walls are in Jones and Saeed
                    (2007). Readings, each when asked: desire lines, the ways out from each 2 m square along the tubes; the
                    floor&apos;s lambda-medial axis (Chazal and Lieutier 2005, lambda 1 m); bottlenecks, the people the desire
                    lines carry over each passage&apos;s clear width at 1.3 persons a second per metre; dead ends, half of the
                    walks to the two nearest exits less the walk between them, against IBC 2021&apos;s corridor limit; and
                    branches explored early and abandoned.
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>The slime against the shortest walks</dt>
                  <dd>
                    When the egress map and a slime grown with no fire are both on the graph, the Slime mould section compares
                    them within 1 m: the share of the slime&apos;s trail on a shortest walk, the share of the shortest walks under
                    a desire line (weight 0.25 or more), and how far apart the exits&apos; shares of the slime&apos;s traffic and of
                    the floor they are nearest for are (total variation, 0 to 1). On the Duplex, the NIBS Office and the NIBS
                    Clinic, 54 to 70 % of the trail lay on shortest walks, 16 to 35 % of the shortest walks carried a desire line,
                    and the exits were 0.64 to 0.86 apart. Switching the slime&apos;s differences off one at a time (3 seeds
                    each): sensors one link out instead of three moved the exit split 35 to 45 % of the way towards the
                    nearest-exit split; a tenth of the agents put as much of its trail next to walls as the shortest walks have
                    (crowding, one agent a node); no trail in what the agents follow moved no reading by more than 0.02. The
                    egress map is each room&apos;s own worst walk; the slime, where escape traffic concentrates under crowding
                    and coarse wayfinding. Neither is calibrated against people (wiki/research/egress-vs-slime-2026-11-12.md).
                  </dd>
                </div>
                <div className="methods__card">
                  <dt>The egress map and the accessibility audit (optional)</dt>
                  <dd>
                    Off until asked. The walk to the nearest exit from every place, one Dijkstra (1959) from all exits at once,
                    read from each room&apos;s worst place; each exit closed in turn and the building solved again, then the
                    worst-first cascade and the list of values near a limit (both after Poux 2026); the common path as the Gromov
                    product of the walks to the two nearest exits, its depth by a search back to two-way floor, dead-end
                    corridors against IBC 2021 1020.5 and rooms against Table 1006.2.1; and the doors that are bridges (Tarjan
                    1974) of the graph of rooms. Measured finely, a 5 cm grid per storey, cut across a walking body&apos;s band,
                    with the exact distance transform (Felzenszwalb and Huttenlocher 2012), the walk on 16 directions (at most
                    2.75 % long, Sixteen.lean) checked by Fast Marching (Sethian 1996), and a wheelchair&apos;s reach, turning
                    circles (an opening by a disc), what stops it, the change that helps most first, and its accessible ways out
                    (IBC 2021 1009), to ICC A117.1-2017 and the 2010 ADA Standards.
                  </dd>
                </div>
              </dl>
            </section>

            <section id="methods-proved" aria-labelledby="h-proved">
              <h3 id="h-proved">What has been proved</h3>
              <p style={{ marginBottom: 12 }}>
                These statements are proved in Lean 4 with Mathlib, more than 1,600 machine-checked theorems and lemmas in 41 modules,
                each resting only on Lean&apos;s standard axioms or none. The proofs are about idealised models in exact
                arithmetic: they do not cover floating-point rounding unless a statement says so, and each file
                lists what it leaves out. Sources: <code>formal/fireegress</code> in the repository; each
                statement links to its Lean file.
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
                  <strong>The temperature is an index.</strong> It is scaled to read 20 to 120 °C, but it is not
                  a temperature a sensor would measure. The forecast applies ISO 13571&apos;s convective dose law
                  to this index, so its doses rank routes under the model and the ISO limits do not carry over.
                </li>
                <li>
                  <strong>Fire time is counted in steps.</strong> The fire models count steps; the forecast
                  converts them to seconds with a factor you set and walks at a set speed. Fire growth is not
                  calibrated.
                </li>
                <li>
                  <strong>In the live simulation the evacuee waits while the fire grows.</strong> Each reroute
                  starts from the original start. A route that has to pass through fire is drawn but reported as not safe.
                </li>
                <li>
                  <strong>A route stays within one part of the graph.</strong> Separate dwellings, or a room whose
                  door is missing from the model, are separate parts; the Duplex is two homes, so it has two.
                </li>
                <li>
                  <strong>Assumed stairs and lifts are approximate.</strong> An assumed stair has no known width
                  or landing, so its line can be longer or shorter than the real stair. On five models with their
                  treads removed, routes to another floor through assumed stairs averaged 1.0 to 1.4 times the
                  length of routes through the real ones. A lift ride counts as walking its rise, with no
                  wait for the car, and a lift is taken to stop at every floor beside it.
                </li>
                <li>
                  <strong>PlumeGraph in the browser is coarse.</strong> The paper resolves centimetres on a desktop
                  GPU; here a cell is 0.2 to 0.45 m and a step 0.1 s. So the fuel&apos;s surface layer, a sub-grid
                  rule for where an ember lands, the first item as a prescribed t-squared design fire (its
                  class&apos;s growth by default; water over it decays it as Evans measured, clean agent puts it
                  out; its flame drawn to Heskestad&apos;s height using cell gas temperature), a raised solid-gas heat transfer coefficient for the fuel (the paper&apos;s own 200; walls
                  and ceilings use FDS natural convection by default) and exact integration of each reaction over a step stand in for what the paper
                  resolves. Walls and slabs do not burn; doors are open and windows
                  closed unless the run closes the doors (each leaf fills its opening, without leaks) or opens the
                  windows (their wall openings vent the smoke); running ventilation joins every air terminal through
                  one duct volume at an assumed 100 L/s a terminal, without reading which system a terminal belongs to
                  or the ducts themselves; and contents are a statistical fire load. It shows how heat and smoke may move through
                  the building. Heated gas expands (the low-Mach form); the default validation configuration runs with
                  non-conserving transport (conserveMass off, where equation-of-state density resets can drift species
                  mass and heat), while mass-conserving transport is available off by default. On the 2026-12-06
                  218-run validation suite (Steckler, NBS multi-room, NIST/NRC, WTC, ATF corridors), default lumped
                  walls reach multi-lab calibrated status for hot gas layer temperature (0.27 m), layer depth (0.27 m)
                  and ceiling jet (0.34 m), while optional CPU layered walls (thickWalls, off by default) reach
                  multi-lab calibrated status for all three at both 0.27 m and 0.34 m (IFC material name mapping is not
                  validated). Calibration is not grid independent (174 refinement runs at 0.34, 0.17 and 0.085 m) and
                  is sensitive to grid placement (406 horizontal shift runs at 0.34 m showed 20.2 to 38.7 % median
                  temperature drift on clean shifts and wall-clipping failure at dy = +0.1 m). Pooled smoke density
                  (NIST/NRC and FAA Cargo), doorway flow, and item-to-item flame-front spread (316-run study) are not
                  calibrated, and embers remain off by default and not calibrated. On the in-app run card, Studio keeps
                  the earlier conservative 2026-11-13 eight-series summary: {validationSummary()} The eight series are
                  Steckler, NBS multi-room, NIST/NRC, WTC, the ATF corridors, UL FSRI&apos;s compartments, UL/NIST&apos;s
                  vents and NIST FSE. {validationBefore()}{" "}
                  &ldquo;Calibrated&rdquo; is this project&apos;s name for passing its pre-registered multi-laboratory
                  bands; the standards (ASTM E1355, NUREG-1824) call it validated for that quantity on those cells.
                  Those tests had their own walls, conducted in layers; the app&apos;s walls are lumped stone by default
                  (with optional CPU layered walls from the IFC in Advanced, whose IFC material-name mapping is not
                  validated). Its fire class values marked provisional are still being
                  checked. Indoors at these cells embers seldom land hot enough to light anything: in a 120 s fire in
                  the Duplex they lit no spot fire. A liquid pool (a spill or a pan of oil) is a design fire too, grown
                  to its steady large-pool burning rate (Babrauskas): on this grid its own flame cannot keep its surface boiling.
                  The heat release depends strongly on the grid, and not in one direction: a sofa fire in the Duplex peaked at
                  0.09 MW on a 0.20 m grid, 2.5 MW on 0.23 m, 6.1 MW on 0.27 m and 0.75 MW on the CPU&apos;s 0.34 m. On the GPU the
                  grid is sized to the GPU&apos;s speed unless the finest is asked for; compare runs on one grid.
                </li>
                <li>
                  <strong>Natural ventilation calibration; optional IFC smoke exhaust is unverified.</strong> PlumeGraph
                  models buoyancy-driven flow through open doors, windows and vents, and its calibration covers natural
                  ventilation only. The optional running-ventilation setting exchanges gas across air terminals through
                  one well-mixed volume to represent ordinary HVAC ductwork, not a mechanical smoke-exhaust or
                  pressurisation system. Advanced also offers an off-by-default CPU smoke exhaust switch using IFC fans
                  or smoke-extract air terminals; it failed the 40-run NFPA 92 (2021) analytical verification matrix
                  (steady-layer MAE 1.68 m at 0.34 m and 1.93 m at 0.27 m, Q-monotonicity, centered-vent plugholing
                  dilution and energy ledger closure) and remains off by default and unverified. Where a model includes
                  fans, smoke dampers or smoke-extract terminals and smoke exhaust is off, the run card notes them and
                  smoke spreads as if they were off.
                </li>
                <li>
                  <strong>People leaving is an illustration, not a calibrated evacuation model.</strong> Everyone sets off
                  within a 10 s stagger rather than a full pre-movement distribution, and no one helps or follows another.
                  Doors use their IFC widths (0.9 m where the IFC gives none), and with a PlumeGraph fire smoke slows
                  walkers by the Frantzich and Nilsson extinction relation. Held-out calibration checks fail for
                  bottlenecks and corridors (Stage M1) and pre-movement (Stage M2), and pass only light-smoke normal
                  walking (Stage M3, compared with digitised figures; dense smoke is untested). Coupled fire-and-people
                  runs are model-to-model comparisons only, not experimental validation.
                </li>
                <li>
                  <strong>The slime mould is a reading, not a crowd.</strong> Agents, one seed a run, no time to quote. Its
                  dead ends apply IBC 2021&apos;s corridor limit to rooms only as a reference, with values from summaries of
                  the code still to be checked against its text. That its networks predict where people go is a hypothesis to
                  test.
                </li>
                <li>
                  <strong>Identifying generic elements is a best guess.</strong> On 159 proxies labelled by hand from their
                  names, the rules were right for 55 to 60%. IFCNet on its own was right for 41% of typed elements (61% within
                  the 20 classes it knows) and added almost nothing to the rules in the benchmark. Its weights are published
                  by its authors without a stated licence and are shipped with credit.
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
                Routing, alternatives, fire and RL run in your browser. The server adds the TopologicPy engine,
                the Navigation cross-check and the Topology JSON tools.
                {serverStatus === "waking" && " A hosted server on a free plan sleeps when idle and takes up to a minute to wake."}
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
