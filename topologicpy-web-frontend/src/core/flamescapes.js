/**
 * A JavaScript version of the Flamescapes fire solver (Wrede, Wagner,
 * Palubicki, Michels, Pirk 2026, ACM TOG 45(6) 246,
 * https://doi.org/10.1145/3842518; CC BY 4.0), following its Algorithm 1 on
 * a coarse grid built from the IFC model (src/core/voxelize.js). Equation
 * numbers below are the paper's (transcription:
 * wiki/sources/papers/flamescapes-2026.md); its gas chemistry is that of
 * Fire-X (Wrede et al. 2025, https://doi.org/10.1145/3763338,
 * wiki/sources/papers/firex-2025.md).
 *
 * What is the paper's, per frame (Algorithm 1):
 *   particles   embers spawned from burning solids and advected by the gas
 *               with first-order drag (section 4.8); flame-front particles
 *               spawned six per combusting cell, carrying its temperature at
 *               the flame-front speed (section 4.7)
 *   radiation   rays from hot solid surfaces (Eq. 16) and sooty gas (Eq. 17),
 *               absorbed by soot with probability 1 - exp(-kappa Y_r l) and
 *               deposited in the first solid they meet (supplement Alg. 1)
 *   particle -> grid  embers deposit their excess heat m c (T_e - T_s) in the
 *               solid they reach; the hottest flame-front particle in a cell
 *               supersedes its temperature in gas combustion (supplement Alg. 2)
 *   gas         semi-Lagrangian advection, buoyancy (1 - rho_0 / rho) g with
 *               rho from the equation of state (Eqs. 6, 7), vorticity
 *               confinement, species diffusion (Eq. 11)
 *   solid       evaporation of moisture, oxidation (Eq. 15), oxygen-limited
 *               pyrolysis (Eq. 14), each an Arrhenius rate; gas combustion
 *               (Eqs. 9, 10, 12); conduction in solids (Eq. 18) and exchange
 *               at the solid-gas interface (Eq. 19); pressure projection by
 *               red-black Gauss-Seidel
 *
 * What is changed, and why (Methods page, "Flamescapes in the browser"):
 *   - The grid is 0.25 to 0.5 m, not centimetres, and the step 0.05 to 0.2 s,
 *     not 4 to 8 ms: it has to run on a phone's CPU. Every reaction is
 *     therefore integrated exactly over the step for its rate frozen at the
 *     step's start (m <- m exp(-k dt), never below zero), and every two-body
 *     heat exchange is the exact relaxation of the pair (energy conserved, no
 *     overshoot). The paper's explicit forms are the first-order expansions
 *     of these (formal/fireegress/FireEgress/FlamescapesPort.lean).
 *   - Radiation is attenuated deterministically along each ray (it keeps the
 *     fraction exp(-kappa Y_r l) of its energy per cell, the paper's
 *     absorption probability as an expected value), with a fixed number of
 *     rays per emitting cell instead of a fixed energy per ray.
 *   - Products of combustion follow the fire class of the burning item
 *     (src/core/fireClasses.js): heat of combustion, oxygen consumed at
 *     417 kJ per mol O2 (Fire-X Eq. 4; Huggett 1980), and CO, soot and CO2 yields; water
 *     closes the mass balance. The paper's "residual" species is the soot.
 *   - Room contents are the paper's statistical interior fuel (Eqs. 3 to 5)
 *     on the floor of every covered space; walls, slabs and roofs are inert
 *     (the trimmed IFC import does not read materials). Doors are open and
 *     windows closed unless the run says otherwise: closed doors are inert
 *     leaves in their openings, open windows holes in their walls
 *     (buildScene in flamescapesRun.js).
 *   - A wall one cell thick whose material lists its layers (a validation
 *     scene's boards) conducts through them normal to its faces, in sub-cell
 *     nodes, as FDS's walls do (wallSetup, walls; calibration plan 13.4 item
 *     1); the app's materials list none and stay lumped into their cells.
 *   - Soot deposits on solid surfaces, thermophoretically onto cooler walls
 *     and by settling onto those below, as FDS deposits aerosols (deposition;
 *     plan 13.4 item 2): the gas's smoke thins near cold walls.
 *   - A sealed region (a room behind closed doors) is a pressure zone, as in
 *     FDS: it keeps its gas's mass, and its pressure follows that mass and its
 *     heat (pressureZones; plan 13.8 item 5). Open regions stay at ambient.
 *   - With surfaceRayStart (plan 13.25 item 10; off by default), a surface's
 *     rays start at a uniform point on the open face they drew, in the gas
 *     cell beyond it, as Monte Carlo ray tracing casts a diffuse surface's
 *     rays (radiation, march). From the cell's centre, as before, a ray that
 *     crossed a side face stayed in the wall beside it (plan 13.24).
 *   - With surfaceEmitFloor as well (plan 13.26 item 11; off by default), a
 *     lumped solid or a one-dimensional wall emits from 10 K above ambient,
 *     not from 500 K (surfaceFloorOf), and what it omits below that floor,
 *     what the cap holds back and the stage's float32 round-off are counted.
 *   - With burnerFlameRays (plan 16.10 item 12; off by default), a validation
 *     burner's radiant part leaves from its flame: each ray from a uniform
 *     point of a cell where its fuel burnt that step, drawn by the kg burnt
 *     there, in a uniform direction, clear of the flame's own cells, to the
 *     first surface or out of the grid (burnerStep, flameRays, burnerMarch).
 *     Before, it left one point half a cell above the burner's top along 16
 *     fixed directions, half of them downward (plan 16.9, point 3).
 *   - With flameRadiantOnce (plan 16.14 item 14; off by default), a burner
 *     with a radiant fraction radiates it once: the cells where its fuel
 *     burnt that step emit nothing by Eq. 17 (radiation) and its rays cross
 *     them without loss (burnerMarch), so the flame's radiant output is
 *     chi_r Q. Before, a sooty flame also emitted by its soot (plan 16.12,
 *     finding 1).
 *   - With sourceExpansion (plan 16.19 item 16, read with the coordinator's
 *     decisions 16.20; off by default), the gas a source adds pushes out the
 *     gas it displaces: every change a source makes to a gas cell's moles
 *     (changeGas: the burner, the contents, gas-phase combustion, the spray,
 *     soot deposition) adds ln(1 + dn/n) to the cell's expansion
 *     (moleChange, expansionEnd), as heat adds ln(T1/T0), FDS's mass-source
 *     term in its divergence. Before, the gas law's reset of the density
 *     deleted the moles a source added in an open region, with their heat,
 *     and filled what a sink took from nowhere.
 *   - With burnoutHeat (plan 16.33 item 18; off by default), the reactions of
 *     a call that burns a porous cell out give their heat to the cell's own
 *     gas, not to a solid that vanishes in the same call (chemistry); a cell
 *     that turns gas keeps no solid temperature; and the flame front reads a
 *     solid's temperature only from a solid that holds heat (particleStep).
 *   - With timberLinings (plan 16.11 item 13; off by default; CPU only), a
 *     one-dimensional wall's timber layer facing gas ignites at its ignition
 *     temperature and burns from a char front at that isotherm, its vapour
 *     fuel of its own kind in the gas (timberSetup, timberFaces, timberVapour).
 *   - With gasRadiation (plan 16.43 item 8, second attempt; off by default;
 *     CPU only), the gas's CO2 and H2O emit and absorb beside its soot, by
 *     the rank correlated spectral line weighted sum of gray gases from
 *     published tables (gasRadiation.js): eight gray gases and a clear one
 *     along every ray (radiationBands, marchBands, burnerBands). It needs
 *     surfaceRayStart, with a radiating burner flameRadiantOnce, and the
 *     tables (public/gas-radiation, with their notice), read only then and
 *     passed to createSolver as gasTables.
 */

import { MATERIALS, occupancy, rng } from "./voxelize.js";
import { T_BOIL, TERMINAL_SPEED, VAPOUR_CP, WATER_CP, WATER_TEMPERATURE, evansFactor } from "./suppression.js";
import { STATE } from "./suppressionSystems.js";
import { FIRE_CLASSES } from "./fireClasses.js";
import { GAS_BANDS, gasCellBands, gasWeights } from "./gasRadiation.js";

export const R_GAS = 8.314462618; // J / (mol K)
export const SIGMA = 5.670374419e-8; // W / (m^2 K^4)
export const P_AMBIENT = 101325; // Pa
export const KELVIN = 273.15;
/**
 * Heat released per kg of oxygen consumed. Fire-X's stoichiometric heat
 * release, Delta_c H = -417 (c + h/4 - o/2) kJ per mol of fuel, is 417 kJ per
 * mol of O2 (its Eq. 4), 13.03 MJ per kg: Huggett's (1980) oxygen-consumption
 * constant, 13.1 MJ per kg, which holds within 5% for most fuels.
 */
export const HEAT_PER_O2 = 417e3 / 0.032; // J per kg O2

/** Gas species, mass fractions; nitrogen is the rest. The paper's "residual" is SOOT. */
export const SPECIES = Object.freeze({ FUEL: 0, O2: 1, CO2: 2, H2O: 3, SOOT: 4, CO: 5 });
export const NS = 6;
/** Molar masses, kg / mol: fuel vapour as a C1 pyrolysate, soot as carbon. */
export const MOLAR = Float64Array.from([0.03, 0.032, 0.044, 0.018, 0.012, 0.028]);
const MOLAR_N2 = 0.028;
/** Specific heats at constant pressure, J / (kg K), near ambient. */
const CP = Float64Array.from([2200, 918, 844, 1864, 710, 1040]);
const CP_N2 = 1040;
/** Air by mass. */
export const Y_O2_AIR = 0.232;

/** Cell kinds. */
export const GAS = 0;
export const POROUS = 1;
export const SOLID = 2;

/**
 * Inert materials (the supplement's Table 3 classes with the paper's Table 4
 * properties): density kg/m^3, specific heat J/(kg K), conductivity
 * W/(m K); emissivities are ours (the paper gives none per material).
 */
export const INERT = [
  { name: "stone", rho: 2700, c: 800, k: 2.5, eps: 0.9 },
  { name: "glass", rho: 2500, c: 840, k: 1.0, eps: 0.9 },
  { name: "metal", rho: 7850, c: 470, k: 52.5, eps: 0.7 },
];

/**
 * Item 13's reference timber (calibration plan 16.11, point 3; 16.12,
 * decision 1): southern pine after Tran and White (1992), every constant
 * held constant. Oven-dry density 508 kg/m^3 (their Table 1); ignition and
 * char-front temperature 593.15 K (320 C, their Table 3); apparent thermal
 * inertia k rho c 0.183 (kJ)^2/(m^4 K^2 s) (their Table 3); k from Janssens
 * (1991) eqs. 15 and 16 at T = (293 + 593.15) / 2, 0.1895 W/(m K), and c =
 * k rho c / (k rho), 1901 J/(kg K); emissivity 0.88 (Janssens 1991, 174); char
 * yield 0.24 and the volatiles' heat 13.88 MJ/kg of dry mass lost (the means
 * of their Tables 5 and 4); its layers graded by 1.5 (point 10, a numerical
 * choice). A material's layer is timber when it carries `timber` (timberLayer).
 */
const PINE_RHO = 508;
const PINE_K = (0.0237 + 2e-4 * PINE_RHO) * ((293 + 593.15) / 2 / 293);
export const TIMBER_SOUTHERN_PINE = Object.freeze({
  name: "southern pine (Tran and White 1992)",
  rho: PINE_RHO,
  c: 0.183e6 / (PINE_K * PINE_RHO),
  k: PINE_K,
  eps: 0.88,
  stretch: 1.5,
  timber: Object.freeze({ ignition: 593.15, charYield: 0.24, heat: 13.88e6 }),
});

/** The thickest timber layer item 13 takes, m (16.12, decision 8): a thicker one stays inert, and the run says so (wall.timberRefused). */
export const TIMBER_MAX_THICKNESS = 0.1;

/** A layer of the reference timber (or `wood`, of TIMBER_SOUTHERN_PINE's shape) `thickness` m thick, as a material's `layers` entry. */
export function timberLayer(thickness, wood = TIMBER_SOUTHERN_PINE) {
  return { thickness, rho: wood.rho, c: wood.c, k: wood.k, stretch: wood.stretch, timber: wood.timber };
}

/**
 * Solver parameters. Defaults follow the supplement's wind-driven structure
 * experiment (its Table 6) where that experiment sets them, and the
 * literature named beside each otherwise.
 */
export const DEFAULTS = Object.freeze({
  dt: 0.1, // s
  ambient: 293.15, // K
  gravity: 9.81, // m / s^2
  // Interface coefficient h of Eq. 19, W / (m^2 K): the top of the paper's
  // range (Table 5), raised "to accelerate the interface heat flux"
  // (section 4.9) for sub-grid turbulence and surfaces; with 25, a natural
  // convection value, the first item does not light its neighbours.
  convection: 200,
  // The same interface for inert solids (walls, slabs, ceilings, doors: a
  // solid cell never holds fuel), W / (m^2 K). The raised value above is for
  // the fuel; on walls and ceilings it took most of the ceiling jet's heat and
  // opened sprinklers late (validation R6.1). 10 is FDS's default convection
  // model in these rooms (4 to 14 on walls and ceilings) and Cooper's ceiling
  // correlation 2 m from a plume (7 to 13); with it the estimate opened every
  // measured head of NIST's tests within twice the measured time, the first
  // at medians 0.78 to 1.26 of it (FDS: 0.73 to 1.13)
  // (wiki/research/sprinkler-activation-fix-2026-11-08.md).
  wallConvection: 10,
  // FDS's natural convection for walls (2026-12-02): h = C |T_gas - T_wall|^(1/3), C 1.52 W/(m^2 K^(4/3)) on
  // horizontal faces (ceilings, floors) and 1.31 on vertical ones (FDS User's Guide, convective heat
  // transfer, its defaults), in place of wallConvection, for both wall models. FDS's ATF corridor ceiling
  // took 0.17 to 0.26 kW/m^2 across about 35 to 40 K (h about 5.5); the fixed 10 doubled it. 0 keeps
  // wallConvection (chosen for sprinkler activation, R6.1). On by default since 2026-12-06 with
  // confinementWallFree (the full suite and the sprinkler check of 2026-12-03).
  wallConvectionFds: 1,
  // One-dimensional walls (calibration plan 13.4, item 1; wallSetup): a
  // solid cell one cell thick whose inert material lists its `layers`
  // conducts normal to its faces through `wallNodes` nodes across its real
  // thickness, finer by `wallStretch` towards each layer's faces, instead of
  // holding one temperature. 20 nodes at 1.2 keep a heated gypsum board within
  // 0.4 % of the series solution and a concrete face within 0.8 % of erfc
  // (flamescapes.wall.test.mjs), and the burner room's heat closes as with
  // lumped walls (tools/calibration/heat-closure.mjs, lumped and layered); so
  // it is on. 0 lumps every wall into its cells as before. The app's
  // materials list no layers, so its runs are unchanged either way.
  wallLayers: 1,
  wallNodes: 20,
  wallStretch: 1.2,
  // Layered conduction on walls thicker than one cell (TASK-021, wallSetup):
  // when on, a solid cell with at least one gas face and a solid neighbour
  // behind it along that normal gets the one-dimensional layered profile along
  // that normal (indoor face: layers[0] toward the gas; outdoor face, where
  // the gas cell is open to the sky or, in an unroofed grid, faces away from
  // the domain centre: layers[last] toward the gas; solid-backed end adiabatic,
  // backing solid lumped and inert). When a cell has two or more such faces,
  // the normal with the most solid transverse neighbours wins, breaking ties
  // by axis order (x, y, z). Off by default; bit-identical when 0.
  thickWalls: 0,
  // Soot deposition on solid surfaces (calibration plan 13.4, item 2;
  // deposition): thermophoretic onto walls cooler than their gas, and
  // gravitational onto upward-facing surfaces, as FDS models them (Floyd,
  // Overholt and Ezekoye 2014, FEMTC). FDS's soot: particles of 1800 kg/m^3
  // (theirs), 0.26 W/(m K) (FDS's CONDUCTIVITY_SOLID, Ben-Dor et al. 2002),
  // 0.03 um for thermophoresis (FDS's THERMOPHORETIC_DIAMETER, a primary
  // particle); 1 um for settling (FDS's examples' MEAN_DIAMETER; FDS sets
  // none). On a cold wall in 600 K gas it deposits at Talbot's velocity within
  // 0.05 %, and the soot released is the soot in the gas, on the surfaces and
  // gone (flamescapes.soot.test.mjs, heat-closure.mjs's soot budgets); so it
  // is on. 0 keeps all soot in the gas, as before.
  sootDeposition: 1,
  sootDensity: 1800, // kg/m^3
  sootDiameter: 1e-6, // m, settling
  sootThermophoreticDiameter: 0.03e-6, // m
  sootConductivity: 0.26, // W/(m K)
  sootAbsorption: 500, // the paper's residual absorption coefficient kappa
  // Confinement strength (Fedkiw, Stam and Jensen 2001: a force vorticity x h
  // x (N x omega)), the solver's one fitted parameter: 3, refitted 2026-11-12
  // on the heat-conserving transport (conservative, expansion) by the rule
  // fixed on 2026-11-11 (tools/calibration/fit-confinement.mjs: candidates 0
  // to 10 on McCaffrey's plume and Alpert's ceiling jet; scores 0.11 for 3,
  // 0.18 for 2; 10 lost the plume's axis). 6 had been fitted on the old
  // transport, which made heat (wiki/research/fire-calibration-claim-protocol-2026-11-12.md).
  vorticity: 3,
  // Confinement away from walls (2026-12-02): no confinement force in a gas cell with a solid face
  // neighbour. The curl there is taken against the solid's zero velocity, a shear of the grid's making,
  // and its force held ATF's corridor ceiling row still (FDS: 0.6 to 1.0 m/s there), so the ceiling jet ran
  // a row low and lost its heat in 8 m (FDS and Hu 2007: 30 m). The fit of 3 (McCaffrey's plume, Alpert's
  // ceiling jet) is away from walls. On by default since 2026-12-06 (the user's decision): with
  // wallConvectionFds the full suite of 2026-12-03 passes hglTemperature 0.27, hglDepth 0.27 and 0.34,
  // ceilingJet 0.34 and headTemperature 0.27 (default then: hglDepth 0.27 only), and sprinkler activation is
  // unchanged (every head opens, medians within 0.03). 0 leaves the force everywhere, as before.
  confinementWallFree: 1,
  // Confinement only where the gas is not stably stratified (2026-12-02): no force in a cell whose gradient
  // Richardson number Ri = (g / T) (dT/dy) / |omega|^2 exceeds 0.25 (Miles and Howard's
  // criterion: a stable layer damps turbulence). ATF's corridor was stirred top to bottom (60 C at 0.85 m
  // against FDS's 32); the plume, unstable, keeps its confinement. 0 leaves the force everywhere. CPU only.
  // Off until its checks pass and the user agrees.
  confinementStable: 0,
  // LES mode (2026-12-02), for fine grids: FDS's turbulence and combustion in place of the coarse grid's
  // confinement and Arrhenius rate. Deardorff's subgrid viscosity mu_t = rho C_v Delta sqrt(k_sgs), k_sgs =
  // 1/2 |u - u_hat|^2 (u_hat a [1 2 1]/4 test filter; FDS Technical Reference, Maragkos et al. 2026 Eqs. 4 and
  // 5), diffusing momentum, heat (Pr_t) and species (Sc_t); the eddy dissipation rate rho min(Y_F, Y_O2 / s) /
  // tau_mix, tau_mix the least of h^2 / D, C_u h / sqrt(2/3 k_sgs) and sqrt(2 h / g) (Eqs. 6, 8 and 9), where
  // the stoichiometric mixture drawn from the cell could reach the fuel's critical flame temperature or the
  // gas is above 600 C (FDS's extinction); the burner gives all its fuel as vapour; no confinement.
  // 0 leaves the solver as it was. CPU only. Off until its checks pass and the user agrees.
  les: 0,
  lesCv: 0.1,
  lesCu: 0.4,
  lesPrandtl: 0.5,
  lesSchmidt: 0.5,
  // A frame's steps are cut so that the flow moves at most `cfl` cells a step
  // and the confinement force at most vorticity x step = `vorticityStep`, in
  // at most `maxSubsteps` (substepsFor; wiki/research/fire-calibration-plan-2026-11-11.md, B).
  cfl: 1,
  vorticityStep: 0.5,
  maxSubsteps: 8,
  // Heat-conserving transport (proposal F, wiki/research/fire-calibration-plan-2026-11-11.md,
  // F6): the gas's mass and species move through the faces, conserved
  // (transportGas), where back-tracing T made heat; and heat put into gas
  // expands it, a divergence ln(T1/T0)/dt in the projection (the low-Mach
  // form FDS uses), so heated gas leaves its cell instead of thinning in
  // place. 0 restores the paper's transport.
  conservative: 1,
  // The transport's slope limiter (2026-12-02): 0 van Leer (as before), 1 Superbee (FDS's default for LES scalars).
  fluxLimiter: 0,
  expansion: 1,
  // Gas a source adds pushes out the gas it displaces (calibration plan
  // 16.19, item 16, with the coordinator's decisions 16.20; changeGas,
  // moleChange, expansionEnd): with `expansion`, each change a source makes
  // to a gas cell's moles (the burner, the contents, gas-phase combustion,
  // the spray, soot deposition) adds ln(1 + dn/n) to the cell's expansion,
  // as heat adds ln(T1/T0), so the flow carries out the volume the moles take
  // at constant pressure (FDS's mass-source term). 0 asks no volume of them,
  // as before: in an open region the gas law's reset of the density then
  // deleted the gas a source added, with its heat, and filled what a sink
  // took from nowhere. Off until its checks pass and the user agrees.
  sourceExpansion: 0,
  // A pressure for each sealed region (calibration plan 13.8, item 5;
  // pressureZones), as FDS's pressure zones: a region no open side reaches
  // keeps its gas's mass, and its pressure follows that mass and its heat.
  // 0 holds every region at ambient pressure, as before: a sealed box cooled
  // by its walls then drew in 31 % more gas in 60 s.
  pressureZones: 1,
  // Leakage to ambient (calibration plan 13.11, item 7; leakTerms): FDS's
  // relation (FDS master 5f8f194: read.f90 READ_ZONE and READ_HVAC defaults,
  // hvac.f90 ADJUST_LEAKAGE_AREA, a leak a duct of loss 1): the mass flow
  // C_d A (dp / dp_ref)^(n - 1/2) sqrt(2 rho |dp|), the area A given at the
  // reference pressure dp_ref, exponent n (FDS's defaults 4 Pa and 1/2), C_d
  // FDS's DISCHARGE_COEFFICIENT, 1. `leakage`: the run's leaks, as the
  // validation harness passes them from each test's FDS input: zone leaks
  // { area_m2, referencePressure_Pa, pressureExponent, toZone } from every
  // pressure zone (or the one holding `cell`) to the ambient (toZone 0), and
  // vent leaks { area_m2, ventXb, to: 'AMBIENT' } between the cell at the vent
  // (FDS's XB, its frame) and ambient; [] seals every region (item 5 alone).
  // Without it, each pressure zone leaks as average construction in Klote,
  // Nelson, Deal and Levin's table (NISTIR 4770, 1992, Table 1, p. 39, read in
  // the report; from Tamura and Shaw's measurements; not checked against the
  // current ASHRAE or NFPA 92 smoke-management tables, which could not be
  // read): its bounding walls (exterior building walls with their
  // windows' and doors' cracks) 0.21e-3 of their area, leakageWall, its floors
  // and ceilings 0.52e-4, leakageFloor.
  leakage: null,
  leakageDischarge: 1,
  leakageWall: 0.21e-3,
  leakageFloor: 0.52e-4,
  porousVelocity: 0.5, // velocity multiplier in porous cells
  // The porous multiplier as a drag rate (calibration plan 16.31, item 19;
  // project, porousFace): m is read as the share of its velocity a porous
  // cell's gas keeps over POROUS_REFERENCE_STEP (0.1 s, the solver's default
  // step) with no force acting, a drag beta = ln(1/m)/0.1 s per porous cell,
  // and each face touching a porous cell integrates du/dt = F - beta u exactly
  // over the step for the step's forcing (exponential time differencing of
  // the first order). 0 takes the factor once a step, as before: a drag of
  // rate ln(1/m)/dt, which grows as the step falls, so a porous cell's air,
  // and the contents' heat release with it, fell with the step (plan 16.31,
  // part 1). Off until its checks pass and the user agrees (plan 16.32).
  porousRate: 0,
  projection: 30, // red-black Gauss-Seidel sweeps at most
  projectionTolerance: 1e-3, // m/s: stop sweeping when a sweep changes the flow less
  // densityProjection 1 (audit C.2, off, CPU only): weight the projection by 1/rho (project).
  densityProjection: 0,
  diffusivity: 2e-5, // m^2 / s, species at ambient (Eq. 11), scaled by (T/T0)^1.75
  conductivity: 0.026, // W / (m K), gas at ambient
  emitAbove: 500, // K: surfaces and gas cooler than this do not cast rays
  rays: 8, // per emitting cell and step
  rayReach: 40, // cells
  // A surface's rays start on its emitting face (calibration plan 13.25,
  // item 10; radiation, march): each ray of a lumped solid or a
  // one-dimensional wall leaves a uniform point on the open face it drew,
  // from the gas cell beyond it, and runs until it meets a surface or leaves
  // the grid (rayReach does not stop it). 0 casts them from the cell's centre,
  // as before, where a flat wall kept 45 % of its emission in the wall cells
  // beside it (plan 13.24). Off until its checks pass and the user agrees
  // (plan 13.25, the coordinator's decision 14).
  surfaceRayStart: 0,
  // Surfaces emit from just above ambient (calibration plan 13.26, item 11;
  // radiation, wallEmit, surfaceFloorOf): with surfaceRayStart 1, a lumped
  // solid cell and a one-dimensional wall emit above theta = min(emitAbove,
  // ambient + surfaceEmitRise), rounded to float32, where emitAbove is below
  // 1e4 K (emitAbove itself otherwise, so 1e9 still turns radiation off).
  // Porous cells and the gas keep emitAbove. What surfaces between ambient
  // and theta would have emitted (stats.surfaceFloor), what the cap held back
  // (surfaceCapped) and the stage's float32 round-off (radRoundoff) are
  // counted. It does nothing while surfaceRayStart is 0. Off until its checks
  // pass and the user agrees (plan 13.26, the coordinator's decision 14).
  surfaceEmitFloor: 0,
  // Audit 2026-12-18 C.1, each off by default, CPU only, until the suite has run with it:
  // rayAbsorbEps 1: a ray that meets a surface is absorbed with probability eps (Russian
  // roulette, unbiased) and otherwise bounces diffusely (cosine) off the face, at most
  // RAY_BOUNCES times; 0 absorbs every ray in full whatever eps is.
  rayAbsorbEps: 0,
  // rayReachEdge 1: a cell's rays run to the domain's edge (nx + ny + nz crossings), not rayReach.
  rayReachEdge: 0,
  // sootSelfAbsorb 1: a gas cell's own soot absorbs its rays on the way out (0 skips the emitting cell).
  sootSelfAbsorb: 0,
  // layeredSideHit 1: a ray meeting a one-dimensional wall's side lands on its node open to the
  // gas (the low end first), not spread over every node as a lumped cell would take it.
  layeredSideHit: 0,
  // gasEmitFloor 1: soot-laden gas emits above min(emitAbove, ambient + surfaceEmitRise), as
  // surfaces do with surfaceEmitFloor; 0 keeps the gas's emitAbove.
  gasEmitFloor: 0,
  // depositDither 1 (GPU only): radiation deposits round to fixed point unbiasedly, not to nearest.
  depositDither: 0,
  surfaceEmitRise: 10, // K: theta above ambient, a numerical cut fixed from no data (plan 13.26, point 2)
  // With surfaceEmitFloor, the rays (1 to `rays`) of a surface whose emitting
  // faces are all at or below emitAbove, each carrying its emission over that
  // number; null casts `rays`, as before (plan 13.26, "An option that holds
  // the cost down"; the coordinator's decision 9).
  surfaceWarmRays: null,
  // A validation burner's radiant part leaves from its flame (calibration
  // plan 16.10, item 12; burnerStep, flameRays, burnerMarch): each of its
  // rays starts at a uniform point of a cell where its fuel burnt this step,
  // the cell drawn by the kg burnt there, in a direction uniform on the
  // sphere; it loses nothing in those cells, is absorbed by soot in the
  // others, and runs until it meets a surface or leaves the grid (rayReach
  // does not stop it); its deposits wait in float64 arrays until every ray
  // is cast, and what leaves the grid is counted (stats.burnerRadiatedOut).
  // 0 casts them from one point half a cell above the burner's top along 16
  // fixed directions turned each step, as before. A burner without rays or
  // radiant part (the app's design fire) is unchanged; CPU only. Off until
  // its checks pass and the user agrees (plan 16.10, Default; 16.12).
  burnerFlameRays: 0,
  // A burner's flame radiates its radiant fraction once (calibration plan
  // 16.14, item 14; 16.15): in a step, the cells where a burner with a
  // radiant fraction burnt its fuel (stamped in burnerStep) cast nothing by
  // Eq. 17 in the radiation stage, what they would have emitted being counted
  // (stats.flameSilenced), and the burner's rays cross them without loss
  // (burnerMarch), what their soot would have taken being counted
  // (stats.flameCleared); what the burner's rays carry beyond the grid is
  // counted (stats.burnerRadiatedOut). So the flame's radiant output is
  // chi_r Q. Rays cast by other gas cells and by surfaces are absorbed in the
  // flame as before. 0 leaves both as before: a sooty flame radiates chi_r Q
  // and its soot's emission. Alone or with burnerFlameRays; a burner with
  // radiant fraction 0 (the app's design fire) is unchanged; CPU only. Off
  // until its checks pass and the user agrees (plan 16.14, Default; 16.15).
  flameRadiantOnce: 0,
  // A porous cell's exchanges in conduction solved together (calibration plan
  // 16.26, item 17; conduct, porousTogether): every exchange that touches a
  // porous cell whose solid holds heat is solved from the stage's starting
  // temperatures, each body taking the share of its capacity that the
  // exchange's conductance is of its conductances in those exchanges, so no
  // order of cells decides a nearly burnt-out cell. 0 keeps the sequence of
  // two-body exchanges, as before, in which such a cell ends near the last
  // body it meets and the GPU meets them in another order (plan 16.18, 16.26).
  // Off until its checks pass and the user agrees (plan 16.27, decision 2).
  porousExchange: 0,
  // Deterministic flame-cap thinning (TASK-104; particleStep, kernels.js
  // flameHist0..3 / flamePick0..3 / spawnFlameDet): when 1, saturated steps
  // (6 * burningCells > room) select the exact floor(room / 6) burning cells
  // with the smallest bijective 32-bit hash rank flameRank(c, step, seed),
  // eliminating both the GPU atomicAdd cap race and CPU cell-order truncation
  // so CPU and WebGPU keep the exact same subset and GPU self-repeats match
  // bit-for-bit. 0 leaves the legacy Bernoulli thinning path unchanged.
  flameCapDeterministic: 0,
  // Burn-out's last heat (calibration plan 16.33, item 18; chemistry,
  // particleStep). With 1: a call whose reactions leave a porous cell with no
  // inert mass at most 1e-7 kg of fuel (the cell then turns gas) writes their
  // heat, dOx dH_c - dPy L_p, into the cell's own gas, not into T_s divided
  // by a capacity floored at 1e-6 J/K; a cell that turns gas takes T_s =
  // ambient, as every gas cell holds; and a flame-front particle or an ember
  // takes a cell's T_s only where the cell is not gas and its solid holds
  // heat, the ambient temperature elsewhere. 0, as before: the last heat set
  // T_s to 1e8 to 5e9 K in a cell that then turned gas, and burnt-out cells
  // and contents of no mass spawned flame particles at it. Off until its
  // checks pass and the user agrees (plan 16.34, decision 3).
  burnoutHeat: 0,
  // Timber linings (calibration plan 16.11, item 13; 16.12's decisions;
  // timberSetup, timberFaces, timberVapour): with 1, an end face of a
  // one-dimensional wall whose layer at that end carries `timber` starts to
  // pyrolyse when its end node first reaches the timber's ignition
  // temperature; a char front at that isotherm then advances by conduction,
  // and 1 - charYield of the charred mass enters the open cell beyond the face
  // as fuel vapour of its own kind (2), with no heat of its own, burnt by the
  // gas combustion at the timber's heat. A timber layer over
  // TIMBER_MAX_THICKNESS stays inert. CPU only. 0 keeps every layer inert, as
  // before. Off until its checks pass (plan 16.11, "Default").
  timberLinings: 0,
  // The gas's CO2 and H2O radiate (calibration plan 16.43, item 8, second
  // attempt; 16.44; radiationBands, marchBands, burnerBands; gasRadiation.js):
  // the rank correlated spectral line weighted sum of gray gases from the
  // tables of Pearson et al. (2014) at 1 atm, eight gray gases and a clear
  // one, soot added to each. A gas cell warmer than ambient + gasEmitRise
  // that holds CO2, H2O or soot casts gasRays rays from uniform points of its
  // faces by the cosine law, each carrying in every band the cell's emission
  // through that point net of the cell's own absorption; a surface's or the
  // burner's ray is black at its source's temperature (the burner's at
  // 1173.15 K) until the first gas cell that holds CO2 or H2O shares it among
  // the bands; every ray runs until it meets a surface or leaves the grid.
  // It acts only with surfaceRayStart 1, with a radiating burner only with
  // flameRadiantOnce 1, and with the tables passed to createSolver as
  // gasTables (gasRadiation.js gasTablesFrom): the solver refuses to start
  // otherwise. 0 leaves every path as before, and no table is read. CPU
  // only: with 1 a scene leaves the GPU (flamescapesGpu.js supported). Off
  // until its checks pass and the user agrees (plan 16.43, Default).
  gasRadiation: 0,
  gasEmitRise: 10, // K above ambient: cooler gas casts no rays, a numerical cut fixed from no data (plan 13.19, point 5)
  gasRays: 8, // per emitting gas cell and step, with gasRadiation
  // An oxygen limit in gas combustion (calibration plan 16.61, item 4; FDS's
  // simplest extinction rule, oxygenLimitOf and oxygenLimitAt): no gas fuel
  // burns in a cell whose oxygen mass fraction is under
  // Y_min (T_c - T) / (T_c - T_ambient), T the cell's gas temperature; at or
  // above 600 C it burns freely. T_c and Y_min are the fuel's (FLAME_LIMITS).
  // It acts on the fuel vapour's combustion (chemistry), on the burner
  // (burnInCell: fuel a cell may not burn goes on to the next and then waits,
  // as fuel that finds no oxygen does) and, with twoStepCO, on step 2. A
  // solid's surface oxidation is left as it is: it is no gas flame, and it
  // is already first order in the oxygen beside it. 0 leaves every path as
  // before. CPU only: with 1 a scene leaves the GPU (flamescapesGpu.js
  // supported). Off until its checks pass and the user agrees.
  oxygenLimit: 0,
  // CO in two steps (calibration plan 16.61, item 5; the method of FDS's
  // simple chemistry with two reactions, twoStepOf): gas fuel burns first to
  // CO (two thirds of its carbon), soot (the rest) and water, with the
  // oxygen that needs; the CO and soot beyond the fuel's final yields are
  // the intermediate products, carried with the gas (sim.Yi) and burnt to
  // CO2 by the oxygen left: at once in a burner's cell, elsewhere at the
  // mixing rate 1 - exp(-dt / tau), tau the smaller of sqrt(2 h / g) and
  // h^2 / D. Complete combustion gives the fuel's own yields and heat. It
  // acts on the fuel vapour's combustion and on the burner; a solid's
  // surface oxidation burns in one step as before. 0 leaves every path as
  // before, and sim.Yi is null. CPU only, as oxygenLimit. Off until its
  // checks pass and the user agrees.
  twoStepCO: 0,
  // Burner vapour (FDS work list, 2026-12-01): the prescribed burner burns
  // what its own cells' oxygen allows, and the rest of its fuel becomes fuel
  // vapour in those cells, of the burner's own fuel (a kind of its own),
  // carried by the flow and burnt by the gas combustion where it meets
  // oxygen, instead of being burnt breadth-first in the nearest cells with
  // oxygen out to the flame height. In an oxygen-starved room that placed the
  // burner's heat in the doorway and its incoming air (ISOHept26, 2026-11-30).
  // 0 leaves the burner as before. CPU only, as oxygenLimit. Off until its checks pass and the user agrees.
  burnerVapour: 0,
  // Vapour mixing (2026-12-02, with burnerVapour): the burner's vapour burns at least at FDS's mixing rate,
  // mass min(Y_F, Y_O2 / s) (1 - exp(-dt / tau)) with tau = mixingTime (the smaller of h^2 / D and
  // sqrt(2 h / g); FDS fire.f90 and Maragkos et al. 2026 Eqs. 8 and 9), where the gas is at or above the
  // fuel's ignition temperature (the simple stand-in for FDS's extinction check). The Arrhenius rate alone
  // left the vapour leaving ISOHept26's room partly unburnt (558 of 905 MJ by 600 s). 0 leaves the rate as
  // before. CPU only. Off until its checks pass and the user agrees.
  vapourMixing: 0,
  // Burner-vapour radiation (TASK-022): when on, fuel vapour from a prescribed
  // burner (burnerVapour) that burns in gas chemistry outside LES keeps the
  // burner's radiant fraction on the burner's rays (even on steps where the
  // burner cells burn no fuel directly or E is zero) instead of heating the
  // gas convectively, and tallies it in burner.radiant. 0 leaves every path as
  // before (bit-identical). CPU only. Off by default.
  vapourRadiant: 0,
  // Conservative low-Mach mass and species transport (TASK-005 / TASK-007, 2026-12-06): keep each cell's
  // conserved density sim.rho across transport, diffusion and pressure zones (never overwriting sim.rho
  // from T at fixed Y), advect rho, rho Y and rho cp T conservatively with unsplit 3D positivity-preserving
  // face fluxes, compute buoyancy from the thermal EOS density, drive project's divergence purely from the
  // step's physical EOS volume change (heat, cooling, species and mass sources, with no closed-loop density
  // relaxation), and solve pressure zones from the advect-invariant ideal-gas sum sum(rho V (R/M) T).
  // 0 leaves the solver as before. CPU only. Off by default.
  conserveMass: 0,
  // Solid fuel: the paper's Table 3 (biomass) and Table 4 (wood).
  pyrolysisA: 4.78e4, // 1 / s
  pyrolysisE: 9.22e4, // J / mol
  pyrolysisHeat: 2.5e5, // J / kg, endothermic
  oxidationA: 1.8e8, // 1 / s
  oxidationE: 9.22e4, // J / mol
  pyrolysisFuel: 0.9, // pyrolysate that is fuel vapour; the rest is residual (soot)
  // pyrolysisResidue 1 (audit C.3, off, CPU only): the residual share stays in the solid as char, not soot in the gas.
  pyrolysisResidue: 0,
  // harmonicK 1 (audit C.4, off, CPU only): solid-solid conduction takes the two cells' k in series.
  harmonicK: 0,
  latentHeat: 4.07e4 / 0.01802, // J / kg, water (Table 3, 40.7 kJ / mol)
  moisture: 0.1, // kg water per kg contents
  fuelHeatCapacity: 2000, // J / (kg K), wood (Table 4); a fuel's own `heatCapacity` overrides it
  // Thermally thick fuel on a coarse grid: only a surface layer of this
  // areal density over the fuel's exposed area heats and reacts; it is
  // replenished from the cool bulk as it burns.
  skinDensity: 1.0, // kg / m^2
  contentsArea: 2.0, // exposed fuel area per unit floor area of a contents cell
  itemArea: 1.0, // exposed area of the ignition item, m^2
  // Gas combustion, Eq. 10 (Table 3): methane-like fuel vapour with
  // Westbrook and Dryer's exponents.
  gasA: 8.3e5, // 1 / s with the concentration exponents below
  gasE: 1.26e5, // J / mol
  gasFuelExponent: -0.3,
  gasOxygenExponent: 1.3,
  // Flame front (section 4.7) and embers (section 4.8, supplement Table 6).
  flameSpeed: 1.0, // m / s
  flameLifetime: 0.5, // s
  flameShare: 0.75, // flame-front particles fill at most this share of the buffer, so embers always find room
  // A solid counts as burning (spawns flame-front particles) once its
  // oxidation releases this much per m^2 of exposed fuel. The Arrhenius rate
  // never stops: at 20 C it releases about 0.1 W/m^2, and without a floor every
  // contents cell spawned particles from the first step. 1 kW/m^2 is reached
  // near 110 C with the paper's kinetics and lies far below what a solid
  // releases at incipient piloted ignition, 24 kW/m^2 at 1 g/(m^2 s) (Lyon &
  // Quintiere 2007, doi:10.1016/j.combustflame.2007.07.020), so no flame is lost.
  burningFlux: 1e3, // W / m^2
  // Candidate off-by-default switch (TASK-034): gate gas-phase sim.burning[c]
  // and sim.ignitedAt[c] by burningFlux too so trace vapour puffs below the
  // threshold do not flip cold cells to burning.
  gasBurningFloor: 0,
  embers: false,
  emberRate: 20, // embers per kg of charring solid burnt
  emberPatch: 1e-3, // m^2 of surface layer an ember heats where it lands
  emberMass: [2e-5, 2e-4], // kg
  emberLifetime: 10, // s
  emberMassLoss: 0.05, // per second, fraction of the ember's mass
  emberDrag: 0.5, // grid velocity factor (Table 5: 0.03 to 0.5)
  emberEmissivity: 0.95, // Table 5
  emberHeatCapacity: 2000, // J / (kg K), wood
  maxParticles: 20000,
  seed: 1,
});

/**
 * The step over which a porous cell's gas keeps the share porousVelocity of
 * its velocity with porousRate on (plan 16.31, point 6): the solver's default
 * step, frozen, not a run's own dt.
 */
export const POROUS_REFERENCE_STEP = DEFAULTS.dt;

/**
 * Item 19's factors for a step dt (plan 16.31, point 2), indexed by n, the
 * porous cells beside a face (0, 1 or 2): e[n] = exp(-x) and phi[n] = (1 -
 * exp(-x))/x, x = n ln(1/m) dt/POROUS_REFERENCE_STEP; e[0] = phi[0] = 1.
 */
export function porousRateTable(m, dt) {
  const lambda = (Math.log(1 / m) * dt) / POROUS_REFERENCE_STEP;
  const e = [1, 1, 1], phi = [1, 1, 1];
  for (let n = 1; n <= 2; n += 1) {
    const x = n * lambda;
    if (x > 0) {
      e[n] = Math.exp(-x);
      phi[n] = -Math.expm1(-x) / x;
    }
  }
  return { e, phi };
}

/**
 * Item 19's face (plan 16.31, points 2 and 3), for the checks: a face beside
 * n porous cells, its velocity u0 at the step's start and uStar the velocity
 * the projection receives; returns e, phi and the predicted velocity
 * uTilde = e u0 + phi (uStar - u0) (uStar itself where n is 0).
 */
export function porousFace(u0, uStar, n, m, dt) {
  const { e, phi } = porousRateTable(m, dt);
  return { e: e[n], phi: phi[n], uTilde: n === 0 ? uStar : e[n] * u0 + phi[n] * (uStar - u0) };
}

/** First-order Arrhenius rate k(T) = A exp(-E / (R T)), 1 / s (Eq. 10's form). */
export function arrhenius(A, E, T) {
  return T > 0 ? A * Math.exp(-E / (R_GAS * T)) : 0;
}

/** Fraction of a first-order reactant left after dt at rate k: exp(-k dt). */
export function survives(k, dt) {
  return Math.exp(-Math.max(0, k) * dt);
}

/**
 * Exact exchange of heat between two bodies of heat capacities Ca, Cb
 * (J/K) through conductance G (W/K) over dt: the energy moved from a to b.
 * dTa/dt = G (Tb - Ta) / Ca and back, solved in closed form.
 */
export function exchange(Ta, Tb, Ca, Cb, G, dt) {
  if (!(Ca > 0) || !(Cb > 0) || !(G > 0)) return 0;
  const mu = (Ca * Cb) / (Ca + Cb);
  return (Ta - Tb) * mu * (1 - Math.exp((-G * dt) / mu));
}

/** Equation of state, Eq. 7: rho = p / (R T sum Y_k / M_k), nitrogen the rest. */
export function gasDensity(T, Y, offset = 0) {
  let inv = 0;
  let rest = 1;
  for (let s = 0; s < NS; s += 1) {
    const y = Y[offset + s];
    inv += y / MOLAR[s];
    rest -= y;
  }
  inv += Math.max(0, rest) / MOLAR_N2;
  return P_AMBIENT / (R_GAS * T * inv);
}

/** Specific heat of the mixture, J / (kg K). */
export function mixtureCp(Y, offset = 0) {
  let cp = 0;
  let rest = 1;
  for (let s = 0; s < NS; s += 1) {
    cp += Y[offset + s] * CP[s];
    rest -= Y[offset + s];
  }
  return cp + Math.max(0, rest) * CP_N2;
}

/**
 * Products of burning 1 kg of fuel of a fire class: oxygen consumed
 * (Huggett) and CO2, CO, soot and water produced, water closing the balance.
 */
export function stoichiometry(fuel) {
  // A metal's oxygen is its own (Mg: 0.658 kg per kg), not Huggett's.
  const o2 = fuel.o2 ?? fuel.heatOfCombustion / HEAT_PER_O2;
  const co2 = fuel.yields.co2;
  const co = fuel.yields.co;
  const soot = fuel.yields.soot;
  const ash = fuel.ash ?? 0; // solid oxide that stays out of the gas
  // Water closes the balance; yields that leave none to close it with would
  // create mass (FlamescapesPort: addProducts conserves mass only then).
  if (co2 + co + soot + ash > 1 + o2 + 1e-9) {
    throw new Error(`A fuel's yields (${(co2 + co + soot + ash).toFixed(3)} kg per kg) exceed the fuel and its oxygen (${(1 + o2).toFixed(3)}).`);
  }
  const h2o = 1 + o2 - co2 - co - soot - ash;
  return { o2, co2, co, soot, h2o, ash, heat: fuel.heatOfCombustion };
}

/**
 * The oxygen limit's constants (oxygenLimit; calibration plan 16.61, item
 * 4), from the defaults of FDS (github.com/firemodels/fds, master at commit
 * 7a488f4): a fuel's critical flame temperature in C and its lower oxygen
 * limit as a volume fraction.
 *   - default: Source/data.f90 line 2689 (1427 C) and line 2720 (0.135);
 *   - methane: Source/data.f90 line 2681 (1507 C) and line 2712 (0.139);
 *   - heptane (n-heptane): Source/data.f90 line 2684 (1497 C) and line 2715 (0.134).
 * A fuel names its entry as `fdsFuel`, or gives its own `flameLimit`
 * ({ criticalFlameTemperature, lowerOxygenLimit }); the burner's default
 * fuel, METHANE, is methane; any other fuel takes the default.
 */
export const FLAME_LIMITS = Object.freeze({
  default: Object.freeze({ criticalFlameTemperature: 1427, lowerOxygenLimit: 0.135 }),
  methane: Object.freeze({ criticalFlameTemperature: 1507, lowerOxygenLimit: 0.139 }),
  heptane: Object.freeze({ criticalFlameTemperature: 1497, lowerOxygenLimit: 0.134 }),
});
/** Above this gas temperature fuel and oxygen burn freely, K: 600 C, FDS's default (Source/cons.f90 line 428). */
export const FREE_BURN_TEMPERATURE = 600 + KELVIN;

/**
 * A fuel's oxygen limit: { Tc, the critical flame temperature in K; yMin, the
 * lower oxygen limit as a mass fraction }. The volume fraction X becomes
 * X M_O2 / (X M_O2 + (1 - X) M_N2), oxygen in nitrogen, as FDS converts it
 * (Source/read.f90 line 4782).
 */
export function oxygenLimitOf(fuel) {
  const own = fuel?.flameLimit || (fuel === METHANE ? FLAME_LIMITS.methane : FLAME_LIMITS[fuel?.fdsFuel]) || FLAME_LIMITS.default;
  const x = own.lowerOxygenLimit;
  return { Tc: own.criticalFlameTemperature + KELVIN, yMin: (x * MOLAR[SPECIES.O2]) / (x * MOLAR[SPECIES.O2] + (1 - x) * MOLAR_N2) };
}

/**
 * The oxygen mass fraction under which nothing burns in gas at T (K), with
 * the ambient at Ta: Y_min (T_c - T) / (T_c - T_a), and 0 at or above the
 * free-burn temperature (FDS's extinction model 1: Source/fire.f90 lines
 * 1510 to 1534; Technical Reference Guide, the combustion chapter's simple
 * extinction model). In ambient gas the limit is Y_min itself.
 */
export function oxygenLimitAt(limit, T, Ta) {
  return T < FREE_BURN_TEMPERATURE ? (limit.yMin * (limit.Tc - T)) / (limit.Tc - Ta) : 0;
}

/** The share of a fuel's carbon that step 1 turns to CO; the rest is soot. FDS's default (Source/read.f90 line 5019). */
export const FUEL_CARBON_TO_CO = 2 / 3;
/**
 * Step 2's heats: CO + 1/2 O2 -> CO2 gives 283.0 kJ per mol of CO, and
 * C + O2 -> CO2 393.5 kJ per mol of carbon (soot as graphite), from the
 * standard enthalpies of formation of CO (-110.5 kJ/mol) and CO2 (-393.5
 * kJ/mol; NIST-JANAF tables). J per kg of CO and of soot, with this
 * solver's molar masses.
 */
export const HEAT_CO = 283.0e3 / 0.028;
export const HEAT_SOOT = 393.5e3 / 0.012;
/** Step 2's oxygen and CO2 per kg of CO and of soot burnt (28 + 16 = 44, 12 + 32 = 44). */
const O2_PER_CO = 16 / 28, O2_PER_SOOT = 32 / 12, CO2_PER_CO = 44 / 28, CO2_PER_SOOT = 44 / 12;
/** The intermediate products' two parts per cell in sim.Yi, as mass fractions of the gas: the CO and the soot that step 2 will burn. */
export const NI = 2;

/**
 * A fuel's two steps (twoStepCO; calibration plan 16.61, item 5), from its
 * one-step products `st` (stoichiometry), per kg of fuel. The fuel's carbon
 * is what its final products hold. Step 1 turns FUEL_CARBON_TO_CO of it to
 * CO and the rest to soot, and all the hydrogen to water (the fuel's final
 * water), as FDS's two-reaction simple chemistry does (Source/read.f90 lines
 * 3907 to 3913), with oxygen `o2`, giving `co` and `soot` and the heat
 * `heat`. Of these, `xco` and `xsoot` are beyond the fuel's final yields:
 * step 2 burns them to CO2, which is exactly the fuel's final CO2, with the
 * rest of the oxygen, and gives HEAT_CO and HEAT_SOOT per kg. Mass, carbon
 * and oxygen close step by step, and the two steps' heats sum to the fuel's.
 */
export function twoStepOf(st) {
  const carbon = (st.co2 * 12) / 44 + (st.co * 12) / 28 + st.soot;
  const co = (FUEL_CARBON_TO_CO * carbon * 28) / 12;
  const soot = (1 - FUEL_CARBON_TO_CO) * carbon;
  const xco = co - st.co, xsoot = soot - st.soot;
  if (xco < -1e-12 || xsoot < -1e-12) throw new Error("twoStepCO: a fuel's final CO or soot yield exceeds what step 1 makes of its carbon (two thirds to CO, a third to soot).");
  const o2 = st.o2 - O2_PER_CO * xco - O2_PER_SOOT * xsoot;
  if (o2 < -1e-9) throw new Error("twoStepCO: a fuel's oxygen (its heat by Huggett's constant) is less than step 2 alone needs for its yields.");
  return { o2: Math.max(0, o2), co, soot, xco: Math.max(0, xco), xsoot: Math.max(0, xsoot), heat: st.heat - HEAT_CO * Math.max(0, xco) - HEAT_SOOT * Math.max(0, xsoot) };
}

/**
 * Build the solver state from a voxelised scene.
 *
 * scene: { grid, fraction (cells x MATERIALS), contents: {cells, masses},
 *          ignition: {cell, mass, fuel} }
 * fuels: the contents' fuel and the ignition item's (fireClasses.js shape:
 *        heatOfCombustion, yields {co2, co, soot}, embers, ignitionTemperature)
 */
export function createSolver(scene, { contentsFuel, ignitionFuel = contentsFuel, gasTables = null, ...options } = {}) {
  const P = { ...DEFAULTS, ...options };
  // A caller who names wallConvection means that fixed coefficient (0 for adiabatic walls in the verification
  // cases, 25 or 200 in the sweeps): FDS's natural convection, the default since 2026-12-06, gives way unless
  // wallConvectionFds is named too.
  if (options && options.wallConvection !== undefined && options.wallConvectionFds === undefined) P.wallConvectionFds = 0;
  // Item 8 (plan 16.43, points 18, 20 and 21): the one test of the flag here.
  if (P.gasRadiation > 0) gasRadiationNeeds(P, scene, gasTables);
  const { grid, fraction } = scene;
  const { nx, ny, nz, h } = grid;
  const N = nx * ny * nz;
  const V = h * h * h;
  const kind = new Uint8Array(N);
  const inertC = new Float64Array(N); // J / K of the inert solid in a cell
  const inertK = new Float32Array(N); // W / (m K)
  const eps = new Float32Array(N).fill(0.9);
  const solidMask = scene.solid || occupancy(grid, fraction);
  // The inert materials' properties: INERT, or a test's own (options.inert,
  // the same order) where a validation run matches its walls (2026-11-12).
  // A material may list its `layers` from its exposed face ({thickness m,
  // rho, c, k}): with wallLayers its one-cell-thick walls conduct through
  // them (wallSetup).
  const inert = P.inert || INERT;
  for (let c = 0; c < N; c += 1) {
    let C = 0, K = 0, E = 0, w = 0;
    for (let m = 0; m < inert.length; m += 1) {
      const f = fraction[c * MATERIALS + m];
      if (f <= 0) continue;
      C += f * inert[m].rho * inert[m].c * V;
      K += f * inert[m].k;
      E += f * inert[m].eps;
      w += f;
    }
    // Only a solid cell holds inert mass. Part of a wall in an open cell is
    // below the grid's resolution, and lumping its stone with the fuel's
    // surface layer would make that layer a wall's thermal mass.
    inertC[c] = solidMask[c] ? C : 0;
    inertK[c] = w > 0 ? K / w : 0;
    if (w > 0) eps[c] = E / w;
    if (solidMask[c]) kind[c] = SOLID;
  }
  // One-dimensional walls, null when off or no material lists its layers.
  const wall = P.wallLayers > 0 && inert.some((m) => m.layers?.length) ? wallSetup(grid, fraction, solidMask, inert, inertC, P) : null;
  const fuelMass = new Float32Array(N);
  const fuelKind = new Uint8Array(N); // 0 contents, 1 ignition item
  const moisture = new Float32Array(N); // kg water in the surface layer
  const area = new Float32Array(N); // exposed fuel surface, m^2
  const contents = scene.contents || { cells: [], masses: [] };
  for (let q = 0; q < contents.cells.length; q += 1) {
    const c = contents.cells[q];
    if (kind[c] === SOLID) continue;
    kind[c] = POROUS;
    fuelMass[c] += contents.masses[q];
    area[c] += P.contentsArea * h * h;
  }
  const fuels = [contentsFuel, ignitionFuel];
  const stoich = fuels.map(stoichiometry);
  // Item 13 (plan 16.11, point 9): the timber vapour's fuel, kind 2, made only when a timber face exists.
  if (wall?.timber) {
    fuels.push(wall.timber.fuel);
    stoich.push(stoichiometry(wall.timber.fuel));
  }
  // A design-fire first item is the scene's burner, not fuel in the grid.
  if (scene.ignition && !scene.ignition.designFire) {
    const { cell, mass } = scene.ignition;
    if (kind[cell] !== SOLID) {
      kind[cell] = POROUS;
      fuelMass[cell] += mass;
      fuelKind[cell] = 1;
      area[cell] += scene.ignition.area ?? P.itemArea;
    }
  }
  // The surface layer starts with its share of the fuel's water (none for a
  // liquid, metal or pack first item: fireClasses.js waterResponse).
  const ownWater = fuels.map((f) => (f?.water?.dry ? 0 : P.moisture));
  for (let c = 0; c < N; c += 1) if (fuelMass[c] > 0) moisture[c] = Math.min(fuelMass[c], P.skinDensity * area[c]) * ownWater[fuelKind[c]];

  const T = new Float32Array(N).fill(P.ambient);
  const Ts = new Float32Array(N).fill(P.ambient);
  const Y = new Float32Array(N * NS);
  for (let c = 0; c < N; c += 1) Y[c * NS + SPECIES.O2] = Y_O2_AIR;
  const rho = new Float32Array(N);
  const rho0 = gasDensity(P.ambient, Y, 0);
  rho.fill(rho0);

  const fans = scene.fans?.length ? createFans(scene.fans, kind, grid) : null;
  const sim = {
    P,
    grid,
    N,
    V,
    kind,
    inertC,
    inertK,
    eps,
    wall,
    fuelMass,
    fuelKind,
    moisture,
    area,
    initialFuel: fuelMass.reduce((a, b) => a + b, 0),
    fuels,
    stoich,
    T,
    Ts,
    Y,
    rho,
    rho0,
    u: new Float32Array((nx + 1) * ny * nz),
    v: new Float32Array(nx * (ny + 1) * nz),
    w: new Float32Array(nx * ny * (nz + 1)),
    p: new Float32Array(N),
    // Soot each open cell has lost to the solid surfaces beside it (kg, deposition), when deposition is on.
    sootDeposit: P.sootDeposition > 0 ? new Float32Array(N) : null,
    // Item 16 (plan 16.19 point 8): each cell's ln of the volume ratio its sources' moles asked this step (changeGas),
    // which expansionEnd puts into the expansion; only with sourceExpansion and expansion, null otherwise.
    sourceExpand: P.sourceExpansion > 0 && P.expansion > 0 ? new Float64Array(N) : null,
    flame: new Float32Array(N), // hottest flame-front or ember temperature in a cell this step
    burning: new Uint8Array(N), // combustion took place in the cell this step
    ignitedAt: new Float32Array(N).fill(Infinity),
    // Particles: struct of arrays, kind 0 flame front, 1 ember.
    parts: {
      n: 0,
      kind: new Uint8Array(P.maxParticles),
      x: new Float32Array(P.maxParticles * 3),
      vel: new Float32Array(P.maxParticles * 3),
      T: new Float32Array(P.maxParticles),
      m: new Float32Array(P.maxParticles),
      age: new Float32Array(P.maxParticles),
      life: new Float32Array(P.maxParticles),
    },
    random: rng(P.seed),
    time: 0,
    // Steps taken: the GPU's hash streams number steps alike (flamescapesGpu.js stepBase).
    steps: 0,
    kindVersion: 0,
    pilot: scene.pilot || null,
    // A prescribed heat release (createBurner); null in every app run.
    burner: scene.burner ? createBurner(scene.burner, kind, grid) : null,
    ducts: scene.ducts?.cells?.length ? scene.ducts : null,
    // Smoke-exhaust / mechanical supply fans on solid faces (TASK-037 Step 2); null when off.
    fans,
    ...(fans ? { detectedAt: Infinity } : {}),
    // The gas radiation tables with their levels (gasRadiation.js gasTablesFrom); null with gasRadiation 0.
    gasModel: P.gasRadiation > 0 ? gasTables : null,
    // Open sprinklers (suppression.js createSuppression), set by the run;
    // declared here so every solver has one shape for the engine.
    suppression: null,
    // Rooms flooded with clean agent or blanketed with foam
    // (suppressionSystems.js systemsSetup), set by the run; null when off.
    systems: null,
    // Soot's budget (kg): released by burning and pyrolysis, deposited on surfaces, carried out of the domain by its shell.
    // With surfaceRayStart: what the radiation stage's rays carried beyond the grid (J), and the surface rays and the cells they crossed.
    // With surfaceEmitFloor as well (radiation): what surfaces below their floor would have emitted, what the cap held back, and the
    // stage's float32 round-off (J) in the emitting cells' own temperatures and in its deposits.
    // With burnerFlameRays (flameRays): what the burner's rays carried beyond the grid (J), and its rays and the cells they crossed.
    // With flameRadiantOnce (J): what the flame's cells would have emitted by Eq. 17 (radiation), what their soot would have taken
    // of the burner's rays (burnerMarch), and what the burner's rays carried beyond the grid.
    // With sourceExpansion and expansion (plan 16.19 point 7): the moles the sources' changes added (mol), and the volume
    // their moles asked the flow to carry out of open regions (m^3); and (plan 16.24 point 14) the volume of those moles
    // that the logarithm leaves to the density reset, sourceShortfall (m^3).
    // With burnoutHeat (chemistry, plan 16.33): the heat the calls that burnt cells out gave their gas (J), and the cells that turned gas.
    // With timber faces (item 13, plan 16.11 point 12): the timber pyrolysed and sent out of the grid (kg), its endotherm and its
    // vapour's heat released in the gas (J), and the faces past onset.
    stats: { hrr: 0, burnt: 0, embersSpawned: 0, spotIgnitions: 0, maxT: P.ambient, released: 0, radiated: 0, pilotHeat: 0, shellHeat: 0, massFloor: 0, courantClamped: 0, sootReleased: 0, sootDeposited: 0, sootLeft: 0, leakMass: 0, leakEnthalpy: 0, leakHeat: 0, leaksIgnored: Array.isArray(P.leakage) ? P.leakage.filter((e) => !e.ventXb && !(e.toZone === undefined || e.toZone === 0 || e.toZone === "AMBIENT")).length : 0, ...(P.surfaceRayStart > 0 ? { radiatedOut: 0, surfaceRays: 0, surfaceCrossings: 0 } : {}), ...(P.surfaceRayStart > 0 && P.surfaceEmitFloor > 0 ? { surfaceFloor: 0, surfaceCapped: 0, radRoundoff: { own: 0, deposits: 0 } } : {}), ...(P.burnerFlameRays > 0 ? { burnerRadiatedOut: 0, burnerRays: 0, burnerCrossings: 0 } : {}), ...(P.flameRadiantOnce > 0 ? { flameSilenced: 0, flameCleared: 0, burnerRadiatedOut: 0 } : {}), ...(P.sourceExpansion > 0 && P.expansion > 0 ? { sourceMoles: 0, sourceVolume: 0, sourceShortfall: 0 } : {}), ...(P.burnoutHeat > 0 ? { burnoutHeat: 0, burnouts: 0 } : {}), ...(wall?.timber ? { timberPyrolysed: 0, timberOut: 0, timberEndotherm: 0, timberReleased: 0, timberFaces: 0 } : {}), ...(P.gasRadiation > 0 ? gasRadiationStats() : {}), ...(fans ? { fanMassOut: 0, fanHeatOut: 0, fanSootOut: 0, fanVolumeOut: 0, fanSpeciesOut: new Float64Array(NS), fanBlocked: 0 } : {}) },
  };
  // Burner vapour: the burner's fuel as a kind of its own, for the vapour its cells cannot burn (burnerStep).
  if ((P.burnerVapour > 0 || P.les > 0) && sim.burner) {
    sim.burner.vapourKind = fuels.length;
    fuels.push(scene.burner.fuel || METHANE);
    stoich.push(sim.burner.stoich);
    sim.burner.vapour = 0;
  }
  if (P.vapourRadiant > 0 && sim.burner) sim.burner.vapourLateRadiant = 0;
  // Item 4 (plan 16.61): each fuel's oxygen limit, and the burner's; null with oxygenLimit 0 (the one test of the flag here).
  sim.limits = P.oxygenLimit > 0 ? fuels.map(oxygenLimitOf) : null;
  // LES: each fuel's critical flame temperature for the extinction check (null when off).
  sim.lesLimits = P.les > 0 ? fuels.map(oxygenLimitOf) : null;
  if (sim.limits && sim.burner) sim.burner.limit = oxygenLimitOf(scene.burner.fuel || METHANE);
  // Item 5 (plan 16.61): each fuel's two steps, the burner's, and the intermediate products' field (NI parts a
  // cell); null with twoStepCO 0 (the one test of the flag here).
  sim.two = P.twoStepCO > 0 ? stoich.map(twoStepOf) : null;
  sim.Yi = sim.two ? new Float32Array(N * NI) : null;
  if (sim.burner) {
    // Late radiant energy queued from chemistry (twoStepCO or les) for the next burnerStep rays.
    sim.burner.lateRadiant = 0;
    sim.burner.lateRadiated = 0;
  }
  if (sim.two && sim.burner) {
    sim.burner.two = twoStepOf(sim.burner.stoich);
    // The heat its fuel gave off this step (J), and the radiant part of step 2's heat away from its cells, which its rays carry next step.
    sim.burner.stepHeat = 0;
  }
  if (sim.two) Object.assign(sim.stats, { stepTwoHeat: 0, sootOxidised: 0 });
  return sim;
}

/**
 * What gasRadiation 1 needs to start (calibration plan 16.43, points 18, 20
 * and 21): surfaceRayStart, with a burner that has a radiant
 * fraction flameRadiantOnce, and the tables. Throws, saying which is missing.
 */
function gasRadiationNeeds(P, scene, gasTables) {
  if (!(P.surfaceRayStart > 0)) throw new Error("gasRadiation acts only with surfaceRayStart 1: the surfaces' rays come before the gas's (calibration plan 16.43, point 21).");
  if (scene.burner && (scene.burner.radiantFraction ?? 0.2) > 0 && !(P.flameRadiantOnce > 0)) throw new Error("gasRadiation with a burner that has a radiant fraction needs flameRadiantOnce 1, so that the flame radiates it once (calibration plan 16.43, point 18).");
  if (!(gasTables && gasTables.co2 && gasTables.h2o && gasTables.levels && gasTables.bandLevels)) throw new Error("gasRadiation needs the gas radiation tables (public/gas-radiation/gas-radiation-tables.f32; calibration plan 16.43, point 20): read the file with gasRadiation.js gasTablesFrom and pass the result to createSolver as gasTables.");
}

/**
 * The tallies of gasRadiation 1 (calibration plan 16.43, point 19), in J but
 * the counts: what gas cells between ambient and ambient + gasEmitRise would
 * have emitted, as 4 (kappa_j + kappa_s) sigma B_j V dt over the bands
 * (radFloor); what the cap held back from gas cells (radCapped); bands whose
 * source the tables' interpolation made negative, in the same form
 * (radNegative); the part of a black ray that fell to bands of negative
 * share (radShareNegative); the gas cells' rays, the cells they crossed and
 * the gas cells that cast them (gasRays, gasCrossings, gasEmitters). With
 * them the surfaces' tallies of item 11, whatever surfaceEmitFloor is
 * (surfaceFloor, surfaceCapped), item 14's (flameSilenced, burnerRadiatedOut)
 * and the float32 round-off of the writes: the emitting surfaces' own, the
 * radiation stage's deposits and the burner's deposits (radRoundoff).
 */
function gasRadiationStats() {
  return { radFloor: 0, radCapped: 0, radNegative: 0, radShareNegative: 0, gasRays: 0, gasCrossings: 0, gasEmitters: 0, surfaceFloor: 0, surfaceCapped: 0, flameSilenced: 0, burnerRadiatedOut: 0, radRoundoff: { own: 0, deposits: 0, burner: 0 } };
}

// ---------------------------------------------------------------- indexing

const at = (g, i, j, k) => i + g.nx * (j + g.ny * k);
const uAt = (g, i, j, k) => i + (g.nx + 1) * (j + g.ny * k);
const vAt = (g, i, j, k) => i + g.nx * (j + (g.ny + 1) * k);
const wAt = (g, i, j, k) => i + g.nx * (j + g.ny * k);

/** Trilinear sample of a cell-centred gas field that gives solid cells no weight (their values are not gas). */
function sampleGas(sim, F, x, y, z) {
  const g = sim.grid;
  x = Math.min(Math.max(x - 0.5, 0), g.nx - 1.001);
  y = Math.min(Math.max(y - 0.5, 0), g.ny - 1.001);
  z = Math.min(Math.max(z - 0.5, 0), g.nz - 1.001);
  const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z);
  const fx = x - i, fy = y - j, fz = z - k;
  let sum = 0, total = 0;
  for (let q = 0; q < 8; q += 1) {
    const a = q & 1, b = (q >> 1) & 1, d = (q >> 2) & 1;
    const ii = Math.min(i + a, g.nx - 1), jj = Math.min(j + b, g.ny - 1), kk = Math.min(k + d, g.nz - 1);
    const c = ii + g.nx * (jj + g.ny * kk);
    if (sim.kind[c] === SOLID) continue;
    const w = (a ? fx : 1 - fx) * (b ? fy : 1 - fy) * (d ? fz : 1 - fz);
    sum += w * F[c];
    total += w;
  }
  return total > 1e-9 ? sum / total : sim.P.ambient;
}

/** Trilinear sample of a face field with dims (dx, dy, dz) and the face's offset from cell centres. */
function sampleFace(F, dx, dy, dz, x, y, z) {
  x = Math.min(Math.max(x, 0), dx - 1.001);
  y = Math.min(Math.max(y, 0), dy - 1.001);
  z = Math.min(Math.max(z, 0), dz - 1.001);
  const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z);
  const fx = x - i, fy = y - j, fz = z - k;
  const b = i + dx * (j + dy * k);
  const sj = dx, sk = dx * dy;
  const c00 = F[b] * (1 - fx) + F[b + 1] * fx;
  const c10 = F[b + sj] * (1 - fx) + F[b + sj + 1] * fx;
  const c01 = F[b + sk] * (1 - fx) + F[b + sk + 1] * fx;
  const c11 = F[b + sk + sj] * (1 - fx) + F[b + sk + sj + 1] * fx;
  return (c00 * (1 - fy) + c10 * fy) * (1 - fz) + (c01 * (1 - fy) + c11 * fy) * fz;
}

/**
 * Gas velocity (m/s) at grid coordinates (cell units, origin at the domain
 * corner), from `field` = {u, v, w} (the solver's own by default).
 */
export function velocityAt(sim, x, y, z, out = [0, 0, 0], field = sim) {
  const g = sim.grid;
  out[0] = sampleFace(field.u, g.nx + 1, g.ny, g.nz, x, y - 0.5, z - 0.5);
  out[1] = sampleFace(field.v, g.nx, g.ny + 1, g.nz, x - 0.5, y, z - 0.5);
  out[2] = sampleFace(field.w, g.nx, g.ny, g.nz + 1, x - 0.5, y - 0.5, z);
  return out;
}

// ------------------------------------------------------------- particles

/** The GPU's PCG hash (kernels.js pcg), on 32-bit unsigned integers. */
export function pcgHash(v) {
  const s = (Math.imul(v >>> 0, 747796405) + 2891336453) >>> 0;
  const w = Math.imul((s >>> ((s >>> 28) + 4)) ^ s, 277803737) >>> 0;
  return ((w >>> 22) ^ w) >>> 0;
}

/** Cell c's random stream in a step (kernels.js seedOf): its state before the first draw. */
export function cellStream(c, step, salt, seed) {
  return pcgHash((c ^ pcgHash((Math.imul(step, 8) + salt + pcgHash(seed >>> 0)) >>> 0)) >>> 0);
}

/**
 * The GPU's first draw from cell c's stream in a step (kernels.js seedOf then
 * rnd), in [0, 1): the same number on both paths for the same cell, step,
 * salt and seed.
 */
export function hashUnit(c, step, salt, seed) {
  return (pcgHash(cellStream(c, step, salt, seed)) >>> 8) / 16777216;
}

/**
 * Bijective 32-bit rank of cell c on a step for deterministic flame-cap
 * thinning (kernels.js flameRank, TASK-104): pure unsigned 32-bit integer
 * arithmetic matching WGSL bit-for-bit, strictly 1-to-1 on cell indices so
 * no two burning cells ever tie.
 */
export function flameRank(c, step, seed) {
  const salt = pcgHash((Math.imul(step >>> 0, 8) + 5 + pcgHash(seed >>> 0)) >>> 0);
  let x = ((c >>> 0) ^ salt) >>> 0;
  x = Math.imul(x, 0x45d9f3b) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  x = Math.imul(x, 0x45d9f3b) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  return x >>> 0;
}

function spawn(sim, kind, x, y, z, vx, vy, vz, T, m, life) {
  const pr = sim.parts;
  if (pr.n >= sim.P.maxParticles) return false;
  if (kind === 0 && pr.n >= sim.P.flameShare * sim.P.maxParticles) return false;
  const q = pr.n;
  pr.kind[q] = kind;
  pr.x[q * 3] = x;
  pr.x[q * 3 + 1] = y;
  pr.x[q * 3 + 2] = z;
  pr.vel[q * 3] = vx;
  pr.vel[q * 3 + 1] = vy;
  pr.vel[q * 3 + 2] = vz;
  pr.T[q] = T;
  pr.m[q] = m;
  pr.age[q] = 0;
  pr.life[q] = life;
  pr.n += 1;
  return true;
}

function removeParticle(pr, q) {
  const last = pr.n - 1;
  if (q !== last) {
    pr.kind[q] = pr.kind[last];
    for (let d = 0; d < 3; d += 1) {
      pr.x[q * 3 + d] = pr.x[last * 3 + d];
      pr.vel[q * 3 + d] = pr.vel[last * 3 + d];
    }
    pr.T[q] = pr.T[last];
    pr.m[q] = pr.m[last];
    pr.age[q] = pr.age[last];
    pr.life[q] = pr.life[last];
  }
  pr.n = last;
}

const DIRS = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
];

/**
 * The solid temperature a particle spawned from cell c takes. With burnoutHeat
 * (plan 16.33, point 6), T_s only where the cell is not gas and its solid holds
 * heat, else the ambient temperature every gas cell holds (float32, as
 * createSolver fills T_s): a solid of no capacity has no temperature to give.
 * Without it, T_s, as before.
 */
function spawnSolidT(sim, c) {
  if (!(sim.P.burnoutHeat > 0)) return sim.Ts[c];
  return sim.kind[c] !== GAS && solidCapacity(sim, c) > 0 ? sim.Ts[c] : Math.fround(sim.P.ambient);
}

/** Algorithm 1 lines 8 to 14: spawn and move embers and flame-front particles. */
export function particleStep(sim, dt) {
  const { P, grid: g, parts: pr } = sim;
  const h = g.h;
  const vel = [0, 0, 0];
  // Flame front (section 4.7): six particles from every cell that burned,
  // one per axis direction; a flame particle keeps its direction in `m`.
  // When they would overfill the flame particles' share of the buffer, each
  // burning cell spawns with the same chance, by a hash of the cell and the
  // step that the GPU draws alike (kernels.js spawnFlame). Refused in cell
  // order instead (before 2026-11-09), the cells numbered last never spawned
  // during a flare, and the CPU's fire fell back where the GPU's, refused by
  // whichever thread came last, burned on (tools/flamescapes-gpu-check.mjs
  // --phase spread).
  let burningCells = 0;
  for (let c = 0; c < sim.N; c += 1) if (sim.burning[c]) burningCells += 1;
  const room = Math.max(0, Math.min(P.maxParticles, Math.ceil(P.flameShare * P.maxParticles)) - pr.n);
  if (P.flameCapDeterministic > 0) {
    const kAllow = Math.floor(room / 6);
    if (kAllow > 0 && burningCells > 0) {
      let cutoff = 0xffffffff;
      const thin = burningCells > kAllow;
      if (thin) {
        const ranks = new Uint32Array(burningCells);
        let m = 0;
        for (let c = 0; c < sim.N; c += 1) if (sim.burning[c]) ranks[m++] = flameRank(c, sim.steps, P.seed);
        ranks.sort();
        cutoff = ranks[kAllow];
      }
      for (let c = 0; c < sim.N; c += 1) {
        if (!sim.burning[c]) continue;
        if (thin && flameRank(c, sim.steps, P.seed) >= cutoff) continue;
        const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
        const temp = Math.max(sim.T[c], spawnSolidT(sim, c));
        for (let d = 0; d < 6; d += 1) {
          const [a, b, e] = DIRS[d];
          spawn(sim, 0, i + 0.5, j + 0.5, k + 0.5, a * P.flameSpeed, b * P.flameSpeed, e * P.flameSpeed, temp, d, P.flameLifetime);
        }
      }
    }
  } else {
    const share = 6 * burningCells > room ? room / (6 * burningCells) : 1;
    for (let c = 0; c < sim.N; c += 1) {
      if (!sim.burning[c]) continue;
      if (share < 1 && hashUnit(c, sim.steps, 5, P.seed) >= share) continue;
      const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
      const temp = Math.max(sim.T[c], spawnSolidT(sim, c));
      for (let d = 0; d < 6; d += 1) {
        const [a, b, e] = DIRS[d];
        spawn(sim, 0, i + 0.5, j + 0.5, k + 0.5, a * P.flameSpeed, b * P.flameSpeed, e * P.flameSpeed, temp, d, P.flameLifetime);
      }
    }
  }
  // Embers (section 4.8): from solids burning a fuel that makes them.
  if (P.embers) {
    for (let c = 0; c < sim.N; c += 1) {
      const loss = sim.solidLoss?.[c] || 0;
      if (!(loss > 0) || !sim.fuels[sim.fuelKind[c]].embers) continue;
      // Expected count this step; the remainder is drawn.
      const expected = P.emberRate * loss;
      let count = Math.floor(expected);
      if (sim.random() < expected - count) count += 1;
      if (!count) continue;
      const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
      for (let e = 0; e < count; e += 1) {
        const x = i + sim.random(), y = j + 1 + sim.random() * 0.5, z = k + sim.random();
        velocityAt(sim, x, y, z, vel);
        const m = P.emberMass[0] + (P.emberMass[1] - P.emberMass[0]) * sim.random();
        if (spawn(sim, 1, x, y, z, vel[0], vel[1], vel[2], Math.max(spawnSolidT(sim, c), 900), m, P.emberLifetime)) sim.stats.embersSpawned += 1;
      }
    }
  }
  // Move (lines 10 to 14). Embers relax toward the drag-scaled gas velocity
  // and cool by radiation and convection while they burn down.
  const relax = 1 - Math.exp(-dt / 0.5);
  for (let q = pr.n - 1; q >= 0; q -= 1) {
    const x = pr.x[q * 3], y = pr.x[q * 3 + 1], z = pr.x[q * 3 + 2];
    velocityAt(sim, x, y, z, vel);
    if (pr.kind[q] === 1) {
      for (let d = 0; d < 3; d += 1) pr.vel[q * 3 + d] += (P.emberDrag * vel[d] - pr.vel[q * 3 + d]) * relax;
      pr.vel[q * 3 + 1] -= 0.5 * dt; // settling of a heavy particle the drag only partly carries
      const m = pr.m[q];
      const r = Math.cbrt((3 * m) / (4 * Math.PI * 300));
      const A = 4 * Math.PI * r * r;
      const Tg = sampleGas(sim, sim.T, x, y, z);
      const loss = (P.emberEmissivity * SIGMA * (pr.T[q] ** 4 - P.ambient ** 4) + P.convection * (pr.T[q] - Tg)) * A * dt;
      pr.T[q] = Math.max(Tg, pr.T[q] - loss / (m * P.emberHeatCapacity));
      pr.m[q] = m * Math.exp(-P.emberMassLoss * dt);
    } else {
      // Flame-front particles: the fuel's flame speed along their own
      // direction, plus the gas velocity (section 4.7).
      const dirn = DIRS[pr.m[q]];
      for (let d = 0; d < 3; d += 1) pr.vel[q * 3 + d] = dirn[d] * P.flameSpeed + vel[d];
    }
    // The move, in pieces of at most half a cell, stopping in the first solid
    // it enters: moved whole, a particle faster than a cell a step jumped
    // walls a cell thick and lit the contents of a sealed room (2026-11-12).
    const dx = (pr.vel[q * 3] * dt) / h, dy = (pr.vel[q * 3 + 1] * dt) / h, dz = (pr.vel[q * 3 + 2] * dt) / h;
    // At most 64 pieces (the GPU's cap), so a non-finite speed cannot hang the step.
    const pieces = Math.min(64, Math.max(1, Math.ceil(2 * Math.max(Math.abs(dx), Math.abs(dy), Math.abs(dz)))) || 1);
    let nxp = pr.x[q * 3], nyp = pr.x[q * 3 + 1], nzp = pr.x[q * 3 + 2];
    let out = false, cell = -1;
    for (let piece = 0; piece < pieces; piece += 1) {
      nxp += dx / pieces;
      nyp += dy / pieces;
      nzp += dz / pieces;
      out = nxp < 0 || nyp < 0 || nzp < 0 || nxp >= g.nx || nyp >= g.ny || nzp >= g.nz;
      if (out) break;
      cell = at(g, Math.floor(nxp), Math.floor(nyp), Math.floor(nzp));
      if (sim.kind[cell] === SOLID) break;
    }
    pr.x[q * 3] = nxp;
    pr.x[q * 3 + 1] = nyp;
    pr.x[q * 3 + 2] = nzp;
    pr.age[q] += dt;
    if (out || pr.age[q] > pr.life[q]) {
      removeParticle(pr, q);
      continue;
    }
    // Boundary handling: flame-front particles stop at solids; embers
    // deposit there (particleToGrid) and are removed.
    if (sim.kind[cell] === SOLID && pr.kind[q] === 0) removeParticle(pr, q);
  }
}

/** Supplement Algorithm 2: embers heat the solids they reach; flame-front temperatures for ignition. */
function particleToGrid(sim) {
  const { P, grid: g, parts: pr } = sim;
  sim.flame.fill(0);
  for (let q = pr.n - 1; q >= 0; q -= 1) {
    const cell = at(g, Math.floor(pr.x[q * 3]), Math.floor(pr.x[q * 3 + 1]), Math.floor(pr.x[q * 3 + 2]));
    if (pr.T[q] > sim.flame[cell]) sim.flame[cell] = pr.T[q];
    if (pr.kind[q] !== 1) continue;
    const k = sim.kind[cell];
    if (k === GAS) continue;
    // Excess thermal energy m c (T_e - T_s), and the ember's own fuel burnt
    // in place (section 4.8: "a small pyrolysis and combustion").
    const C = solidCapacity(sim, cell);
    if (C > 0) {
      const excess = pr.m[q] * P.emberHeatCapacity * Math.max(0, pr.T[q] - sim.Ts[cell]);
      const own = pr.m[q] * sim.stoich[0].heat;
      sim.Ts[cell] += (excess + own) / C;
      sim.stats.released += own;
      // Sub-grid spot ignition. The paper's centimetre voxel is about the
      // size of the ember's contact patch; a coarse cell's surface layer is
      // a hundred times larger and would dilute the ember's heat. So the
      // ember is taken to heat a patch of `emberPatch` m^2 of the surface
      // layer with its excess thermal energy m c (T_e - T_s) (supplement
      // Algorithm 2, line 5): if that brings the patch to the fuel's ignition
      // temperature, the cell's surface ignites there (it is set to the
      // ignition temperature) and the solver burns it from then on. The
      // ember's own burning heats the whole layer over time (above), not the
      // patch at once; counting it in the patch lit any fuel an ember
      // touched (291 spot fires in a 30 m2 room), whereas firebrands mostly
      // ignite fuel that is already hot (manzello2020).
      const ign = ignitionK(sim, cell);
      if (sim.fuelMass[cell] > 0 && sim.Ts[cell] < ign) {
        const patch = P.skinDensity * P.emberPatch * fuelCp(sim, cell);
        if (sim.Ts[cell] + excess / patch >= ign) {
          sim.stats.pilotHeat += (ign - sim.Ts[cell]) * C;
          sim.Ts[cell] = ign;
          sim.stats.spotIgnitions += 1;
        }
      }
    }
    removeParticle(pr, q);
  }
}

/**
 * The most a liquid pool of exposed area `area` gives off in `dt`:
 * m''_inf (1 - exp(-k beta D)) A dt, D the diameter of a round pool of that
 * area (Babrauskas 1983, via the SFPE Handbook table in NUREG-1805 Suppl. 1).
 * Without k beta the rate does not depend on the diameter; without m''_inf
 * there is no cap.
 */
export function poolCap(liquid, area, dt) {
  if (!(liquid?.mInf > 0)) return Infinity;
  const D = Math.sqrt((4 * area) / Math.PI);
  const size = liquid.kBeta > 0 ? 1 - Math.exp(-liquid.kBeta * D) : 1;
  return liquid.mInf * size * area * dt;
}

function ignitionK(sim, c) {
  return sim.fuels[sim.fuelKind[c]].ignitionTemperature + KELVIN;
}

/**
 * Specific heat of a cell's fuel, J/(kg K): the fuel's own (a metal's is
 * about half wood's), else wood's. With magnesium at wood's value, burning it
 * could lower the solid's heat capacity even with its ash kept
 * (FlamescapesPort.chemistry_ash_capacity_counterexample).
 */
function fuelCp(sim, c) {
  return sim.fuels[sim.fuelKind[c]].heatCapacity ?? sim.P.fuelHeatCapacity;
}

/** Fuel in a cell's reacting surface layer (kg). */
export function skinMass(sim, c) {
  return Math.min(sim.fuelMass[c], sim.P.skinDensity * sim.area[c]);
}

/** Heat capacity of a cell's solid: inert part, the fuel's surface layer and its water (J / K). */
function solidCapacity(sim, c) {
  return sim.inertC[c] + skinMass(sim, c) * fuelCp(sim, c) + sim.moisture[c] * 4186;
}

// -------------------------------------------------------------- radiation

/**
 * The floor above which a lumped solid or a one-dimensional wall emits
 * (calibration plan 13.26, point 1, the coordinator's decision 6): with
 * surfaceEmitFloor and surfaceRayStart on, theta = min(emitAbove, ambient +
 * surfaceEmitRise) where emitAbove is below 1e4 K, else emitAbove, rounded to
 * float32 so that both paths compare a float32 temperature with one number;
 * otherwise emitAbove, as before. It never raises the floor.
 */
export function surfaceFloorOf(P) {
  if (!(P.surfaceEmitFloor > 0 && P.surfaceRayStart > 0)) return P.emitAbove;
  return Math.fround(P.emitAbove < 1e4 ? Math.min(P.emitAbove, P.ambient + P.surfaceEmitRise) : P.emitAbove);
}

/**
 * With item 11 on and surfaceWarmRays set, the rays (1 to `rays`) of a
 * surface whose emitting faces are all at or below emitAbove (plan 13.26, the
 * coordinator's decision 9); null otherwise, when every surface casts `rays`.
 */
export function warmRaysOf(P) {
  if (!(P.surfaceEmitFloor > 0 && P.surfaceRayStart > 0) || P.surfaceWarmRays == null) return null;
  return Math.min(P.rays | 0, Math.max(1, Math.floor(P.surfaceWarmRays)));
}

/** What lumped solid cell c, between ambient and its floor, would emit in a step over its open faces (item 11's stats.surfaceFloor). */
function lumpedFloor(sim, c, dt) {
  const { P, grid: g } = sim;
  const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
  let open = 0;
  for (const [a, b, d] of DIRS) {
    const ii = i + a, jj = j + b, kk = k + d;
    if (ii < 0 || jj < 0 || kk < 0 || ii >= g.nx || jj >= g.ny || kk >= g.nz || sim.kind[at(g, ii, jj, kk)] === GAS) open += 1;
  }
  if (!open) return 0;
  const e = sim.eps[c] * SIGMA * (sim.Ts[c] ** 4 - P.ambient ** 4) * (g.h * g.h * open) * dt;
  return Math.max(0, Math.min(e, 0.5 * solidCapacity(sim, c) * (sim.Ts[c] - P.ambient)));
}

/**
 * Supplement Algorithm 1 with Eqs. 16 and 17: hot solid surfaces and sooty
 * gas emit; each emitting cell casts `rays` rays carrying equal shares, which
 * lose the fraction 1 - exp(-kappa Y_soot l) in every gas cell they cross and
 * leave the rest in the first solid or porous cell they meet.
 *
 * Every cell emits from its temperature at the start of the stage; what the
 * rays leave is added once all have emitted, as on the GPU. Added as each ray
 * went (before 2026-11-09), a cell later in the loop re-emitted heat it had
 * taken in the same step, so the result hung on the cells' numbering: on the
 * CPU a 200 kW burner's room cooled after the contents flared and its fire
 * fell back, where the GPU's went on at 1 to 2 MW (tools/flamescapes-gpu-check.mjs
 * --phase spread). The rays' directions come from each cell's own stream of
 * the step (cellStream), as the GPU draws them, so both paths cast the same
 * rays and differ only by float32 round-off.
 *
 * With surfaceRayStart (calibration plan 13.25, item 10), each ray of a lumped
 * solid or a one-dimensional wall starts at a uniform point on the face it
 * drew, two more draws from the cell's own stream of salt 3, so its direction
 * and face are those it has with the switch off; it enters the march in the
 * gas cell beyond the face (named by index), and runs until it meets a surface
 * or leaves the grid. A face on the grid's side sends its ray out at once.
 * What the stage's rays carry beyond the grid is then counted
 * (stats.radiatedOut), with the surface rays and the cells they cross.
 *
 * With surfaceEmitFloor as well (calibration plan 13.26, item 11), a lumped
 * solid and a one-dimensional wall emit above theta (surfaceFloorOf), not
 * emitAbove; porous cells and the gas keep emitAbove. The stage then counts,
 * in J: what lumped solids and walls' faces between ambient and theta would
 * have emitted, cast nothing (stats.surfaceFloor); what the cap held back
 * from surfaces (surfaceCapped); and by how much its float32 writes differ
 * from the float64 changes it meant, (stored - meant) x capacity, in the
 * emitting cells' own temperatures and in its deposits (radRoundoff.own,
 * .deposits; for a wall, its nodes' and, since the walls stage spreads its
 * mean less `last`, the J by which their changes round apart). With
 * surfaceWarmRays, a surface whose emitting faces are all at or below
 * emitAbove casts that many rays, each carrying its emission over that number.
 *
 * With flameRadiantOnce (calibration plan 16.14, item 14), a gas cell in
 * which the burner burnt its fuel this step (flameOfStep) casts no rays and
 * keeps its temperature: the burner has cast its radiant fraction already.
 * What the cell would have emitted, with its cap, is added to
 * stats.flameSilenced, not to stats.radiated. Rays from other cells are
 * absorbed in it as before.
 */
function radiation(sim, dt) {
  // Item 8 (plan 16.43): with gasRadiation the stage is radiationBands; the one flag a call.
  if (sim.P.gasRadiation > 0) return radiationBands(sim, dt);
  const { P, grid: g } = sim;
  const h = g.h;
  const A = h * h;
  const Ta4 = P.ambient ** 4;
  const dir = [0, 0, 0];
  // Item 14 (plan 16.14): the step's flame, null when off (the one flag a stage).
  const flame = P.flameRadiantOnce > 0 ? flameOfStep(sim) : null;
  let silenced = 0;
  // One-dimensional walls emit from, and take rays on, the face concerned
  // (wallEmit, march): their ends' deposits wait in lo and hi with the rest.
  const W = sim.wall;
  const fromFaces = P.surfaceRayStart > 0;
  // Item 11 (plan 13.26): the surfaces' floor (emitAbove when off), and with it on the stage's tallies and warm surfaces' rays.
  const theta = surfaceFloorOf(P);
  const gasFloor = P.gasEmitFloor > 0 && P.emitAbove < 1e4 ? Math.fround(Math.min(P.emitAbove, P.ambient + P.surfaceEmitRise)) : P.emitAbove;
  const tally = fromFaces && P.surfaceEmitFloor > 0 ? { floor: 0, capped: 0, own: 0, deposits: 0, hot: false } : null;
  const warmRays = (tally && warmRaysOf(P)) ?? P.rays;
  const dep = {
    T: workArray(sim, "radGas", sim.N, Float64Array).fill(0),
    Ts: workArray(sim, "radSolid", sim.N, Float64Array).fill(0),
    lo: W ? workArray(sim, "radWallLo", W.cells.length, Float64Array).fill(0) : null,
    hi: W ? workArray(sim, "radWallHi", W.cells.length, Float64Array).fill(0) : null,
    // With surfaceRayStart, what the rays carry beyond the grid (J).
    out: fromFaces ? workArray(sim, "radOut", 1, Float64Array).fill(0) : null,
  };
  const faceE = [0, 0, 0, 0, 0, 0];
  let stream = 0;
  const draw = () => {
    stream = pcgHash(stream);
    return (stream >>> 8) / 16777216;
  };
  // A surface ray's start: the cell's stream of salt 3, and where the march begins.
  let faceStream = 0;
  const drawOnFace = () => {
    faceStream = pcgHash(faceStream);
    return (faceStream >>> 8) / 16777216;
  };
  const start = { cell: [0, 0, 0], frac: [0, 0, 0], reach: g.nx + g.ny + g.nz };
  for (let c = 0; c < sim.N; c += 1) {
    const kc = sim.kind[c];
    let emitted = 0;
    let fromSolid = false;
    // The rays this cell casts: `rays`, or with item 11 a warm surface's surfaceWarmRays.
    let rays = P.rays;
    const w = W ? W.index[c] : -1;
    if (w >= 0) {
      emitted = wallEmit(sim, w, c, dt, faceE, theta, tally);
      if (!(emitted > 0)) continue;
      fromSolid = true;
      if (tally && !tally.hot) rays = warmRays;
    } else if (kc !== GAS && sim.Ts[c] > (kc === SOLID ? theta : P.emitAbove)) {
      // Eq. 16 over the cell's faces open to gas.
      const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
      let open = 0;
      for (const [a, b, d] of DIRS) {
        const ii = i + a, jj = j + b, kk = k + d;
        if (ii < 0 || jj < 0 || kk < 0 || ii >= g.nx || jj >= g.ny || kk >= g.nz || sim.kind[at(g, ii, jj, kk)] === GAS) open += 1;
      }
      if (!open) continue;
      const surface = kc === POROUS ? Math.max(sim.area[c], A) : A * open;
      emitted = sim.eps[c] * SIGMA * (sim.Ts[c] ** 4 - Ta4) * surface * dt;
      // Never emit more than half the heat above ambient in one step.
      const cap = 0.5 * solidCapacity(sim, c) * (sim.Ts[c] - P.ambient);
      if (tally && kc === SOLID && emitted > cap) tally.capped += emitted - Math.max(cap, 0);
      emitted = Math.min(emitted, cap);
      if (emitted <= 0) continue;
      if (tally) {
        // Item 11: the write's float32 round-off, and a surface at or below emitAbove casts the warm surfaces' rays.
        const Cs = solidCapacity(sim, c);
        if (kc === SOLID && sim.Ts[c] <= P.emitAbove) rays = warmRays;
        const meant = sim.Ts[c] - emitted / Cs;
        sim.Ts[c] = meant;
        tally.own += (sim.Ts[c] - meant) * Cs;
      } else sim.Ts[c] -= emitted / solidCapacity(sim, c);
      fromSolid = true;
    } else if (kc === GAS && sim.T[c] > gasFloor) {
      // Eq. 17: 4 kappa Y_soot sigma (T^4 - T_amb^4) per unit volume.
      const ys = sim.Y[c * NS + SPECIES.SOOT];
      if (!(ys > 0)) continue;
      const Cg = sim.rho[c] * mixtureCp(sim.Y, c * NS) * sim.V;
      emitted = 4 * P.sootAbsorption * ys * SIGMA * (sim.T[c] ** 4 - Ta4) * sim.V * dt;
      emitted = Math.min(emitted, 0.5 * Cg * (sim.T[c] - P.ambient));
      if (emitted <= 0) continue;
      if (flame && flame.stamp[c] === flame.mark) {
        // Item 14: the burner burnt here this step and has cast its radiant fraction; this cell casts nothing.
        silenced += emitted;
        continue;
      }
      if (tally) {
        const meant = sim.T[c] - emitted / Cg;
        sim.T[c] = meant;
        tally.own += (sim.T[c] - meant) * Cg;
      } else sim.T[c] -= emitted / Cg;
    } else {
      // Item 11: what a lumped solid between ambient and theta would have emitted, cast nothing.
      if (tally && kc === SOLID && sim.Ts[c] > P.ambient) tally.floor += lumpedFloor(sim, c, dt);
      continue;
    }
    sim.stats.radiated += emitted;
    const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
    const share = emitted / rays;
    const faces = fromSolid ? openFaces(sim, i, j, k) : null;
    // The cell's own stream of the step (salt 2), the GPU's: both paths cast the same rays.
    stream = cellStream(c, sim.steps, 2, P.seed);
    // With surfaceRayStart, a lumped solid's or a one-dimensional wall's rays start on their face (a porous cell's stay at its centre).
    const onFace = fromFaces && fromSolid && (w >= 0 || kc === SOLID);
    if (onFace) faceStream = cellStream(c, sim.steps, 3, P.seed);
    for (let r = 0; r < rays; r += 1) {
      // A uniform direction on the sphere; from a surface, added to the
      // normal of one of its open faces, which gives Lambert's cosine law
      // over that face's hemisphere.
      const zc = 2 * draw() - 1;
      const phi = 2 * Math.PI * draw();
      const s = Math.sqrt(1 - zc * zc);
      dir[0] = s * Math.cos(phi);
      dir[1] = zc;
      dir[2] = s * Math.sin(phi);
      if (faces) {
        let f = 0;
        if (w >= 0) {
          // A one-dimensional wall's face drawn by its share of the emission (its faces differ in temperature).
          let u = draw() * emitted;
          for (const d of faces) {
            if (!(faceE[d] > 0)) continue;
            f = d;
            u -= faceE[d];
            if (u < 0) break;
          }
        } else f = faces[Math.min(Math.floor(draw() * faces.length), faces.length - 1)];
        const n = DIRS[f];
        for (let d = 0; d < 3; d += 1) dir[d] += n[d];
        const len = Math.hypot(dir[0], dir[1], dir[2]) || 1;
        for (let d = 0; d < 3; d += 1) dir[d] /= len;
        if (onFace) {
          // A direction along or behind the face (u = -n to round-off) is its normal.
          const a = f >> 1;
          if (dir[a] * n[a] <= 0) for (let d = 0; d < 3; d += 1) dir[d] = n[d];
          const u1 = drawOnFace(), u2 = drawOnFace();
          sim.stats.surfaceRays += 1;
          const ii = i + n[0], jj = j + n[1], kk = k + n[2];
          if (ii < 0 || jj < 0 || kk < 0 || ii >= g.nx || jj >= g.ny || kk >= g.nz) {
            // A face on the grid's side: the ray leaves the grid at once.
            dep.out[0] += share;
            continue;
          }
          // A uniform point on the face, as fractions of the gas cell beyond
          // it: its near side along the normal, u1 and u2 along the other two
          // axes in the order i, j, k.
          start.cell[0] = ii;
          start.cell[1] = jj;
          start.cell[2] = kk;
          start.frac[a] = n[a] > 0 ? 0 : 1;
          start.frac[a === 0 ? 1 : 0] = u1;
          start.frac[a === 2 ? 1 : 2] = u2;
          sim.stats.surfaceCrossings += march(sim, ii + start.frac[0], jj + start.frac[1], kk + start.frac[2], dir, share, c, fromSolid, dep, start);
          continue;
        }
      }
      march(sim, i + 0.5, j + 0.5, k + 0.5, dir, share, c, fromSolid, dep);
    }
  }
  if (tally) {
    // Item 11: the same deposits, each write's float32 round-off counted in J by the capacity march divided by.
    for (let c = 0; c < sim.N; c += 1) {
      if (dep.T[c]) {
        const meant = sim.T[c] + dep.T[c];
        sim.T[c] = meant;
        tally.deposits += (sim.T[c] - meant) * (sim.rho[c] * mixtureCp(sim.Y, c * NS) * sim.V);
      }
      if (dep.Ts[c]) {
        const meant = sim.Ts[c] + dep.Ts[c];
        sim.Ts[c] = meant;
        tally.deposits += (sim.Ts[c] - meant) * Math.max(solidCapacity(sim, c), 1e-6);
      }
    }
    if (W) {
      for (let q = 0; q < W.cells.length; q += 1) {
        if (dep.lo[q]) tally.deposits += wallEnd(sim, q, W.cells[q], 0, dep.lo[q], true);
        if (dep.hi[q]) tally.deposits += wallEnd(sim, q, W.cells[q], 1, dep.hi[q], true);
      }
    }
  } else {
    for (let c = 0; c < sim.N; c += 1) {
      if (dep.T[c]) sim.T[c] += dep.T[c];
      if (dep.Ts[c]) sim.Ts[c] += dep.Ts[c];
    }
    if (W) {
      for (let q = 0; q < W.cells.length; q += 1) {
        if (dep.lo[q]) wallEnd(sim, q, W.cells[q], 0, dep.lo[q]);
        if (dep.hi[q]) wallEnd(sim, q, W.cells[q], 1, dep.hi[q]);
      }
    }
  }
  if (fromFaces) sim.stats.radiatedOut += dep.out[0];
  if (flame) sim.stats.flameSilenced = (sim.stats.flameSilenced || 0) + silenced;
  if (tally) {
    const st = sim.stats;
    st.surfaceFloor = (st.surfaceFloor || 0) + tally.floor;
    st.surfaceCapped = (st.surfaceCapped || 0) + tally.capped;
    // A new object each stage, so a copy of the stats never shares it.
    const rr = st.radRoundoff || { own: 0, deposits: 0 };
    st.radRoundoff = { own: rr.own + tally.own, deposits: rr.deposits + tally.deposits };
  }
}

/** The radiation stage alone, for the checks (tools/surface-rays-check.mjs); no run calls it. */
export const radiationStage = radiation;

/** The directions (DIRS indices) in which a cell has an open neighbour or the open domain side. */
function openFaces(sim, i, j, k) {
  const g = sim.grid;
  const out = [];
  for (let d = 0; d < 6; d += 1) {
    const [a, b, e] = DIRS[d];
    const ii = i + a, jj = j + b, kk = k + e;
    if (ii < 0 || jj < 0 || kk < 0 || ii >= g.nx || jj >= g.ny || kk >= g.nz || sim.kind[at(g, ii, jj, kk)] === GAS) out.push(d);
  }
  return out;
}

/**
 * March one ray cell by cell (Amanatides-Woo), depositing its energy: into
 * `dep` ({T, Ts}, kelvin a cell) when given, to be added later, else at once.
 * With `start` ({cell, frac, reach}: a surface's ray, calibration plan 13.25)
 * the ray starts in that cell at those fractions of it, not at (x, y, z), and
 * runs for at most `reach` crossings, not rayReach; with dep.out, what it
 * carries beyond the grid is added there. Returns the crossings it made.
 */
function march(sim, x, y, z, dir, energy, from, skipOwn, dep = null, start = null) {
  const { P, grid: g } = sim;
  const gasT = dep ? dep.T : sim.T, solidTs = dep ? dep.Ts : sim.Ts;
  const h = g.h;
  const step = dir.map((d) => (d > 0 ? 1 : -1));
  const tDelta = dir.map((d) => (d !== 0 ? Math.abs(1 / d) : Infinity));
  let i, j, k, tMax, reach;
  if (start) {
    i = start.cell[0];
    j = start.cell[1];
    k = start.cell[2];
    tMax = dir.map((d, a) => (d !== 0 ? (d > 0 ? 1 - start.frac[a] : start.frac[a]) / Math.abs(d) : Infinity));
    reach = start.reach;
  } else {
    i = Math.floor(x);
    j = Math.floor(y);
    k = Math.floor(z);
    const pos = [x, y, z];
    const cell0 = [i, j, k];
    tMax = dir.map((d, a) => (d !== 0 ? (d > 0 ? cell0[a] + 1 - pos[a] : pos[a] - cell0[a]) / Math.abs(d) : Infinity));
    reach = P.rayReachEdge > 0 ? g.nx + g.ny + g.nz : P.rayReach;
  }
  let left = energy;
  let t = 0;
  let n = 0;
  for (; n < reach && left > 1e-9 * energy; n += 1) {
    const a = tMax[0] < tMax[1] ? (tMax[0] < tMax[2] ? 0 : 2) : tMax[1] < tMax[2] ? 1 : 2;
    const length = (tMax[a] - t) * h;
    t = tMax[a];
    const c = at(g, i, j, k);
    if (sim.kind[c] === GAS && (c !== from || P.sootSelfAbsorb > 0)) {
      // Absorbed by soot along the segment (Section 4.6).
      const tau = P.sootAbsorption * sim.Y[c * NS + SPECIES.SOOT] * length;
      if (tau > 0) {
        const taken = left * (1 - Math.exp(-tau));
        gasT[c] += taken / (sim.rho[c] * mixtureCp(sim.Y, c * NS) * sim.V);
        left -= taken;
      }
    }
    tMax[a] += tDelta[a];
    if (a === 0) i += step[0];
    else if (a === 1) j += step[1];
    else k += step[2];
    if (i < 0 || j < 0 || k < 0 || i >= g.nx || j >= g.ny || k >= g.nz) {
      // Leaves the domain (counted with surfaceRayStart).
      if (dep?.out) dep.out[0] += left;
      return n + 1;
    }
    const next = at(g, i, j, k);
    if (sim.kind[next] !== GAS && !(skipOwn && next === from)) {
      const bounce = start?.bounce ?? 0;
      if (P.rayAbsorbEps > 0 && bounce < RAY_BOUNCES && sim.random() >= sim.eps[next]) {
        // Reflected (audit C.1): off the face it crossed, from the gas cell before it.
        const cell = [i, j, k];
        cell[a] -= step[a];
        const frac = [0.5, 0.5, 0.5];
        for (let b = 0; b < 3; b += 1) {
          if (b === a) frac[b] = step[a] > 0 ? 1 - 1e-9 : 1e-9;
          else if (Number.isFinite(tMax[b])) {
            const rest = Math.min(1, Math.max(0, (tMax[b] - t) * Math.abs(dir[b])));
            frac[b] = dir[b] > 0 ? 1 - rest : rest;
          }
        }
        const u1 = sim.random(), u2 = sim.random(), r = Math.sqrt(u1), phi = 2 * Math.PI * u2;
        const out = [0, 0, 0];
        out[a] = -step[a] * Math.sqrt(Math.max(1 - u1, 1e-12));
        out[(a + 1) % 3] = r * Math.cos(phi);
        out[(a + 2) % 3] = r * Math.sin(phi);
        return n + 1 + march(sim, 0, 0, 0, out, left, -1, false, dep, { cell, frac, reach: Math.max(1, reach - n - 1), bounce: bounce + 1 });
      }
      const rise = left / Math.max(solidCapacity(sim, next), 1e-6);
      const w = sim.wall ? sim.wall.index[next] : -1;
      if (w >= 0 && P.layeredSideHit > 0 && a !== (sim.wall.meta[w] & 3)) {
        // A side hit on a one-dimensional wall lands on its end open to the gas.
        const ax = sim.wall.meta[w] & 3;
        const end = openNeighbour(sim, i, j, k, 2 * ax + 1) >= 0 ? 0 : openNeighbour(sim, i, j, k, 2 * ax) >= 0 ? 1 : -1;
        if (end >= 0) {
          if (dep) (end ? dep.hi : dep.lo)[w] += rise;
          else wallEnd(sim, w, next, end, rise);
          return n + 1;
        }
      }
      if (w >= 0 && a === (sim.wall.meta[w] & 3)) {
        // A one-dimensional wall reached along its normal takes the ray on the
        // face it crossed: its low end when the ray runs up the axis.
        const end = step[a] > 0 ? 0 : 1;
        if (dep) (end ? dep.hi : dep.lo)[w] += rise;
        else wallEnd(sim, w, next, end, rise);
        return n + 1;
      }
      solidTs[next] += rise;
      return n + 1;
    }
  }
  // Out of reach (or below the cut-off): what the ray still carries is
  // absorbed in the gas cell it ended in, so no energy is lost.
  if (left > 0 && i >= 0 && j >= 0 && k >= 0 && i < g.nx && j < g.ny && k < g.nz) {
    const c = at(g, i, j, k);
    if (sim.kind[c] === GAS) gasT[c] += left / (sim.rho[c] * mixtureCp(sim.Y, c * NS) * sim.V);
    else solidTs[c] += left / Math.max(solidCapacity(sim, c), 1e-6);
  }
  return n;
}

// ------------------------------------------- the gas's radiation in bands (item 8, second attempt)

/** At most this many bounces with rayAbsorbEps; the last surface takes the ray in full. */
export const RAY_BOUNCES = 8;

/** FDS's RADTMP (read.f90), K: the black temperature of the burner's rays (calibration plan 16.43, point 16). */
export const BURNER_BLACK_TEMPERATURE = 1173.15;
/** Below this sum of the mole fractions of CO2 and H2O a cell is clear: it has no gray gas (plan 16.43, point 10). */
export const GAS_CLEAR_BELOW = 1e-6;
const N_BANDS = GAS_BANDS + 1;

/**
 * Item 8's working state on the solver, made once: each gas cell's gray
 * gases, kept for one call of the radiation stage or one cast of the
 * burner's rays (`epoch`): its mole fractions of CO2 and H2O, whether it is
 * clear, kappa_j (1/m) for j = 1 to 8 and the levels' cross-sections Ct_k
 * (m2/mol) for k = 0 to 7.
 */
function bandWork(sim) {
  let B = sim.bands;
  if (!B) {
    const N = sim.N;
    const rays = Math.max(1, Math.round(sim.P.gasRays));
    B = sim.bands = {
      model: sim.gasModel,
      epoch: 0,
      stamp: new Int32Array(N),
      clear: new Uint8Array(N),
      xc: new Float64Array(N),
      xw: new Float64Array(N),
      kappa: new Float64Array(N * GAS_BANDS),
      Ct: new Float64Array(N * GAS_BANDS),
      C: new Float64Array(GAS_BANDS),
      a: new Float64Array(N_BANDS),
      a0: new Float64Array(N_BANDS),
      src: new Float64Array(N_BANDS),
      e: new Float64Array(N_BANDS),
      rays,
      rayE: new Float64Array(rays * N_BANDS),
      rayDir: new Float64Array(rays * 3),
      rayU: new Float64Array(rays * 2),
      rayFace: new Uint8Array(rays),
      cell: [0, 0, 0],
      frac: [0, 0, 0],
      dir: [0, 0, 0],
      // Added to by a march that shared a black ray among bands of negative share (J).
      shareNegative: 0,
    };
  }
  return B;
}

/**
 * Cell c's gray gases for this call (calibration plan 16.43, points 10 and
 * 12), worked the first time the call needs them: the mole fractions as the
 * equation of state takes them (gasDensity), the molar density N = P_AMBIENT
 * / (R_GAS T), and kappa_j = N C_j. A cell with x_CO2 + x_H2O below 1e-6 is
 * clear: every kappa_j is 0.
 */
function bandCell(sim, B, c) {
  if (B.stamp[c] === B.epoch) return;
  B.stamp[c] = B.epoch;
  const Y = sim.Y, o = c * NS;
  let inv = 0, rest = 1;
  for (let s = 0; s < NS; s += 1) {
    const y = Y[o + s];
    inv += y / MOLAR[s];
    rest -= y;
  }
  inv += Math.max(0, rest) / MOLAR_N2;
  const xc = Y[o + SPECIES.CO2] / MOLAR[SPECIES.CO2] / inv, xw = Y[o + SPECIES.H2O] / MOLAR[SPECIES.H2O] / inv;
  B.xc[c] = xc;
  B.xw[c] = xw;
  const q = c * GAS_BANDS;
  if (xc + xw < GAS_CLEAR_BELOW) {
    B.clear[c] = 1;
    for (let j = 0; j < GAS_BANDS; j += 1) {
      B.kappa[q + j] = 0;
      B.Ct[q + j] = 0;
    }
    return;
  }
  B.clear[c] = 0;
  const T = sim.T[c];
  gasCellBands(B.model, T, xc, xw, B.C, 0, B.Ct, q);
  const molar = P_AMBIENT / (R_GAS * T);
  for (let j = 0; j < GAS_BANDS; j += 1) B.kappa[q + j] = molar * B.C[j];
}

/**
 * Into B.src, for gas cell c at T (its gray gases worked, bandCell): sigma
 * B_j, W/m2, with B_j = a_j(T, T) T^4 - a_j(T, T_a) T_a^4 (calibration plan
 * 16.43, point 14), for the clear gas j = 0 and the gray gases 1 to 8. A
 * clear cell has the clear gas alone, with weight 1. A B_j the tables'
 * interpolation makes negative is set to 0. Returns 4 sum_j (kappa_j +
 * kappa_s) sigma |B_j| over the bands set to 0, W/m3.
 */
function bandSource(sim, B, c, T, ks) {
  const Ta = sim.P.ambient, T4 = T ** 4, Ta4 = Ta ** 4;
  const src = B.src;
  if (B.clear[c]) {
    src.fill(0);
    src[0] = SIGMA * (T4 - Ta4);
    return 0;
  }
  const q = c * GAS_BANDS, xc = B.xc[c], xw = B.xw[c];
  gasWeights(B.model, B.Ct, q, T, T, xc, xw, B.a);
  gasWeights(B.model, B.Ct, q, T, Ta, xc, xw, B.a0);
  let negative = 0;
  for (let j = 0; j < N_BANDS; j += 1) {
    const b = SIGMA * (B.a[j] * T4 - B.a0[j] * Ta4);
    if (b < 0) {
      negative += 4 * ((j ? B.kappa[q + j - 1] : 0) + ks) * -b;
      src[j] = 0;
    } else src[j] = b;
  }
  return negative;
}

/** Item 8's deposits of one call, J, float64, zeroed: the gas, the solids, the one-dimensional walls' ends, and beyond the grid. */
function bandDeposits(sim, name) {
  const W = sim.wall;
  return {
    gas: workArray(sim, `${name}Gas`, sim.N, Float64Array).fill(0),
    solid: workArray(sim, `${name}Solid`, sim.N, Float64Array).fill(0),
    lo: W ? workArray(sim, `${name}WallLo`, W.cells.length, Float64Array).fill(0) : null,
    hi: W ? workArray(sim, `${name}WallHi`, W.cells.length, Float64Array).fill(0) : null,
    out: workArray(sim, `${name}Out`, 1, Float64Array).fill(0),
  };
}

/** A solid or porous cell `next`, entered along axis a in the sense `sign`, takes J whole: a one-dimensional wall reached along its normal on the face crossed (march's rule). */
function bandTake(sim, dep, next, a, sign, J) {
  const w = sim.wall ? sim.wall.index[next] : -1;
  if (w >= 0 && a === (sim.wall.meta[w] & 3)) (sign > 0 ? dep.lo : dep.hi)[w] += J;
  else dep.solid[next] += J;
}

/**
 * Adds one call's deposits to the state (calibration plan 16.43, point 17:
 * once every ray is cast), the gas cells' own loss `own` (J a cell, or null)
 * taken in the same write. Returns the float32 round-off of its writes, J,
 * as item 11 counts it (plan 13.26, point 5): (stored - meant) times the
 * capacity divided by, worked here as (stored - before) x capacity - J, the
 * same quantity without the cancellation in `meant` (the difference of two
 * float32 temperatures is exact in float64); a wall's ends as wallEnd counts
 * them.
 */
function bandApply(sim, dep, own) {
  const W = sim.wall;
  let round = 0;
  for (let c = 0; c < sim.N; c += 1) {
    const net = dep.gas[c] - (own ? own[c] : 0);
    if (net) {
      const Cg = sim.rho[c] * mixtureCp(sim.Y, c * NS) * sim.V;
      const before = sim.T[c];
      sim.T[c] = before + net / Cg;
      round += (sim.T[c] - before) * Cg - net;
    }
    if (dep.solid[c]) {
      const Cs = Math.max(solidCapacity(sim, c), 1e-6);
      const before = sim.Ts[c];
      sim.Ts[c] = before + dep.solid[c] / Cs;
      round += (sim.Ts[c] - before) * Cs - dep.solid[c];
    }
  }
  if (W) {
    for (let q = 0; q < W.cells.length; q += 1) {
      const c = W.cells[q];
      if (dep.lo[q]) round += wallEnd(sim, q, c, 0, dep.lo[q] / Math.max(solidCapacity(sim, c), 1e-6), true);
      if (dep.hi[q]) round += wallEnd(sim, q, c, 1, dep.hi[q] / Math.max(solidCapacity(sim, c), 1e-6), true);
    }
  }
  return round;
}

/**
 * The radiation stage with gasRadiation 1 (calibration plan 16.43, points 13
 * to 19). Surfaces emit as radiation has them with surfaceRayStart (and with
 * surfaceEmitFloor when it is on), their rays black at the surface's
 * temperature: a lumped or porous cell's T_s, a one-dimensional wall's face
 * temperature, each read before the emission is taken from it.
 *
 * A gas cell emits when T > ambient + gasEmitRise and it holds CO2, H2O or
 * soot. Each of its gasRays rays starts at a uniform point of one of its six
 * faces, drawn uniformly, in a direction drawn by the cosine law about the
 * face's outward normal, and carries in band j
 *   e_j = (6 h^2 sigma B_j dt / gasRays) (1 - exp(-(kappa_j + kappa_s) l)),
 * l the chord of the cell from the point back along the ray. The draws, per
 * ray and in order: the face, the point's two fractions (along the face's two
 * axes in the order i, j, k), then the direction's two, from the cell's
 * stream of the step with salt 4. The cell loses what its rays carry, never
 * more than half its heat above ambient (every ray scaled alike, the rest
 * counted). A ray enters the march in the neighbour beyond its face, as a
 * surface's does; beyond the grid it is counted as leaving, and a solid or
 * porous neighbour takes it whole. A cell in which the burner burnt this
 * step (item 14's stamp) casts nothing: what its rays would have carried is
 * counted (stats.flameSilenced).
 *
 * No temperature of the gas changes until every ray is cast: each gas cell's
 * loss and deposits are then taken in one write. The step's tallies stay in
 * the solver's work arrays for the checks, J: bandEmit (the gas's and the
 * surfaces' emission), bandCellEmit (each gas cell's loss), bandGas,
 * bandSolid, bandWallLo, bandWallHi and bandOut (the deposits). With
 * sim.probe set (the checks), it is called before the stage and after it.
 */
function radiationBands(sim, dt) {
  const { P, grid: g } = sim;
  const h = g.h;
  const A = h * h;
  const Ta = P.ambient, Ta4 = Ta ** 4;
  if (sim.probe) sim.probe("radiation", 0);
  const B = bandWork(sim);
  B.epoch += 1;
  B.shareNegative = 0;
  const flame = P.flameRadiantOnce > 0 ? flameOfStep(sim) : null;
  const W = sim.wall;
  const n1 = W ? W.n : 0;
  const theta = surfaceFloorOf(P);
  const tally = { floor: 0, capped: 0, own: 0, deposits: 0, hot: false };
  const warmRays = warmRaysOf(P) ?? P.rays;
  const dep = bandDeposits(sim, "band");
  const cellEmit = workArray(sim, "bandCellEmit", sim.N, Float64Array).fill(0);
  const totals = workArray(sim, "bandEmit", 2, Float64Array).fill(0);
  const faceE = [0, 0, 0, 0, 0, 0];
  const dir = B.dir, cell = B.cell, frac = B.frac;
  const reach = g.nx + g.ny + g.nz;
  let stream = 0;
  const draw = () => {
    stream = pcgHash(stream);
    return (stream >>> 8) / 16777216;
  };
  let faceStream = 0;
  const drawOnFace = () => {
    faceStream = pcgHash(faceStream);
    return (faceStream >>> 8) / 16777216;
  };
  const gasRays = B.rays;
  const riseFloor = Ta + P.gasEmitRise;
  let silenced = 0, floorJ = 0, cappedJ = 0, negativeJ = 0, rayCount = 0, crossings = 0, emitters = 0;
  for (let c = 0; c < sim.N; c += 1) {
    const kc = sim.kind[c];
    const w = W ? W.index[c] : -1;
    if (kc === GAS && w < 0) {
      // ---- a gas cell (points 14 and 15)
      const T = sim.T[c];
      if (!(T > Ta)) continue;
      const ks = P.sootAbsorption * sim.Y[c * NS + SPECIES.SOOT];
      bandCell(sim, B, c);
      if (B.clear[c] && !(ks > 0)) continue;
      const negative = bandSource(sim, B, c, T, ks);
      const src = B.src;
      const q = c * GAS_BANDS;
      if (!(T > riseFloor)) {
        // Below the floor: what it would have emitted, cast nothing.
        let e = 0;
        for (let j = 0; j < N_BANDS; j += 1) e += ((j ? B.kappa[q + j - 1] : 0) + ks) * src[j];
        floorJ += 4 * e * sim.V * dt;
        continue;
      }
      negativeJ += negative * sim.V * dt;
      stream = cellStream(c, sim.steps, 4, P.seed);
      const each = (6 * A * dt) / gasRays;
      let loss = 0;
      for (let r = 0; r < gasRays; r += 1) {
        const f = Math.min(Math.floor(draw() * 6), 5);
        const u1 = draw(), u2 = draw();
        const v1 = draw(), v2 = draw();
        const n = DIRS[f];
        const a = f >> 1, t1 = a === 0 ? 1 : 0, t2 = a === 2 ? 1 : 2;
        // The cosine law about the outward normal.
        const s = Math.sqrt(v1), phi = 2 * Math.PI * v2;
        const dn = Math.sqrt(1 - v1), d1 = s * Math.cos(phi), d2 = s * Math.sin(phi);
        // The chord of the cell from the point back along the ray, in cells.
        let l = 1 / dn;
        if (d1 > 0) l = Math.min(l, u1 / d1);
        else if (d1 < 0) l = Math.min(l, (1 - u1) / -d1);
        if (d2 > 0) l = Math.min(l, u2 / d2);
        else if (d2 < 0) l = Math.min(l, (1 - u2) / -d2);
        l *= h;
        for (let j = 0; j < N_BANDS; j += 1) {
          const k = (j ? B.kappa[q + j - 1] : 0) + ks;
          const e = k > 0 && src[j] > 0 ? each * src[j] * -Math.expm1(-k * l) : 0;
          B.rayE[r * N_BANDS + j] = e;
          loss += e;
        }
        B.rayFace[r] = f;
        B.rayU[r * 2] = u1;
        B.rayU[r * 2 + 1] = u2;
        B.rayDir[r * 3 + a] = n[a] * dn;
        B.rayDir[r * 3 + t1] = d1;
        B.rayDir[r * 3 + t2] = d2;
      }
      if (!(loss > 0)) continue;
      // Never lose more than half the heat above ambient in one step.
      const Cg = sim.rho[c] * mixtureCp(sim.Y, c * NS) * sim.V;
      const cap = 0.5 * Cg * (T - Ta);
      const stamped = flame !== null && flame.stamp[c] === flame.mark;
      let scale = 1;
      if (loss > cap) {
        scale = cap / loss;
        if (!stamped) cappedJ += loss - cap;
        loss = cap;
      }
      if (stamped) {
        // Item 14: the burner burnt here this step and has cast its radiant fraction; this cell casts nothing.
        silenced += loss;
        continue;
      }
      emitters += 1;
      const i = c % g.nx, j0 = Math.floor(c / g.nx) % g.ny, k0 = Math.floor(c / (g.nx * g.ny));
      let lost = 0;
      for (let r = 0; r < gasRays; r += 1) {
        let total = 0;
        for (let j = 0; j < N_BANDS; j += 1) {
          const e = B.rayE[r * N_BANDS + j] * scale;
          B.e[j] = e;
          total += e;
        }
        if (!(total > 0)) continue;
        lost += total;
        rayCount += 1;
        const f = B.rayFace[r], n = DIRS[f], a = f >> 1;
        const ii = i + n[0], jj = j0 + n[1], kk = k0 + n[2];
        if (ii < 0 || jj < 0 || kk < 0 || ii >= g.nx || jj >= g.ny || kk >= g.nz) {
          // A face on the grid's side: the ray leaves the grid at once.
          dep.out[0] += total;
          continue;
        }
        const next = at(g, ii, jj, kk);
        if (sim.kind[next] !== GAS) {
          bandTake(sim, dep, next, a, n[a], total);
          continue;
        }
        cell[0] = ii;
        cell[1] = jj;
        cell[2] = kk;
        frac[a] = n[a] > 0 ? 0 : 1;
        frac[a === 0 ? 1 : 0] = B.rayU[r * 2];
        frac[a === 2 ? 1 : 2] = B.rayU[r * 2 + 1];
        dir[0] = B.rayDir[r * 3];
        dir[1] = B.rayDir[r * 3 + 1];
        dir[2] = B.rayDir[r * 3 + 2];
        crossings += marchBands(sim, B, cell, frac, dir, B.e, 0, 0, 0, dep, -1, null, reach);
      }
      cellEmit[c] = lost;
      totals[0] += lost;
      sim.stats.radiated += lost;
      continue;
    }
    // ---- a surface, as radiation has it with surfaceRayStart; its rays black
    let emitted = 0;
    let rays = P.rays;
    let Tlo = 0, Thi = 0;
    const Tcell = sim.Ts[c];
    if (w >= 0) {
      Tlo = W.T[w * n1];
      Thi = W.T[w * n1 + n1 - 1];
      emitted = wallEmit(sim, w, c, dt, faceE, theta, tally);
      if (!(emitted > 0)) continue;
      if (!tally.hot) rays = warmRays;
    } else if (kc !== GAS && sim.Ts[c] > (kc === SOLID ? theta : P.emitAbove)) {
      // Eq. 16 over the cell's faces open to gas.
      const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
      let open = 0;
      for (const [a, b, d] of DIRS) {
        const ii = i + a, jj = j + b, kk = k + d;
        if (ii < 0 || jj < 0 || kk < 0 || ii >= g.nx || jj >= g.ny || kk >= g.nz || sim.kind[at(g, ii, jj, kk)] === GAS) open += 1;
      }
      if (!open) continue;
      const surface = kc === POROUS ? Math.max(sim.area[c], A) : A * open;
      emitted = sim.eps[c] * SIGMA * (sim.Ts[c] ** 4 - Ta4) * surface * dt;
      // Never emit more than half the heat above ambient in one step.
      const Cs = solidCapacity(sim, c);
      const cap = 0.5 * Cs * (sim.Ts[c] - Ta);
      if (kc === SOLID && emitted > cap) tally.capped += emitted - Math.max(cap, 0);
      emitted = Math.min(emitted, cap);
      if (emitted <= 0) continue;
      if (kc === SOLID && sim.Ts[c] <= P.emitAbove) rays = warmRays;
      // The write's round-off, as bandApply works it.
      sim.Ts[c] = Tcell - emitted / Cs;
      tally.own += (sim.Ts[c] - Tcell) * Cs + emitted;
    } else {
      // What a lumped solid between ambient and its floor would have emitted, cast nothing.
      if (kc === SOLID && sim.Ts[c] > Ta) tally.floor += lumpedFloor(sim, c, dt);
      continue;
    }
    sim.stats.radiated += emitted;
    totals[1] += emitted;
    const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
    const share = emitted / rays;
    const faces = openFaces(sim, i, j, k);
    stream = cellStream(c, sim.steps, 2, P.seed);
    const onFace = w >= 0 || kc === SOLID;
    if (onFace) faceStream = cellStream(c, sim.steps, 3, P.seed);
    for (let r = 0; r < rays; r += 1) {
      const zc = 2 * draw() - 1;
      const phi = 2 * Math.PI * draw();
      const s = Math.sqrt(1 - zc * zc);
      dir[0] = s * Math.cos(phi);
      dir[1] = zc;
      dir[2] = s * Math.sin(phi);
      let f = 0;
      if (w >= 0) {
        // A one-dimensional wall's face drawn by its share of the emission (its faces differ in temperature).
        let u = draw() * emitted;
        for (const d of faces) {
          if (!(faceE[d] > 0)) continue;
          f = d;
          u -= faceE[d];
          if (u < 0) break;
        }
      } else f = faces[Math.min(Math.floor(draw() * faces.length), faces.length - 1)];
      const n = DIRS[f];
      for (let d = 0; d < 3; d += 1) dir[d] += n[d];
      const len = Math.hypot(dir[0], dir[1], dir[2]) || 1;
      for (let d = 0; d < 3; d += 1) dir[d] /= len;
      // The ray's black temperature: the face's, before the emission was taken.
      let Tb = Tcell;
      if (w >= 0 && f >> 1 === (W.meta[w] & 3)) Tb = f & 1 ? Tlo : Thi;
      if (!onFace) {
        // A porous cell's ray, from its centre.
        cell[0] = i;
        cell[1] = j;
        cell[2] = k;
        frac[0] = 0.5;
        frac[1] = 0.5;
        frac[2] = 0.5;
        marchBands(sim, B, cell, frac, dir, null, share, Tb, 1, dep, -1, null, reach);
        continue;
      }
      // A direction along or behind the face (u = -n to round-off) is its normal.
      const a = f >> 1;
      if (dir[a] * n[a] <= 0) for (let d = 0; d < 3; d += 1) dir[d] = n[d];
      const u1 = drawOnFace(), u2 = drawOnFace();
      sim.stats.surfaceRays += 1;
      const ii = i + n[0], jj = j + n[1], kk = k + n[2];
      if (ii < 0 || jj < 0 || kk < 0 || ii >= g.nx || jj >= g.ny || kk >= g.nz) {
        // A face on the grid's side: the ray leaves the grid at once.
        dep.out[0] += share;
        continue;
      }
      cell[0] = ii;
      cell[1] = jj;
      cell[2] = kk;
      frac[a] = n[a] > 0 ? 0 : 1;
      frac[a === 0 ? 1 : 0] = u1;
      frac[a === 2 ? 1 : 2] = u2;
      sim.stats.surfaceCrossings += marchBands(sim, B, cell, frac, dir, null, share, Tb, 1, dep, -1, null, reach);
    }
  }
  tally.deposits += bandApply(sim, dep, cellEmit);
  const st = sim.stats;
  st.radiatedOut += dep.out[0];
  st.flameSilenced += silenced;
  st.surfaceFloor += tally.floor;
  st.surfaceCapped += tally.capped;
  st.radFloor += floorJ;
  st.radCapped += cappedJ;
  st.radNegative += negativeJ;
  st.radShareNegative += B.shareNegative;
  st.gasRays += rayCount;
  st.gasCrossings += crossings;
  st.gasEmitters += emitters;
  // A new object each stage, so a copy of the stats never shares it.
  const rr = st.radRoundoff;
  st.radRoundoff = { own: rr.own + tally.own, deposits: rr.deposits + tally.deposits, burner: rr.burner };
  if (sim.probe) sim.probe("radiation", 1);
}

/**
 * March one ray of item 8 cell by cell (calibration plan 16.43, points 16
 * and 17), from cell `cell` at the fractions `frac` of it, depositing J into
 * `dep`. With `e` (nine energies, J) it is a band ray: in each gas cell it
 * crosses for a length l, band j loses e_j (1 - exp(-(kappa_j + kappa_s) l))
 * with that cell's kappa_j, and the cell takes the sum. With `e` null it is a
 * black ray of `black` J at the temperature Tb: in clear cells soot takes 1 -
 * exp(-kappa_s l) of it, and the first gas cell that is not clear shares it
 * among the nine bands, by the weights that cell's gas gives to black
 * radiation at Tb: for a surface's ray (`source` 1), net of the ambient's,
 *   w_j = [a_j(T, Tb) Tb^4 - a_j(T, Ta) Ta^4] / (Tb^4 - Ta^4);
 * for the burner's (`source` 2), w_j = a_j(T, Tb). A negative w_j is set to
 * 0 and the rest scaled to keep the sum; the energy moved is added to
 * B.shareNegative. From there it is a band ray.
 *
 * `from` (a cell or -1) absorbs nothing, and neither does a gas cell stamped
 * with `rec`'s mark (the burner's flame of the step, clear to the burner's
 * rays: item 14); such a cell does not share a black ray either. The ray
 * runs until it enters a solid or porous cell, which takes it whole (a
 * one-dimensional wall reached along its normal on the face crossed), leaves
 * the grid (dep.out), or carries less than 1e-9 of its start, when the rest
 * goes into the cell it has reached; at most `reach` crossings. Returns the
 * crossings it made.
 */
function marchBands(sim, B, cell, frac, dir, e, black, Tb, source, dep, from, rec, reach) {
  const { P, grid: g } = sim;
  const h = g.h;
  const sx = dir[0] > 0 ? 1 : -1, sy = dir[1] > 0 ? 1 : -1, sz = dir[2] > 0 ? 1 : -1;
  const dx = dir[0] !== 0 ? Math.abs(1 / dir[0]) : Infinity, dy = dir[1] !== 0 ? Math.abs(1 / dir[1]) : Infinity, dz = dir[2] !== 0 ? Math.abs(1 / dir[2]) : Infinity;
  let tx = dir[0] !== 0 ? (dir[0] > 0 ? 1 - frac[0] : frac[0]) * dx : Infinity;
  let ty = dir[1] !== 0 ? (dir[1] > 0 ? 1 - frac[1] : frac[1]) * dy : Infinity;
  let tz = dir[2] !== 0 ? (dir[2] > 0 ? 1 - frac[2] : frac[2]) * dz : Infinity;
  let i = cell[0], j = cell[1], k = cell[2];
  let banded = e !== null;
  let left = black;
  if (banded) {
    left = 0;
    for (let q = 0; q < N_BANDS; q += 1) left += e[q];
  } else e = B.e;
  const first = left;
  let t = 0;
  let n = 0;
  for (; n < reach && left > 1e-9 * first; n += 1) {
    const a = tx < ty ? (tx < tz ? 0 : 2) : ty < tz ? 1 : 2;
    const tNext = a === 0 ? tx : a === 1 ? ty : tz;
    const length = (tNext - t) * h;
    t = tNext;
    const c = at(g, i, j, k);
    if (sim.kind[c] === GAS && c !== from && !(rec && rec.stamp[c] === rec.mark)) {
      const ks = P.sootAbsorption * sim.Y[c * NS + SPECIES.SOOT];
      bandCell(sim, B, c);
      if (!banded) {
        if (B.clear[c]) {
          // A clear cell: soot alone takes of the black ray.
          if (ks > 0) {
            const taken = left * -Math.expm1(-ks * length);
            dep.gas[c] += taken;
            left -= taken;
          }
        } else {
          // The first gas the ray meets shares it among the bands (point 16).
          const T = sim.T[c], qc = c * GAS_BANDS;
          gasWeights(B.model, B.Ct, qc, T, Tb, B.xc[c], B.xw[c], B.a);
          let positive = 0, negative = 0;
          if (source === 1) {
            const Ta = P.ambient, Tb4 = Tb ** 4, Ta4 = Ta ** 4;
            gasWeights(B.model, B.Ct, qc, T, Ta, B.xc[c], B.xw[c], B.a0);
            for (let q = 0; q < N_BANDS; q += 1) B.a[q] = (B.a[q] * Tb4 - B.a0[q] * Ta4) / (Tb4 - Ta4);
          }
          for (let q = 0; q < N_BANDS; q += 1) {
            if (B.a[q] < 0) negative -= B.a[q];
            else positive += B.a[q];
          }
          if (positive > 0) {
            for (let q = 0; q < N_BANDS; q += 1) e[q] = B.a[q] > 0 ? (left * B.a[q]) / positive : 0;
          } else {
            e.fill(0);
            e[0] = left;
          }
          if (negative > 0) B.shareNegative += left * negative;
          banded = true;
        }
      }
      if (banded) {
        const qc = c * GAS_BANDS;
        let rest = 0;
        for (let q = 0; q < N_BANDS; q += 1) {
          const kq = (q ? B.kappa[qc + q - 1] : 0) + ks;
          if (kq > 0 && e[q] > 0) e[q] *= Math.exp(-kq * length);
          rest += e[q];
        }
        // The cell takes what the bands lost: the ray's energy before less their sum now, so none is parted by rounding.
        dep.gas[c] += left - rest;
        left = rest;
      }
    }
    if (a === 0) {
      tx += dx;
      i += sx;
    } else if (a === 1) {
      ty += dy;
      j += sy;
    } else {
      tz += dz;
      k += sz;
    }
    if (i < 0 || j < 0 || k < 0 || i >= g.nx || j >= g.ny || k >= g.nz) {
      dep.out[0] += left;
      return n + 1;
    }
    const next = at(g, i, j, k);
    if (sim.kind[next] !== GAS) {
      bandTake(sim, dep, next, a, a === 0 ? sx : a === 1 ? sy : sz, left);
      return n + 1;
    }
  }
  // Below the cut-off (or out of reach): what the ray still carries goes into the cell it has reached.
  if (left > 0) dep.gas[at(g, i, j, k)] += left;
  return n;
}

/**
 * The burner's radiant part with gasRadiation 1 (calibration plan 16.43,
 * points 16 and 18): its `rays` rays, each of radiant / rays, black at
 * BURNER_BLACK_TEMPERATURE, through marchBands. They leave from where the
 * base casts them: with item 12's record `fl`, from uniform points of the
 * cells that burnt, by flameRays' draws; without it, from the axis cell's
 * centre along the fixed directions turned each step, absorbed nowhere in the
 * axis cell. The step's flame (`once`, item 14's stamp) is clear to them, and
 * rayReach does not stop them. Their deposits wait until all are cast
 * (burnerBandGas, burnerBandSolid, burnerBandWallLo, burnerBandWallHi and
 * burnerBandOut in the work arrays, J; burnerBandEmit their sum), and the
 * round-off of the writes is counted (radRoundoff.burner). With sim.probe
 * set (the checks), it is called before the cast and after the deposits.
 * Item 14's flameCleared is not worked with gasRadiation: no shadow ray is cast.
 */
function burnerBands(sim, b, fl, once, radiant, rays) {
  const { P, grid: g } = sim;
  if (sim.probe) sim.probe("burnerRays", 0);
  const B = bandWork(sim);
  B.epoch += 1;
  B.shareNegative = 0;
  const dep = bandDeposits(sim, "burnerBand");
  const share = radiant / rays;
  const reach = g.nx + g.ny + g.nz;
  const rec = fl || once;
  const dir = B.dir, cell = B.cell, frac = B.frac;
  let crossings = 0, cast = 0;
  if (fl) {
    let stream = cellStream(b.axis, sim.steps, 4, P.seed);
    const draw = () => {
      stream = pcgHash(stream);
      return (stream >>> 8) / 16777216;
    };
    const none = fl.n === 0;
    for (let r = 0; r < rays; r += 1) {
      const u0 = draw();
      const c = none ? b.axis : fl.cells[burnerFlameCell(fl.sum, fl.n, u0)];
      const mu = 2 * draw() - 1;
      const phi = 2 * Math.PI * draw();
      const s = Math.sqrt(1 - mu * mu);
      dir[0] = s * Math.cos(phi);
      dir[1] = mu;
      dir[2] = s * Math.sin(phi);
      frac[0] = draw();
      frac[1] = draw();
      frac[2] = draw();
      cell[0] = c % g.nx;
      cell[1] = Math.floor(c / g.nx) % g.ny;
      cell[2] = Math.floor(c / (g.nx * g.ny));
      crossings += marchBands(sim, B, cell, frac, dir, null, share, BURNER_BLACK_TEMPERATURE, 2, dep, -1, rec, reach);
      cast += share;
    }
  } else {
    b.turn += Math.PI * (3 - Math.sqrt(5));
    const cos = Math.cos(b.turn), sin = Math.sin(b.turn);
    const i = Math.floor(b.origin[0]), j = Math.floor(b.origin[1]), k = Math.floor(b.origin[2]);
    for (let r = 0; r < rays; r += 1) {
      const x = b.dirs[r * 3], z = b.dirs[r * 3 + 2];
      dir[0] = cos * x - sin * z;
      dir[1] = b.dirs[r * 3 + 1];
      dir[2] = sin * x + cos * z;
      cell[0] = i;
      cell[1] = j;
      cell[2] = k;
      frac[0] = b.origin[0] - i;
      frac[1] = b.origin[1] - j;
      frac[2] = b.origin[2] - k;
      crossings += marchBands(sim, B, cell, frac, dir, null, share, BURNER_BLACK_TEMPERATURE, 2, dep, b.axis, rec, reach);
      cast += share;
    }
  }
  workArray(sim, "burnerBandEmit", 1, Float64Array)[0] = cast;
  const round = bandApply(sim, dep, null);
  const st = sim.stats;
  st.burnerRadiatedOut += dep.out[0];
  st.radShareNegative += B.shareNegative;
  if (fl) {
    st.burnerRays = (st.burnerRays || 0) + rays;
    st.burnerCrossings = (st.burnerCrossings || 0) + crossings;
  }
  const rr = st.radRoundoff;
  st.radRoundoff = { own: rr.own, deposits: rr.deposits, burner: rr.burner + round };
  if (sim.probe) sim.probe("burnerRays", 1);
}

// ------------------------------------------------------------- gas phase

/** Semi-Lagrangian advection (Algorithm 1 line 20) of velocity, temperature and species. */
function advect(sim, dt) {
  const { grid: g } = sim;
  const { nx, ny, nz, h } = g;
  const s = dt / h;
  const vel = [0, 0, 0];
  const pos = [0, 0, 0];
  // The back-trace reads the velocity of the step's start, not the faces
  // being overwritten.
  const u = copyOf(sim, "u0", sim.u), v = copyOf(sim, "v0", sim.v), w = copyOf(sim, "w0", sim.w);
  const old = { u, v, w };
  // Midpoint (RK2) back-trace in cell units, into `pos` (no allocation), from
  // the velocity (a, b, c) at its start.
  const backFrom = (x, y, z, a, b, c) => {
    const mx = x - 0.5 * s * a, my = y - 0.5 * s * b, mz = z - 0.5 * s * c;
    velocityAt(sim, mx, my, mz, vel, old);
    pos[0] = x - s * vel[0];
    pos[1] = y - s * vel[1];
    pos[2] = z - s * vel[2];
  };
  const back = (x, y, z) => {
    velocityAt(sim, x, y, z, vel, old);
    backFrom(x, y, z, vel[0], vel[1], vel[2]);
  };
  // A back-trace starts at a face or a cell centre, where sampleFace's
  // trilinear weights are 0, 1/2 or 1. Away from the domain's sides (where it
  // clamps) the start's velocity is read here with sampleFace's own products
  // and sums, less the terms it weights 0: the same numbers (but for the sign
  // of an exact zero), three of the seven samples a face takes (2026-11-09).
  const u1 = nx + 1, vk = nx * (ny + 1), wk = nx * ny, uk = (nx + 1) * ny;
  const T = copyOf(sim, "T0", sim.T), Y = copyOf(sim, "Y0", sim.Y);
  // Item 5 (plan 16.61): the intermediate products move as the species do; null when off.
  const Yi = sim.Yi && !(sim.P.conservative > 0) ? copyOf(sim, "Yi0", sim.Yi) : null;
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i <= nx; i += 1) {
        if (i >= 1 && i <= nx - 1 && j <= ny - 2 && k <= nz - 2) {
          const bv = i - 1 + nx * j + vk * k, bw = i - 1 + nx * j + wk * k;
          const v0 = v[bv] * 0.5 + v[bv + 1] * 0.5, v1 = v[bv + nx] * 0.5 + v[bv + nx + 1] * 0.5;
          const w0 = w[bw] * 0.5 + w[bw + 1] * 0.5, w1 = w[bw + wk] * 0.5 + w[bw + wk + 1] * 0.5;
          backFrom(i, j + 0.5, k + 0.5, u[i + u1 * j + uk * k], v0 * 0.5 + v1 * 0.5, w0 * 0.5 + w1 * 0.5);
        } else back(i, j + 0.5, k + 0.5);
        sim.u[uAt(g, i, j, k)] = sampleFace(u, nx + 1, ny, nz, pos[0], pos[1] - 0.5, pos[2] - 0.5);
      }
    }
  }
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j <= ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        if (i <= nx - 2 && j >= 1 && j <= ny - 1 && k <= nz - 2) {
          const bu = i + u1 * (j - 1) + uk * k, bw = i + nx * (j - 1) + wk * k;
          const u0 = u[bu] * 0.5 + u[bu + 1] * 0.5, uu = u[bu + u1] * 0.5 + u[bu + u1 + 1] * 0.5;
          const wv = (w[bw] * 0.5 + w[bw + nx] * 0.5) * 0.5 + (w[bw + wk] * 0.5 + w[bw + wk + nx] * 0.5) * 0.5;
          backFrom(i + 0.5, j, k + 0.5, u0 * 0.5 + uu * 0.5, v[i + nx * j + vk * k], wv);
        } else back(i + 0.5, j, k + 0.5);
        sim.v[vAt(g, i, j, k)] = sampleFace(v, nx, ny + 1, nz, pos[0] - 0.5, pos[1], pos[2] - 0.5);
      }
    }
  }
  for (let k = 0; k <= nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        if (i <= nx - 2 && j <= ny - 2 && k >= 1 && k <= nz - 1) {
          const bu = i + u1 * j + uk * (k - 1), bv = i + nx * j + vk * (k - 1);
          const u0 = u[bu] * 0.5 + u[bu + 1] * 0.5, uu = u[bu + uk] * 0.5 + u[bu + uk + 1] * 0.5;
          const vv = (v[bv] * 0.5 + v[bv + nx] * 0.5) * 0.5 + (v[bv + vk] * 0.5 + v[bv + vk + nx] * 0.5) * 0.5;
          backFrom(i + 0.5, j + 0.5, k, u0 * 0.5 + uu * 0.5, vv, w[i + nx * j + wk * k]);
        } else back(i + 0.5, j + 0.5, k);
        sim.w[wAt(g, i, j, k)] = sampleFace(w, nx, ny, nz + 1, pos[0] - 0.5, pos[1] - 0.5, pos[2]);
      }
    }
  }
  // The gas itself: conserved (proposal F), or the paper's back-traced T and Y.
  if (sim.P.conservative > 0) {
    transportGas(sim, dt, u, v, w);
    return;
  }
  // Temperature and the six species share one back-trace and one set of
  // trilinear weights per cell (as sampleCell computes them).
  const sx = 1, sy = nx, sz = nx * ny;
  const corner = new Int32Array(8);
  const weight = new Float64Array(8);
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        const c = at(g, i, j, k);
        if (sim.kind[c] === SOLID) continue;
        if (i <= nx - 2 && j <= ny - 2 && k <= nz - 2) {
          const bu = i + u1 * j + uk * k, bv = i + nx * j + vk * k, bw = i + nx * j + wk * k;
          backFrom(i + 0.5, j + 0.5, k + 0.5, u[bu] * 0.5 + u[bu + 1] * 0.5, v[bv] * 0.5 + v[bv + nx] * 0.5, w[bw] * 0.5 + w[bw + wk] * 0.5);
        } else back(i + 0.5, j + 0.5, k + 0.5);
        const x = Math.min(Math.max(pos[0] - 0.5, 0), nx - 1.001);
        const y = Math.min(Math.max(pos[1] - 0.5, 0), ny - 1.001);
        const z = Math.min(Math.max(pos[2] - 0.5, 0), nz - 1.001);
        const i0 = Math.floor(x), j0 = Math.floor(y), k0 = Math.floor(z);
        const fx = x - i0, fy = y - j0, fz = z - k0;
        const di = i0 + 1 < nx ? sx : 0, dj = j0 + 1 < ny ? sy : 0, dk = k0 + 1 < nz ? sz : 0;
        const b = i0 + nx * (j0 + ny * k0);
        // Corners inside solids hold no gas (their T and Y are never updated):
        // they get no weight, and the rest are renormalised; a cell whose
        // back-trace lands among solids only keeps its own state (review 1:
        // walls had been an endless source of cool fresh air).
        corner[0] = b; corner[1] = b + di; corner[2] = b + dj; corner[3] = b + dj + di;
        corner[4] = b + dk; corner[5] = b + dk + di; corner[6] = b + dk + dj; corner[7] = b + dk + dj + di;
        weight[0] = (1 - fx) * (1 - fy) * (1 - fz); weight[1] = fx * (1 - fy) * (1 - fz);
        weight[2] = (1 - fx) * fy * (1 - fz); weight[3] = fx * fy * (1 - fz);
        weight[4] = (1 - fx) * (1 - fy) * fz; weight[5] = fx * (1 - fy) * fz;
        weight[6] = (1 - fx) * fy * fz; weight[7] = fx * fy * fz;
        let total = 0;
        for (let q = 0; q < 8; q += 1) {
          if (sim.kind[corner[q]] === SOLID) weight[q] = 0;
          total += weight[q];
        }
        if (!(total > 1e-9)) continue;
        let t = 0;
        for (let q = 0; q < 8; q += 1) t += weight[q] * T[corner[q]];
        sim.T[c] = t / total;
        for (let q = 0; q < NS; q += 1) {
          let acc = 0;
          for (let r = 0; r < 8; r += 1) acc += weight[r] * Y[corner[r] * NS + q];
          sim.Y[c * NS + q] = acc / total;
        }
        if (Yi) {
          for (let q = 0; q < NI; q += 1) {
            let acc = 0;
            for (let r = 0; r < 8; r += 1) acc += weight[r] * Yi[corner[r] * NI + q];
            sim.Yi[c * NI + q] = acc / total;
          }
        }
      }
    }
  }
}

/**
 * The gas's transport (proposal F): its density and its species' densities
 * move through the faces by the step's starting flow, one sweep along each
 * axis in turn. A face carries its upwind cell's density and mass fractions,
 * plus a van Leer limited slope where the Courant number leaves room (van
 * Leer 1974). Density, not T, is what mixes: gases mix by volume at constant
 * pressure, and averaging T made heat (F6). Each cell takes the flux
 * difference and gives back its own density times the faces' divergence,
 * the advective form d rho / dt + u . grad rho = 0 in fluxes: a uniform gas
 * stays uniform whatever divergence the projection leaves (with T following
 * the density, the fully conservative form turned that remainder into hot
 * and cold spots), the heat sources' own thinning of the gas they heat is
 * not taken twice, and where the flow is divergence-free no mass is made or
 * lost. Outside the domain is still ambient air; the ground and the faces of
 * solids carry nothing. T follows from the density by the gas law.
 */
function transportGas(sim, dt, u, v, w) {
  superbee = sim.P.fluxLimiter > 0;
  const conserve = sim.P.conserveMass > 0;
  const { grid: g } = sim;
  const { nx, ny, nz, h } = g;
  const N = sim.N;
  const kind = sim.kind;
  const rho = workArray(sim, "gasRho", N, Float64Array);
  const Y = workArray(sim, "gasY", N * NS, Float64Array);
  const dm = workArray(sim, "gasDm", N, Float64Array);
  const dY = workArray(sim, "gasDY", N * NS, Float64Array);
  const dd = workArray(sim, "gasDiv", N, Float64Array);
  // The densities at the start: each sweep gives back these times its faces'
  // divergence, so that over the three sweeps the divergence-free part of the
  // flow gives back nothing (the current density would leave a splitting
  // error, 5 % of the heat in the sealed box's mixing).
  const rho0 = workArray(sim, "gasRho0", N, Float64Array);
  const ry0 = workArray(sim, "gasRY0", N * NS, Float64Array);
  // Conservative mode: carry specific enthalpy h = cp T beside Y so uniform gas stays at uniform T
  // even with residual div(u), while conserving total mass, species masses and gas enthalpy.
  const H = conserve ? workArray(sim, "gasH", N, Float64Array) : null;
  const dH = conserve ? workArray(sim, "gasDH", N, Float64Array) : null;
  // Item 5 (plan 16.61): the intermediate products' parts, moved as the species are (none outside the domain); null when off.
  const X = sim.Yi ? workArray(sim, "gasX", N * NI, Float64Array) : null;
  const dX = X ? workArray(sim, "gasDX", N * NI, Float64Array) : null;
  const rx0 = X ? workArray(sim, "gasRX0", N * NI, Float64Array) : null;
  const fx = new Float64Array(NI);
  for (let c = 0; c < N; c += 1) {
    if (kind[c] === SOLID) continue;
    rho[c] = rho0[c] = conserve ? sim.rho[c] : gasDensity(sim.T[c], sim.Y, c * NS) * zonePressure(sim, c);
    if (H) H[c] = mixtureCp(sim.Y, c * NS) * sim.T[c];
    for (let q = 0; q < NS; q += 1) {
      Y[c * NS + q] = sim.Y[c * NS + q];
      ry0[c * NS + q] = rho[c] * Y[c * NS + q];
    }
    if (X) {
      for (let q = 0; q < NI; q += 1) {
        X[c * NI + q] = sim.Yi[c * NI + q];
        rx0[c * NI + q] = rho[c] * X[c * NI + q];
      }
    }
  }
  const rhoA = sim.rho0;
  const hA = CP_AIR * sim.P.ambient;
  const yA = new Float64Array(NS);
  yA[SPECIES.O2] = Y_O2_AIR;
  const s = dt / h;
  const fy = new Float64Array(NS);
  // The fuel vapour's kind follows its fuel under conserveMass > 0 (2026-12-06; found by an independent
  // mutation check): with a burner vapour kind (burnerVapour or les), a cell takes the kind of its largest
  // fuel inflow of the unsplit substep when that inflow is more than half its fuel after it. Gated to
  // conserveMass > 0 so conserveMass === 0 behaves identically to 3755a0b.
  const tag = conserve && sim.burner && sim.burner.vapourKind !== undefined && sim.fuelVapourKind ? sim.fuelVapourKind : null;
  const nKinds = tag ? sim.fuels.length : 0;
  const inFuel = tag ? workArray(sim, "tagInFuel", N * nKinds, Float64Array) : null;
  // Fan boundary scalar transport (TASK-037 Step 2): solid-adjacent fan faces
  // are skipped by the open-cell loops above (`from === -2 || to === -2`), so
  // active fan faces move gas, species, and enthalpy explicitly by upwind donor
  // flux and tally exact mass/heat/species budgets on sim.stats. Zero work when
  // sim.fans is null.
  const fanZones = sim.fans ? zoneState(sim) : null;
  const applyFanFlux = (axisFilter, sAxis, track) => {
    const F = sim.fans;
    if (!F) return;
    const outM = track ? track.outM : null;
    const outY = track ? track.outY : null;
    const outN2 = track ? track.outN2 : null;
    const outX = track ? track.outX : null;
    const stats = sim.stats;
    for (let fIdx = 0; fIdx < F.list.length; fIdx += 1) {
      const fan = F.list[fIdx];
      const { cells: fCells, axis: fAxis, sign: fSign, faceIdx: fFace } = fan;
      for (let q = 0; q < fCells.length; q += 1) {
        const ax = fAxis[q];
        if (axisFilter >= 0 && ax !== axisFilter) continue;
        const c = fCells[q];
        if (kind[c] === SOLID) continue;
        const vf = ax === 0 ? u[fFace[q]] : ax === 1 ? v[fFace[q]] : w[fFace[q]];
        if (vf === 0) continue;
        const vOut = fSign[q] * vf; // > 0 extract out of gas cell c, < 0 supply into c
        const rawC = Math.abs(vOut) * sAxis;
        if (rawC > 1) stats.courantClamped += 1;
        const courant = Math.min(1, rawC);
        if (!conserve) dd[c] += vOut > 0 ? courant : -courant;
        if (vOut > 0) {
          const m = courant * rho[c];
          dm[c] -= m;
          let sumFy = 0;
          for (let sp = 0; sp < NS; sp += 1) {
            const fyq = m * Y[c * NS + sp];
            dY[c * NS + sp] -= fyq;
            sumFy += fyq;
            stats.fanSpeciesOut[sp] += fyq * sim.V;
            if (outY) outY[c * NS + sp] += fyq;
          }
          if (X) {
            for (let sp = 0; sp < NI; sp += 1) {
              const fxq = m * X[c * NI + sp];
              dX[c * NI + sp] -= fxq;
              if (outX) outX[c * NI + sp] += fxq;
            }
          }
          const cpC = mixtureCp(Y, c * NS);
          let Tc;
          if (H) {
            dH[c] -= m * H[c];
            Tc = H[c] / cpC;
          } else {
            Tc = (gasDensity(1, Y, c * NS) * zonePressure(sim, c)) / rho[c];
          }
          if (outM) {
            outM[c] += m;
            outN2[c] += m - sumFy;
          }
          const dmZone = m * sim.V;
          if (fanZones && fanZones.cell[c] >= 0) {
            fanZones.mass[fanZones.cell[c]] = Math.max(1e-12, fanZones.mass[fanZones.cell[c]] - dmZone);
          }
          stats.fanMassOut += dmZone;
          stats.fanVolumeOut += courant * sim.V;
          stats.fanHeatOut += dmZone * cpC * (Tc - sim.P.ambient);
          stats.fanSootOut += dmZone * Y[c * NS + SPECIES.SOOT];
        } else {
          const m = courant * rhoA;
          dm[c] += m;
          const fyO2 = m * Y_O2_AIR;
          dY[c * NS + SPECIES.O2] += fyO2;
          if (H) dH[c] += m * hA;
          const dmZone = m * sim.V;
          if (fanZones && fanZones.cell[c] >= 0) {
            fanZones.mass[fanZones.cell[c]] += dmZone;
          }
          stats.fanMassOut -= dmZone;
          stats.fanVolumeOut -= courant * sim.V;
          stats.fanSpeciesOut[SPECIES.O2] -= fyO2 * sim.V;
        }
      }
    }
  };
  // One sweep along an axis: n cells along it, stride `step` between them,
  // `lines` the first cells of the lines, `vel(line, a)` the flow through the
  // face before cell a of the line (a from 0 to n).
  const sweep = (n, stride, lines, vel, ground, axis) => {
    dm.fill(0);
    dY.fill(0);
    if (dH) dH.fill(0);
    if (dX) dX.fill(0);
    dd.fill(0);
    for (let l = 0; l < lines.length; l += 1) {
      const base = lines[l];
      // A cell along the line: -1 outside the domain (ambient air), -2 a solid.
      const cellAt = (a) => (a < 0 || a >= n ? -1 : kind[base + a * stride] === SOLID ? -2 : base + a * stride);
      const r = (c) => (c === -1 ? rhoA : rho[c]);
      for (let a = 0; a <= n; a += 1) {
        if (a === 0 && ground) continue;
        const vf = vel(l, a);
        if (vf === 0) continue;
        const from = vf > 0 ? cellAt(a - 1) : cellAt(a);
        const to = vf > 0 ? cellAt(a) : cellAt(a - 1);
        if (from === -2 || to === -2) continue;
        const back = vf > 0 ? cellAt(a - 2) : cellAt(a + 1);
        const courant = Math.min(1, Math.abs(vf) * s);
        // Faces moving more than a cell a step (the cut steps' cap of 8 can leave some on fine grids): counted, so a budget can see them.
        if (Math.abs(vf) * s > 1) sim.stats.courantClamped += 1;
        // The face's flow out of the cell before it and into the cell after.
        const out = vf > 0 ? courant : -courant;
        const left = cellAt(a - 1), right = cellAt(a);
        if (left >= 0) dd[left] += out;
        if (right >= 0) dd[right] -= out;
        // The face's density: the donor's, with a limited slope towards the acceptor.
        const rd = r(from), ra = r(to);
        let rf = rd;
        if (back !== -2) {
          const dr = ra - rd;
          if (dr !== 0) {
            const q = (rd - r(back)) / dr;
            rf += 0.5 * limiter(q) * (1 - courant) * dr;
          }
        }
        const m = courant * rf; // mass through the face, per unit cell volume
        for (let q = 0; q < NS; q += 1) {
          const yd = from === -1 ? yA[q] : Y[from * NS + q];
          const ya = to === -1 ? yA[q] : Y[to * NS + q];
          let yf = yd;
          if (back !== -2) {
            const dy = ya - yd;
            if (dy !== 0) {
              const yb = back === -1 ? yA[q] : Y[back * NS + q];
              const t = (yd - yb) / dy;
              yf += 0.5 * limiter(t) * (1 - courant) * dy;
            }
          }
          fy[q] = m * yf;
        }
        if (X) {
          for (let q = 0; q < NI; q += 1) {
            const yd = from === -1 ? 0 : X[from * NI + q];
            const ya = to === -1 ? 0 : X[to * NI + q];
            let yf = yd;
            if (back !== -2) {
              const dy = ya - yd;
              if (dy !== 0) {
                const yb = back === -1 ? 0 : X[back * NI + q];
                const t = (yd - yb) / dy;
                yf += 0.5 * limiter(t) * (1 - courant) * dy;
              }
            }
            fx[q] = m * yf;
          }
          if (from >= 0) for (let q = 0; q < NI; q += 1) dX[from * NI + q] -= fx[q];
          if (to >= 0) for (let q = 0; q < NI; q += 1) dX[to * NI + q] += fx[q];
        }
        if (H) {
          const hd = from === -1 ? hA : H[from];
          const ha = to === -1 ? hA : H[to];
          let hf = hd;
          if (back !== -2) {
            const dh = ha - hd;
            if (dh !== 0) {
              const hb = back === -1 ? hA : H[back];
              const t = (hd - hb) / dh;
              hf += 0.5 * limiter(t) * (1 - courant) * dh;
            }
          }
          const fh = m * hf;
          if (from >= 0) dH[from] -= fh;
          if (to >= 0) dH[to] += fh;
        }
        if (from >= 0) {
          dm[from] -= m;
          for (let q = 0; q < NS; q += 1) dY[from * NS + q] -= fy[q];
        }
        if (to >= 0) {
          dm[to] += m;
          for (let q = 0; q < NS; q += 1) dY[to * NS + q] += fy[q];
        }
      }
    }
    if (sim.fans) applyFanFlux(axis, s, null);
    for (let c = 0; c < N; c += 1) {
      if (kind[c] === SOLID) continue;
      const before = rho[c];
      let after = before + dm[c] + (conserve ? 0 : rho0[c] * dd[c]);
      // A cell emptied faster than it fills (two faces out at Courant
      // numbers summing past 1): kept at a hundredth of ambient, the mass
      // added counted, so that a budget can see it.
      if (after < 0.01 * rhoA) {
        sim.stats.massFloor += (0.01 * rhoA - after) * sim.V;
        after = 0.01 * rhoA;
      }
      for (let q = 0; q < NS; q += 1) {
        const y = Y[c * NS + q];
        Y[c * NS + q] = Math.min(1, Math.max(0, (before * y + (conserve ? 0 : ry0[c * NS + q] * dd[c]) + dY[c * NS + q]) / after));
      }
      if (X) for (let q = 0; q < NI; q += 1) X[c * NI + q] = Math.min(1, Math.max(0, (before * X[c * NI + q] + (conserve ? 0 : rx0[c * NI + q] * dd[c]) + dX[c * NI + q]) / after));
      if (H) H[c] = (before * H[c] + dH[c]) / after;
      rho[c] = after;
    }
  };
  // Unsplit 3D conservative transport (conserveMass > 0): accumulate X, Y and Z face fluxes
  // simultaneously from the substep's starting (rho, Y, H, X) so uniform divergence-free 3D flows
  // turning a corner stay free-stream preserving (zero operator-splitting density pile-up).
  // Internal substeps keep every cell's outgoing Courant sum <= 0.85 so upwind is unconditionally
  // positive; whenever 2nd-order van Leer fluxes would over-drain a cell's mass or any species
  // (including N2), a per-cell conservative blend factor theta in [0, 1] blends that cell's outgoing
  // faces toward upwind so exact conservation and positivity hold with zero clamping.
  const accumUnsplit = (n, stride, lines, vel, ground, sSub, track, theta) => {
    const outM = track ? track.outM : null;
    const outY = track ? track.outY : null;
    const outN2 = track ? track.outN2 : null;
    const outX = track ? track.outX : null;
    for (let l = 0; l < lines.length; l += 1) {
      const base = lines[l];
      const cellAt = (a) => (a < 0 || a >= n ? -1 : kind[base + a * stride] === SOLID ? -2 : base + a * stride);
      const r = (c) => (c === -1 ? rhoA : rho[c]);
      for (let a = 0; a <= n; a += 1) {
        if (a === 0 && ground) continue;
        const vf = vel(l, a);
        if (vf === 0) continue;
        const from = vf > 0 ? cellAt(a - 1) : cellAt(a);
        const to = vf > 0 ? cellAt(a) : cellAt(a - 1);
        if (from === -2 || to === -2) continue;
        const back = vf > 0 ? cellAt(a - 2) : cellAt(a + 1);
        const courant = Math.min(1, Math.abs(vf) * sSub);
        if (!theta && Math.abs(vf) * sSub > 1) sim.stats.courantClamped += 1;
        const th = theta && from >= 0 ? theta[from] : 1;
        const rd = r(from), ra = r(to);
        const mLo = courant * rd;
        let rf = rd;
        if (th > 0 && back !== -2) {
          const dr = ra - rd;
          if (dr !== 0) {
            const q = (rd - r(back)) / dr;
            rf += 0.5 * limiter(q) * (1 - courant) * dr;
          }
        }
        const mHi = courant * rf;
        const m = th < 1 ? mLo + th * (mHi - mLo) : mHi;
        let sumFy = 0;
        for (let q = 0; q < NS; q += 1) {
          const yd = from === -1 ? yA[q] : Y[from * NS + q];
          const ya = to === -1 ? yA[q] : Y[to * NS + q];
          let yf = yd;
          if (th > 0 && back !== -2) {
            const dy = ya - yd;
            if (dy !== 0) {
              const yb = back === -1 ? yA[q] : Y[back * NS + q];
              const t = (yd - yb) / dy;
              yf += 0.5 * limiter(t) * (1 - courant) * dy;
            }
          }
          const fyLo = mLo * yd;
          const fyHi = mHi * yf;
          fy[q] = th < 1 ? fyLo + th * (fyHi - fyLo) : fyHi;
          sumFy += fy[q];
        }
        if (X) {
          for (let q = 0; q < NI; q += 1) {
            const yd = from === -1 ? 0 : X[from * NI + q];
            const ya = to === -1 ? 0 : X[to * NI + q];
            let yf = yd;
            if (th > 0 && back !== -2) {
              const dy = ya - yd;
              if (dy !== 0) {
                const yb = back === -1 ? 0 : X[back * NI + q];
                const t = (yd - yb) / dy;
                yf += 0.5 * limiter(t) * (1 - courant) * dy;
              }
            }
            const fxLo = mLo * yd;
            const fxHi = mHi * yf;
            fx[q] = th < 1 ? fxLo + th * (fxHi - fxLo) : fxHi;
          }
          if (from >= 0) {
            for (let q = 0; q < NI; q += 1) {
              dX[from * NI + q] -= fx[q];
              if (outX) outX[from * NI + q] += fx[q];
            }
          }
          if (to >= 0) for (let q = 0; q < NI; q += 1) dX[to * NI + q] += fx[q];
        }
        {
          const hd = from === -1 ? hA : H[from];
          const ha = to === -1 ? hA : H[to];
          let hf = hd;
          if (th > 0 && back !== -2) {
            const dh = ha - hd;
            if (dh !== 0) {
              const hb = back === -1 ? hA : H[back];
              const t = (hd - hb) / dh;
              hf += 0.5 * limiter(t) * (1 - courant) * dh;
            }
          }
          const fhLo = mLo * hd;
          const fhHi = mHi * hf;
          const fh = th < 1 ? fhLo + th * (fhHi - fhLo) : fhHi;
          if (from >= 0) dH[from] -= fh;
          if (to >= 0) dH[to] += fh;
          if (from >= 0 && to === -1) sim.stats.shellHeat += (fh - m * hA) * sim.V;
        }
        if (from >= 0) {
          dm[from] -= m;
          for (let q = 0; q < NS; q += 1) dY[from * NS + q] -= fy[q];
          if (to === -1) sim.stats.sootLeft += fy[SPECIES.SOOT] * sim.V;
          if (outM) {
            outM[from] += m;
            for (let q = 0; q < NS; q += 1) outY[from * NS + q] += fy[q];
            outN2[from] += m - sumFy;
          }
        }
        if (to >= 0) {
          dm[to] += m;
          for (let q = 0; q < NS; q += 1) dY[to * NS + q] += fy[q];
          if (inFuel && from >= 0 && fy[SPECIES.FUEL] > 0) inFuel[to * nKinds + tag[from]] += fy[SPECIES.FUEL];
        }
      }
    }
  };
  const xLines = [], yLines = [], zLines = [];
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) xLines.push(nx * (j + ny * k));
  for (let k = 0; k < nz; k += 1) for (let i = 0; i < nx; i += 1) yLines.push(i + nx * ny * k);
  for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) zLines.push(i + nx * j);
  if (conserve) {
    const outC = workArray(sim, "gasOutC", N, Float64Array);
    outC.fill(0);
    const addOutC = (n, stride, lines, vel, ground) => {
      for (let l = 0; l < lines.length; l += 1) {
        const base = lines[l];
        const cellAt = (a) => (a < 0 || a >= n ? -1 : kind[base + a * stride] === SOLID ? -2 : base + a * stride);
        for (let a = 0; a <= n; a += 1) {
          if (a === 0 && ground) continue;
          const vf = vel(l, a);
          if (vf === 0) continue;
          const from = vf > 0 ? cellAt(a - 1) : cellAt(a);
          const to = vf > 0 ? cellAt(a) : cellAt(a - 1);
          if (from === -2 || to === -2) continue;
          if (from >= 0) outC[from] += Math.abs(vf) * s;
        }
      }
    };
    const uVel = (l, a) => u[a + (nx + 1) * l];
    const vVel = (l, a) => {
      const i = l % nx, k = Math.floor(l / nx);
      return v[i + nx * (a + (ny + 1) * k)];
    };
    const wVel = (l, a) => w[l + nx * ny * a];
    addOutC(nx, 1, xLines, uVel, false);
    addOutC(ny, nx, yLines, vVel, true);
    addOutC(nz, nx * ny, zLines, wVel, false);
    if (sim.fans) {
      for (const fan of sim.fans.list) {
        const { cells: fCells, axis: fAxis, sign: fSign, faceIdx: fFace } = fan;
        for (let q = 0; q < fCells.length; q += 1) {
          const c = fCells[q];
          if (kind[c] === SOLID) continue;
          const ax = fAxis[q];
          const vf = ax === 0 ? u[fFace[q]] : ax === 1 ? v[fFace[q]] : w[fFace[q]];
          const vOut = fSign[q] * vf;
          if (vOut > 0) outC[c] += vOut * s;
        }
      }
    }
    let maxOutC = 0;
    for (let c = 0; c < N; c += 1) if (outC[c] > maxOutC) maxOutC = outC[c];
    const nSub = Math.max(1, Math.ceil(maxOutC / 0.85));
    const sSub = s / nSub;
    if (nSub > 1) for (let c = 0; c < N; c += 1) outC[c] /= nSub;
    const track = {
      outM: workArray(sim, "gasOutM", N, Float64Array),
      outY: workArray(sim, "gasOutY", N * NS, Float64Array),
      outN2: workArray(sim, "gasOutN2", N, Float64Array),
      outX: X ? workArray(sim, "gasOutX", N * NI, Float64Array) : null,
    };
    const theta = workArray(sim, "gasTheta", N, Float64Array);
    const bad = [];
    const runAll = (tr) => {
      if (inFuel) inFuel.fill(0);
      dm.fill(0);
      dY.fill(0);
      dH.fill(0);
      if (dX) dX.fill(0);
      tr.outM.fill(0);
      tr.outY.fill(0);
      tr.outN2.fill(0);
      if (tr.outX) tr.outX.fill(0);
      accumUnsplit(nx, 1, xLines, uVel, false, sSub, tr, null);
      accumUnsplit(ny, nx, yLines, vVel, true, sSub, tr, null);
      accumUnsplit(nz, nx * ny, zLines, wVel, false, sSub, tr, null);
      if (sim.fans) applyFanFlux(-1, sSub, tr);
    };
    // Sparse positivity correction: only revisit outgoing faces of cells whose theta < 1,
    // adjusting their fluxes by (1 - theta) * (lo - hi) = exact blend lo + theta * (hi - lo).
    const correctFace = (from, to, back, vf, wgt) => {
      const courant = Math.min(1, Math.abs(vf) * sSub);
      const rd = rho[from], ra = to === -1 ? rhoA : rho[to];
      const mLo = courant * rd;
      let rf = rd;
      if (back !== -2) {
        const dr = ra - rd;
        if (dr !== 0) {
          const rb = back === -1 ? rhoA : rho[back];
          rf += 0.5 * limiter((rd - rb) / dr) * (1 - courant) * dr;
        }
      }
      const mHi = courant * rf;
      const dM = wgt * (mLo - mHi);
      dm[from] -= dM;
      if (to >= 0) dm[to] += dM;
      for (let q = 0; q < NS; q += 1) {
        const yd = Y[from * NS + q], ya = to === -1 ? yA[q] : Y[to * NS + q];
        let yf = yd;
        if (back !== -2) {
          const dy = ya - yd;
          if (dy !== 0) {
            const yb = back === -1 ? yA[q] : Y[back * NS + q];
            yf += 0.5 * limiter((yd - yb) / dy) * (1 - courant) * dy;
          }
        }
        const dYq = wgt * (mLo * yd - mHi * yf);
        dY[from * NS + q] -= dYq;
        if (to >= 0) {
          dY[to * NS + q] += dYq;
          if (inFuel && q === SPECIES.FUEL) inFuel[to * nKinds + tag[from]] += dYq;
        } else if (q === SPECIES.SOOT) {
          sim.stats.sootLeft += dYq * sim.V;
        }
      }
      if (X) {
        for (let q = 0; q < NI; q += 1) {
          const yd = X[from * NI + q], ya = to === -1 ? 0 : X[to * NI + q];
          let yf = yd;
          if (back !== -2) {
            const dy = ya - yd;
            if (dy !== 0) {
              const yb = back === -1 ? 0 : X[back * NI + q];
              yf += 0.5 * limiter((yd - yb) / dy) * (1 - courant) * dy;
            }
          }
          const dXq = wgt * (mLo * yd - mHi * yf);
          dX[from * NI + q] -= dXq;
          if (to >= 0) dX[to * NI + q] += dXq;
        }
      }
      const hd = H[from], ha = to === -1 ? hA : H[to];
      let hf = hd;
      if (back !== -2) {
        const dh = ha - hd;
        if (dh !== 0) {
          const hb = back === -1 ? hA : H[back];
          hf += 0.5 * limiter((hd - hb) / dh) * (1 - courant) * dh;
        }
      }
      const dHq = wgt * (mLo * hd - mHi * hf);
      dH[from] -= dHq;
      if (to >= 0) dH[to] += dHq;
      else sim.stats.shellHeat += (dHq - dM * hA) * sim.V;
    };
    const cellRel = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz ? -1 : kind[i + nx * (j + ny * k)] === SOLID ? -2 : i + nx * (j + ny * k));
    const tighten = (cur, Q, outLo, outHi) => {
      const cap = (1 - 1e-12) * Q;
      if (!(outHi > cap)) return cur;
      if (!(cap > outLo)) return 0;
      const denom = outHi - outLo;
      return denom > 0 ? Math.min(cur, Math.max(0, (cap - outLo) / denom)) : 0;
    };
    for (let sub = 0; sub < nSub; sub += 1) {
      runAll(track);
      bad.length = 0;
      for (let c = 0; c < N; c += 1) {
        if (kind[c] === SOLID) { theta[c] = 1; continue; }
        const oc = outC[c];
        const rc = rho[c];
        let th = tighten(1, rc, oc * rc, track.outM[c]);
        let sumY = 0;
        for (let q = 0; q < NS; q += 1) {
          const yq = Y[c * NS + q];
          sumY += yq;
          const Q = rc * yq;
          th = tighten(th, Q, oc * Q, track.outY[c * NS + q]);
        }
        const yN2 = Math.max(0, 1 - sumY);
        th = tighten(th, rc * yN2, oc * rc * yN2, track.outN2[c]);
        if (X) {
          for (let q = 0; q < NI; q += 1) {
            const Q = rc * X[c * NI + q];
            th = tighten(th, Q, oc * Q, track.outX[c * NI + q]);
          }
        }
        theta[c] = th;
        if (th < 1) bad.push(c);
      }
      for (let b = 0; b < bad.length; b += 1) {
        const c = bad[b], wgt = 1 - theta[c];
        const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
        const uHi = u[i + 1 + (nx + 1) * (j + ny * k)];
        if (uHi > 0) { const to = cellRel(i + 1, j, k); if (to !== -2) correctFace(c, to, cellRel(i - 1, j, k), uHi, wgt); }
        const uLo = u[i + (nx + 1) * (j + ny * k)];
        if (uLo < 0) { const to = cellRel(i - 1, j, k); if (to !== -2) correctFace(c, to, cellRel(i + 1, j, k), uLo, wgt); }
        const vHi = v[i + nx * (j + 1 + (ny + 1) * k)];
        if (vHi > 0) { const to = cellRel(i, j + 1, k); if (to !== -2) correctFace(c, to, cellRel(i, j - 1, k), vHi, wgt); }
        if (j > 0) {
          const vLo = v[i + nx * (j + (ny + 1) * k)];
          if (vLo < 0) { const to = cellRel(i, j - 1, k); if (to !== -2) correctFace(c, to, cellRel(i, j + 1, k), vLo, wgt); }
        }
        const wHi = w[i + nx * (j + ny * (k + 1))];
        if (wHi > 0) { const to = cellRel(i, j, k + 1); if (to !== -2) correctFace(c, to, cellRel(i, j, k - 1), wHi, wgt); }
        const wLo = w[i + nx * (j + ny * k)];
        if (wLo < 0) { const to = cellRel(i, j, k - 1); if (to !== -2) correctFace(c, to, cellRel(i, j, k + 1), wLo, wgt); }
      }
      for (let c = 0; c < N; c += 1) {
        if (kind[c] === SOLID) continue;
        const before = rho[c];
        let after = before + dm[c];
        if (after < 0.01 * rhoA) {
          sim.stats.massFloor += (0.01 * rhoA - after) * sim.V;
          after = 0.01 * rhoA;
        }
        for (let q = 0; q < NS; q += 1) Y[c * NS + q] = Math.min(1, Math.max(0, (before * Y[c * NS + q] + dY[c * NS + q]) / after));
        if (X) for (let q = 0; q < NI; q += 1) X[c * NI + q] = Math.min(1, Math.max(0, (before * X[c * NI + q] + dX[c * NI + q]) / after));
        H[c] = (before * H[c] + dH[c]) / after;
        rho[c] = after;
        if (inFuel) {
          let best = 0, bestK = tag[c];
          const base = c * nKinds;
          for (let k = 0; k < nKinds; k += 1) {
            if (inFuel[base + k] > best) { best = inFuel[base + k]; bestK = k; }
          }
          if (best > 0 && bestK !== tag[c] && best > 0.5 * after * Y[c * NS + SPECIES.FUEL]) tag[c] = bestK;
        }
      }
    }
  } else {
  const sweepX = () => sweep(nx, 1, xLines, (l, a) => u[a + (nx + 1) * l], false, 0);
  const sweepY = () =>
    sweep(ny, nx, yLines, (l, a) => {
      const i = l % nx, k = Math.floor(l / nx);
      return v[i + nx * (a + (ny + 1) * k)];
    }, true, 1);
  const sweepZ = () => sweep(nz, nx * ny, zLines, (l, a) => w[l + nx * ny * a], false, 2);
  // x, y, z on even steps and z, y, x on odd ones: a fixed order favoured the
  // first axis swept (15 % in a ceiling jet's rise, review 2026-11-12).
  if (sim.steps % 2 === 0) {
    sweepX();
    sweepY();
    sweepZ();
  } else {
    sweepZ();
    sweepY();
    sweepX();
  }
  }
  for (let c = 0; c < N; c += 1) {
    if (kind[c] === SOLID) continue;
    for (let q = 0; q < NS; q += 1) sim.Y[c * NS + q] = Y[c * NS + q];
    if (X) for (let q = 0; q < NI; q += 1) sim.Yi[c * NI + q] = X[c * NI + q];
    if (conserve) {
      sim.rho[c] = rho[c];
      sim.T[c] = Math.max(50, H[c] / mixtureCp(sim.Y, c * NS));
    } else {
      sim.T[c] = (gasDensity(1, sim.Y, c * NS) * zonePressure(sim, c)) / rho[c];
    }
  }
}

/**
 * Buoyancy (Algorithm 1 line 21): Eq. 6's body force (1 - rho_0 / rho) g on
 * the vertical faces, g pointing down, so gas lighter than the ambient rises
 * with acceleration (rho_0 / rho - 1) |g|.
 */
function buoyancy(sim, dt) {
  const { grid: g, P } = sim;
  const eos = P.conserveMass > 0;
  for (let k = 0; k < g.nz; k += 1) {
    for (let j = 1; j < g.ny; j += 1) {
      for (let i = 0; i < g.nx; i += 1) {
        const a = at(g, i, j - 1, k), b = at(g, i, j, k);
        if (sim.kind[a] === SOLID || sim.kind[b] === SOLID) continue;
        // In conserveMass mode, compute buoyancy from the thermal/composition EOS density so unconverged
        // projection residuals in sim.rho do not create spurious gravity waves in ambient air.
        const pi = zonePressure(sim, a);
        const r = eos ? 0.5 * (gasDensity(sim.T[a], sim.Y, a * NS) + gasDensity(sim.T[b], sim.Y, b * NS)) * pi : 0.5 * (sim.rho[a] + sim.rho[b]);
        // In a pressure zone, against the zone's own ambient density (its gas at its pressure and the ambient temperature).
        sim.v[vAt(g, i, j, k)] += dt * P.gravity * ((sim.rho0 * pi) / r - 1);
      }
    }
  }
}

/** Vorticity confinement (Algorithm 1 line 22; Fedkiw, Stam and Jensen 2001). */
function vorticityConfinement(sim, dt) {
  const { grid: g, P } = sim;
  if (!(P.vorticity > 0) || P.les > 0) return;
  const { nx, ny, nz, h } = g;
  const N = sim.N;
  const wallFree = P.confinementWallFree > 0;
  const stable = P.confinementStable > 0;
  const wx = workArray(sim, "wx", N), wy = workArray(sim, "wy", N), wz = workArray(sim, "wz", N), mag = workArray(sim, "mag", N);
  mag.fill(0);
  // Cell-centred velocity: the mean of each cell's two faces per axis.
  const cu = workArray(sim, "cu", N), cv = workArray(sim, "cv", N), cw = workArray(sim, "cw", N);
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        const c = at(g, i, j, k);
        cu[c] = 0.5 * (sim.u[uAt(g, i, j, k)] + sim.u[uAt(g, i + 1, j, k)]);
        cv[c] = 0.5 * (sim.v[vAt(g, i, j, k)] + sim.v[vAt(g, i, j + 1, k)]);
        cw[c] = 0.5 * (sim.w[wAt(g, i, j, k)] + sim.w[wAt(g, i, j, k + 1)]);
      }
    }
  }
  const fields = [cu, cv, cw];
  const vel = (i, j, k, a) => fields[a][at(g, i, j, k)];
  for (let k = 1; k < nz - 1; k += 1) {
    for (let j = 1; j < ny - 1; j += 1) {
      for (let i = 1; i < nx - 1; i += 1) {
        const c = at(g, i, j, k);
        if (sim.kind[c] === SOLID) continue;
        wx[c] = (vel(i, j + 1, k, 2) - vel(i, j - 1, k, 2) - vel(i, j, k + 1, 1) + vel(i, j, k - 1, 1)) / (2 * h);
        wy[c] = (vel(i, j, k + 1, 0) - vel(i, j, k - 1, 0) - vel(i + 1, j, k, 2) + vel(i - 1, j, k, 2)) / (2 * h);
        wz[c] = (vel(i + 1, j, k, 1) - vel(i - 1, j, k, 1) - vel(i, j + 1, k, 0) + vel(i, j - 1, k, 0)) / (2 * h);
        mag[c] = Math.hypot(wx[c], wy[c], wz[c]);
      }
    }
  }
  for (let k = 2; k < nz - 2; k += 1) {
    for (let j = 2; j < ny - 2; j += 1) {
      for (let i = 2; i < nx - 2; i += 1) {
        const c = at(g, i, j, k);
        if (sim.kind[c] === SOLID || !(mag[c] > 0)) continue;
        if (stable) {
          // The gradient Richardson number over the cell (centred differences in the vertical).
          const up = c + nx, dn = c - nx;
          const dTdy = (sim.T[up] - sim.T[dn]) / (2 * h);
          // The shear is the whole vorticity's square, |omega|^2: a plume's (horizontal changes of its rising
          // speed) counts, so a plume crossing a hot layer keeps its confinement.
          if (dTdy > 0 && (Math.abs(P.gravity) / sim.T[c]) * dTdy > 0.25 * mag[c] * mag[c]) continue;
        }
        if (wallFree && (sim.kind[c - 1] === SOLID || sim.kind[c + 1] === SOLID || sim.kind[c - nx] === SOLID || sim.kind[c + nx] === SOLID || sim.kind[c - nx * ny] === SOLID || sim.kind[c + nx * ny] === SOLID)) continue;
        let Nx = (mag[at(g, i + 1, j, k)] - mag[at(g, i - 1, j, k)]) / (2 * h);
        let Ny = (mag[at(g, i, j + 1, k)] - mag[at(g, i, j - 1, k)]) / (2 * h);
        let Nz = (mag[at(g, i, j, k + 1)] - mag[at(g, i, j, k - 1)]) / (2 * h);
        const len = Math.hypot(Nx, Ny, Nz);
        if (!(len > 1e-9)) continue;
        Nx /= len;
        Ny /= len;
        Nz /= len;
        const f = P.vorticity * h * dt;
        const fx = f * (Ny * wz[c] - Nz * wy[c]);
        const fy = f * (Nz * wx[c] - Nx * wz[c]);
        const fz = f * (Nx * wy[c] - Ny * wx[c]);
        sim.u[uAt(g, i, j, k)] += 0.5 * fx;
        sim.u[uAt(g, i + 1, j, k)] += 0.5 * fx;
        sim.v[vAt(g, i, j, k)] += 0.5 * fy;
        sim.v[vAt(g, i, j + 1, k)] += 0.5 * fy;
        sim.w[wAt(g, i, j, k)] += 0.5 * fz;
        sim.w[wAt(g, i, j, k + 1)] += 0.5 * fz;
      }
    }
  }
}

/**
 * Running ventilation (sim.ducts, from ductsFor): each system's air terminals
 * swap a share of their cell's gas with the system's ducts, taken as one
 * well-mixed volume. A terminal draws f = Q dt / V of its cell's gas, mass
 * m_t = f rho_t V, and gets the same mass of the system's mixture back, so
 * each species and the heat (as m T) are conserved over each system, and
 * smoke drawn in at one terminal comes out at all of them. Not the paper's:
 * Flamescapes and Fire-X model no ducts (DuctMixing.lean proves the sums).
 */
export function ducts(sim, dt) {
  const D = sim.ducts;
  if (!D) return;
  const f = Math.min(1, (D.flow * dt) / sim.V);
  if (!(f > 0)) return;
  const S = D.systems;
  const mass = new Float64Array(S), heat = new Float64Array(S), species = new Float64Array(S * NS);
  // Item 5 (plan 16.61): the intermediate products go through the ducts as the species do; null when off.
  const Yi = sim.Yi, inter = Yi ? new Float64Array(S * NI) : null;
  for (let q = 0; q < D.cells.length; q += 1) {
    const c = D.cells[q], s = D.system[q];
    const m = f * sim.rho[c] * sim.V;
    mass[s] += m;
    heat[s] += m * sim.T[c];
    for (let i = 0; i < NS; i += 1) species[s * NS + i] += m * sim.Y[c * NS + i];
    if (Yi) for (let i = 0; i < NI; i += 1) inter[s * NI + i] += m * Yi[c * NI + i];
  }
  for (let q = 0; q < D.cells.length; q += 1) {
    const c = D.cells[q], s = D.system[q];
    if (!(mass[s] > 0)) continue;
    sim.T[c] = (1 - f) * sim.T[c] + (f * heat[s]) / mass[s];
    for (let i = 0; i < NS; i += 1) sim.Y[c * NS + i] = (1 - f) * sim.Y[c * NS + i] + (f * species[s * NS + i]) / mass[s];
    if (Yi) for (let i = 0; i < NI; i += 1) Yi[c * NI + i] = (1 - f) * Yi[c * NI + i] + (f * inter[s * NI + i]) / mass[s];
  }
}

/**
 * LES (P.les): Deardorff's subgrid kinetic energy and viscosity per open cell
 * (sim.ksgs, m^2/s^2; sim.nuT, m^2/s), then the explicit diffusion of the face
 * velocities by nu_t (a face takes its two cells' mean; a face beside a solid
 * is left out of its neighbours' sums, so walls are free-slip, as FDS's
 * coarse-grid wall model is near). k_sgs = 1/2 |u - u_hat|^2 with u the
 * cell-centred velocity and u_hat its [1 2 1]/4 test filter on each axis over
 * the open cells. Nothing when off.
 */
function subgrid(sim, dt) {
  const { grid: g, P } = sim;
  if (!(P.les > 0)) return;
  const { nx, ny, nz, h } = g;
  const N = sim.N;
  const open = (c) => sim.kind[c] !== SOLID;
  const cu = workArray(sim, "lcu", N), cv = workArray(sim, "lcv", N), cw = workArray(sim, "lcw", N);
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    const c = at(g, i, j, k);
    cu[c] = 0.5 * (sim.u[uAt(g, i, j, k)] + sim.u[uAt(g, i + 1, j, k)]);
    cv[c] = 0.5 * (sim.v[vAt(g, i, j, k)] + sim.v[vAt(g, i, j + 1, k)]);
    cw[c] = 0.5 * (sim.w[wAt(g, i, j, k)] + sim.w[wAt(g, i, j, k + 1)]);
  }
  sim.ksgs ??= new Float32Array(N);
  sim.nuT ??= new Float32Array(N);
  const W1 = [0.25, 0.5, 0.25];
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    const c = at(g, i, j, k);
    if (!open(c)) { sim.ksgs[c] = 0; sim.nuT[c] = 0; continue; }
    let su = 0, sv = 0, sw = 0, sum = 0;
    for (let dk = -1; dk <= 1; dk += 1) for (let dj = -1; dj <= 1; dj += 1) for (let di = -1; di <= 1; di += 1) {
      const ii = i + di, jj = j + dj, kk = k + dk;
      if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) continue;
      const n = at(g, ii, jj, kk);
      if (!open(n)) continue;
      const wgt = W1[di + 1] * W1[dj + 1] * W1[dk + 1];
      su += wgt * cu[n]; sv += wgt * cv[n]; sw += wgt * cw[n]; sum += wgt;
    }
    const ku = cu[c] - su / sum, kv = cv[c] - sv / sum, kw = cw[c] - sw / sum;
    const kc = 0.5 * (ku * ku + kv * kv + kw * kw);
    sim.ksgs[c] = kc;
    sim.nuT[c] = P.lesCv * h * Math.sqrt(kc);
  }
  // Momentum: each face velocity relaxes toward its open neighbours' by nu_t dt / h^2 (capped at 1/7 a face).
  const faces = [
    ["u", nx + 1, ny, nz, [1, 0, 0]],
    ["v", nx, ny + 1, nz, [0, 1, 0]],
    ["w", nx, ny, nz + 1, [0, 0, 1]],
  ];
  for (const [name, fx, fy, fz, [ax, ay, az]] of faces) {
    const F = sim[name], F0 = copyOf(sim, "les_" + name, F);
    const fAt = (i, j, k) => i + fx * (j + fy * k);
    // A face is live when both its cells are open and inside the grid.
    const live = (i, j, k) => {
      const i0 = i - ax, j0 = j - ay, k0 = k - az;
      if (i0 < 0 || j0 < 0 || k0 < 0 || i >= nx || j >= ny || k >= nz) return false;
      return open(at(g, i0, j0, k0)) && open(at(g, i, j, k));
    };
    for (let k = 0; k < fz; k += 1) for (let j = 0; j < fy; j += 1) for (let i = 0; i < fx; i += 1) {
      if (!live(i, j, k)) continue;
      const nu = 0.5 * (sim.nuT[at(g, i - ax, j - ay, k - az)] + sim.nuT[at(g, i, j, k)]);
      const lam = Math.min((nu * dt) / (h * h), 1 / 7);
      if (!(lam > 0)) continue;
      const f0 = F0[fAt(i, j, k)];
      let d = 0;
      for (const [a, b, e] of DIRS) {
        const ii = i + a, jj = j + b, kk = k + e;
        if (ii < 0 || jj < 0 || kk < 0 || ii >= fx || jj >= fy || kk >= fz || !live(ii, jj, kk)) continue;
        d += F0[fAt(ii, jj, kk)] - f0;
      }
      F[fAt(i, j, k)] = f0 + lam * d;
    }
  }
}

/** LES: FDS's mixing time, the least of the diffusion, subgrid and buoyant times (Maragkos et al. 2026 Eqs. 8 and 9). */
function lesMixingTime(sim, c) {
  const { P, grid } = sim;
  const h = grid.h;
  const D = P.diffusivity * Math.pow(sim.T[c] / P.ambient, 1.75);
  const k = sim.ksgs ? sim.ksgs[c] : 0;
  const tu = k > 0 ? (P.lesCu * h) / Math.sqrt((2 / 3) * k) : Infinity;
  return Math.min((h * h) / Math.max(D, 1e-12), tu, Math.sqrt((2 * h) / Math.max(Math.abs(P.gravity), 1e-12)));
}

/** Explicit diffusion of species and heat (Eq. 11 and Eq. 8's conduction) between open cells. */
function diffuse(sim, dt) {
  const { grid: g, P } = sim;
  const h = g.h;
  const Y = copyOf(sim, "Y0", sim.Y);
  const T = copyOf(sim, "T0", sim.T);
  const topo = topology(sim);
  // Item 5 (plan 16.61): the intermediate products diffuse as the species do; null when off.
  const Yi = sim.Yi ? copyOf(sim, "Yi0", sim.Yi) : null;
  const off = topo.offsets;
  // LES: the subgrid viscosity adds nu_t / Sc_t to the species' diffusivity and nu_t / Pr_t to the heat's (null when off).
  const nuT = P.les > 0 && sim.nuT ? sim.nuT : null;
  // rho D per open cell; a face takes the mean of its two cells, so the
  // species mass flux rho D (Y_n - Y_c) / h is the same seen from both sides
  // (FlamescapesPort: diffusion conserves each species).
  const rhoD = sim.scratchRhoD && sim.scratchRhoD.length === sim.N ? sim.scratchRhoD : (sim.scratchRhoD = new Float64Array(sim.N));
  for (const list of topo.colours) {
    for (let q = 0; q < list.length; q += 1) {
      const c = list[q];
      rhoD[c] = sim.rho[c] * (P.diffusivity * Math.pow(T[c] / P.ambient, 1.75) + (nuT ? nuT[c] / P.lesSchmidt : 0));
    }
  }
  for (const list of topo.colours) {
    for (let q = 0; q < list.length; q += 1) {
      const c = list[q];
      const mask = topo.mask[c];
      if (!mask) continue;
      const alpha = P.conductivity / (sim.rho[c] * mixtureCp(Y, c * NS));
      const lamT = Math.min((alpha * dt) / (h * h), 1 / 7);
      for (let d = 0; d < 6; d += 1) {
        if (!(mask & (1 << d))) continue;
        const n = c + off[d];
        const lamD = P.conserveMass > 0
          ? Math.min(0.5 * (rhoD[c] + rhoD[n]) * dt, (Math.min(sim.rho[c], sim.rho[n]) * h * h) / 7) / (sim.rho[c] * h * h)
          : Math.min((0.5 * (rhoD[c] + rhoD[n]) * dt) / (sim.rho[c] * h * h), 1 / 7);
        for (let s2 = 0; s2 < NS; s2 += 1) sim.Y[c * NS + s2] += lamD * (Y[n * NS + s2] - Y[c * NS + s2]);
        if (Yi) for (let s2 = 0; s2 < NI; s2 += 1) sim.Yi[c * NI + s2] += lamD * (Yi[n * NI + s2] - Yi[c * NI + s2]);
        if (P.conserveMass > 0 || nuT) {
          const capC = sim.rho[c] * mixtureCp(Y, c * NS), capN = sim.rho[n] * mixtureCp(Y, n * NS);
          const kFace = P.conductivity + (nuT ? (0.5 * (nuT[c] * capC + nuT[n] * capN)) / P.lesPrandtl : 0);
          const qT = Math.min((kFace * dt) / (h * h), Math.min(capC, capN) / 7) * (T[n] - T[c]);
          sim.T[c] += qT / capC;
        } else {
          sim.T[c] += lamT * (T[n] - T[c]);
        }
      }
    }
  }
}

// ---------------------------------------------------------------- chemistry

/**
 * A cell of a flooded room whose agent is at or above the extinguishing
 * concentration of its vapour's fuel (heptane's cup-burner value for a
 * liquid, class A's otherwise; suppressionSystems.js), counted in the room's
 * tally of flames stopped.
 */
function flooded(sim, sys, c) {
  const r = sys.room[c];
  const o = r * STATE.stride;
  const ext = sim.fuels[sim.fuelVapourKind?.[c] ?? 0].liquid ? sys.state[o + STATE.extB] : sys.state[o + STATE.extA];
  if (sys.state[o + STATE.agent] < ext) return false;
  sys.rooms[r - 1].stats.flameSteps += 1;
  return true;
}

/**
 * Lines 24 to 27: evaporation, oxidation of solids (Eq. 15), oxygen-limited
 * pyrolysis (Eq. 14) and gas combustion (Eqs. 9, 10, 12). A solid cell
 * trades species with its open neighbours, a porous cell with its own gas.
 */
function chemistry(sim, dt) {
  const { P, grid: g } = sim;
  const { nx, ny, nz } = g;
  // Open sprinklers cap the fuel under them (suppression.js; null when off).
  const sup = sim.suppression;
  // Rooms flooded with clean agent or blanketed with foam
  // (suppressionSystems.js; null when off): each room's state this step.
  const sys = sim.systems;
  if (sys) sys.update(sim.time);
  const limits = sim.limits;
  // Item 5 (plan 16.61): each fuel's two steps and the intermediate products; null when off.
  const two = sim.two, Yi = sim.Yi;
  // The share of step 2's heat that a burner with a radiant fraction radiates (burnerStep carries it next step).
  const lateShare = Yi && sim.burner && sim.burner.two && sim.burner.dirs.length > 0 ? sim.burner.radiantFraction : 0;
  sim.burning.fill(0);
  if (!sim.solidLoss) sim.solidLoss = new Float32Array(sim.N);
  sim.solidLoss.fill(0);
  let released = 0;
  let burnt = 0;
  for (let c = 0; c < sim.N; c += 1) {
    const kc = sim.kind[c];
    // ---- solid fuel ----
    if (kc !== GAS && sim.fuelMass[c] > 0) {
      // The gas this solid exchanges with: its own (porous) or the first
      // open neighbour, upward first (where the hot gas goes).
      let gcell = c;
      if (kc === SOLID) {
        gcell = -1;
        const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
        for (const [a, b, d] of [DIRS[2], DIRS[0], DIRS[1], DIRS[4], DIRS[5], DIRS[3]]) {
          const ii = i + a, jj = j + b, kk = k + d;
          if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) continue;
          const n = at(g, ii, jj, kk);
          if (sim.kind[n] !== SOLID) {
            gcell = n;
            break;
          }
        }
        if (gcell < 0) continue;
      }
      const fuel = sim.fuels[sim.fuelKind[c]];
      const st = sim.stoich[sim.fuelKind[c]];
      const C = solidCapacity(sim, c);
      const gasMass = sim.rho[gcell] * sim.V;
      const o2 = sim.Y[gcell * NS + SPECIES.O2] * gasMass;
      // Evaporation: water leaves with the heat above 100 C.
      if (sim.moisture[c] > 0 && sim.Ts[c] > 373.15) {
        const dw = Math.min(sim.moisture[c], (C * (sim.Ts[c] - 373.15)) / P.latentHeat);
        sim.moisture[c] -= dw;
        sim.Ts[c] -= (dw * P.latentHeat) / C;
        addGas(sim, gcell, SPECIES.H2O, dw);
      }
      // A liquid first item (fire classes B and K) evaporates instead: the
      // heat above its boiling point turns its surface into fuel vapour
      // (Fire-X's energy-limited evaporation), which burns in the gas. The
      // pool gives off at most its large-pool burning rate,
      // m'' = m''_inf (1 - exp(-k beta D)) (Babrauskas 1983): the coarse grid
      // cannot resolve the flame's heat feedback to the pool, and without the
      // cap the pilot holding the surface hot boiled the whole pool off in a
      // few steps into one cell, too rich to burn.
      if (fuel.liquid) {
        if (sim.Ts[c] > fuel.liquid.boiling) {
          const skin0 = skinMass(sim, c);
          let dv = Math.min(skin0, (C * (sim.Ts[c] - fuel.liquid.boiling)) / fuel.liquid.latent, poolCap(fuel.liquid, sim.area[c], dt));
          if (sup && sup.tau[c] > 0 && fuel.water?.evans !== false) dv *= evansFactor(sup, c, dv, sim.time, dt);
          // Foam over the pool: the share of its evaporation the blanket leaves.
          if (sys && sys.room[gcell]) {
            const left = sys.state[sys.room[gcell] * STATE.stride + STATE.blanket];
            if (left < 1) {
              sys.rooms[sys.room[gcell] - 1].stats.withheld += dv * (1 - left);
              dv *= left;
            }
          }
          if (dv > 0) {
            sim.fuelMass[c] -= dv;
            sim.Ts[c] -= (dv * fuel.liquid.latent) / C;
            addGas(sim, gcell, SPECIES.FUEL, dv);
            sim.fuelVapourKind ??= new Uint8Array(sim.N);
            sim.fuelVapourKind[gcell] = sim.fuelKind[c];
            sim.solidLoss[c] = dv;
            if (sim.fuelMass[c] <= 1e-7) {
              sim.fuelMass[c] = 0;
              if (kc === POROUS && sim.inertC[c] === 0) {
                sim.kind[c] = GAS;
                sim.kindVersion += 1;
                // Item 18 (plan 16.33, point 5): a cell that turns gas holds the T_s every gas cell holds.
                if (P.burnoutHeat > 0) {
                  sim.Ts[c] = P.ambient;
                  sim.stats.burnouts += 1;
                }
              }
            }
          }
        }
      } else {
      // Oxidation, Eq. 15: an Arrhenius rate in the solid temperature, first
      // order in the surface layer's fuel and in the oxygen beside it.
      const skin = skinMass(sim, c);
      const ko = arrhenius(P.oxidationA, P.oxidationE, sim.Ts[c]) * (sim.Y[gcell * NS + SPECIES.O2] / Y_O2_AIR);
      let dOx = skin * (1 - survives(ko, dt));
      dOx = Math.min(dOx, o2 / st.o2);
      // Clean agent at or above the class A extinguishing concentration in
      // the gas beside the fuel: no oxidation (pyrolysis goes on below).
      if (sys && sys.room[gcell]) {
        const o = sys.room[gcell] * STATE.stride;
        if (sys.state[o + STATE.agent] >= sys.state[o + STATE.extA]) {
          sys.rooms[sys.room[gcell] - 1].stats.oxBlocked += dOx;
          dOx = 0;
        }
      }
      // Pyrolysis, Eq. 14: suppressed as oxygen becomes available.
      // Metal fuels whose oxide stays as solid ash (Class D, st.ash > 0) oxidize directly and do not pyrolyse into wood vapour/soot.
      const starved = 1 - Math.min(1, sim.Y[gcell * NS + SPECIES.O2] / Y_O2_AIR);
      const kp = st.ash > 0 ? 0 : arrhenius(P.pyrolysisA, P.pyrolysisE, sim.Ts[c]) * (0.25 + 0.75 * starved);
      let dPy = kp > 0 ? Math.max(0, skin - dOx) * (1 - survives(kp, dt)) : 0;
      // Evans's cap under an open sprinkler: both reactions scaled alike
      // (solids only: fireClasses.js waterResponse).
      if (sup && sup.tau[c] > 0 && fuel.water?.evans !== false) {
        const f = evansFactor(sup, c, dOx + dPy, sim.time, dt);
        dOx *= f;
        dPy *= f;
      }
      // Item 18 (plan 16.33, points 2 and 3): a call whose two reactions leave a porous cell with no inert mass
      // at most 1e-7 kg of fuel (the test of the burn-out below, made before the writes, with the fuel rounded
      // as it is stored) turns the cell gas; its reactions then write their heat, Q_b, into the cell's own
      // gas below, not into a solid that vanishes in the same call.
      let burnout = false;
      let Qb = 0;
      if (P.burnoutHeat > 0 && kc === POROUS && sim.inertC[c] === 0 && !(st.ash > 0 && dOx > 0)) {
        let left = sim.fuelMass[c];
        if (dOx > 0) left = Math.fround(left - dOx);
        if (dPy > 0) left = Math.fround(left - dPy);
        burnout = left <= 1e-7;
      }
      if (dOx > 0) {
        sim.fuelMass[c] -= dOx;
        // A metal's oxide stays as ash (MgO, about 900 J/(kg K)).
        if (st.ash > 0) sim.inertC[c] += st.ash * dOx * 900;
        const heat = dOx * st.heat;
        if (burnout) Qb += heat;
        else sim.Ts[c] += heat / Math.max(solidCapacity(sim, c), 1e-6);
        addProducts(sim, gcell, st, dOx);
        released += heat;
        burnt += dOx;
        if (heat >= P.burningFlux * sim.area[c] * dt) sim.burning[c] = 1;
      }
      if (dPy > 0 && P.pyrolysisResidue > 0) {
        // Audit C.3 (off): the residue stays in the solid as char, to burn by oxidation; only the fuel vapour leaves.
        dPy *= P.pyrolysisFuel;
        sim.fuelMass[c] -= dPy;
        if (burnout) Qb -= dPy * P.pyrolysisHeat;
        else sim.Ts[c] -= (dPy * P.pyrolysisHeat) / Math.max(solidCapacity(sim, c), 1e-6);
        addGas(sim, gcell, SPECIES.FUEL, dPy);
        sim.fuelVapourKind ??= new Uint8Array(sim.N);
        sim.fuelVapourKind[gcell] = sim.fuelKind[c];
      } else if (dPy > 0) {
        sim.fuelMass[c] -= dPy;
        if (burnout) Qb -= dPy * P.pyrolysisHeat;
        else sim.Ts[c] -= (dPy * P.pyrolysisHeat) / Math.max(solidCapacity(sim, c), 1e-6);
        addGas(sim, gcell, SPECIES.FUEL, dPy * P.pyrolysisFuel);
        addGas(sim, gcell, SPECIES.SOOT, dPy * (1 - P.pyrolysisFuel));
        if (dPy > 0) sim.stats.sootReleased += dPy * (1 - P.pyrolysisFuel);
        sim.fuelVapourKind ??= new Uint8Array(sim.N);
        sim.fuelVapourKind[gcell] = sim.fuelKind[c];
      }
      sim.solidLoss[c] = dOx + dPy;
      // Fresh fuel from the bulk replaces what reacted, at ambient
      // temperature and with its water: mixing it in costs the layer heat.
      const fresh = Math.min(dOx + dPy, Math.max(0, sim.fuelMass[c] - (skin - dOx - dPy)));
      if (fresh > 0) {
        const water = fuel.water?.dry ? 0 : fresh * P.moisture;
        const Cfresh = fresh * fuelCp(sim, c) + water * 4186;
        sim.moisture[c] += water;
        const Cnow = solidCapacity(sim, c);
        sim.Ts[c] =(sim.Ts[c] * Math.max(0, Cnow - Cfresh) + P.ambient * Cfresh) / Math.max(Cnow, 1e-9);
      }
      if (sim.burning[c] && sim.ignitedAt[c] === Infinity) sim.ignitedAt[c] = sim.time;
      if (sim.fuelMass[c] <= 1e-7) {
        sim.fuelMass[c] = 0;
        if (kc === POROUS && sim.inertC[c] === 0) {
          sim.kind[c] = GAS; // burnt out
          sim.kindVersion += 1;
          // Item 18 (point 5): the cell holds the T_s every gas cell holds.
          if (P.burnoutHeat > 0) {
            sim.Ts[c] = P.ambient;
            sim.stats.burnouts += 1;
          }
        }
      }
      // Item 18 (point 4): the gas takes Q_b once, after the block's last change to it, as gas combustion
      // puts its heat into the gas.
      if (burnout && Qb !== 0) {
        sim.T[gcell] += Qb / (sim.rho[gcell] * sim.V * mixtureCp(sim.Y, gcell * NS));
        sim.stats.burnoutHeat += Qb;
      }
      }
    }
    // ---- gas combustion, Eqs. 9, 10, 12 ----
    if (kc !== SOLID) {
      const yF = sim.Y[c * NS + SPECIES.FUEL];
      const yO = sim.Y[c * NS + SPECIES.O2];
      // Clean agent at or above the extinguishing concentration of the
      // vapour's fuel: no flame in the cell (tested only where a flame could be).
      // Item 4 (plan 16.61): nor under the oxygen limit of the vapour's fuel at the cell's gas temperature (limits is null when off).
      if (yF > 1e-7 && yO > 1e-6 && !(limits && yO < oxygenLimitAt(limits[sim.fuelVapourKind?.[c] ?? 0], sim.T[c], P.ambient)) && !(sys && sys.room[c] && flooded(sim, sys, c))) {
        const mass = sim.rho[c] * sim.V;
        const kindF = sim.fuelVapourKind?.[c] ?? 0;
        const st = sim.stoich[kindF];
        // Flame-front particles and embers supersede the cell's temperature
        // when hotter (section 4.7, supplement Alg. 2 line 11).
        const Teff = Math.max(sim.T[c], sim.flame[c]);
        const cF = (sim.rho[c] * yF) / MOLAR[SPECIES.FUEL];
        const cO = (sim.rho[c] * yO) / MOLAR[SPECIES.O2];
        const omega = arrhenius(P.gasA, P.gasE, Teff) * cF ** (P.gasFuelExponent - 1) * cO ** P.gasOxygenExponent;
        let dF = yF * mass * (1 - survives(omega, dt));
        // LES: the eddy dissipation rate where the mixture could burn (FDS's extinction), in place of the rate above.
        if (P.les > 0) {
          const crit = sim.lesLimits[kindF]?.Tc ?? 1427 + KELVIN;
          const Tad = sim.T[c] + st.heat / ((1 + st.o2 / Math.max(yO, 1e-6)) * mixtureCp(sim.Y, c * NS));
          dF = sim.T[c] >= FREE_BURN_TEMPERATURE || Tad >= crit ? mass * Math.min(yF, yO / st.o2) * -Math.expm1(-dt / lesMixingTime(sim, c)) : 0;
        }
        // Vapour mixing: the burner's vapour at FDS's mixing rate where hot enough to burn.
        if (P.vapourMixing > 0 && sim.burner && kindF === sim.burner.vapourKind && Teff >= (sim.fuels[kindF].ignitionTemperature ?? 0) + KELVIN) {
          dF = Math.max(dF, mass * Math.min(yF, yO / st.o2) * -Math.expm1(-dt / mixingTime(sim, c)));
        }
        // Item 5 (plan 16.61): with two steps the vapour takes step 1's oxygen and gives step 1's heat.
        const st1 = two ? two[kindF] : null;
        dF = Math.min(dF, (yO * mass) / (st1 ? st1.o2 : st.o2));
        if (dF > 1e-12) {
          if (st1) addStepOne(sim, c, st, st1, dF, true);
          else addProducts(sim, c, st, dF, true);
          const heat = dF * (st1 ? st1.heat : st.heat);
          // LES or vapourRadiant: the burner's vapour gives its radiant fraction to the burner's rays (next step), the rest to the gas.
          const rad = (P.les > 0 || P.vapourRadiant > 0) && sim.burner && kindF === sim.burner.vapourKind && sim.burner.dirs.length > 0 ? sim.burner.radiantFraction * heat : 0;
          if (rad > 0) {
            if (P.vapourRadiant > 0) sim.burner.vapourLateRadiant += rad;
            else sim.burner.lateRadiant += rad;
          }
          sim.T[c] += (heat - rad) / (mass * mixtureCp(sim.Y, c * NS));
          released += heat;
          burnt += dF;
          // Item 13: timber vapour's heat (kind 2 exists only with timber faces).
          if (kindF === 2) sim.stats.timberReleased += heat;
          const gasArea = sim.area[c] > 0 ? sim.area[c] : sim.grid.h * sim.grid.h;
          if (!(P.gasBurningFloor > 0) || heat >= P.burningFlux * gasArea * dt) {
            sim.burning[c] = 1;
            if (sim.ignitedAt[c] === Infinity) sim.ignitedAt[c] = sim.time;
          }
        }
      }
      // Item 5 (plan 16.61), step 2: the cell's intermediate products burn with the oxygen left, the share
      // 1 - exp(-dt / tau) of them that mixes in the step (mixingTime). Not under the oxygen limit when that
      // is on (the burner's fuel's, else the cell's vapour's), nor in a room whose clean agent is at or above
      // the class A extinguishing concentration.
      if (Yi && (Yi[c * NI] > 1e-12 || Yi[c * NI + 1] > 1e-12) && sim.Y[c * NS + SPECIES.O2] > 1e-6) {
        const limit = limits ? (sim.burner && sim.burner.limit) || limits[sim.fuelVapourKind?.[c] ?? 0] : null;
        const quenched = limit && sim.Y[c * NS + SPECIES.O2] < oxygenLimitAt(limit, sim.T[c], P.ambient);
        const agent = sys && sys.room[c] && sys.state[sys.room[c] * STATE.stride + STATE.agent] >= sys.state[sys.room[c] * STATE.stride + STATE.extA];
        if (!quenched && !agent) {
          const heat = burnIntermediates(sim, c, -Math.expm1(-dt / mixingTime(sim, c)));
          if (heat > 0) {
            sim.T[c] += ((1 - lateShare) * heat) / (sim.rho[c] * sim.V * mixtureCp(sim.Y, c * NS));
            if (lateShare > 0) sim.burner.lateRadiant += lateShare * heat;
            released += heat;
          }
        }
      }
    }
  }
  sim.stats.hrr = released / dt + (sim.burner ? sim.burner.flameRate : 0);
  sim.stats.released += released;
  sim.stats.burnt += burnt;
}

/**
 * The chemistry stage alone, for the checks (tools/source-expansion-check.mjs,
 * calibration plan 16.19 point 8; item 15, plan 16.16 point 9, exports the
 * same for its own; tools/timber-lining-check.mjs and
 * tools/burnout-heat-check.mjs); no run calls it.
 */
export const chemistryStage = chemistry;

/**
 * The sprinklers' spray (suppression.js; sprinkler-physics-2026-11-07.md
 * 7.2): down each column under an open head, a share of the water left
 * evaporates in each cell, 1 - exp(-eta (T - T_boil) h), at most what cools
 * the cell to boiling. The steam joins the gas and the gas keeps its energy,
 * the vapour carrying its own heat (Suppression.lean evaporate_energy:
 * C T = (C + c_v dv) T' + dv (e - c_v T_boil)); the falling water drags the
 * gas down, (water / (v_t h^2 rho)) g; what is left reaches the floor.
 * Flame-front particles are left to the solver's own cull (where combustion
 * stops): culling them in every sprayed cell, as the plan first proposed,
 * put the flame out by fiat, halving a test fire's heat while the water
 * absorbed a few hundredths of it.
 */
function spray(sim, dt) {
  const sup = sim.suppression;
  if (!sup || !sup.columns.length) return;
  const g = sim.grid;
  const { nx, ny, h } = g;
  const e = WATER_CP * (T_BOIL - WATER_TEMPERATURE) + sim.P.latentHeat;
  const drag = Math.abs(sim.P.gravity) / (TERMINAL_SPEED * h * h);
  let emitted = 0, evaporated = 0, wetted = 0, floor = 0;
  const wet = sup.wet || 0;
  for (const col of sup.columns) {
    let m = col.flux * dt;
    emitted += m;
    let c = col.top;
    let jCol = Math.floor(c / nx) % ny;
    for (let n = 0; n < col.count && m > 0 && jCol >= 0; n += 1, c -= nx, jCol -= 1) {
      if (sim.kind[c] === SOLID) break;
      const T = sim.T[c];
      if (T > T_BOIL) {
        const Cg = sim.rho[c] * mixtureCp(sim.Y, c * NS) * sim.V;
        const dv = Math.min((1 - Math.exp(-sup.eta * (T - T_BOIL) * h)) * m, (Cg * (T - T_BOIL)) / e);
        if (dv > 0) {
          sim.T[c] = (Cg * T - dv * (e - VAPOUR_CP * T_BOIL)) / (Cg + VAPOUR_CP * dv);
          addGas(sim, c, SPECIES.H2O, dv);
          m -= dv;
          evaporated += dv;
        }
      }
      const i = c % nx, k = Math.floor(c / (nx * ny));
      sim.v[vAt(g, i, jCol, k)] -= (drag * m) / Math.max(sim.rho[c], 1e-6);
    }
    // Wetting: the column ends on the fuel's top surface (sprinklerSetup's
    // columns stop at it) or the floor. A share of the water left soaks into
    // that fuel cell's surface layer, mixed in at the water's temperature so
    // the layer keeps its energy; fuel stacked below it stays dry (shielded).
    if (wet > 0 && m > 0 && jCol >= 0 && c >= 0 && sim.kind[c] !== SOLID && sim.fuelMass[c] > 0 && sim.fuels[sim.fuelKind[c]]?.water?.wets !== false) {
      const dw = wet * m;
      const Cs = solidCapacity(sim, c);
      sim.Ts[c] = (Cs * sim.Ts[c] + dw * WATER_CP * WATER_TEMPERATURE) / (Cs + dw * WATER_CP);
      sim.moisture[c] += dw;
      m -= dw;
      wetted += dw;
    }
    floor += m;
  }
  sup.stats.emitted += emitted;
  sup.stats.evaporated += evaporated;
  sup.stats.wetted = (sup.stats.wetted || 0) + wetted;
  sup.stats.floor += floor;
}

/**
 * Foam-water sprinklers' water on class A fuel (suppressionSystems.js):
 * while a room's foam is applied, the first fuel cell down each of its
 * columns takes a share of the solution landing on its column, mixed in at
 * the water's temperature, as the spray's wetting does. Liquids (blanketed
 * in chemistry), metals and packs take none (fireClasses.js waterResponse).
 */
function foamWet(sim, dt) {
  const sys = sim.systems;
  if (!sys || !sys.wet.length) return;
  for (let q = 0; q < sys.wet.length; q += 1) {
    const share = sys.state[sys.wetRoom[q] * STATE.stride + STATE.wet];
    if (!(share > 0)) continue;
    const c = sys.wet[q];
    if (sim.kind[c] === SOLID || !(sim.fuelMass[c] > 0) || sim.fuels[sim.fuelKind[c]]?.water?.wets === false) continue;
    const dw = share * sys.wetFlux[q] * dt;
    const Cs = solidCapacity(sim, c);
    sim.Ts[c] = (Cs * sim.Ts[c] + dw * WATER_CP * WATER_TEMPERATURE) / (Cs + dw * WATER_CP);
    sim.moisture[c] += dw;
    sys.rooms[sys.wetRoom[q] - 1].stats.wetted += dw;
  }
}

/**
 * A run's health (wiki/research/fire-calibration-plan-2026-11-11.md, proposal
 * A): a guard, not physics. A run is stopped when its gas holds a non-finite
 * or non-positive value, is hotter than maxT (K, well above any hydrocarbon's
 * adiabatic flame temperature in air), moves faster than maxSpeed (m/s, far
 * above a building fire's gas), or holds more heat above ambient than
 * energyFactor times what the fire has released plus energySlack (J): the
 * calibration's diverging runs reached 6,400 K and 10^4 m/s within seconds.
 * The gas's heat is read at a fixed cp, the same on both paths.
 */
export const HEALTH = Object.freeze({ maxT: 3000, maxSpeed: 50, energyFactor: 1.5, energySlack: 1e6, cp: 1005 });

/**
 * One frame's health readings over the gas cells of a state {T, rho, u, v, w,
 * kind} (the solver itself, or fields read back from the GPU): the hottest
 * gas (K), the fastest cell-centred speed (m/s), the gas's heat above ambient
 * (J), whether any value is non-finite or non-positive, and the cell that
 * most fails (the first non-finite one, else the hottest or fastest).
 */
export function healthReadings(state, grid, P, V = grid.h ** 3) {
  const { nx, ny, nz } = grid;
  const { T, rho, u, v, w, kind } = state;
  const Ta = P.ambient;
  let maxT = Ta, maxSpeed = 0, gasHeat = 0, nonFinite = false, hotCell = -1, fastCell = -1, badCell = -1;
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        const c = at(grid, i, j, k);
        if (kind[c] === SOLID) continue;
        const a = 0.5 * (u[uAt(grid, i, j, k)] + u[uAt(grid, i + 1, j, k)]);
        const b = 0.5 * (v[vAt(grid, i, j, k)] + v[vAt(grid, i, j + 1, k)]);
        const d = 0.5 * (w[wAt(grid, i, j, k)] + w[wAt(grid, i, j, k + 1)]);
        const s = Math.hypot(a, b, d);
        const t = T[c], r = rho[c];
        if (!(Number.isFinite(t) && Number.isFinite(r) && Number.isFinite(s)) || !(r > 0)) {
          if (!nonFinite) badCell = c;
          nonFinite = true;
          continue;
        }
        if (t > maxT) [maxT, hotCell] = [t, c];
        if (s > maxSpeed) [maxSpeed, fastCell] = [s, c];
        if (t > Ta) gasHeat += r * V * HEALTH.cp * (t - Ta);
      }
    }
  }
  return { maxT, maxSpeed, gasHeat, nonFinite, badCell, hotCell, fastCell };
}

/**
 * The verdict on a frame's readings, given the heat put into the run so far
 * (J): what the fire released and what a pilot added (stats.released +
 * stats.pilotHeat), plus optional net sensible heat moved out by mechanical
 * fans (stats.fanHeatOut, J, positive out; 0 when no fans are active).
 * {ok: true} or {ok: false, reason, value, cell}.
 */
export function healthVerdict(r, released, fanHeatOut = 0) {
  if (r.nonFinite) return { ok: false, reason: "non-finite", value: null, cell: r.badCell };
  if (r.maxT > HEALTH.maxT) return { ok: false, reason: "temperature", value: r.maxT, cell: r.hotCell };
  if (r.maxSpeed > HEALTH.maxSpeed) return { ok: false, reason: "speed", value: r.maxSpeed, cell: r.fastCell };
  if (fanHeatOut === 0) {
    if (r.gasHeat > HEALTH.energyFactor * Math.max(0, released) + HEALTH.energySlack) return { ok: false, reason: "energy", value: r.gasHeat, cell: r.hotCell };
    return { ok: true };
  }
  const accounted = r.gasHeat + Math.max(0, fanHeatOut);
  const heatIn = Math.max(0, released) + Math.max(0, -fanHeatOut);
  if (accounted > HEALTH.energyFactor * heatIn + HEALTH.energySlack) return { ok: false, reason: "energy", value: accounted, cell: r.hotCell };
  return { ok: true };
}

/**
 * The steps a frame's time step dt is cut into (proposal B), from the fastest
 * gas of the frame before: the flow moves at most `cfl` cells a step, and the
 * explicit confinement force adds at most about the flow's own speed a step
 * (vorticity times the step at most `vorticityStep`: the force is vorticity
 * h |omega| per unit mass and |omega| is up to about twice the speed over h);
 * at most `maxSubsteps`, past which the health guard stops a runaway. The
 * same function on both paths, from the same frame reading, so the CPU and
 * the GPU cut their steps alike.
 */
export function substepsFor(P, h, maxSpeed, dt) {
  const byFlow = P.cfl > 0 && maxSpeed > 0 ? Math.ceil((maxSpeed * dt) / (P.cfl * h) - 1e-6) : 1;
  const byForce = P.vorticity > 0 && P.vorticityStep > 0 ? Math.ceil((P.vorticity * dt) / P.vorticityStep - 1e-6) : 1;
  return Math.max(1, Math.min(P.maxSubsteps || 1, Math.max(byFlow, byForce)));
}

/** The gas speed at a cell's centre from its six faces (m/s), for a sprinkler's link. */
export function cellSpeed(sim, c) {
  const g = sim.grid;
  const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
  const u = 0.5 * (sim.u[uAt(g, i, j, k)] + sim.u[uAt(g, i + 1, j, k)]);
  const v = 0.5 * (sim.v[vAt(g, i, j, k)] + sim.v[vAt(g, i, j + 1, k)]);
  const w = 0.5 * (sim.w[wAt(g, i, j, k)] + sim.w[wAt(g, i, j, k + 1)]);
  return Math.hypot(u, v, w);
}

const scratch = new Float64Array(NS);

/**
 * Item 16 (calibration plan 16.19 point 2): the moles of a gas cell of `mass`
 * kg and mass fractions Y (NS from `offset`, nitrogen the rest), n = sum_q
 * m_q / M_q + max(0, m_N2) / M_N2 with m_q = Y_q mass, and the moles a
 * change `delta` (kg of each species) adds, dn = sum_q d_q / M_q, with
 * d_q = delta_q, or -m_q where m_q + delta_q < 0 (changeGas's clamp).
 * Nitrogen does not change; dn is summed from the changes, so it keeps its
 * precision where dn << n. Writes { n, dn } into `out` and returns it. A
 * pure function, which changeGas calls and the checks test.
 */
export function moleChange(mass, Y, offset, delta, out = { n: 0, dn: 0 }) {
  let n2 = mass, n = 0, dn = 0;
  for (let q = 0; q < NS; q += 1) {
    const m = Y[offset + q] * mass;
    n2 -= m;
    n += m / MOLAR[q];
    dn += (m + delta[q] < 0 ? -m : delta[q]) / MOLAR[q];
  }
  out.n = n + Math.max(0, n2) / MOLAR_N2;
  out.dn = dn;
  return out;
}

const moles = { n: 0, dn: 0 };

/**
 * Change a gas cell's species masses by `delta` (kg each), nitrogen kept,
 * and renormalise: Y_k = m_k / sum m, rho = sum m / V. With sourceExpansion
 * (item 16, plan 16.19 points 2 and 3), before its writes, the change's
 * volume ratio at constant pressure and temperature, ln(1 + dn/n)
 * (moleChange), is added to the cell's sourceExpand for expansionEnd.
 */
export function changeGas(sim, c, delta) {
  const o = c * NS;
  const mass = sim.rho[c] * sim.V;
  const A = sim.sourceExpand;
  if (A) {
    moleChange(mass, sim.Y, o, delta, moles);
    // A change that empties the cell (n + dn = 0) is not made below and asks nothing.
    if (moles.dn !== 0 && moles.n > 0 && moles.dn > -moles.n) {
      A[c] += Math.log1p(moles.dn / moles.n);
      sim.stats.sourceMoles += moles.dn;
    }
  }
  let n2 = mass;
  let total = 0;
  for (let q = 0; q < NS; q += 1) {
    const m = sim.Y[o + q] * mass;
    n2 -= m;
    scratch[q] = Math.max(0, m + delta[q]);
    total += scratch[q];
  }
  total += Math.max(0, n2);
  if (!(total > 0)) return;
  for (let q = 0; q < NS; q += 1) sim.Y[o + q] = scratch[q] / total;
  // Item 5 (plan 16.61): the intermediate products' masses, with deltaI's change (cleared here), over the cell's new mass.
  const Yi = sim.Yi;
  if (Yi) {
    for (let q = 0; q < NI; q += 1) {
      Yi[c * NI + q] = Math.max(0, Yi[c * NI + q] * mass + deltaI[q]) / total;
      deltaI[q] = 0;
    }
  }
  sim.rho[c] = total / sim.V;
  // A sealed region's gas gains or loses only what its cells' species do (pressureZones).
  const Z = sim.zones;
  if (Z && Z.cell[c] >= 0) Z.source[Z.cell[c]] += total - mass;
}

const delta = new Float64Array(NS);
/** With twoStepCO: the change (kg) of the intermediate products' two parts that the next changeGas applies and clears. */
const deltaI = new Float64Array(NI);

/** Put dm kg of one species into a gas cell. */
function addGas(sim, c, s, dm) {
  if (!(dm > 0)) return;
  delta.fill(0);
  delta[s] = dm;
  changeGas(sim, c, delta);
}

/**
 * Burning dm kg of fuel (Eq. 12 with the fire class's yields): o2 dm of
 * oxygen consumed, (1 + o2) dm of CO2, CO, soot and water produced. From a
 * solid the gas gains dm in all; from fuel vapour (`vapour`) the vapour is
 * taken from the gas too, and the gas's mass is unchanged.
 */
function addProducts(sim, c, st, dm, vapour = false) {
  delta.fill(0);
  delta[SPECIES.O2] = -st.o2 * dm;
  delta[SPECIES.CO2] = st.co2 * dm;
  delta[SPECIES.CO] = st.co * dm;
  delta[SPECIES.SOOT] = st.soot * dm;
  delta[SPECIES.H2O] = st.h2o * dm;
  if (vapour) delta[SPECIES.FUEL] = -dm;
  changeGas(sim, c, delta);
  sim.stats.sootReleased += st.soot * dm;
}

/**
 * Step 1 of two (twoStepCO; twoStepOf) for dm kg of fuel: its oxygen taken,
 * CO, soot and the fuel's water made, and the CO and soot beyond the fuel's
 * final yields entered as intermediate products. From fuel vapour (`vapour`)
 * the vapour is taken from the gas too.
 */
function addStepOne(sim, c, st, two, dm, vapour = false) {
  delta.fill(0);
  delta[SPECIES.O2] = -two.o2 * dm;
  delta[SPECIES.CO] = two.co * dm;
  delta[SPECIES.SOOT] = two.soot * dm;
  delta[SPECIES.H2O] = st.h2o * dm;
  if (vapour) delta[SPECIES.FUEL] = -dm;
  deltaI[0] = two.xco * dm;
  deltaI[1] = two.xsoot * dm;
  changeGas(sim, c, delta);
  sim.stats.sootReleased += two.soot * dm;
}

/**
 * Step 2 of two (twoStepCO) in cell c: the share `share` of its intermediate
 * products burns to CO2, as far as the cell's oxygen allows, CO and soot in
 * the proportion the cell holds them (CO + 1/2 O2 -> CO2, C + O2 -> CO2),
 * and never more than the CO and soot the cell has (the transport limits
 * each field by itself, so a cell's awaiting part can pass its CO or soot by
 * a little; it is kept, and burns where its CO or soot is).
 * Returns the heat given off, J; the caller puts it in the gas.
 */
function burnIntermediates(sim, c, share) {
  const Yi = sim.Yi, o = c * NS, oi = c * NI;
  const mass = sim.rho[c] * sim.V;
  let dco = Math.min(Yi[oi], sim.Y[o + SPECIES.CO]) * mass * share, dsoot = Math.min(Yi[oi + 1], sim.Y[o + SPECIES.SOOT]) * mass * share;
  const need = O2_PER_CO * dco + O2_PER_SOOT * dsoot;
  if (!(need > 0)) return 0;
  const have = sim.Y[o + SPECIES.O2] * mass;
  if (!(have > 0)) return 0;
  if (need > have) {
    dco *= have / need;
    dsoot *= have / need;
  }
  delta.fill(0);
  delta[SPECIES.O2] = -(O2_PER_CO * dco + O2_PER_SOOT * dsoot);
  delta[SPECIES.CO] = -dco;
  delta[SPECIES.SOOT] = -dsoot;
  delta[SPECIES.CO2] = CO2_PER_CO * dco + CO2_PER_SOOT * dsoot;
  deltaI[0] = -dco;
  deltaI[1] = -dsoot;
  changeGas(sim, c, delta);
  // The soot budget (stats.sootReleased) is of soot that stays soot: what step 2 burns is taken back.
  sim.stats.sootReleased -= dsoot;
  sim.stats.sootOxidised += dsoot;
  const heat = HEAT_CO * dco + HEAT_SOOT * dsoot;
  sim.stats.stepTwoHeat += heat;
  return heat;
}

/**
 * The slope limiter of the conservative transport (transportGas): van Leer's
 * (q + |q|) / (1 + |q|) by default, Superbee's max(0, min(2q, 1), min(q, 2))
 * with fluxLimiter 1 (FDS's default for LES scalars; sharper at a layer
 * interface, 2026-12-02).
 */
let superbee = false;
function limiter(q) {
  return superbee ? Math.max(0, Math.min(2 * q, 1), Math.min(q, 2)) : (q + Math.abs(q)) / (1 + Math.abs(q));
}

/**
 * The mixing time of a cell (twoStepCO, step 2 away from a burner's cells),
 * s: the smaller of the diffusion time h^2 / D and the buoyant time
 * sqrt(2 h / g), the two of the four times of FDS's mixing model that this
 * solver can form (Technical Reference Guide, the combustion chapter's
 * mixing time; Source/fire.f90 lines 924 to 946). FDS takes the smallest of
 * these, a time from its subgrid kinetic energy and a flame time; this
 * solver has no subgrid kinetic energy, so its mixing is never faster than
 * FDS's.
 */
/** FDS's natural-convection coefficient for a wall face, W/(m^2 K) (wallConvectionFds). */
function hFds(dT, horizontal) {
  return (horizontal ? 1.52 : 1.31) * Math.cbrt(Math.abs(dT));
}

function mixingTime(sim, c) {
  const { P, grid } = sim;
  const h = grid.h;
  const D = P.diffusivity * Math.pow(sim.T[c] / P.ambient, 1.75);
  return Math.min((h * h) / Math.max(D, 1e-12), Math.sqrt((2 * h) / Math.max(Math.abs(P.gravity), 1e-12)));
}

// ---------------------------------------------------------- heat transfer

/**
 * Item 17 (calibration plan 16.26, points 1 to 3; porousExchange): the
 * exchanges of the stage that touch a porous cell whose solid holds heat (its
 * solid with its own gas, with a gas neighbour, with a porous or lumped solid
 * neighbour of capacity > 0; no one-dimensional wall), solved together from
 * the stage's starting temperatures. A body is a cell's solid (2c, Ts) or its
 * gas (2c + 1, T). S sums each body's conductances over these exchanges; in
 * each exchange a body takes the share G / S of its capacity, and the
 * exchange is the exact two-body relaxation between the two shares. What each
 * body gains is summed in float64 and added once, after every exchange is
 * solved, so no order of cells enters. A body with one such exchange takes its
 * whole capacity into it (G / G = 1), the present arithmetic bit for bit.
 */
function porousTogether(sim, dt) {
  const { P, grid: g } = sim;
  const { nx, ny, nz, h } = g;
  const A = h * h;
  const wall = sim.wall ? sim.wall.index : null;
  const S = workArray(sim, "porousShares", 2 * sim.N, Float64Array);
  const d = workArray(sim, "porousChange", 2 * sim.N, Float64Array);
  S.fill(0);
  d.fill(0);
  const gasCap = (c) => sim.rho[c] * mixtureCp(sim.Y, c * NS) * sim.V;
  // Each porous exchange once: (body a, body b, G), a the porous cell's solid.
  const each = (fn) => {
    for (let c = 0; c < sim.N; c += 1) {
      if (sim.kind[c] !== POROUS || (wall && wall[c] >= 0)) continue;
      const Cs = solidCapacity(sim, c);
      if (!(Cs > 0)) continue;
      fn(2 * c, 2 * c + 1, P.convection * Math.max(sim.area[c], A), Cs, gasCap(c));
      const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
      for (const [a, b, e] of DIRS) {
        const ii = i + a, jj = j + b, kk = k + e;
        if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) continue;
        const n = at(g, ii, jj, kk);
        if (wall && wall[n] >= 0) continue;
        const kn = sim.kind[n];
        if (kn === GAS) {
          fn(2 * c, 2 * n + 1, P.convection * A, Cs, gasCap(n));
          continue;
        }
        const Cn = solidCapacity(sim, n);
        if (!(Cn > 0)) continue; // contents drawn with no mass: nothing to exchange (0 / 0)
        // Two porous cells holding heat: the pair is taken once, from the lower of them.
        if (kn === POROUS && n < c) continue;
        const kk2 = 0.5 * (Math.max(sim.inertK[c], 0.1) + Math.max(sim.inertK[n], 0.1));
        fn(2 * c, 2 * n, (kk2 * A) / h, Cs, Cn);
      }
    }
  };
  each((a, b, G) => {
    S[a] += G;
    S[b] += G;
  });
  const T0 = (q) => ((q & 1) === 0 ? sim.Ts[q >> 1] : sim.T[q >> 1]);
  each((a, b, G, Ca, Cb) => {
    const q = exchange(T0(a), T0(b), Ca * (G / S[a]), Cb * (G / S[b]), G, dt);
    d[a] -= q / Ca;
    d[b] += q / Cb;
  });
  for (let c = 0; c < sim.N; c += 1) {
    if (S[2 * c] > 0) sim.Ts[c] += d[2 * c];
    if (S[2 * c + 1] > 0) sim.T[c] += d[2 * c + 1];
  }
}

/**
 * Line 30: conduction in solids (Eq. 18) and the interface exchange of Eq. 19
 * between each solid or porous cell and the gas beside or inside it, each as
 * an exact two-body relaxation. With porousExchange (item 17) the exchanges
 * that touch a porous cell holding heat are solved together first
 * (porousTogether), and this loop skips them.
 */
function conduct(sim, dt) {
  const { P, grid: g } = sim;
  const { nx, ny, nz, h } = g;
  const A = h * h;
  const together = P.porousExchange > 0;
  if (together) porousTogether(sim, dt);
  // A one-dimensional wall exchanges through its own profile (walls), and
  // with no solid beside it, as FDS's walls conduct normal to their faces only.
  const wall = sim.wall ? sim.wall.index : null;
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        const c = at(g, i, j, k);
        const kc = sim.kind[c];
        if (kc === GAS || (wall && wall[c] >= 0)) continue;
        const Cs = solidCapacity(sim, c);
        if (!(Cs > 0)) continue;
        if (kc === POROUS && !together) {
          // Gas flows through: exchange with the cell's own gas over the
          // fuel's exposed surface.
          const Cg = sim.rho[c] * mixtureCp(sim.Y, c * NS) * sim.V;
          const q = exchange(sim.Ts[c], sim.T[c], Cs, Cg, P.convection * Math.max(sim.area[c], A), dt);
          sim.Ts[c] -= q / Cs;
          sim.T[c] += q / Cg;
        }
        // A face to gas: the fuel's coefficient, or the wall's for an inert solid.
        const hc = kc === SOLID ? P.wallConvection : P.convection;
        // Forward neighbours only, so each pair is visited once.
        for (const [a, b, d] of [DIRS[0], DIRS[2], DIRS[4], DIRS[1], DIRS[3], DIRS[5]]) {
          const ii = i + a, jj = j + b, kk = k + d;
          if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) continue;
          const n = at(g, ii, jj, kk);
          if (wall && wall[n] >= 0) continue;
          const kn = sim.kind[n];
          // Item 17: a porous cell's exchanges were solved together above.
          if (together && (kc === POROUS || kn === POROUS)) continue;
          if (kn === GAS) {
            const Cg = sim.rho[n] * mixtureCp(sim.Y, n * NS) * sim.V;
            const hk = kc === SOLID && P.wallConvectionFds > 0 ? hFds(sim.Ts[c] - sim.T[n], b !== 0) : hc;
            const q = exchange(sim.Ts[c], sim.T[n], Cs, Cg, hk * A, dt);
            sim.Ts[c] -= q / Cs;
            sim.T[n] += q / Cg;
          } else if (n > c) {
            const Cn = solidCapacity(sim, n);
            if (!(Cn > 0)) continue; // contents drawn with no mass: nothing to exchange (0 / 0)
            const k1 = Math.max(sim.inertK[c], 0.1), k2c = Math.max(sim.inertK[n], 0.1);
            // Two half cells in series (harmonicK, audit C.4, off): 2 k1 k2 / (k1 + k2); else the arithmetic mean.
            const kk2 = P.harmonicK > 0 ? (2 * k1 * k2c) / (k1 + k2c) : 0.5 * (k1 + k2c);
            const q = exchange(sim.Ts[c], sim.Ts[n], Cs, Cn, (kk2 * A) / h, dt);
            sim.Ts[c] -= q / Cs;
            sim.Ts[n] += q / Cn;
          }
        }
      }
    }
  }
}

// ---------------------------------------------------- one-dimensional walls

/** Most nodes a wall's profile may have (the GPU's per-thread arrays hold this many). */
export const WALL_NODES_MAX = 24;

/**
 * A layered wall (calibration plan 13.4, item 1) as `nodes` nodes across its
 * thickness, from its first layer's exposed face to its last layer's back:
 * the vertex-centred finite volumes of FDS's solid phase (FDS Technical
 * Reference Guide, chapter 7). Every layer has at least one interval; the rest
 * go to the layers by their thermal thickness L / sqrt(alpha), the largest
 * remainders first. Within a layer the intervals grow by `stretch` from each of
 * its two faces towards its middle (FDS stretches from both faces too), so the
 * steep early profile under a heated face is resolved. Per unit area: node
 * capacities C (J/(m^2 K), half of each interval beside the node) and the
 * conductances G between neighbouring nodes (k / interval, W/(m^2 K)); heat,
 * their sum; x, the nodes' depths; intervals, each layer's count. A layer
 * that gives its own `stretch` (item 13's timber, plan 16.11 point 10) is
 * graded by it in place of `stretch`.
 */
export function wallStack(layers, nodes = DEFAULTS.wallNodes, stretch = DEFAULTS.wallStretch) {
  const n = Math.min(WALL_NODES_MAX, Math.max(layers.length + 1, nodes | 0));
  const spare = n - 1 - layers.length;
  const weight = layers.map((l) => l.thickness / Math.sqrt(l.k / (l.rho * l.c)));
  const total = weight.reduce((a, b) => a + b, 0);
  const want = weight.map((w) => (spare * w) / total);
  const intervals = want.map((w) => 1 + Math.floor(w));
  let left = n - 1 - intervals.reduce((a, b) => a + b, 0);
  for (const [, l] of want.map((w, l) => [w - Math.floor(w), l]).sort((a, b) => b[0] - a[0] || a[1] - b[1])) {
    if (left <= 0) break;
    intervals[l] += 1;
    left -= 1;
  }
  const C = new Float64Array(n), G = new Float64Array(n - 1), x = new Float64Array(n);
  let q = 0;
  layers.forEach((l, li) => {
    const m = intervals[li];
    const st = l.stretch ?? stretch;
    let sum = 0;
    for (let i = 0; i < m; i += 1) sum += st ** Math.min(i, m - 1 - i);
    for (let i = 0; i < m; i += 1) {
      const d = (l.thickness * st ** Math.min(i, m - 1 - i)) / sum;
      G[q] = l.k / d;
      C[q] += (l.rho * l.c * d) / 2;
      C[q + 1] += (l.rho * l.c * d) / 2;
      x[q + 1] = x[q] + d;
      q += 1;
    }
  });
  return { n, C, G, x, heat: C.reduce((a, b) => a + b, 0), thickness: x[n - 1], intervals };
}

const wallCp = new Float64Array(WALL_NODES_MAX);
const wallDp = new Float64Array(WALL_NODES_MAX);

/**
 * One step of a wall's profile: nodes T[o .. o + n) (in place), capacities
 * C[co ..] and conductances G[go ..] per unit area, by backward Euler, so that
 * a thin node next to a conductive one is stable at any step. Each end
 * exchanges with a gas at Tlo or Thi through hLo or hHi (W/(m^2 K); 0, an
 * insulated end), the gas held at its temperature for the step. The Thomas
 * algorithm solves the tridiagonal system for the nodes' changes (the delta
 * form): its right-hand side is made of temperature differences, so a wall
 * level with its gas stays exactly level in float32 too (solved for the
 * temperatures themselves, the GPU's nodes drifted by two ulps a step).
 * `out` gets the heat each end gave its gas over the step, J/m^2: the wall's
 * own heat changes by exactly minus their sum.
 */
export function wallStep(T, o, n, C, co, G, go, dt, hLo, Tlo, hHi, Thi, out) {
  for (let i = 0; i < n; i += 1) {
    const a = i > 0 ? -G[go + i - 1] : 0;
    const c = i < n - 1 ? -G[go + i] : 0;
    const t = T[o + i];
    let b = C[co + i] / dt - a - c;
    let d = (i > 0 ? a * (t - T[o + i - 1]) : 0) + (i < n - 1 ? c * (t - T[o + i + 1]) : 0);
    if (i === 0) {
      b += hLo;
      d += hLo * (Tlo - t);
    }
    if (i === n - 1) {
      b += hHi;
      d += hHi * (Thi - t);
    }
    const m = i > 0 ? b - a * wallCp[i - 1] : b;
    wallCp[i] = c / m;
    wallDp[i] = i > 0 ? (d - a * wallDp[i - 1]) / m : d / m;
  }
  let change = wallDp[n - 1];
  const hi = T[o + n - 1] + change;
  T[o + n - 1] = hi;
  let lo = hi;
  for (let i = n - 2; i >= 0; i -= 1) {
    change = wallDp[i] - wallCp[i] * change;
    lo = T[o + i] + change;
    T[o + i] = lo;
  }
  out[0] = hLo * (lo - Tlo) * dt;
  out[1] = hHi * (hi - Thi) * dt;
  return out;
}

/** A stack with its nodes in the opposite order (its last layer's back at node 0). */
function reversed(s) {
  return { ...s, C: s.C.slice().reverse(), G: s.G.slice().reverse(), x: s.x.map((v) => s.thickness - v).reverse() };
}

/**
 * The one-dimensional walls of a scene: the solid cells whose largest inert
 * material lists its layers and that are one cell thick along some axis (no
 * solid on either side along it; the domain's side counts as open), that
 * axis the wall's normal (the most gas neighbours, then the lowest axis).
 * The first layer faces the grid's interior along the normal (the room, in
 * a validation scene's compartment). Each holds its stack's real heat
 * capacity (inertC, J/K); its nodes start at ambient. Per wall: its cell, its
 * axis and stack (meta = axis + 4 stack), its nodes, the mean temperature its
 * nodes had when the walls stage last wrote it (last: what other stages add
 * to Ts since is theirs), and the heat each of its six faces gave its gas in
 * the last walls stage (Q, J). Per stack (two per material, one reversed):
 * C, G (float32, the GPU's) and its heat and thickness.
 */
function wallSetup(grid, fraction, solid, inert, inertC, P) {
  const { nx, ny, nz, h } = grid;
  const N = nx * ny * nz;
  // A material's layers that can be a profile: of positive thickness and
  // properties, no more than the nodes allow. Any other stays lumped.
  const usable = inert.map((m) => {
    const layers = (m.layers || []).filter((l) => l.thickness > 0);
    const ok = layers.length && layers.length < WALL_NODES_MAX && layers.every((l) => l.k > 0 && l.rho > 0 && l.c > 0);
    return ok ? layers : null;
  });
  // Every wall has the same number of nodes (the GPU's layout): enough for the most layered stack.
  const n = Math.min(WALL_NODES_MAX, Math.max(2, P.wallNodes | 0, ...usable.map((l) => (l ? l.length + 1 : 0))));
  const stacks = [];
  const stackOf = usable.map((layers) => {
    if (!layers) return -1;
    const s = wallStack(layers, n, P.wallStretch);
    stacks.push(s, reversed(s));
    return stacks.length - 2;
  });
  const dims = [nx, ny, nz], strides = [1, nx, nx * ny];
  // With thickWalls on, mark gas cells covered by a solid roof/ceiling above (same column
  // rule as voxelize.js interiorCells) so outdoor faces orient layers[last] toward outside air.
  let covered = null, anyCovered = false;
  if (P.thickWalls > 0) {
    covered = new Uint8Array(N);
    for (let k = 0; k < nz; k += 1) {
      for (let i = 0; i < nx; i += 1) {
        let roof = false;
        for (let j = ny - 1; j >= 0; j -= 1) {
          const c = i + nx * (j + ny * k);
          if (solid[c]) roof = true;
          else if (roof) {
            covered[c] = 1;
            anyCovered = true;
          }
        }
      }
    }
  }
  const index = new Int32Array(N).fill(-1);
  const cells = [], meta = [];
  for (let c = 0; c < N; c += 1) {
    if (!solid[c]) continue;
    let best = -1;
    for (let m = 0; m < inert.length; m += 1) if (fraction[c * MATERIALS + m] > 0 && (best < 0 || fraction[c * MATERIALS + m] > fraction[c * MATERIALS + best])) best = m;
    if (best < 0 || stackOf[best] < 0) continue;
    const p = [c % nx, Math.floor(c / nx) % ny, Math.floor(c / (nx * ny))];
    let axis = -1, most = -1;
    for (let a = 0; a < 3; a += 1) {
      const lo = p[a] > 0, hi = p[a] < dims[a] - 1;
      if ((lo && solid[c - strides[a]]) || (hi && solid[c + strides[a]])) continue;
      const gas = (lo ? 1 : 0) + (hi ? 1 : 0);
      if (gas > most) {
        most = gas;
        axis = a;
      }
    }
    let s = -1;
    if (axis >= 0) {
      // In the lower half along the normal the interior is up the axis: the first layer at the high end.
      s = stackOf[best] + (2 * p[axis] + 1 < dims[axis] ? 1 : 0);
    } else if (P.thickWalls > 0) {
      // Thick-wall face cell: gas on one side of axis `a` and backing solid on the other.
      // Tie-break across multiple gas faces: most solid transverse neighbours, then axis order (x, y, z).
      let bestSupport = -1, faceHi = false;
      for (let a = 0; a < 3; a += 1) {
        const lo = p[a] > 0, hi = p[a] < dims[a] - 1;
        const gasLo = lo && !solid[c - strides[a]];
        const gasHi = hi && !solid[c + strides[a]];
        const solLo = lo && solid[c - strides[a]];
        const solHi = hi && solid[c + strides[a]];
        if (!(gasLo && solHi) && !(gasHi && solLo)) continue;
        let support = 0;
        for (let b = 0; b < 3; b += 1) {
          if (b === a) continue;
          if (p[b] > 0 && solid[c - strides[b]]) support += 1;
          if (p[b] < dims[b] - 1 && solid[c + strides[b]]) support += 1;
        }
        if (support > bestSupport) {
          bestSupport = support;
          axis = a;
          faceHi = Boolean(gasHi && solLo);
        }
      }
      if (axis < 0) continue;
      // Indoor face: layers[0] at the gas end. Outdoor face: layers[last] at the gas end.
      // A gas neighbour is outdoor when open to the sky (no solid above it); in an unroofed
      // grid (no covered gas cell), fall back to the one-cell path's domain-centre rule.
      const gasNb = c + (faceHi ? strides[axis] : -strides[axis]);
      const outdoor = anyCovered ? !covered[gasNb] : (faceHi ? 2 * p[axis] + 1 >= dims[axis] : 2 * p[axis] + 1 < dims[axis]);
      s = stackOf[best] + (faceHi !== outdoor ? 1 : 0);
    } else {
      continue;
    }
    index[c] = cells.length;
    cells.push(c);
    meta.push(axis + 4 * s);
  }
  const W = cells.length;
  // No wall one cell thick (the walls are thicker than the cells): the walls stay lumped, at no cost.
  if (!W) return null;
  const C = new Float32Array(stacks.length * n), G = new Float32Array(stacks.length * (n - 1));
  stacks.forEach((s, k) => {
    C.set(s.C, k * n);
    G.set(s.G, k * (n - 1));
  });
  // Each stack's heat from its float32 capacities, as both paths sum them.
  const heat = Float32Array.from(stacks, (s, k) => C.subarray(k * n, (k + 1) * n).reduce((a, b) => a + b, 0));
  for (let w = 0; w < W; w += 1) inertC[cells[w]] = heat[meta[w] >> 2] * h * h;
  const wall = {
    n,
    cells: Int32Array.from(cells),
    index,
    meta: Uint32Array.from(meta),
    T: new Float32Array(W * n).fill(P.ambient),
    last: new Float32Array(W).fill(P.ambient),
    Q: new Float32Array(W * 6),
    C,
    G,
    heat,
    thickness: Float32Array.from(stacks, (s) => s.thickness),
  };
  // Item 13 (plan 16.11): timber faces, built only with the switch on.
  if (P.timberLinings > 0) timberSetup(wall, grid, solid, usable, stacks, stackOf, inert, P);
  return wall;
}

/**
 * Item 13's timber faces (calibration plan 16.11, points 1 to 12; 16.12's
 * decisions), with timberLinings on. An end face of a one-dimensional wall
 * is a timber face when the layer at that end carries `timber` ({ignition K,
 * charYield, heat J/kg}); a layer over TIMBER_MAX_THICKNESS stays inert and
 * is listed in wall.timberRefused (16.12, decision 8). A single timber layer
 * gives its wall two faces that share it (partners): together their fronts
 * stop at its thickness. Sets wall.timber (left unset when no face exists):
 * per face its wall, its end node (0 or n - 1) and the step inward, its
 * outward direction (DIRS), its layer's record (ends), its partner, and its
 * state: delta (char depth, m), charAt (the end of the step of onset, s;
 * Infinity before) and released (kg); per wall its first face and count;
 * the vapour's fuel (kind 2); and toGas (kg the gas cells were given) and
 * roundoff (J, the endotherm writes' float32 rounding, (stored - meant) x
 * capacity), for the checks.
 */
function timberSetup(W, grid, solid, usable, stacks, stackOf, inert, P) {
  const { nx, ny, nz } = grid;
  const dims = [nx, ny, nz], strides = [1, nx, nx * ny];
  const n = W.n;
  const refused = [];
  // Per stack and end (node 0, node n - 1): an index into `ends`, or -1.
  const endOf = stacks.map(() => [-1, -1]);
  const ends = [];
  let heat = null;
  usable.forEach((layers, m) => {
    if (!layers) return;
    const last = layers.length - 1;
    const ok = (l) => {
      if (!l.timber) return false;
      if (l.thickness <= TIMBER_MAX_THICKNESS) return true;
      if (!refused.some((r) => r.material === m && r.thickness === l.thickness)) refused.push({ material: m, name: inert[m].name ?? null, thickness: l.thickness });
      return false;
    };
    const base = stackOf[m];
    // The base stack has its first layer at node 0; its reversed twin, at node n - 1.
    for (const [s, layerAt] of [[base, [0, last]], [base + 1, [last, 0]]]) {
      const st = stacks[s];
      for (const e of [0, 1]) {
        const li = layerAt[e], l = layers[li];
        if (!ok(l)) continue;
        if (heat === null) heat = l.timber.heat;
        else if (l.timber.heat !== heat) throw new Error("Timber linings: one timber vapour a run (every timber layer's heat must be the same)");
        const count = stacks[base].intervals[li] + 1;
        const depth = new Float64Array(count);
        for (let i = 1; i < count; i += 1) depth[i] = Math.abs(st.x[e ? n - 1 - i : i] - st.x[e ? n - 1 : 0]);
        depth[count - 1] = l.thickness; // the layer's own thickness at its last node (point 6)
        endOf[s][e] = ends.length;
        ends.push({ count, depth, L: l.thickness, rho: l.rho, yc: l.timber.charYield, tp: l.timber.ignition, shared: last === 0 });
      }
    }
  });
  if (refused.length) W.timberRefused = refused;
  const Wn = W.cells.length;
  const first = new Int32Array(Wn).fill(-1), count = new Uint8Array(Wn);
  const wall = [], node = [], inward = [], dir = [], end = [], partner = [];
  for (let w = 0; w < Wn; w += 1) {
    const s = W.meta[w] >> 2, axis = W.meta[w] & 3;
    const c = W.cells[w];
    const p = [c % nx, Math.floor(c / nx) % ny, Math.floor(c / (nx * ny))];
    for (const e of [0, 1]) {
      if (endOf[s][e] < 0) continue;
      // On a thick-wall face cell, skip the solid-backed end so only gas-facing ends pyrolyse.
      if (P.thickWalls > 0) {
        const backSolid = e ? (p[axis] < dims[axis] - 1 && solid[c + strides[axis]]) : (p[axis] > 0 && solid[c - strides[axis]]);
        if (backSolid) continue;
      }
      if (first[w] < 0) first[w] = wall.length;
      count[w] += 1;
      wall.push(w);
      node.push(e ? n - 1 : 0);
      inward.push(e ? -1 : 1);
      // Node 0 faces down the axis (an odd direction), node n - 1 up it.
      dir.push(e ? 2 * axis : 2 * axis + 1);
      end.push(endOf[s][e]);
      partner.push(-1);
    }
    if (count[w] === 2 && ends[end[first[w]]].shared) {
      partner[first[w]] = first[w] + 1;
      partner[first[w] + 1] = first[w];
    }
  }
  const F = wall.length;
  // No timber face: the wall stays as with the switch off (no `timber`).
  if (!F) return;
  const N = grid.nx * grid.ny * grid.nz;
  W.timber = {
    faces: F,
    wall: Int32Array.from(wall),
    node: Int32Array.from(node),
    inward: Int8Array.from(inward),
    dir: Uint8Array.from(dir),
    end: Int32Array.from(end),
    partner: Int32Array.from(partner),
    ends,
    first,
    count,
    delta: new Float64Array(F),
    charAt: new Float64Array(F).fill(Infinity),
    released: new Float64Array(F),
    // Class A's CO and soot yields and its carbon for CO2 (fireClasses.js), at the timber's heat (point 9).
    fuel: { name: "timber vapour", heatOfCombustion: heat, yields: { ...FIRE_CLASSES.A.fuel.yields }, embers: false },
    gas: new Float64Array(N),
    touched: [],
    toGas: 0,
    roundoff: 0,
  };
}

/**
 * Item 13 (plan 16.11, points 5 to 8 and 11): wall w's timber faces after its
 * wallStep, before its mean is written. A face starts to pyrolyse when its
 * end node first reaches T_p (its onset). Then its char depth delta becomes
 * the largest of delta and d*, the largest depth in its layer at which the
 * nodes' temperatures, linear between neighbouring nodes, are at least T_p
 * (the layer's thickness when its last node is). For a layer two faces share,
 * d* is read along the run of nodes at or above T_p from the face, and the two
 * depths together stop at the layer's thickness. The charred mass's 1 - Y_c,
 * rho (1 - Y_c) h^2 (delta' - delta), goes to the open cell beyond the face
 * (gathered in float64; timberVapour adds it), or out of the grid on its side
 * (stats.timberOut); its endotherm, pyrolysisHeat a kg, leaves the deepest
 * node of the layer at or above T_p within the new depth.
 */
function timberFaces(sim, TB, w, c, o, co, dt) {
  const W = sim.wall, g = sim.grid, A = g.h * g.h, st = sim.stats;
  for (let f = TB.first[w], last = f + TB.count[w]; f < last; f += 1) {
    const e = TB.ends[TB.end[f]], q0 = TB.node[f], s = TB.inward[f], tp = e.tp;
    if (TB.charAt[f] === Infinity) {
      if (!(W.T[o + q0] >= tp)) continue;
      TB.charAt[f] = sim.time + dt;
      if (sim.ignitedAt[c] === Infinity) sim.ignitedAt[c] = sim.time;
      st.timberFaces += 1;
    }
    const m = e.count - 1, z = e.depth;
    let top = -1;
    if (e.shared) {
      while (top < m && W.T[o + q0 + s * (top + 1)] >= tp) top += 1;
    } else {
      for (let i = m; i >= 0; i -= 1) {
        if (W.T[o + q0 + s * i] >= tp) {
          top = i;
          break;
        }
      }
    }
    if (top < 0) continue;
    let reach = e.L;
    if (top < m) {
      const a = W.T[o + q0 + s * top], b = W.T[o + q0 + s * (top + 1)];
      reach = z[top] + ((a - tp) / (a - b)) * (z[top + 1] - z[top]);
    }
    const p = TB.partner[f];
    const next = Math.min(Math.max(TB.delta[f], reach), p >= 0 ? e.L - TB.delta[p] : e.L);
    if (!(next > TB.delta[f])) continue;
    const dm = e.rho * (1 - e.yc) * A * (next - TB.delta[f]);
    TB.delta[f] = next;
    TB.released[f] += dm;
    st.timberPyrolysed += dm;
    // The endotherm from the deepest node at or above T_p no deeper than the new front.
    let k = top;
    while (k > 0 && z[k] > next) k -= 1;
    const E = sim.P.pyrolysisHeat * dm;
    if (E !== 0) {
      const q = q0 + s * k, cap = W.C[co + q] * A;
      const meant = W.T[o + q] - E / cap;
      W.T[o + q] = meant;
      TB.roundoff += (W.T[o + q] - meant) * cap;
      st.timberEndotherm += E;
    }
    const nb = openNeighbour(sim, c % g.nx, Math.floor(c / g.nx) % g.ny, Math.floor(c / (g.nx * g.ny)), TB.dir[f]);
    if (nb < 0) {
      // Along its normal a one-dimensional wall has no solid beside it: this face is on the grid's side.
      st.timberOut += dm;
    } else {
      if (TB.gas[nb] === 0) TB.touched.push(nb);
      TB.gas[nb] += dm;
    }
  }
}

/**
 * Item 13 (plan 16.11, point 7): each open cell beside a timber face takes
 * the vapour gathered in walls as fuel of kind 2, its gas keeping its
 * enthalpy above ambient, m c_p (T - T_a), as the burner's fuel does
 * (burnInCell): the vapour brings no heat of its own.
 */
function timberVapour(sim, TB) {
  const list = TB.touched;
  if (!list.length) return;
  const Ta = sim.P.ambient;
  sim.fuelVapourKind ??= new Uint8Array(sim.N);
  for (let q = 0; q < list.length; q += 1) {
    const c = list[q], dm = TB.gas[c];
    TB.gas[c] = 0;
    const excess = sim.rho[c] * sim.V * mixtureCp(sim.Y, c * NS) * (sim.T[c] - Ta);
    addGas(sim, c, SPECIES.FUEL, dm);
    sim.T[c] = Ta + excess / (sim.rho[c] * sim.V * mixtureCp(sim.Y, c * NS));
    sim.fuelVapourKind[c] = 2;
    TB.toGas += dm;
  }
  list.length = 0;
}

/** Wall w's area on a side face (not on its normal): its edge, its thickness by the cell, at most the face. */
function wallSide(sim, w) {
  const h = sim.grid.h;
  return Math.min(sim.wall.thickness[sim.wall.meta[w] >> 2], h) * h;
}

/**
 * Heat into one end of wall w (in cell c), as the rise k (K) it would give
 * the whole cell: its end node takes it, and the cell's mean temperature
 * (Ts) and `last` rise by k alike, so the walls stage does not spread it again.
 * With `counted` (item 11, plan 13.26), returns the J by which the float32
 * writes differ from the float64 changes meant: the node's, (stored - meant)
 * by its capacity, and the mean's and `last`'s rises rounding apart, by the
 * wall's (the walls stage would spread that difference); else 0.
 */
function wallEnd(sim, w, c, end, k, counted = false) {
  const W = sim.wall, n = W.n, s = W.meta[w] >> 2;
  const q = end ? n - 1 : 0;
  if (counted) {
    const A = sim.grid.h * sim.grid.h, o = w * n + q;
    const meant = W.T[o] + (k * W.heat[s]) / W.C[s * n + q];
    W.T[o] = meant;
    const before = sim.Ts[c] - W.last[w];
    sim.Ts[c] += k;
    W.last[w] += k;
    return (W.T[o] - meant) * W.C[s * n + q] * A + (sim.Ts[c] - W.last[w] - before) * W.heat[s] * A;
  }
  W.T[w * n + q] += (k * W.heat[s]) / W.C[s * n + q];
  sim.Ts[c] += k;
  W.last[w] += k;
  return 0;
}

/**
 * Radiation leaving wall w (cell c) over its faces open to gas or the
 * domain's side (Eq. 16 per face): an end face at its end node's temperature,
 * a side face at the cell's mean over its edge's area (wallSide), each above
 * `floor` (emitAbove; with item 11, theta: surfaceFloorOf), never more than
 * half its node's (or the cell's) heat above ambient. `faceE` (six, by DIRS)
 * gets each face's energy; the energy leaves the nodes it came from. Returns
 * the total. With `tally` (item 11, plan 13.26, radiation), it also counts
 * what faces between ambient and the floor would have emitted (floor), what
 * the cap held back (capped) and the round-off of its writes (own), and sets
 * `hot` when a face it emits from is above emitAbove.
 */
function wallEmit(sim, w, c, dt, faceE, floor = sim.P.emitAbove, tally = null) {
  const { P, grid: g } = sim;
  const W = sim.wall, n = W.n;
  const o = w * n;
  if (tally) tally.hot = false;
  // Cool walls (most of them, most of the time) cast nothing. With item 11
  // a wall above ambient goes on, to count what its faces would have emitted.
  if (!(W.T[o] > floor || W.T[o + n - 1] > floor || sim.Ts[c] > floor)) {
    if (!(tally && (W.T[o] > P.ambient || W.T[o + n - 1] > P.ambient || sim.Ts[c] > P.ambient))) return 0;
  }
  const A = g.h * g.h, side = wallSide(sim, w);
  const axis = W.meta[w] & 3, s = W.meta[w] >> 2;
  const total = W.heat[s] * A;
  const Ta = P.ambient, Ta4 = Ta ** 4;
  const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
  let all = 0, sides = 0;
  for (let d = 0; d < 6; d += 1) {
    faceE[d] = 0;
    const dir = DIRS[d];
    const ii = i + dir[0], jj = j + dir[1], kk = k + dir[2];
    if (!(ii < 0 || jj < 0 || kk < 0 || ii >= g.nx || jj >= g.ny || kk >= g.nz || sim.kind[at(g, ii, jj, kk)] === GAS)) continue;
    const end = d >> 1 === axis;
    // An odd direction is down the axis: the end at node 0.
    const q = d & 1 ? 0 : n - 1;
    const Tf = end ? W.T[o + q] : sim.Ts[c];
    if (!(Tf > floor)) {
      if (tally && Tf > Ta) tally.floor += Math.min(sim.eps[c] * SIGMA * (Tf ** 4 - Ta4) * (end ? A : side) * dt, 0.5 * (end ? W.C[s * n + q] * A : total) * (Tf - Ta));
      continue;
    }
    const cap = end ? W.C[s * n + q] * A : total;
    let emitted = sim.eps[c] * SIGMA * (Tf ** 4 - Ta4) * (end ? A : side) * dt;
    const most = 0.5 * cap * (Tf - Ta);
    if (tally && emitted > most) tally.capped += emitted - Math.max(most, 0);
    emitted = Math.min(emitted, most);
    if (!(emitted > 0)) continue;
    if (tally && Tf > P.emitAbove) tally.hot = true;
    faceE[d] = emitted;
    all += emitted;
    if (!end) sides += emitted;
    else if (tally) {
      const meant = W.T[o + q] - emitted / cap;
      W.T[o + q] = meant;
      tally.own += (W.T[o + q] - meant) * cap;
    } else W.T[o + q] -= emitted / cap;
  }
  if (!(all > 0)) return 0;
  if (tally) {
    if (sides > 0) {
      for (let q = 0; q < n; q += 1) {
        const meant = W.T[o + q] - sides / total;
        W.T[o + q] = meant;
        tally.own += (W.T[o + q] - meant) * W.C[s * n + q] * A;
      }
    }
    // The mean and `last` fall alike; what their changes round apart, the walls stage would spread.
    const before = sim.Ts[c] - W.last[w];
    sim.Ts[c] -= all / total;
    W.last[w] -= all / total;
    tally.own += (sim.Ts[c] - W.last[w] - before) * total;
    return all;
  }
  if (sides > 0) for (let q = 0; q < n; q += 1) W.T[o + q] -= sides / total;
  sim.Ts[c] -= all / total;
  W.last[w] -= all / total;
  return all;
}

/**
 * One-dimensional walls (calibration plan 13.4, item 1), after conduct. Each
 * wall first takes into its nodes, evenly, what other stages added to its
 * cell's mean since its last step (embers, rays through its side faces); then
 * its side faces exchange its mean with the gas beside them over their edge's
 * area, exactly as conduct exchanges a lumped wall; then its profile steps
 * (wallStep) with each end exchanging with the gas beyond it (insulated
 * against the domain's side), the gas held at its temperature at the stage's
 * start. Every wall reads the gas before any is changed, and each gas cell
 * then takes what its wall neighbours gave it, gathered in direction order (as
 * the GPU gathers it), so no wall depends on another's order and the heat each
 * wall loses is the heat its gas gains.
 */
export function walls(sim, dt) {
  const W = sim.wall;
  if (!W) return;
  const { P, grid: g } = sim;
  const { nx, ny, h } = g;
  const A = h * h, hc = P.wallConvection, n = W.n;
  const fdsH = P.wallConvectionFds > 0;
  const out = wallOut;
  // Item 13's timber faces (timberSetup): null unless the switch is on and a face exists.
  const TB = W.timber;
  for (let w = 0; w < W.cells.length; w += 1) {
    const c = W.cells[w];
    const axis = W.meta[w] & 3, s = W.meta[w] >> 2;
    const o = w * n, co = s * n, total = W.heat[s] * A;
    const added = sim.Ts[c] - W.last[w];
    if (added !== 0) for (let q = 0; q < n; q += 1) W.T[o + q] += added;
    let mean = 0;
    for (let q = 0; q < n; q += 1) mean += W.C[co + q] * W.T[o + q];
    mean = (mean * A) / total;
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    let sides = 0;
    const side = Math.min(W.thickness[s], h) * h;
    for (let d = 0; d < 6; d += 1) {
      W.Q[w * 6 + d] = 0;
      if (d >> 1 === axis) continue;
      const nb = openNeighbour(sim, i, j, k, d);
      if (nb < 0) continue;
      const hs = fdsH ? hFds(mean - sim.T[nb], d >> 1 === 1) : hc;
      const q = exchange(mean, sim.T[nb], total, sim.rho[nb] * mixtureCp(sim.Y, nb * NS) * sim.V, hs * side, dt);
      W.Q[w * 6 + d] = q;
      sides += q;
    }
    if (sides !== 0) for (let q = 0; q < n; q += 1) W.T[o + q] -= sides / total;
    // Its ends: down the axis (an odd direction) at node 0, up it at node n - 1.
    const lo = openNeighbour(sim, i, j, k, 2 * axis + 1), hi = openNeighbour(sim, i, j, k, 2 * axis);
    const hLo = lo < 0 ? 0 : fdsH ? hFds(W.T[o] - sim.T[lo], axis === 1) : hc, hHi = hi < 0 ? 0 : fdsH ? hFds(W.T[o + n - 1] - sim.T[hi], axis === 1) : hc;
    wallStep(W.T, o, n, W.C, co, W.G, s * (n - 1), dt, hLo, lo >= 0 ? sim.T[lo] : 0, hHi, hi >= 0 ? sim.T[hi] : 0, out);
    W.Q[w * 6 + 2 * axis + 1] = out[0] * A;
    W.Q[w * 6 + 2 * axis] = out[1] * A;
    if (TB && TB.count[w] > 0) timberFaces(sim, TB, w, c, o, co, dt);
    mean = 0;
    for (let q = 0; q < n; q += 1) mean += W.C[co + q] * W.T[o + q];
    sim.Ts[c] = (mean * A) / total;
    W.last[w] = sim.Ts[c];
  }
  // Each open cell beside a wall takes what the wall's faces towards it gave
  // (summed in float64 first: a cell between two walls takes both at once).
  const heat = workArray(sim, "wallGas", sim.N, Float64Array);
  for (let pass = 0; pass < 2; pass += 1) {
    for (let w = 0; w < W.cells.length; w += 1) {
      const c = W.cells[w];
      for (let d = 0; d < 6; d += 1) {
        const q = W.Q[w * 6 + d];
        if (q === 0) continue;
        const nb = c + (d === 0 ? 1 : d === 1 ? -1 : d === 2 ? nx : d === 3 ? -nx : d === 4 ? nx * ny : -nx * ny);
        if (pass === 0) heat[nb] += q;
        else if (heat[nb] !== 0) {
          sim.T[nb] += heat[nb] / (sim.rho[nb] * mixtureCp(sim.Y, nb * NS) * sim.V);
          heat[nb] = 0;
        }
      }
    }
  }
  // Item 13: the timber faces' vapour, once every wall has stepped.
  if (TB) timberVapour(sim, TB);
}

const wallOut = [0, 0];

// ------------------------------------------------------ soot deposition

/** Air's dynamic viscosity, Pa s: Sutherland's law (1.716e-5 Pa s at 273.15 K, S = 110.4 K). */
export function viscosity(T) {
  return 1.716e-5 * (T / 273.15) ** 1.5 * ((273.15 + 110.4) / (T + 110.4));
}

/**
 * A particle's Cunningham slip factor at gas temperature T (Floyd, Overholt
 * and Ezekoye 2014, eqs. 2 and 3): Cn = 1 + 1.25 Kn + 0.41 Kn exp(-0.88 / Kn),
 * Kn = (lambda / r) (T / T_inf), the gas's mean free path lambda 0.065 um at 25 C.
 */
export function slipFactor(d, T) {
  const Kn = (0.065e-6 / (d / 2)) * (T / 298.15);
  return { Kn, Cn: 1 + 1.25 * Kn + 0.41 * Kn * Math.exp(-0.88 / Kn) };
}

/**
 * Soot's thermophoretic velocity towards a wall at Tw from gas at Tg (m/s;
 * 0 from gas no hotter than the wall): Talbot, Cheng, Schefer and Willis's
 * (1980) u = K_th nu (dT/dx) / Tg with K_th = 2 Cs (a + Ct Kn) Cn / ((1 + 3
 * Cm Kn)(1 + 2 a + 2 Ct Kn)), Cs 1.17, Ct 2.18, Cm 1.14, a = kg / kp; and
 * FDS's wall gradient from the wall's heat transfer coefficient, dT/dx =
 * h (Tg - Tw) / kg, the gradient a coarse grid cannot resolve (Floyd et al.
 * eqs. 4 to 6). The gas's conductivity from its viscosity, kg = mu cp / 0.71.
 */
export function thermophoreticVelocity(Tg, Tw, rhoGas, cp, h, P) {
  if (!(Tg > Tw) || !(h > 0)) return 0;
  const mu = viscosity(Tg), kg = (mu * cp) / 0.71;
  const { Kn, Cn } = slipFactor(P.sootThermophoreticDiameter, Tg);
  const a = kg / P.sootConductivity;
  const K = (2 * 1.17 * (a + 2.18 * Kn) * Cn) / ((1 + 3 * 1.14 * Kn) * (1 + 2 * a + 2 * 2.18 * Kn));
  return ((K * mu) / (rhoGas * Tg)) * ((h * (Tg - Tw)) / kg);
}

/** Soot's settling velocity in gas at T (m/s): Stokes's with the slip factor, rho_p d^2 g Cn / (18 mu) (Floyd et al. eq. 1, spheres). */
export function settlingVelocity(T, P) {
  const d = P.sootDiameter;
  return (P.sootDensity * d * d * Math.abs(P.gravity) * slipFactor(d, T).Cn) / (18 * viscosity(T));
}

/**
 * Soot deposition (calibration plan 13.4, item 2), after the walls: each open
 * cell loses soot to every solid face beside it at the deposition velocity
 * of that face, thermophoretic towards a cooler surface (its surface
 * temperature: a one-dimensional wall's end node facing the cell, else the
 * cell's Ts) plus gravitational settling onto the solid below; FDS's
 * velocities, summed per face as FDS sums them (Floyd et al.; turbulent
 * deposition, also FDS's, is not modelled). Over the step the cell's soot
 * falls as exp(-sum(u) dt / h), all its faces h^2 over its volume h^3 (the
 * exact solution of FDS's explicit removal, as every rate here is
 * integrated). What leaves the gas is the cell's sootDeposit and
 * stats.sootDeposited, so the soot released equals that in the gas, on the
 * surfaces and gone out of the domain. Gravitational settling within the gas
 * (FDS's drift in the species transport) is not modelled: 1 um soot settles
 * at about 0.1 mm/s.
 */
export function deposition(sim, dt) {
  const { P, grid: g } = sim;
  if (!(P.sootDeposition > 0) || !sim.sootDeposit) return;
  const { nx, ny, h } = g;
  const kind = sim.kind;
  const hc = P.wallConvection;
  // A cell with all six neighbours open (most of them) has no surface.
  const mask = topology(sim).mask;
  for (let c = 0; c < sim.N; c += 1) {
    if (kind[c] === SOLID || mask[c] === 63) continue;
    const ys = sim.Y[c * NS + SPECIES.SOOT];
    if (!(ys > 0)) continue;
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    let rate = 0;
    for (let d = 0; d < 6; d += 1) {
      const n = solidNeighbour(sim, i, j, k, d);
      if (n < 0) continue;
      rate += thermophoreticVelocity(sim.T[c], surfaceTemperature(sim, n, d), sim.rho[c], mixtureCp(sim.Y, c * NS), hc, P);
      // Settling onto the solid below (DIRS[3] is down).
      if (d === 3) rate += settlingVelocity(sim.T[c], P);
    }
    if (!(rate > 0)) continue;
    const dm = sim.rho[c] * ys * sim.V * -Math.expm1((-rate * dt) / h);
    delta.fill(0);
    delta[SPECIES.SOOT] = -dm;
    // Item 5 (plan 16.61): the soot that awaits step 2 deposits in the same share.
    if (sim.Yi) deltaI[1] = -dm * Math.min(1, sim.Yi[c * NI + 1] / ys);
    changeGas(sim, c, delta);
    sim.sootDeposit[c] += dm;
    sim.stats.sootDeposited += dm;
  }
}

/** The solid neighbour of cell (i, j, k) in direction d, or -1. */
function solidNeighbour(sim, i, j, k, d) {
  const g = sim.grid;
  const dir = DIRS[d];
  const ii = i + dir[0], jj = j + dir[1], kk = k + dir[2];
  if (ii < 0 || jj < 0 || kk < 0 || ii >= g.nx || jj >= g.ny || kk >= g.nz) return -1;
  const n = at(g, ii, jj, kk);
  return sim.kind[n] === SOLID ? n : -1;
}

/**
 * The temperature of solid n's face towards the cell in direction d from it:
 * a one-dimensional wall's end node when the face is on its normal (the cell
 * up the axis faces its low end), else n's Ts.
 */
function surfaceTemperature(sim, n, d) {
  const W = sim.wall;
  const w = W ? W.index[n] : -1;
  if (w < 0 || d >> 1 !== (W.meta[w] & 3)) return sim.Ts[n];
  // From the cell, an even direction is up the axis: the wall is above it, the cell faces its low end (node 0).
  return W.T[w * W.n + (d & 1 ? W.n - 1 : 0)];
}

/** The open (not solid) neighbour of cell (i, j, k) in direction d, or -1 (a solid, or outside the domain). */
function openNeighbour(sim, i, j, k, d) {
  const g = sim.grid;
  const dir = DIRS[d];
  const ii = i + dir[0], jj = j + dir[1], kk = k + dir[2];
  if (ii < 0 || jj < 0 || kk < 0 || ii >= g.nx || jj >= g.ny || kk >= g.nz) return -1;
  const nb = at(g, ii, jj, kk);
  return sim.kind[nb] === SOLID ? -1 : nb;
}

/**
 * The gas's expansion (proposal F): at constant pressure a cell whose gas is
 * heated from T0 to T1 swells by ln(T1/T0) of its volume, and that volume
 * must leave it. Each step's heat sources are read as the change of T they
 * make, apart from the advection's: those before it (the pilot or burner,
 * particles, radiation) at the step's start, and those after it (diffusion,
 * ducts, chemistry, spray, conduction) since the advection. The projection
 * then asks the flow for that divergence. The domain's shell is held at
 * ambient and expands nothing.
 */
function expansionStart(sim) {
  if (!(sim.P.expansion > 0)) return;
  if (sim.P.conserveMass > 0) {
    const R0 = workArray(sim, "expandR0", sim.N, Float64Array);
    for (let c = 0; c < sim.N; c += 1) R0[c] = sim.kind[c] === SOLID ? 1 : sim.rho[c] / (gasDensity(sim.T[c], sim.Y, c * NS) * zonePressure(sim, c));
  } else copyOf(sim, "expandT0", sim.T);
}

function expansionBeforeAdvect(sim) {
  if (!(sim.P.expansion > 0)) return;
  const D = workArray(sim, "expand", sim.N, Float64Array);
  if (sim.P.conserveMass > 0) {
    const R0 = sim.work.expandR0;
    for (let c = 0; c < sim.N; c += 1) {
      if (sim.kind[c] === SOLID) { D[c] = 0; continue; }
      const rNow = sim.rho[c] / (gasDensity(sim.T[c], sim.Y, c * NS) * zonePressure(sim, c));
      D[c] = Math.log(rNow / R0[c]);
    }
  } else {
    const T0 = sim.work.expandT0;
    for (let c = 0; c < sim.N; c += 1) D[c] = sim.kind[c] === SOLID ? 0 : Math.log(sim.T[c] / T0[c]);
  }
}

function expansionAfterAdvect(sim) {
  if (!(sim.P.expansion > 0)) return;
  if (sim.P.conserveMass > 0) {
    const R1 = workArray(sim, "expandR1", sim.N, Float64Array);
    for (let c = 0; c < sim.N; c += 1) R1[c] = sim.kind[c] === SOLID ? 1 : sim.rho[c] / (gasDensity(sim.T[c], sim.Y, c * NS) * zonePressure(sim, c));
  } else copyOf(sim, "expandT1", sim.T);
}

function expansionEnd(sim, dt) {
  if (!(sim.P.expansion > 0)) return;
  const { nx, ny, nz } = sim.grid;
  const D = sim.work.expand, T1 = sim.work.expandT1;
  // Conservative low-Mach mode: drive the projection divergence purely from the step's physical
  // EOS volume change (heat, cooling, species and mass sources over dt, invariant to substepping),
  // without closed-loop density relaxation into D (which causes Routh-Hurwitz breathing oscillations
  // with warm-started finite-sweep Gauss-Seidel on long corridors).
  if (sim.P.conserveMass > 0) {
    const R1 = sim.work.expandR1;
    const cap = 0.5 / dt;
    for (let c = 0; c < sim.N; c += 1) {
      if (sim.kind[c] === SOLID) continue;
      const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
      if (i === 0 || k === 0 || i === nx - 1 || k === nz - 1 || j === ny - 1) D[c] = 0;
      else {
        const pi = zonePressure(sim, c);
        const rhoStar = gasDensity(sim.T[c], sim.Y, c * NS) * pi;
        const rNow = sim.rho[c] / rhoStar;
        const dPhys = (D[c] + Math.log(rNow / R1[c])) / dt;
        D[c] = Math.max(-cap, Math.min(cap, dPhys));
      }
    }
  } else if (sim.sourceExpand) sourceExpansionEnd(sim, dt, D, T1);
  else for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === SOLID) continue;
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    if (i === 0 || k === 0 || i === nx - 1 || k === nz - 1 || j === ny - 1) D[c] = 0;
    else D[c] = (D[c] + Math.log(sim.T[c] / T1[c])) / dt;
  }
  // Vent leaks in open regions: the gas they let out or the air they drew in (ventLeaks).
  const L = sim.ventLeaks, leak = sim.work.leakDiv;
  if (L && leak) for (let q = 0; q < L.length; q += 1) D[L[q].cell] += leak[q];
}

/**
 * Item 16 (calibration plan 16.19 points 4 and 7): expansionEnd's loop with
 * the sources' moles. An open cell outside the domain's shell whose A (the
 * sum of its changes' ln(1 + dn/n) since the last expansionEnd, changeGas)
 * is not 0 takes D = (D + ln(T/T1) + A) / dt, the ln of its gas's volume
 * ratio over the step's sources, the moles and the heat together; one whose
 * A is 0 takes expansionEnd's own line. The shell's cells are held at 0, as
 * now. Then A is cleared, so every change counts once, in the step whose
 * expansionEnd follows it. Tallies: stats.sourceVolume, the sum of V A over
 * the open cells outside sealed regions and the shell (what the flow is asked
 * to carry out of open regions); and stats.sourceShortfall (plan 16.24 point
 * 14), the sum over the same cells of V (e^A - 1 - A): the volume the moles
 * take at constant pressure, V (e^A - 1), less what the flow is asked, which
 * the density reset still deletes.
 */
function sourceExpansionEnd(sim, dt, D, T1) {
  const { nx, ny, nz } = sim.grid;
  const A = sim.sourceExpand;
  const { region, sealed } = topology(sim);
  let volume = 0, shortfall = 0;
  for (let c = 0; c < sim.N; c += 1) {
    const a = A[c];
    if (a !== 0) A[c] = 0;
    if (sim.kind[c] === SOLID) continue;
    const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
    if (i === 0 || k === 0 || i === nx - 1 || k === nz - 1 || j === ny - 1) D[c] = 0;
    else if (a !== 0) {
      D[c] = (D[c] + Math.log(sim.T[c] / T1[c]) + a) / dt;
      if (!(region[c] >= 0 && sealed[region[c]])) {
        volume += sim.V * a;
        shortfall += sim.V * (Math.expm1(a) - a);
      }
    } else D[c] = (D[c] + Math.log(sim.T[c] / T1[c])) / dt;
  }
  sim.stats.sourceVolume += volume;
  sim.stats.sourceShortfall += shortfall;
}

/**
 * The expansion's four stages alone, for the checks
 * (tools/source-expansion-check.mjs, calibration plan 16.19 point 8); no run
 * calls them: expansionStart, expansionBeforeAdvect, expansionAfterAdvect and
 * expansionEnd, as step runs them.
 */
export const expansionStages = Object.freeze({ expansionStart, expansionBeforeAdvect, expansionAfterAdvect, expansionEnd });

/**
 * Line 31: the equation of state for every open cell, a pressure zone's at
 * its pressure: after the heat sources (resolve) each zone's pressure is
 * found again from its gas (pressureZones); after the advection, zoneTransport.
 */
function updateDensity(sim, resolve = true, leakDt = 0) {
  if (sim.P.conserveMass > 0) {
    if (resolve) pressureZones(sim, leakDt);
    return;
  }
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === SOLID) continue;
    sim.rho[c] = gasDensity(sim.T[c], sim.Y, c * NS);
  }
  if (resolve) pressureZones(sim, leakDt);
  else zoneTransport(sim);
}

/**
 * A pressure zone after the advection. Its T is the gas law's at the zone's
 * pressure already, but the transport does not keep a zone's mass exactly
 * (in the heat-closure mix box it lost 0.9 % in 10 s, its volume kept): the
 * zone's densities and pressure are scaled back to its mass at the same T,
 * so the transport's error is not taken as the zone's gas being compressed
 * (which heated the mix box's gas by 3 % of its heat).
 */
function zoneTransport(sim) {
  const Z = zoneState(sim);
  if (!Z) return;
  const S = Z.pi.length;
  if (zoneScratch.G.length < S) {
    zoneScratch.G = new Float64Array(S);
    zoneScratch.K = new Float64Array(S);
  }
  const M = zoneScratch.G;
  M.fill(0, 0, S);
  for (let q = 0; q < Z.list.length; q += 1) {
    const c = Z.list[q], z = Z.cell[c];
    sim.rho[c] *= Z.pi[z];
    M[z] += sim.rho[c] * sim.V;
  }
  for (let z = 0; z < S; z += 1) {
    Z.ratio[z] = Z.mass[z] / M[z];
    Z.pi[z] *= Z.ratio[z];
  }
  for (let q = 0; q < Z.list.length; q += 1) {
    const c = Z.list[q];
    sim.rho[c] *= Z.ratio[Z.cell[c]];
  }
}

/**
 * The pressure zones (calibration plan 13.8, item 5): the sealed regions of
 * topology(), each with its pressure as a share of ambient (pi) and its gas's
 * mass, which changes only by its cells' species sources (changeGas). At the
 * first step every zone is at ambient pressure with the gas it has then. Null
 * when off or no region is sealed.
 */
export function zoneState(sim) {
  if (!(sim.P.pressureZones > 0)) return null;
  const topo = topology(sim);
  let Z = sim.zones;
  if (Z && Z.version === topo.version) return Z;
  const index = new Int32Array(topo.sealed.length).fill(-1);
  let S = 0;
  for (let r = 0; r < topo.sealed.length; r += 1) if (topo.sealed[r]) index[r] = S++;
  if (!S) {
    sim.zones = null;
    return null;
  }
  const cell = new Int32Array(sim.N).fill(-1);
  const list = [];
  for (let c = 0; c < sim.N; c += 1) {
    if (topo.region[c] >= 0) cell[c] = index[topo.region[c]];
    if (cell[c] >= 0) list.push(c);
  }
  // The regions only change if a cell turns solid, which none does; should
  // their number change, every zone starts again at ambient pressure.
  const keep = Z && Z.pi.length === S;
  const volume = new Float64Array(S);
  for (const c of list) volume[cell[c]] += sim.V;
  Z = sim.zones = {
    version: topo.version,
    cell,
    // The zones' cells in cell order.
    list: Int32Array.from(list),
    pi: keep ? Z.pi : new Float64Array(S).fill(1),
    mass: keep ? Z.mass : zoneMasses(sim, cell, S),
    source: keep ? Z.source : new Float64Array(S),
    ratio: new Float64Array(S),
    // The last update's rise of T, ratio^kappa.
    kappa: new Float64Array(S),
    volume,
    // Its leaks (leakTerms: per zone, from termStart, each C_d A, n and
    // dp_ref), the share of its gas each zone takes in as ambient air at its
    // next update, and the mass the last update let out.
    ...leakTerms(sim, cell, list, S),
    inflow: keep && Z.inflow ? Z.inflow : new Float64Array(S),
    out: new Float64Array(S),
  };
  return Z;
}

/**
 * The run's leaks (P.leakage; plan 13.11, item 7) as the solver's: each a
 * term C_d A, n, dp_ref. Zone leaks (no ventXb; toZone 0 or 'AMBIENT') go to
 * every pressure zone, or to the zone holding their `cell`; vent leaks
 * (ventXb, FDS's frame: the grid's (x, z, y), as tools/calibration/lib/fds.mjs
 * maps it) go to the zone holding the vent's cell, and in an open region
 * stay vent leaks (ventLeaks). Leaks between two zones are not modelled and
 * are counted (stats.leaksIgnored). Without P.leakage, each zone's
 * construction: its faces against solids (or the ground) that stand upright
 * times leakageWall, those that lie flat times leakageFloor, as one term of
 * exponent 1/2.
 */
function leakTerms(sim, cell, list, S) {
  const { P, grid: g } = sim;
  const terms = Array.from({ length: S }, () => []);
  if (Array.isArray(P.leakage)) {
    for (const e of P.leakage) {
      const term = leakTerm(P, e);
      if (!term) continue;
      if (e.ventXb) {
        const c = ventCell(g, e.ventXb);
        if (c >= 0 && cell[c] >= 0) terms[cell[c]].push(term);
      } else if (e.toZone === undefined || e.toZone === 0 || e.toZone === "AMBIENT") {
        if (Number.isInteger(e.cell)) {
          if (cell[e.cell] >= 0) terms[cell[e.cell]].push(term);
        } else for (const t of terms) t.push(term);
      }
    }
  } else {
    const A = g.h * g.h;
    const area = new Float64Array(S);
    for (const c of list) {
      const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
      for (let d = 0; d < 6; d += 1) {
        const dir = DIRS[d];
        const ii = i + dir[0], jj = j + dir[1], kk = k + dir[2];
        const closed = jj < 0 || (ii >= 0 && kk >= 0 && ii < g.nx && jj < g.ny && kk < g.nz && sim.kind[at(g, ii, jj, kk)] === SOLID);
        if (closed) area[cell[c]] += A * (d === 2 || d === 3 ? P.leakageFloor : P.leakageWall);
      }
    }
    for (let z = 0; z < S; z += 1) if (area[z] > 0) terms[z].push({ CA: P.leakageDischarge * area[z], n: 0.5, ref: 4 });
  }
  const termStart = new Int32Array(S + 1);
  for (let z = 0; z < S; z += 1) termStart[z + 1] = termStart[z] + terms[z].length;
  const flat = terms.flat();
  return { termStart, termCA: Float64Array.from(flat, (t) => t.CA), termN: Float64Array.from(flat, (t) => t.n), termRef: Float64Array.from(flat, (t) => t.ref) };
}

/** A leak entry (the harness's format) as a term { CA, n, ref }, or null with no area. */
function leakTerm(P, e) {
  const A = e.area_m2 ?? e.area ?? 0;
  if (!(A > 0)) return null;
  return { CA: (e.dischargeCoefficient ?? P.leakageDischarge) * A, n: e.pressureExponent ?? 0.5, ref: e.referencePressure_Pa ?? 4 };
}

/** The grid cell at the middle of an FDS XB [x0, x1, y0, y1, z0, z1] (FDS's frame: the grid's (x, z, y)), clamped into the grid. */
function ventCell(g, xb) {
  const local = [(xb[0] + xb[1]) / 2, (xb[4] + xb[5]) / 2, (xb[2] + xb[3]) / 2];
  const n = [g.nx, g.ny, g.nz];
  const idx = local.map((x, d) => Math.min(n[d] - 1, Math.max(0, Math.floor((x - g.origin[d]) / g.h))));
  return at(g, idx[0], idx[1], idx[2]);
}

/** The vent leaks of P.leakage whose cell is open (in an open region they stay vent leaks; ventLeaks), each { cell, CA, n, ref }; null if none. */
export function ventLeakList(sim) {
  const { P, grid: g } = sim;
  if (!Array.isArray(P.leakage)) return null;
  const out = [];
  for (const e of P.leakage) {
    if (!e.ventXb) continue;
    const term = leakTerm(P, e);
    const c = ventCell(g, e.ventXb);
    if (term && sim.kind[c] !== SOLID) out.push({ cell: c, ...term });
  }
  return out.length ? out : null;
}

/** A leak's mass flow (kg/s) at a pressure difference dp (Pa) for gas of density rho: FDS's C_d A (dp / dp_ref)^(n - 1/2) sqrt(2 rho dp). */
export function leakFlow(CA, n, ref, dp, rho) {
  if (!(dp > 0)) return 0;
  return CA * Math.pow(dp / ref, n - 0.5) * Math.sqrt(2 * rho * dp);
}

/**
 * The gas a pressure zone lets out (positive) or draws in over dt (plan
 * 13.11, item 7): the sum of its leaks' flows, the donor's density (the
 * zone's mean leaving, ambient air entering), taken at the step's end
 * (implicit): with pressure pi(m) = (m / (pi_0^kappa G))^(1 / (1 - kappa)) the
 * zone's at mass m, the dm that its leaks pass at pi(M -+ dm) over dt, by
 * bisection between nothing and the mass at ambient pressure. terms: the
 * zone's C_d A, n and dp_ref from index `from` to `to`.
 */
export function zoneLeak(M, ambientMass, kappa, volume, rhoAir, dt, termCA, termN, termRef, from, to) {
  if (to <= from || M === ambientMass) return 0;
  const out = M > ambientMass;
  const piOf = (m) => Math.pow(m / ambientMass, 1 / (1 - kappa));
  let lo = 0, hi = Math.abs(M - ambientMass);
  for (let it = 0; it < 60; it += 1) {
    const mid = 0.5 * (lo + hi);
    const dp = out ? P_AMBIENT * (piOf(M - mid) - 1) : P_AMBIENT * (1 - piOf(M + mid));
    const rho = out ? (M - mid) / volume : rhoAir;
    let flow = 0;
    for (let q = from; q < to; q += 1) flow += leakFlow(termCA[q], termN[q], termRef[q], dp, rho);
    if (mid > flow * dt) hi = mid;
    else lo = mid;
  }
  const dm = 0.5 * (lo + hi);
  return out ? dm : -dm;
}

/**
 * Vent leaks in open regions (plan 13.11, item 7: an HVAC leak at a vent
 * between its cell and ambient), before the expansion is read: the cell's
 * pressure over ambient is the projection's (sim.p, Pa, the ambient's
 * hydrostatics taken out); gas let out leaves as a sink in the cell's
 * expansion (the transport carries it), ambient air drawn in is mixed into
 * the cell at constant pressure and its volume added to the cell's
 * expansion. The divergences wait in work.leakDiv for expansionEnd. Leaks in
 * a pressure zone are the zone's (pressureZones).
 */
function ventLeaks(sim, dt) {
  if (sim.ventLeaks === undefined) sim.ventLeaks = ventLeakList(sim);
  const L = sim.ventLeaks;
  if (!L) return;
  const D = workArray(sim, "leakDiv", L.length, Float64Array);
  const Z = sim.zones;
  for (let q = 0; q < L.length; q += 1) {
    const { cell: c, CA, n, ref } = L[q];
    D[q] = 0;
    if (sim.kind[c] === SOLID || (Z && Z.cell[c] >= 0)) continue;
    const dp = sim.p[c], o = c * NS, m = sim.rho[c] * sim.V;
    if (dp > 0) {
      const flow = leakFlow(CA, n, ref, dp, sim.rho[c]);
      if (sim.P.conserveMass > 0) sim.rho[c] = Math.max(0.01 * sim.rho0, (m - flow * dt) / sim.V);
      else D[q] = -flow / sim.rho[c] / sim.V;
      sim.stats.leakMass += flow * dt;
      const leakCp = mixtureCp(sim.Y, o);
      sim.stats.leakEnthalpy += flow * dt * leakCp * sim.T[c];
      sim.stats.leakHeat += flow * dt * leakCp * (sim.T[c] - sim.P.ambient);
    } else if (dp < 0) {
      const dm = leakFlow(CA, n, ref, -dp, sim.rho0) * dt;
      const H = m * mixtureCp(sim.Y, o) * sim.T[c] + dm * CP_AIR * sim.P.ambient;
      for (let s = 0; s < NS; s += 1) sim.Y[o + s] = (sim.Y[o + s] * m + (s === SPECIES.O2 ? Y_O2_AIR * dm : 0)) / (m + dm);
      sim.T[c] = H / ((m + dm) * mixtureCp(sim.Y, o));
      if (sim.P.conserveMass > 0) sim.rho[c] = (m + dm) / sim.V;
      else D[q] = Math.log1p(dm / m) / dt;
      // Item 5 (plan 16.61): the air drawn in holds no intermediate products.
      if (sim.Yi) for (let s = 0; s < NI; s += 1) sim.Yi[c * NI + s] = (sim.Yi[c * NI + s] * m) / (m + dm);
      sim.stats.leakMass -= dm;
      sim.stats.leakEnthalpy -= dm * CP_AIR * sim.P.ambient;
    }
  }
}

/** Each zone's gas mass at ambient pressure (kg): its cells' gas-law densities at their T. */
function zoneMasses(sim, cell, S) {
  const m = new Float64Array(S);
  for (let c = 0; c < sim.N; c += 1) if (cell[c] >= 0) m[cell[c]] += gasDensity(sim.T[c], sim.Y, c * NS) * sim.V;
  return m;
}

/** Cell c's pressure as a share of ambient: its zone's, else 1. */
export function zonePressure(sim, c) {
  const Z = sim.zones;
  return Z && Z.cell[c] >= 0 ? Z.pi[Z.cell[c]] : 1;
}

/**
 * Each zone's pressure from its gas's mass and heat (FDS's pressure zones;
 * plan 13.8, item 5). The heat sources add heat as at constant pressure (the
 * solver's convention); a zone's gas cannot expand, so it is compressed
 * adiabatically back into its volume: its pressure goes from pi_0 to pi_1 and
 * every cell's T rises by (pi_1 / pi_0)^kappa, kappa = R / (M c_p) (the zone's
 * mass-weighted mean), which is heating at constant volume. pi_1 is the one at
 * which the zone's cells hold its mass exactly: with G the cells' mass at
 * ambient pressure and their present T, M = pi_1^(1 - kappa) pi_0^kappa G, so
 * pi_1 / pi_0 = (1 + y)^(1 / (1 - kappa)) with y = M / (pi_0 G) - 1, the
 * zone's small imbalance (taken through ln(1 + y), which float32 keeps where
 * a power of a number near 1 does not). Then each cell's density is the gas
 * law's at its new T times pi_1. Run before the advection and after the heat
 * sources.
 */
export function pressureZones(sim, leakDt = 0) {
  const Z = zoneState(sim);
  if (!Z) return;
  const S = Z.pi.length;
  const Ta = sim.P.ambient;
  const conserve = sim.P.conserveMass > 0;
  if (zoneScratch.G.length < S) {
    zoneScratch.G = new Float64Array(S);
    zoneScratch.K = new Float64Array(S);
  }
  const G = zoneScratch.G, K = zoneScratch.K;
  G.fill(0, 0, S);
  K.fill(0, 0, S);
  for (let q = 0; q < Z.list.length; q += 1) {
    const c = Z.list[q], z = Z.cell[c], o = c * NS;
    // Ambient air the last update drew in, mixed into each cell by its share
    // of the zone's gas, at ambient temperature and constant pressure (zoneLeak).
    const a = Z.inflow[z];
    if (a > 0) {
      const m = sim.rho[c] * sim.V, dm = a * m;
      const H = m * mixtureCp(sim.Y, o) * sim.T[c] + dm * CP_AIR * Ta;
      for (let s = 0; s < NS; s += 1) sim.Y[o + s] = (sim.Y[o + s] * m + (s === SPECIES.O2 ? Y_O2_AIR * dm : 0)) / (m + dm);
      sim.T[c] = H / ((m + dm) * mixtureCp(sim.Y, o));
      sim.rho[c] = (m + dm) / sim.V;
      // Item 5 (plan 16.61): the air drawn in holds no intermediate products.
      if (sim.Yi) for (let s = 0; s < NI; s += 1) sim.Yi[c * NI + s] = (sim.Yi[c * NI + s] * m) / (m + dm);
      Z.source[z] += dm;
      sim.stats.leakMass -= dm;
      sim.stats.leakEnthalpy -= dm * CP_AIR * Ta;
    }
    // The gas law's moles per kg and the mixture's c_p in one pass (gasDensity, mixtureCp).
    let inv = 0, cp = 0, rest = 1;
    for (let s = 0; s < NS; s += 1) {
      const y = sim.Y[o + s];
      inv += y / MOLAR[s];
      cp += y * CP[s];
      rest -= y;
    }
    inv += Math.max(0, rest) / MOLAR_N2;
    cp += Math.max(0, rest) * CP_N2;
    if (conserve) {
      // Exact ideal-gas pressure sum P_cp V_z = sum(rho V (R/M) T) and enthalpy sum H_z = sum(rho V cp T):
      // invariant under conservative advection even when local rho differs slightly from rho*, so advective
      // transport never triggers spurious adiabatic compression/expansion.
      const mc = sim.rho[c] * sim.V;
      G[z] += mc * R_GAS * inv * sim.T[c];
      K[z] += mc * cp * sim.T[c];
    } else {
      const m = (P_AMBIENT / (R_GAS * sim.T[c] * inv)) * sim.V;
      G[z] += m;
      K[z] += (m * R_GAS * inv) / cp;
    }
  }
  for (let z = 0; z < S; z += 1) {
    Z.mass[z] += Z.source[z];
    Z.source[z] = 0;
    Z.inflow[z] = 0;
    Z.out[z] = 0;
    const kappa = conserve ? G[z] / K[z] : K[z] / G[z];
    let piCp = conserve ? G[z] / (P_AMBIENT * Z.volume[z]) : 0;
    // Leakage over the step (zoneLeak): gas let out leaves at once, at the
    // zone's state; air drawn in is mixed in at the next update.
    if (leakDt > 0 && Z.termStart[z + 1] > Z.termStart[z]) {
      const ambMass = conserve ? (Z.mass[z] * Math.pow(Z.pi[z], kappa)) / piCp : Math.pow(Z.pi[z], kappa) * G[z];
      const dm = zoneLeak(Z.mass[z], ambMass, kappa, Z.volume[z], sim.rho0, leakDt, Z.termCA, Z.termN, Z.termRef, Z.termStart[z], Z.termStart[z + 1]);
      if (dm > 0) {
        Z.out[z] = dm;
        Z.mass[z] -= dm;
        if (conserve) piCp *= Z.mass[z] / (Z.mass[z] + dm);
      } else if (dm < 0) Z.inflow[z] = -dm / Z.mass[z];
    }
    const lr = conserve
      ? Math.log1p((piCp - Z.pi[z]) / Z.pi[z]) / (1 - kappa)
      : Math.log1p((Z.mass[z] - Z.pi[z] * G[z]) / (Z.pi[z] * G[z])) / (1 - kappa);
    Z.ratio[z] = Math.exp(lr);
    // Each cell's T rises by ratio^kappa.
    Z.kappa[z] = Math.exp(kappa * lr);
    Z.pi[z] *= Z.ratio[z];
  }
  for (let q = 0; q < Z.list.length; q += 1) {
    const c = Z.list[q], z = Z.cell[c];
    const T = sim.T[c] * Z.kappa[z];
    sim.T[c] = T;
    if (sim.P.conserveMass > 0) {
      if (Z.out[z] > 0) {
        const share = Z.out[z] / (Z.mass[z] + Z.out[z]);
        const dm = share * sim.rho[c] * sim.V;
        const leakCp = mixtureCp(sim.Y, c * NS);
        sim.stats.leakMass += dm;
        sim.stats.leakEnthalpy += dm * leakCp * T;
        sim.stats.leakHeat += dm * leakCp * (T - Ta);
        sim.rho[c] *= 1 - share;
      }
    } else {
      sim.rho[c] = gasDensity(T, sim.Y, c * NS) * Z.pi[z];
      // The gas let out, tallied at the zone's state (its share of each cell's enthalpy, absolute and sensible above Ta).
      if (Z.out[z] > 0) {
        const share = Z.out[z] / Z.mass[z];
        const dm = share * sim.rho[c] * sim.V;
        const leakCp = mixtureCp(sim.Y, c * NS);
        sim.stats.leakMass += dm;
        sim.stats.leakEnthalpy += dm * leakCp * T;
        sim.stats.leakHeat += dm * leakCp * (T - Ta);
      }
    }
  }
}

const zoneScratch = { G: new Float64Array(0), K: new Float64Array(0) };
/** Air's specific heat at constant pressure, J/(kg K), by the solver's species values. */
const CP_AIR = Y_O2_AIR * 918 + (1 - Y_O2_AIR) * 1040;

/** Line 32: the domain's sides are open to still ambient air. */
function boundaries(sim) {
  const { grid: g, P } = sim;
  const { nx, ny, nz } = g;
  const reset = (c) => {
    // The heat and the soot the shell's gas carried, leaving the domain (for budgets only).
    sim.stats.shellHeat += sim.rho[c] * sim.V * mixtureCp(sim.Y, c * NS) * (sim.T[c] - P.ambient);
    sim.stats.sootLeft += sim.rho[c] * sim.V * sim.Y[c * NS + SPECIES.SOOT];
    sim.T[c] = P.ambient;
    for (let q = 0; q < NS; q += 1) sim.Y[c * NS + q] = 0;
    sim.Y[c * NS + SPECIES.O2] = Y_O2_AIR;
    if (sim.Yi) for (let q = 0; q < NI; q += 1) sim.Yi[c * NI + q] = 0;
    sim.rho[c] = sim.rho0;
  };
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        if (i === 0 || k === 0 || i === nx - 1 || k === nz - 1 || j === ny - 1) {
          const c = at(g, i, j, k);
          if (sim.kind[c] !== SOLID) reset(c);
        }
      }
    }
  }
}

/**
 * Per open cell: which of its six neighbours are open cells (bit d for
 * DIRS[d]), how many pressure links it has (open neighbours plus open domain
 * sides; the ground is closed), and the open cells split red and black.
 * Rebuilt only when a cell changes kind (fuel burnt out).
 */
export function topology(sim) {
  if (sim.topo && sim.topo.version === sim.kindVersion) return sim.topo;
  const g = sim.grid;
  const { nx, ny, nz } = g;
  const mask = new Uint8Array(sim.N);
  const count = new Uint8Array(sim.N);
  const red = [];
  const black = [];
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        const c = at(g, i, j, k);
        if (sim.kind[c] === SOLID) continue;
        let m = 0, n = 0;
        for (let d = 0; d < 6; d += 1) {
          const [a, b, e] = DIRS[d];
          const ii = i + a, jj = j + b, kk = k + e;
          if (jj < 0) continue; // the ground
          if (ii < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) {
            n += 1; // open side, pressure zero
            continue;
          }
          if (sim.kind[at(g, ii, jj, kk)] === SOLID) continue;
          m |= 1 << d;
          n += 1;
        }
        mask[c] = m;
        count[c] = Math.max(1, n);
        ((i + j + k) % 2 ? black : red).push(c);
      }
    }
  }
  const offsets = DIRS.map(([a, b, e]) => a + nx * (b + ny * e));
  // The open cells' connected regions, and which reach an open side of the
  // domain. A sealed region (a room behind closed doors) cannot let its gas
  // expand out, so the projection takes the region's mean expansion off: its
  // heat stays in it as hotter, thinner gas, as before (proposal F).
  const region = new Int32Array(sim.N).fill(-1);
  const sealed = [];
  const queue = new Int32Array(sim.N);
  for (let s = 0; s < sim.N; s += 1) {
    if (sim.kind[s] === SOLID || region[s] >= 0) continue;
    const id = sealed.length;
    let head = 0, tail = 0, open = false;
    region[s] = id;
    queue[tail++] = s;
    while (head < tail) {
      const c = queue[head++];
      let links = 0;
      for (let d = 0; d < 6; d += 1) {
        if (!(mask[c] & (1 << d))) continue;
        links += 1;
        const n = c + offsets[d];
        if (region[n] < 0) {
          region[n] = id;
          queue[tail++] = n;
        }
      }
      if (count[c] > links) open = true;
    }
    sealed.push(open ? 0 : 1);
  }
  sim.topo = { version: sim.kindVersion, mask, count, colours: [Int32Array.from(red), Int32Array.from(black)], offsets, region, sealed: Uint8Array.from(sealed) };
  return sim.topo;
}

/**
 * Compile mechanical smoke-exhaust or supply fan specs on solid boundary faces
 * (TASK-037 Step 2). Each fan spec carries:
 *   faces: [{ cell, axis (0|1|2), sign (-1|+1 outward from gas cell into solid face) }]
 *          (or { i, j, k, axis, sign })
 *   flow:  volumetric flow rate (m^3/s; > 0 extract out of gas, < 0 supply into gas)
 *   start: start time in seconds (>= 0) or "detection" (starts once sim.detectedAt is set)
 * Returns null when no valid fan faces exist (zero cost when off).
 */
export function createFans(specs, kind, grid) {
  if (!Array.isArray(specs) || specs.length === 0) return null;
  const { nx, ny, nz, h } = grid;
  const seen = new Set();
  const list = [];
  let faceCount = 0;
  for (const spec of specs) {
    if (!spec || !Array.isArray(spec.faces) || !spec.faces.length) continue;
    const flow = Number(spec.flow);
    if (!Number.isFinite(flow) || flow === 0) continue;
    const start = spec.start === "detection" ? "detection" : Math.max(0, Number(spec.start) || 0);
    const cells = [], axes = [], signs = [], faceIdxs = [];
    for (const f of spec.faces) {
      const axis = f.axis;
      const sign = f.sign > 0 ? 1 : f.sign < 0 ? -1 : 0;
      if ((axis !== 0 && axis !== 1 && axis !== 2) || sign === 0) continue;
      let i, j, k, cell;
      if (Number.isInteger(f.cell)) {
        cell = f.cell;
        if (cell < 0 || cell >= nx * ny * nz) continue;
        i = cell % nx;
        j = Math.floor(cell / nx) % ny;
        k = Math.floor(cell / (nx * ny));
      } else {
        i = f.i; j = f.j; k = f.k;
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) continue;
        cell = at(grid, i, j, k);
      }
      if (kind[cell] === SOLID) continue;
      const ni = i + (axis === 0 ? sign : 0);
      const nj = j + (axis === 1 ? sign : 0);
      const nk = k + (axis === 2 ? sign : 0);
      const isGround = axis === 1 && sign === -1 && j === 0;
      const isSolidNeighbor = ni >= 0 && nj >= 0 && nk >= 0 && ni < nx && nj < ny && nk < nz && kind[at(grid, ni, nj, nk)] === SOLID;
      if (!isSolidNeighbor && !isGround) continue;
      const faceIdx =
        axis === 0 ? uAt(grid, i + (sign > 0 ? 1 : 0), j, k) : axis === 1 ? vAt(grid, i, j + (sign > 0 ? 1 : 0), k) : wAt(grid, i, j, k + (sign > 0 ? 1 : 0));
      const key = `${axis}:${faceIdx}`;
      if (seen.has(key)) continue;
      seen.add(key);
      cells.push(cell);
      axes.push(axis);
      signs.push(sign);
      faceIdxs.push(faceIdx);
    }
    if (!cells.length) continue;
    faceCount += cells.length;
    list.push({
      id: spec.id ?? null,
      name: spec.name ?? null,
      assumed: Boolean(spec.assumed),
      cells: Int32Array.from(cells),
      axis: Uint8Array.from(axes),
      sign: Int8Array.from(signs),
      faceIdx: Int32Array.from(faceIdxs),
      flow,
      area: cells.length * h * h,
      start,
      onAt: start === "detection" ? Infinity : start,
      active: false,
      effectiveFlow: 0,
    });
  }
  return list.length ? { list, faceCount } : null;
}

/** Fastest prescribed face velocity among active fans (m/s), for CFL substepping. 0 when off. */
export function maxFanSpeed(sim) {
  const F = sim.fans;
  if (!F) return 0;
  let best = 0;
  for (const fan of F.list) {
    const onAt = fan.start === "detection" ? sim.detectedAt : fan.start;
    if (!(Number.isFinite(onAt) && sim.time >= onAt - 1e-9)) continue;
    const s = Math.abs(fan.flow) / fan.area;
    if (s > best) best = s;
  }
  return best;
}

/**
 * Impose Neumann face velocities for active fans onto sim.u/v/w before the
 * divergence calculation in project(). In a sealed gas region with no open
 * boundary path for make-up air, unbalanced fan flow is clamped to zero so
 * replacement air enters only through open vents and openings.
 */
function applyFanFaces(sim, topo) {
  const F = sim.fans;
  if (!F) return;
  const { region, sealed } = topo;
  const nReg = sealed.length;
  const extReq = new Float64Array(nReg);
  const supReq = new Float64Array(nReg);
  for (const fan of F.list) {
    const onAt = fan.start === "detection" ? sim.detectedAt : fan.start;
    fan.onAt = onAt;
    fan.active = Number.isFinite(onAt) && sim.time >= onAt - 1e-9;
    fan.effectiveFlow = 0;
    if (!fan.active) continue;
    const faceFlow = fan.flow / fan.cells.length;
    for (let q = 0; q < fan.cells.length; q += 1) {
      const c = fan.cells[q];
      if (sim.kind[c] === SOLID) continue;
      const r = region[c];
      if (r < 0 || !sealed[r]) continue;
      if (faceFlow > 0) extReq[r] += faceFlow;
      else supReq[r] += -faceFlow;
    }
  }
  const h2 = sim.grid.h * sim.grid.h;
  for (const fan of F.list) {
    if (!fan.active) continue;
    const uBase = fan.flow / fan.area;
    const faceFlow = fan.flow / fan.cells.length;
    for (let q = 0; q < fan.cells.length; q += 1) {
      const c = fan.cells[q];
      if (sim.kind[c] === SOLID) continue;
      const r = region[c];
      let scale = 1;
      if (r >= 0 && sealed[r]) {
        if (faceFlow > 0) scale = extReq[r] > 0 ? Math.min(1, supReq[r] / extReq[r]) : 0;
        else scale = supReq[r] > 0 ? Math.min(1, extReq[r] / supReq[r]) : 0;
        if (scale < 1) sim.stats.fanBlocked += 1;
      }
      const uFace = fan.sign[q] * uBase * scale;
      const ax = fan.axis[q];
      if (ax === 0) sim.u[fan.faceIdx[q]] = uFace;
      else if (ax === 1) sim.v[fan.faceIdx[q]] = uFace;
      else sim.w[fan.faceIdx[q]] = uFace;
      fan.effectiveFlow += uBase * scale * h2;
    }
  }
}

/**
 * Line 33: make the flow divergence-free by red-black Gauss-Seidel on the
 * pressure Poisson equation. Faces against solids carry no flow; the domain's
 * sides are open (pressure zero outside). Faces in porous cells are slowed.
 */
function project(sim, dt) {
  const { grid: g, P } = sim;
  const { nx, ny, nz, h } = g;
  const solid = (i, j, k) => i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz && sim.kind[at(g, i, j, k)] === SOLID;
  // Zero the faces of solid cells.
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i <= nx; i += 1) if (solid(i - 1, j, k) || solid(i, j, k)) sim.u[uAt(g, i, j, k)] = 0;
    }
  }
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j <= ny; j += 1) {
      for (let i = 0; i < nx; i += 1) if (solid(i, j - 1, k) || solid(i, j, k) || j === 0) sim.v[vAt(g, i, j, k)] = 0;
    }
  }
  for (let k = 0; k <= nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) if (solid(i, j, k - 1) || solid(i, j, k)) sim.w[wAt(g, i, j, k)] = 0;
    }
  }
  const topo = topology(sim);
  if (sim.fans) applyFanFaces(sim, topo);
  // Porous cells slow the flow through them (the paper's velocity bound), as a
  // weight on each face, the product of its two cells' factors, inside the
  // projection: the weighted flow still carries the gas's expansion. Scaled
  // after the projection (before 2026-11-12), div u was no longer the
  // expansion in and round them, and the transport made heat there.
  const pv = P.porousVelocity;
  let porous = false;
  if (pv < 1) for (let c = 0; c < sim.N && !porous; c += 1) porous = sim.kind[c] === POROUS;
  const pf = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz ? 1 : sim.kind[at(g, i, j, k)] === POROUS ? pv : 1);
  // Item 19 (plan 16.31, porousRate): each face beside n porous cells (outside
  // the domain counts as none) integrates du/dt = F - beta_n u over the step,
  // beta_n = n ln(1/m)/POROUS_REFERENCE_STEP, for the step's forcing (u* - u0
  // and the pressure's): u = e_n u0 + phi_n (u* - u0) - phi_n k2 dp. So the
  // divergence is that of the predicted velocity u~ = e_n u0 + phi_n (u* - u0),
  // the links weigh phi_n, and a face with n = 0 is the weighted projection's
  // as before, number for number. u0 is the step's starting velocity, the
  // copy the advection takes (advect).
  const rate = porous && P.porousRate > 0;
  let eT = null, phiT = null, u0a = null, v0a = null, w0a = null;
  if (rate) {
    ({ e: eT, phi: phiT } = porousRateTable(pv, dt));
    u0a = sim.work?.u0;
    v0a = sim.work?.v0;
    w0a = sim.work?.w0;
    if (!u0a || !v0a || !w0a) throw new Error("porousRate: the step's starting velocity (the advection's copy) is missing.");
  }
  const pn = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz ? 0 : sim.kind[at(g, i, j, k)] === POROUS ? 1 : 0);
  const tilde = (n, u0, us) => (n === 0 ? us : eT[n] * u0 + phiT[n] * (us - u0));
  // The predicted velocity of the faces (lower side at i, j or k); faces of solids and the ground carry nothing, as zeroed above.
  const faceU = (i, j, k) => (solid(i - 1, j, k) || solid(i, j, k) ? 0 : tilde(pn(i - 1, j, k) + pn(i, j, k), u0a[uAt(g, i, j, k)], sim.u[uAt(g, i, j, k)]));
  const faceV = (i, j, k) => (j === 0 || solid(i, j - 1, k) || solid(i, j, k) ? 0 : tilde(pn(i, j - 1, k) + pn(i, j, k), v0a[vAt(g, i, j, k)], sim.v[vAt(g, i, j, k)]));
  const faceW = (i, j, k) => (solid(i, j, k - 1) || solid(i, j, k) ? 0 : tilde(pn(i, j, k - 1) + pn(i, j, k), w0a[wAt(g, i, j, k)], sim.w[wAt(g, i, j, k)]));
  const div = workArray(sim, "div", sim.N);
  div.fill(0);
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        const c = at(g, i, j, k);
        if (sim.kind[c] === SOLID) continue;
        if (rate) {
          div[c] = (faceU(i + 1, j, k) - faceU(i, j, k) + faceV(i, j + 1, k) - faceV(i, j, k) + faceW(i, j, k + 1) - faceW(i, j, k)) / h;
          continue;
        }
        if (porous) {
          const me = pf(i, j, k);
          div[c] =
            (me * pf(i + 1, j, k) * sim.u[uAt(g, i + 1, j, k)] - me * pf(i - 1, j, k) * sim.u[uAt(g, i, j, k)] +
              me * pf(i, j + 1, k) * sim.v[vAt(g, i, j + 1, k)] - me * pf(i, j - 1, k) * sim.v[vAt(g, i, j, k)] +
              me * pf(i, j, k + 1) * sim.w[wAt(g, i, j, k + 1)] - me * pf(i, j, k - 1) * sim.w[wAt(g, i, j, k)]) / h;
          continue;
        }
        div[c] =
          (sim.u[uAt(g, i + 1, j, k)] - sim.u[uAt(g, i, j, k)] +
            sim.v[vAt(g, i, j + 1, k)] - sim.v[vAt(g, i, j, k)] +
            sim.w[wAt(g, i, j, k + 1)] - sim.w[wAt(g, i, j, k)]) / h;
      }
    }
  }
  // If porous or porousRate altered or skipped solid-face velocity contributions
  // in div[c], restore the exact prescribed flux of active fan faces.
  if (sim.fans && (rate || porous)) {
    for (const fan of sim.fans.list) {
      if (!fan.active) continue;
      for (let q = 0; q < fan.cells.length; q += 1) {
        const c = fan.cells[q];
        if (sim.kind[c] === SOLID) continue;
        const ax = fan.axis[q];
        const uFace = ax === 0 ? sim.u[fan.faceIdx[q]] : ax === 1 ? sim.v[fan.faceIdx[q]] : sim.w[fan.faceIdx[q]];
        if (uFace === 0) continue;
        const vOut = fan.sign[q] * uFace;
        if (rate) div[c] += vOut / h;
        else if (sim.kind[c] === POROUS) div[c] += ((1 - pv) * vOut) / h;
      }
    }
  }
  const scale = (sim.rho0 * h * h) / dt;
  const p = sim.p;
  const off = topo.offsets;
  // The gas's expansion (expansionEnd): the flow is asked for it, less each
  // sealed region's mean, which has nowhere to go.
  if (P.expansion > 0 && sim.work?.expand) {
    const D = sim.work.expand;
    const { region, sealed } = topo;
    const sum = new Float64Array(sealed.length), cells = new Float64Array(sealed.length);
    for (let c = 0; c < sim.N; c += 1) {
      const r = region[c];
      if (r >= 0 && sealed[r]) {
        sum[r] += D[c];
        cells[r] += 1;
      }
    }
    const used = workArray(sim, "expandUsed", sim.N, Float64Array);
    for (let c = 0; c < sim.N; c += 1) {
      const r = region[c];
      used[c] = r < 0 ? 0 : sealed[r] ? D[c] - sum[r] / cells[r] : D[c];
      div[c] -= used[c];
    }
  }
  // Sweeps stop early once the largest pressure change in a sweep would move
  // the flow by less than `projectionTolerance` m/s (the pressure is kept
  // from the last step, so a calm flow needs few).
  const settle = (P.projectionTolerance * sim.rho0 * h) / dt;
  sim.stats.sweeps = 0;
  const o0 = off[0], o1 = off[1], o2 = off[2], o3 = off[3], o4 = off[4], o5 = off[5];
  // With porous cells: each link's weight (the face's), and their sum, open
  // sides counted at the cell's own factor; the ground and solids carry none.
  let beta = null, wsum = null;
  // Audit C.2 (densityProjection, off, CPU only, not with porous cells): a variable-density
  // projection, div((1/rho) grad p) = div u*/dt, each link weighted rho0 over its face's density
  // (the mean of its two cells'; outside the domain is ambient), and the faces corrected the same.
  const vd = P.densityProjection > 0 && !porous && !rate;
  const rc = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz ? sim.rho0 : sim.rho[at(g, i, j, k)]);
  const rf = (i0, j0, k0, i1, j1, k1) => (2 * sim.rho0) / Math.max(rc(i0, j0, k0) + rc(i1, j1, k1), 1e-9);
  if (porous || vd) {
    beta = workArray(sim, "porousBeta", sim.N * 6, Float64Array);
    wsum = workArray(sim, "porousWsum", sim.N, Float64Array);
    for (let c = 0; c < sim.N; c += 1) {
      if (sim.kind[c] === SOLID) continue;
      const i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / (nx * ny));
      const me = pf(i, j, k);
      let ws = 0;
      for (let d = 0; d < 6; d += 1) {
        const [a, b, e] = DIRS[d];
        const ii = i + a, jj = j + b, kk = k + e;
        let w = 0;
        if (jj < 0) w = 0;
        else if (vd) w = ii < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz || sim.kind[at(g, ii, jj, kk)] !== SOLID ? rf(i, j, k, ii, jj, kk) : 0;
        else if (ii < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) w = rate ? phiT[pn(i, j, k)] : me;
        else if (sim.kind[at(g, ii, jj, kk)] !== SOLID) w = rate ? phiT[pn(i, j, k) + pn(ii, jj, kk)] : me * pf(ii, jj, kk);
        beta[c * 6 + d] = w;
        ws += w;
      }
      wsum[c] = ws > 0 ? ws : 1;
    }
  }
  for (let sweep = 0; sweep < P.projection; sweep += 1) {
    let change = 0;
    for (const list of topo.colours) {
      for (let q = 0; q < list.length; q += 1) {
        const c = list[q];
        const mask = topo.mask[c];
        if (porous || vd) {
          let sum = 0;
          for (let d = 0; d < 6; d += 1) if (mask & (1 << d)) sum += beta[c * 6 + d] * p[c + off[d]];
          const next = (sum - scale * div[c]) / wsum[c];
          const dd = Math.abs(next - p[c]);
          if (dd > change) change = dd;
          p[c] = next;
          continue;
        }
        let sum;
        // A cell with all six neighbours open (most of them): the same sum in the same order, unbranched.
        if (mask === 63) sum = p[c + o0] + p[c + o1] + p[c + o2] + p[c + o3] + p[c + o4] + p[c + o5];
        else {
          sum = 0;
          if (mask & 1) sum += p[c + o0];
          if (mask & 2) sum += p[c + o1];
          if (mask & 4) sum += p[c + o2];
          if (mask & 8) sum += p[c + o3];
          if (mask & 16) sum += p[c + o4];
          if (mask & 32) sum += p[c + o5];
        }
        const next = (sum - scale * div[c]) / topo.count[c];
        const d = Math.abs(next - p[c]);
        if (d > change) change = d;
        p[c] = next;
      }
    }
    sim.stats.sweeps = sweep + 1;
    if (sweep >= 3 && change < settle) break;
  }
  const k2 = dt / (sim.rho0 * h);
  const pr = (i, j, k) => (i < 0 || k < 0 || i >= nx || j >= ny || k >= nz || j < 0 ? 0 : p[at(g, i, j, k)]);
  // A face's weight: 1 without porous cells (the scheme as it was), else the
  // product of its two cells' factors (outside the domain counts 1).
  const fw = (i0, j0, k0, i1, j1, k1) => (porous ? pf(i0, j0, k0) * pf(i1, j1, k1) : 1);
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i <= nx; i += 1) {
        if (solid(i - 1, j, k) || solid(i, j, k)) continue;
        const f = uAt(g, i, j, k);
        if (rate && pn(i - 1, j, k) + pn(i, j, k) > 0) {
          const n = pn(i - 1, j, k) + pn(i, j, k);
          sim.u[f] = tilde(n, u0a[f], sim.u[f]) - phiT[n] * (k2 * (pr(i, j, k) - pr(i - 1, j, k)));
        } else if (porous) sim.u[f] = fw(i - 1, j, k, i, j, k) * (sim.u[f] - k2 * (pr(i, j, k) - pr(i - 1, j, k)));
        else sim.u[f] -= (vd ? k2 * rf(i - 1, j, k, i, j, k) : k2) * (pr(i, j, k) - pr(i - 1, j, k));
      }
    }
  }
  for (let k = 0; k < nz; k += 1) {
    for (let j = 1; j <= ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        if (solid(i, j - 1, k) || solid(i, j, k)) continue;
        const f = vAt(g, i, j, k);
        if (rate && pn(i, j - 1, k) + pn(i, j, k) > 0) {
          const n = pn(i, j - 1, k) + pn(i, j, k);
          sim.v[f] = tilde(n, v0a[f], sim.v[f]) - phiT[n] * (k2 * (pr(i, j, k) - pr(i, j - 1, k)));
        } else if (porous) sim.v[f] = fw(i, j - 1, k, i, j, k) * (sim.v[f] - k2 * (pr(i, j, k) - pr(i, j - 1, k)));
        else sim.v[f] -= (vd ? k2 * rf(i, j - 1, k, i, j, k) : k2) * (pr(i, j, k) - pr(i, j - 1, k));
      }
    }
  }
  for (let k = 0; k <= nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        if (solid(i, j, k - 1) || solid(i, j, k)) continue;
        const f = wAt(g, i, j, k);
        if (rate && pn(i, j, k - 1) + pn(i, j, k) > 0) {
          const n = pn(i, j, k - 1) + pn(i, j, k);
          sim.w[f] = tilde(n, w0a[f], sim.w[f]) - phiT[n] * (k2 * (pr(i, j, k) - pr(i, j, k - 1)));
        } else if (porous) sim.w[f] = fw(i, j, k - 1, i, j, k) * (sim.w[f] - k2 * (pr(i, j, k) - pr(i, j, k - 1)));
        else sim.w[f] -= (vd ? k2 * rf(i, j, k - 1, i, j, k) : k2) * (pr(i, j, k) - pr(i, j, k - 1));
      }
    }
  }
}

/**
 * Algorithm 1 line 35: a flame-front particle in a cell where no combustion
 * took place this step has left the flame front and is removed.
 */
function cullFlameFront(sim) {
  const { grid: g, parts: pr } = sim;
  for (let q = pr.n - 1; q >= 0; q -= 1) {
    if (pr.kind[q] !== 0) continue;
    const cell = at(g, Math.floor(pr.x[q * 3]), Math.floor(pr.x[q * 3 + 1]), Math.floor(pr.x[q * 3 + 2]));
    if (!sim.burning[cell]) removeParticle(pr, q);
  }
}

/**
 * The ignition source. With `temperature`, the first item is alight: its
 * surface layer is held at least at that temperature for `duration` seconds
 * (a design fire starts with its first item burning), after which the fire
 * must sustain itself. With `power` instead, a burner of that many watts
 * heats the item's surface for `duration` seconds. A prescribed burner
 * (createBurner), when the scene has one, releases its heat here too.
 */
function pilot(sim, dt) {
  if (sim.burner) burnerStep(sim, dt);
  const pl = sim.pilot;
  if (!pl || sim.time >= pl.duration || !pl.cells.length) return;
  // The heat the pilot adds is tallied (stats.pilotHeat): it is heat the
  // fire has not released, and the health guard's energy check counts it.
  if (pl.temperature) {
    for (const c of pl.cells) {
      if (sim.Ts[c] < pl.temperature) {
        sim.stats.pilotHeat += solidCapacity(sim, c) * (pl.temperature - sim.Ts[c]);
        sim.Ts[c] = pl.temperature;
      }
    }
    return;
  }
  const share = (pl.power * dt) / pl.cells.length;
  for (const c of pl.cells) {
    const C = solidCapacity(sim, c);
    if (C > 0) sim.Ts[c] += share / C;
    else sim.T[c] += share / (sim.rho[c] * mixtureCp(sim.Y, c * NS) * sim.V);
    sim.stats.pilotHeat += share;
  }
}

// ---------------------------------------------------------- burner

/**
 * Methane, a prescribed burner's default fuel: 50.0 MJ/kg and 2.72 kg CO2
 * per kg, no CO or soot (Tewarson's table in the SFPE Handbook). Its oxygen
 * is Huggett's, as for every fuel here (stoichiometry).
 */
export const METHANE = Object.freeze({ heatOfCombustion: 50.0e6, yields: Object.freeze({ co2: 2.72, co: 0, soot: 0 }) });

/**
 * A prescribed heat release, for checking the model against measured tests
 * (tools/sprinkler-validation.mjs). Not the paper's, and no app run makes
 * one. scene.burner = { cells, hrr, radiantFraction = 0.2, fuel = METHANE, rays = 16 }:
 *   - hrr is a table [[t (s), Q (W)], ...], linear between its rows and
 *     held at its end values outside them (as an FDS ramp); each step
 *     releases the table's exact integral over the step;
 *   - the convective part, (1 - radiantFraction) Q dt, heats the gas of
 *     `cells` (the open cells over the burner's area: a flame volume),
 *     shared equally, and with it go the products of burning Q dt / H_c of
 *     `fuel` (oxygen at 417 kJ per mol O2, stoichiometry). The fuel enters
 *     at ambient temperature, so each cell's gas enthalpy above ambient,
 *     m c_p (T - T_amb), rises by exactly its share;
 *   - the radiant part leaves the burner's axis cell along `rays`
 *     directions (a Fibonacci sphere, turned each step), absorbed by soot on
 *     the way and by the first solid it meets (march), as the gas's own
 *     radiation is; with burnerFlameRays (plan 16.10, item 12) it leaves
 *     from the cells where the fuel burnt instead (flameRays);
 *   - all of Q dt counts as released heat (sim.stats.released), so the
 *     frame heat release that the sprinklers' Alpert estimate reads
 *     (runScene) includes the burner.
 * The axis cell is the lowest-layer cell nearest the cells' centroid: the
 * plume's axis for the sprinklers when the scene has no first item. With
 * `rays` 0 the radiant part leaves the domain. (buildScene's `burner` option
 * is something else: the pilot that lights the first item.)
 *
 * The first item as a design fire (buildScene's `designFire`, 2026-11-08)
 * is a burner too: its table is the item's t-squared curve until its energy
 * is spent, its fuel the item's (with its soot), `radiantFraction` 0 (the
 * solver's own radiation from the hot, sooty flame cells takes that part),
 * and `layers` the open cells over the item's area a layer at a time from
 * its base: each step's heat goes to as many layers as Heskestad's mean
 * flame height reaches for that heat release over a fire of `diameter`
 * (burnerCells). The run caps it once water or clean agent reaches the item
 * (b.suppression, b.stopAt; burnerHeat). The GPU port runs this kind of
 * burner (its radiant part is none); the validation's, with rays, is CPU only.
 */
export function createBurner(spec, kind, grid) {
  const { nx, ny } = grid;
  const open = (c) => c >= 0 && c < kind.length && kind[c] !== SOLID;
  const layers = (spec.layers || [spec.cells || []]).map((layer) => layer.filter(open)).filter((layer) => layer.length);
  const cells = Int32Array.from(layers.flat());
  if (!cells.length) throw new Error("A burner needs at least one open cell.");
  // Where each layer starts in `cells`, and where the last ends.
  const layerStart = new Int32Array(layers.length + 1);
  for (let l = 0; l < layers.length; l += 1) layerStart[l + 1] = layerStart[l] + layers[l].length;
  const table = spec.hrr || [];
  if (!table.length) throw new Error("A burner needs a heat release table.");
  const times = Float64Array.from(table, (row) => row[0]);
  const values = Float64Array.from(table, (row) => row[1]);
  for (let q = 0; q < times.length; q += 1) {
    if (!Number.isFinite(times[q]) || !Number.isFinite(values[q]) || values[q] < 0 || (q && times[q] < times[q - 1])) {
      throw new Error("A burner's heat release table needs finite, non-negative values at non-decreasing times.");
    }
  }
  // The table's integral at each row, J.
  const cumulative = new Float64Array(times.length);
  for (let q = 1; q < times.length; q += 1) cumulative[q] = cumulative[q - 1] + 0.5 * (values[q - 1] + values[q]) * (times[q] - times[q - 1]);
  const radiantFraction = spec.radiantFraction ?? 0.2;
  if (!(radiantFraction >= 0 && radiantFraction <= 1)) throw new Error("A burner's radiant fraction must be between 0 and 1.");
  // The axis: the lowest layer's cell nearest the centroid of all the cells.
  const ijk = (c) => [c % nx, Math.floor(c / nx) % ny, Math.floor(c / (nx * ny))];
  let si = 0, sk = 0, low = Infinity;
  for (const c of cells) {
    const [i, j, k] = ijk(c);
    si += i;
    sk += k;
    low = Math.min(low, j);
  }
  si /= cells.length;
  sk /= cells.length;
  let axis = cells[0], best = Infinity;
  for (const c of cells) {
    const [i, j, k] = ijk(c);
    const d = (i - si) ** 2 + (k - sk) ** 2;
    if (j === low && d < best) [axis, best] = [c, d];
  }
  const [ai, aj, ak] = ijk(axis);
  // Where the flame may reach for oxygen its own cells lack (burnerStep):
  // the open cells joined to its cells, in breadth-first order, with their
  // distance in cells, out to Heskestad's flame height at the table's
  // largest heat release (at most 4096 cells). Fixed for the run: walls do
  // not move, and contents that burn out stay open.
  const diameter = spec.diameter > 0 ? spec.diameter : Math.sqrt((4 * layers[0].length * grid.h * grid.h) / Math.PI);
  const farthest = Math.max(1, Math.ceil(flameHeight(Math.max(...values), diameter) / grid.h));
  const reachDist = new Map(Array.from(cells, (c) => [c, 0]));
  const reach = [];
  let front = Array.from(cells);
  for (let d = 1; d <= farthest && front.length && reach.length < 4096; d += 1) {
    const next = [];
    for (const c of front) {
      const [i, j, k] = ijk(c);
      for (const [a, b, e] of DIRS) {
        const ii = i + a, jj = j + b, kk = k + e;
        if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= grid.nz) continue;
        const n = ii + nx * (jj + ny * kk);
        if (reachDist.has(n) || !open(n)) continue;
        reachDist.set(n, d);
        next.push(n);
        if (reach.length + next.length >= 4096) break;
      }
      if (reach.length + next.length >= 4096) break;
    }
    reach.push(...next);
    front = next;
  }
  const rays = Math.max(0, Math.round(spec.rays ?? 16));
  const dirs = new Float64Array(rays * 3);
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let r = 0; r < rays; r += 1) {
    const y = 1 - (2 * (r + 0.5)) / rays;
    const s = Math.sqrt(1 - y * y);
    dirs[r * 3] = s * Math.cos(golden * r);
    dirs[r * 3 + 1] = y;
    dirs[r * 3 + 2] = s * Math.sin(golden * r);
  }
  return {
    cells,
    layerStart,
    diameter: spec.diameter ?? 0,
    h: grid.h,
    axis,
    origin: [ai + 0.5, aj + 0.5, ak + 0.5],
    times,
    values,
    cumulative,
    radiantFraction,
    stoich: stoichiometry(spec.fuel || METHANE),
    dirs,
    dir: [0, 0, 0],
    turn: 0,
    // The cells beyond its own the flame may reach, and their distance in cells (burnerStep).
    reach: Int32Array.from(reach),
    reachDist: Int32Array.from(reach, (c) => reachDist.get(c)),
    diameterUsed: diameter,
    // What it has given off so far, J, and the heat whose fuel has found no
    // oxygen yet (it burns in a later step, when oxygen comes).
    released: 0,
    convective: 0,
    radiant: 0,
    pending: 0,
    // A design-fire item's curve (buildScene), and, set by the run, water
    // on the item ({start, tau, q, by}) and the time clean agent puts its flames out.
    design: spec.design ?? null,
    suppression: null,
    stopAt: Infinity,
    // The last step's flame, for drawing it (flamescapesRun.js withBurnerFlame):
    // the cells it reached (burnerCells) and its heat release, W.
    flameCells: 0,
    flameRate: 0,
  };
}

/** A burner's heat release rate at t, W: its table, linear between rows, held at its ends. */
export function burnerRate(b, t) {
  const { times: T, values: Q } = b;
  const n = T.length;
  if (t <= T[0]) return Q[0];
  if (t >= T[n - 1]) return Q[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (T[mid] <= t) lo = mid;
    else hi = mid;
  }
  return Q[lo] + ((t - T[lo]) / (T[hi] - T[lo])) * (Q[hi] - Q[lo]);
}

/** Heskestad's mean flame height (m) for a heat release Q (W) over a fire of diameter D (m): 0.235 Q^(2/5) - 1.02 D, Q in kW. */
export function flameHeight(Q, D) {
  return 0.235 * Math.max(0, Q / 1000) ** 0.4 - 1.02 * D;
}

/** McCaffrey's (1979) Table 1: the flame's rise (K), and the coefficients of the intermittent flame's (K m kW^-2/5) and the plume's (K m^5/3 kW^-2/3). */
const MCCAFFREY = Object.freeze({ flame: 797, intermittent: 62.9, plume: 21.6 });

/**
 * McCaffrey's mean centreline temperature rise (K) at a height z (m) over a
 * fire of heat release Q (W), with z* = z / Q^(2/5) (Q in kW): 797 K in the
 * continuous flame, 62.9 / z* in the intermittent flame, 21.6 z*^(-5/3) in
 * the plume, the weighted averages of his Table 1 (McCaffrey 1979, NBSIR
 * 79-1910, doi:10.6028/NBS.IR.79-1910). The regions meet where these are
 * equal, z* = 0.079 and 0.201, as he found.
 */
export function plumeRise(z, Q) {
  const q = Math.max(0, Q / 1000);
  if (!(q > 0)) return 0;
  const zs = Math.max(0, z) / q ** 0.4;
  const { flame, intermittent, plume } = MCCAFFREY;
  if (zs <= intermittent / flame) return flame;
  if (zs <= (plume / intermittent) ** 1.5) return intermittent / zs;
  return plume * zs ** (-5 / 3);
}

/** How many of a burner's cells take a step's heat at a heat release Q (W): all of them, or a design-fire item's layers its flame reaches (at least one). */
export function burnerCells(b, Q) {
  const L = b.layerStart.length - 1;
  if (L <= 1 || !(b.diameter > 0)) return b.layerStart[L];
  return b.layerStart[Math.min(L, Math.max(1, Math.ceil(flameHeight(Q, b.diameter) / b.h)))];
}

/** Foam blanket remaining evaporation share at time t: 1 before t0, linear to 0.1 at control, linear to 0 at extinguish. */
function foamFactorAt(f, t) {
  if (!(t >= f.t0)) return 1;
  const s = t - f.t0;
  if (s < f.control) return 1 - (0.9 * s) / f.control;
  if (s < f.extinguish) return 0.1 * (1 - (s - f.control) / Math.max(f.extinguish - f.control, 1e-9));
  return 0;
}

/**
 * The heat (J) a burner gives off over [t0, t1]: its table's integral; once
 * foam blankets a liquid pool (b.foam = {t0, control, extinguish}), the table
 * rate is scaled by the piecewise-linear foam blanket (1 to 0.1 at control, to
 * 0 at extinguish); once water reaches a wettable item (b.suppression =
 * {start, tau, q}), the rate decays from q as Evans (1993) measured on wetted
 * furnishings, q exp(-(t - start) / tau), never above the table; once the
 * room's clean agent or foam reaches extinguishment (b.stopAt), nothing.
 */
export function burnerHeat(b, t0, t1) {
  const end = Math.min(t1, b.stopAt ?? Infinity);
  if (!(end > t0)) return 0;
  const f = b.foam;
  if (f && end > f.t0) {
    const hi = Math.min(end, f.t0 + f.extinguish);
    if (!(hi > t0)) return 0;
    const knots = [t0, hi];
    for (const kt of [f.t0, f.t0 + f.control]) if (kt > t0 && kt < hi) knots.push(kt);
    const { times: T } = b;
    for (let i = 0; i < T.length; i += 1) if (T[i] > t0 && T[i] < hi) knots.push(T[i]);
    knots.sort((a, c) => a - c);
    let E = 0;
    for (let i = 0; i + 1 < knots.length; i += 1) {
      const a = knots[i], c = knots[i + 1];
      if (!(c > a)) continue;
      const m = 0.5 * (a + c);
      const fa = burnerRate(b, a) * foamFactorAt(f, a);
      const fm = burnerRate(b, m) * foamFactorAt(f, m);
      const fc = burnerRate(b, c) * foamFactorAt(f, c);
      E += ((c - a) / 6) * (fa + 4 * fm + fc);
    }
    return Math.max(0, E);
  }
  const s = b.suppression;
  if (!s || !(end > s.start)) return burnerEnergy(b, end) - burnerEnergy(b, t0);
  const a = Math.max(t0, s.start);
  const before = a > t0 ? burnerEnergy(b, a) - burnerEnergy(b, t0) : 0;
  const decay = s.q * s.tau * (Math.exp(-(a - s.start) / s.tau) - Math.exp(-(end - s.start) / s.tau));
  return before + Math.max(0, Math.min(decay, burnerEnergy(b, end) - burnerEnergy(b, a)));
}

/** The integral of a burner's table from its first row to time t, J (burnerEnergy(b, t1) - burnerEnergy(b, t0) is released over [t0, t1]). */
export function burnerEnergy(b, t) {
  const { times: T, values: Q, cumulative: F } = b;
  const n = T.length;
  if (t <= T[0]) return (t - T[0]) * Q[0];
  if (t >= T[n - 1]) return F[n - 1] + (t - T[n - 1]) * Q[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (T[mid] <= t) lo = mid;
    else hi = mid;
  }
  const q = Q[lo] + ((t - T[lo]) / (T[hi] - T[lo])) * (Q[hi] - Q[lo]);
  return F[lo] + 0.5 * (Q[lo] + q) * (t - T[lo]);
}

/**
 * Burns up to `fuel` kg of a burner's fuel in cell c, as far as the cell's
 * oxygen allows: its products, and the convective part of its heat into the
 * gas (the fuel enters at ambient temperature). Returns the kg burnt.
 */
function burnInCell(sim, b, c, fuel) {
  // Item 4 (plan 16.61): nothing under the fuel's oxygen limit at the cell's gas temperature (b.limit is unset when off).
  if (b.limit && sim.Y[c * NS + SPECIES.O2] < oxygenLimitAt(b.limit, sim.T[c], sim.P.ambient)) return 0;
  const mass = sim.rho[c] * sim.V;
  // Item 5 (plan 16.61): in two steps (b.two is unset when off).
  if (b.two) return burnInCellTwo(sim, b, c, fuel, mass);
  const burnt = Math.min(fuel, Math.max(0, (sim.Y[c * NS + SPECIES.O2] * mass) / b.stoich.o2));
  if (!(burnt > 0)) return 0;
  const Ta = sim.P.ambient;
  const excess = mass * mixtureCp(sim.Y, c * NS) * (sim.T[c] - Ta);
  addProducts(sim, c, b.stoich, burnt);
  sim.T[c] = Ta + (excess + (1 - b.radiantFraction) * burnt * b.stoich.heat) / (sim.rho[c] * sim.V * mixtureCp(sim.Y, c * NS));
  return burnt;
}

/**
 * burnInCell in two steps (twoStepCO): up to `fuel` kg does step 1 as far as
 * the cell's oxygen allows at step 1's need, and then the cell's
 * intermediate products, these and any it held, burn at once with the
 * oxygen left (the flame's own cell is taken as mixed, as burnInCell takes
 * it for the fuel). The convective part of both heats goes into the gas;
 * the heat is added to b.stepHeat. Returns the kg of fuel that did step 1.
 */
function burnInCellTwo(sim, b, c, fuel, mass) {
  const two = b.two;
  const burnt = two.o2 > 0 ? Math.min(fuel, Math.max(0, (sim.Y[c * NS + SPECIES.O2] * mass) / two.o2)) : fuel;
  if (!(burnt > 0)) return 0;
  const Ta = sim.P.ambient;
  const excess = mass * mixtureCp(sim.Y, c * NS) * (sim.T[c] - Ta);
  addStepOne(sim, c, b.stoich, two, burnt);
  const heat = burnt * two.heat + burnIntermediates(sim, c, 1);
  sim.T[c] = Ta + (excess + (1 - b.radiantFraction) * heat) / (sim.rho[c] * sim.V * mixtureCp(sim.Y, c * NS));
  b.stepHeat += heat;
  return burnt;
}

/**
 * With twoStepCO: the radiant part of step 2's heat that waited for the
 * burner's rays, when the burner casts none this step, goes into the gas of
 * its axis cell, so that no heat is lost.
 */
function lateToGas(sim, b) {
  const c = b.axis;
  sim.T[c] += b.lateRadiant / (sim.rho[c] * sim.V * mixtureCp(sim.Y, c * NS));
  b.lateRadiant = 0;
}

/**
 * One step of the prescribed burner (createBurner): its heat, products and
 * radiation over [time, time + dt]. Its fuel burns only with oxygen
 * (2026-11-12): each flame cell takes an equal share, as far as its own
 * oxygen allows; what a cell cannot burn goes to the next, then to the open
 * cells beyond the flame's own in breadth-first order (the flame lengthening
 * and running under a ceiling to find air), no farther than Heskestad's
 * flame height for the heat to release; what still finds no oxygen waits
 * (b.pending) and is tried again in the next step. Before, the share heated
 * each cell whatever its oxygen, and a cell under a corridor's ceiling with
 * none left passed 3,000 K.
 *
 * With burnerFlameRays (calibration plan 16.10, item 12) a burner with rays
 * and a radiant part records where its fuel burns this step (flameRecord,
 * burnInFlame), and its rays leave from there (flameRays). Which cells burn,
 * how much, the heat, products and pending are as without it.
 *
 * With flameRadiantOnce (calibration plan 16.14, item 14) a burner with a
 * radiant part stamps the cells where its fuel burns this step (flameOnce,
 * burnInStamp, or item 12's record when that is on). The radiation stage
 * then leaves them silent (flameOfStep), and the burner's rays cross them
 * without loss: with item 12 its own rays, and without it the rays from the
 * axis cell as before, marched by burnerMarch in place of march. Tallies:
 * flameCleared and burnerRadiatedOut, and b.rayFate for the step.
 */
export function burnerStep(sim, dt) {
  const b = sim.burner;
  // Item 12: the step's record of the cells that burn, null when off (the one flag a step).
  const fl = sim.P.burnerFlameRays > 0 ? flameRecord(sim, b) : null;
  // Item 14: the step's stamp (item 12's record when it has one), null when off (one more flag a step).
  const once = sim.P.flameRadiantOnce > 0 ? flameOnce(sim, b, fl) : null;
  const burn = fl ? burnInFlame : once ? burnInStamp : burnInCell;
  const E = burnerHeat(b, sim.time, sim.time + dt) + b.pending;
  b.flameCells = 0;
  // Item 5 (plan 16.61): the step's heat is counted as it is given off (b.two is unset when off).
  if (b.two) b.stepHeat = 0;
  const vLate = b.vapourLateRadiant > 0 ? b.vapourLateRadiant : 0;
  if (!(E > 0) && !(vLate > 0)) {
    if (b.lateRadiant > 0) lateToGas(sim, b);
    return;
  }
  let burnt = 0;
  if (E > 0) {
    const n = burnerCells(b, E / dt);
    b.flameCells = n;
    const H = b.stoich.heat;
    let left = E / H;
    const each = left / n;
    // LES: the burner burns nothing itself; all its fuel is vapour for the eddy dissipation rate.
    if (!(sim.P.les > 0)) {
      for (let q = 0; q < n; q += 1) left -= burn(sim, b, b.cells[q], each);
      // The burner's own cells beyond those its flame reached, then the cells round them.
      for (let q = n; q < b.cells.length && left > 1e-12; q += 1) left -= burn(sim, b, b.cells[q], left);
    }
    // Burner vapour: what its own cells could not burn becomes fuel vapour in them, for the gas combustion.
    let vapourHeat = 0;
    if (b.vapourKind !== undefined && left > 1e-12) {
      const Ta = sim.P.ambient;
      const share = left / b.cells.length;
      sim.fuelVapourKind ??= new Uint8Array(sim.N);
      for (const c of b.cells) {
        const excess = sim.rho[c] * sim.V * mixtureCp(sim.Y, c * NS) * (sim.T[c] - Ta);
        addGas(sim, c, SPECIES.FUEL, share);
        sim.T[c] = Ta + excess / (sim.rho[c] * sim.V * mixtureCp(sim.Y, c * NS));
        sim.fuelVapourKind[c] = b.vapourKind;
      }
      b.vapour += left;
      vapourHeat = left * H;
      left = 0;
    }
    if (left > 1e-12) {
      const far = Math.max(1, Math.ceil(flameHeight(E / dt, b.diameterUsed) / b.h));
      for (let q = 0; q < b.reach.length && left > 1e-12 && b.reachDist[q] <= far; q += 1) left -= burn(sim, b, b.reach[q], left);
    }
    left = Math.max(0, left);
    b.pending = left * H;
    // Item 5 (plan 16.61): in two steps the heat given off is what the two steps gave in the burner's cells,
    // not the heat of the fuel that left the waiting list (its step 2 may come later, elsewhere, or never).
    burnt = b.two ? b.stepHeat : E - b.pending - vapourHeat;
    b.flameRate = burnt / dt;
  } else {
    b.flameRate = 0;
  }
  // LES or vapourRadiant: even if the burner burned nothing itself, radiate its vapour's radiant part along its rays.
  const lesRays = (sim.P.les > 0 && b.lateRadiant > 0) || vLate > 0;
  if (!(burnt > 0) && !lesRays) {
    if (b.lateRadiant > 0) lateToGas(sim, b);
    return;
  }
  const convective = (1 - b.radiantFraction) * burnt;
  const rays = b.dirs.length / 3;
  // With two steps, the radiant part of step 2's heat given off away from the burner's cells since its
  // last rays (chemistry) leaves with this step's rays; tallied in b.lateRadiated, not in b.radiant.
  const late = b.lateRadiant > 0 ? b.lateRadiant : 0;
  if (late > 0) {
    b.lateRadiated += late;
    b.lateRadiant = 0;
  }
  if (vLate > 0) b.vapourLateRadiant = 0;
  const radiant = (late > 0 ? burnt - convective + late : burnt - convective) + vLate;
  if (rays && radiant > 0) {
    // Item 8 (plan 16.43, point 18): with gasRadiation the burner's rays are black rays through marchBands; the one flag a call.
    if (sim.P.gasRadiation > 0) burnerBands(sim, b, fl, once, radiant, rays);
    else if (fl) flameRays(sim, b, fl, radiant, rays, once ? b.rayFate : null);
    else if (once) axisRaysClear(sim, b, once, radiant, rays);
    else {
      // The directions turn about the vertical by the golden angle each step,
      // so the radiant heat spreads over the surfaces without random numbers.
      b.turn += Math.PI * (3 - Math.sqrt(5));
      const cos = Math.cos(b.turn), sin = Math.sin(b.turn);
      for (let r = 0; r < rays; r += 1) {
        const x = b.dirs[r * 3], z = b.dirs[r * 3 + 2];
        b.dir[0] = cos * x - sin * z;
        b.dir[1] = b.dirs[r * 3 + 1];
        b.dir[2] = sin * x + cos * z;
        march(sim, b.origin[0], b.origin[1], b.origin[2], b.dir, radiant / rays, b.axis, false);
      }
    }
    if (once) sim.stats.flameCleared = (sim.stats.flameCleared || 0) + b.rayFate.cleared;
  }
  b.released += burnt;
  b.convective += convective;
  b.radiant += burnt - convective + vLate;
  sim.stats.released += burnt;
}

// ------------------------------------------- burner rays from the flame (item 12)

/**
 * Item 12's record for one burner step (calibration plan 16.10, points 2, 6
 * and 8), or null for a burner without rays or radiant part, which is as
 * before. Made once a run: a stamp per cell (Uint32), the list of the cells
 * that burn and the running sum of their kg. Each step the mark moves on
 * (a cell stamped with it burnt this step; 0 is no step), the list empties,
 * and the deposit arrays (burnerGas, burnerSolid in kelvin, burnerWallLo,
 * burnerWallHi, and burnerOut in J) start at 0: they keep the step's
 * deposits until the next step, for the checks to read.
 */
function flameRecord(sim, b) {
  if (!(b.dirs.length > 0 && b.radiantFraction > 0)) return null;
  const W = sim.wall;
  let fl = b.flame;
  if (!fl) {
    const size = b.cells.length + b.reach.length;
    fl = b.flame = { stamp: new Uint32Array(sim.N), mark: 0, n: 0, cells: new Int32Array(size), sum: new Float64Array(size), dep: null };
  }
  fl.mark += 1;
  fl.n = 0;
  fl.dep = {
    T: workArray(sim, "burnerGas", sim.N, Float64Array).fill(0),
    Ts: workArray(sim, "burnerSolid", sim.N, Float64Array).fill(0),
    lo: W ? workArray(sim, "burnerWallLo", W.cells.length, Float64Array).fill(0) : null,
    hi: W ? workArray(sim, "burnerWallHi", W.cells.length, Float64Array).fill(0) : null,
    out: workArray(sim, "burnerOut", 1, Float64Array).fill(0),
  };
  return fl;
}

/** burnInCell, and with item 12 the cell, if fuel burnt there, stamped and listed with the running sum of the kg burnt (plan 16.10, point 2). */
function burnInFlame(sim, b, c, fuel) {
  const burnt = burnInCell(sim, b, c, fuel);
  if (burnt > 0) {
    const fl = b.flame;
    if (fl.n === fl.cells.length) {
      // Never reached: a cell burns at most once a step, and the list holds the burner's cells and its reach.
      const cells = new Int32Array(2 * fl.n + 1), sum = new Float64Array(2 * fl.n + 1);
      cells.set(fl.cells);
      sum.set(fl.sum);
      fl.cells = cells;
      fl.sum = sum;
    }
    fl.stamp[c] = fl.mark;
    fl.cells[fl.n] = c;
    fl.sum[fl.n] = (fl.n ? fl.sum[fl.n - 1] : 0) + burnt;
    fl.n += 1;
  }
  return burnt;
}

/**
 * Item 12's choice of the cell a ray leaves (plan 16.10, point 4): the first
 * q whose running sum of the kg burnt, sum[q], exceeds u times their whole,
 * sum[n - 1]; so cell q is drawn with probability m_q / sum m, its share of
 * the heat. `sum` is non-decreasing; u in [0, 1).
 */
export function burnerFlameCell(sum, n, u) {
  const target = u * sum[n - 1];
  let lo = 0, hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sum[mid] > target) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

/**
 * Item 12 (plan 16.10, points 3 to 9): the burner's radiant part over its
 * `rays` rays, each carrying radiant / rays, as before. One stream a step,
 * the axis cell's of salt 4; per ray six draws in order: u0 the cell
 * (burnerFlameCell), u1 and u2 the direction (mu = 2 u1 - 1, phi = 2 pi u2,
 * y up), u3 to u5 the start's fractions of the cell along i, j and k. Each
 * ray runs in burnerMarch; once all are cast their float64 deposits are
 * added to the state as the radiation stage adds its own, a wall's ends
 * through wallEnd. Tallies: burnerRadiatedOut (J), burnerRays, burnerCrossings.
 * With item 14, `fate` (b.rayFate) takes where each ray's energy went and
 * what the flame's soot would have taken of it (burnerMarch).
 */
function flameRays(sim, b, fl, radiant, rays, fate = null) {
  const { P, grid: g } = sim;
  const W = sim.wall;
  const dep = fl.dep;
  const share = radiant / rays;
  const dir = [0, 0, 0];
  const frac = [0, 0, 0];
  let stream = cellStream(b.axis, sim.steps, 4, P.seed);
  const draw = () => {
    stream = pcgHash(stream);
    return (stream >>> 8) / 16777216;
  };
  // At most n_x + n_y + n_z crossings: enough to leave the grid from any cell.
  const reach = g.nx + g.ny + g.nz;
  // No cell burnt, yet rounding left `burnt` above 0 (E - (E / H) H): the rays carry that residue from the axis cell.
  const none = fl.n === 0;
  let crossings = 0;
  for (let r = 0; r < rays; r += 1) {
    const u0 = draw();
    const c = none ? b.axis : fl.cells[burnerFlameCell(fl.sum, fl.n, u0)];
    const mu = 2 * draw() - 1;
    const phi = 2 * Math.PI * draw();
    const s = Math.sqrt(1 - mu * mu);
    dir[0] = s * Math.cos(phi);
    dir[1] = mu;
    dir[2] = s * Math.sin(phi);
    frac[0] = draw();
    frac[1] = draw();
    frac[2] = draw();
    const i = c % g.nx, j = Math.floor(c / g.nx) % g.ny, k = Math.floor(c / (g.nx * g.ny));
    crossings += burnerMarch(sim, i, j, k, frac, dir, share, fl, dep, reach, -1, fate);
  }
  for (let c = 0; c < sim.N; c += 1) {
    if (dep.T[c]) sim.T[c] += dep.T[c];
    if (dep.Ts[c]) sim.Ts[c] += dep.Ts[c];
  }
  if (W) {
    for (let q = 0; q < W.cells.length; q += 1) {
      if (dep.lo[q]) wallEnd(sim, q, W.cells[q], 0, dep.lo[q]);
      if (dep.hi[q]) wallEnd(sim, q, W.cells[q], 1, dep.hi[q]);
    }
  }
  const st = sim.stats;
  st.burnerRadiatedOut = (st.burnerRadiatedOut || 0) + dep.out[0];
  st.burnerRays = (st.burnerRays || 0) + rays;
  st.burnerCrossings = (st.burnerCrossings || 0) + crossings;
}

/**
 * march for the burner's rays alone (plan 16.10, points 5 to 8; the
 * coordinator's decision 4 in 16.12 keeps march itself as it was), with item
 * 12's rays and with item 14's (plan 16.14, point 4). The ray starts in cell
 * (i, j, k) at the fractions `frac` of it. In a gas cell stamped with the
 * step's mark (where the burner burnt this step) it loses nothing; in every
 * other gas cell but `from` soot absorbs it as in march. The first non-gas
 * cell it enters takes the rest whole, a one-dimensional wall reached along
 * its normal on the face it crossed. It runs for at most `reach` crossings.
 * Its deposits go into `dep` (float64, kelvin a cell) and what it carries
 * beyond the grid into dep.out (J), as item 12 has them; with `dep` null they
 * are made at once, as march makes them (item 14 without item 12, whose rays
 * leave the axis cell, `from`, and stop at rayReach as before).
 *
 * With item 14, `fate` (b.rayFate, J, float64) takes where the energy went:
 * stamped (a ray's remainder left in a stamped cell), gas, solid (solids and
 * walls' ends) and out (beyond the grid); and `cleared`, what the stamped
 * cells' soot would have taken of the ray under the present rule: a shadow of
 * the ray, absorbed in every gas cell it crosses but the one it starts in,
 * whose loss in stamped cells is counted. The shadow changes nothing.
 * Returns the crossings it made.
 */
function burnerMarch(sim, i, j, k, frac, dir, energy, fl, dep, reach, from = -1, fate = null) {
  const { P, grid: g } = sim;
  const h = g.h;
  const stamp = fl.stamp, mark = fl.mark;
  const step = dir.map((d) => (d > 0 ? 1 : -1));
  const tDelta = dir.map((d) => (d !== 0 ? Math.abs(1 / d) : Infinity));
  const tMax = dir.map((d, a) => (d !== 0 ? (d > 0 ? 1 - frac[a] : frac[a]) / Math.abs(d) : Infinity));
  // Item 14: the shadow skips the cell the ray starts in, as march skips the cell that casts a ray.
  const own = fate ? at(g, i, j, k) : -1;
  let shadow = energy;
  let left = energy;
  let t = 0;
  let n = 0;
  for (; n < reach && left > 1e-9 * energy; n += 1) {
    const a = tMax[0] < tMax[1] ? (tMax[0] < tMax[2] ? 0 : 2) : tMax[1] < tMax[2] ? 1 : 2;
    const length = (tMax[a] - t) * h;
    t = tMax[a];
    const c = at(g, i, j, k);
    if (sim.kind[c] === GAS) {
      const flame = stamp[c] === mark;
      // Absorbed by soot along the segment (Section 4.6), outside the flame (and outside `from`).
      const absorbs = !flame && c !== from;
      const shades = fate !== null && c !== own;
      if (absorbs || shades) {
        const tau = P.sootAbsorption * sim.Y[c * NS + SPECIES.SOOT] * length;
        if (tau > 0) {
          const lost = 1 - Math.exp(-tau);
          if (shades) {
            const s = shadow * lost;
            shadow -= s;
            if (flame) fate.cleared += s;
          }
          if (absorbs) {
            const taken = left * lost;
            const rise = taken / (sim.rho[c] * mixtureCp(sim.Y, c * NS) * sim.V);
            if (dep) dep.T[c] += rise;
            else sim.T[c] += rise;
            if (fate) fate.gas += taken;
            left -= taken;
          }
        }
      }
    }
    tMax[a] += tDelta[a];
    if (a === 0) i += step[0];
    else if (a === 1) j += step[1];
    else k += step[2];
    if (i < 0 || j < 0 || k < 0 || i >= g.nx || j >= g.ny || k >= g.nz) {
      // Leaves the domain, counted.
      if (dep) dep.out[0] += left;
      if (fate) fate.out += left;
      return n + 1;
    }
    const next = at(g, i, j, k);
    if (sim.kind[next] !== GAS) {
      const rise = left / Math.max(solidCapacity(sim, next), 1e-6);
      const w = sim.wall ? sim.wall.index[next] : -1;
      if (fate) fate.solid += left;
      if (w >= 0 && a === (sim.wall.meta[w] & 3)) {
        // A one-dimensional wall reached along its normal takes the ray on the
        // face it crossed: its low end when the ray runs up the axis.
        const end = step[a] > 0 ? 0 : 1;
        if (dep) (end ? dep.hi : dep.lo)[w] += rise;
        else wallEnd(sim, w, next, end, rise);
        return n + 1;
      }
      if (dep) dep.Ts[next] += rise;
      else sim.Ts[next] += rise;
      return n + 1;
    }
  }
  // Below the cut-off, or out of reach: what the ray still carries is
  // absorbed in the cell it ended in, so no energy is lost.
  if (left > 0 && i >= 0 && j >= 0 && k >= 0 && i < g.nx && j < g.ny && k < g.nz) {
    const c = at(g, i, j, k);
    if (sim.kind[c] === GAS) {
      const rise = left / (sim.rho[c] * mixtureCp(sim.Y, c * NS) * sim.V);
      if (dep) dep.T[c] += rise;
      else sim.T[c] += rise;
      if (fate) {
        if (stamp[c] === mark) {
          fate.stamped += left;
          fate.stampedEnds += 1;
        } else fate.gas += left;
      }
    } else {
      const rise = left / Math.max(solidCapacity(sim, c), 1e-6);
      if (dep) dep.Ts[c] += rise;
      else sim.Ts[c] += rise;
      if (fate) fate.solid += left;
    }
  }
  return n;
}

// ------------------------------------------- a flame radiates its radiant fraction once (item 14)

/**
 * Item 14's stamp for one burner step (calibration plan 16.14, points 2 and
 * 6; 16.15), or null for a burner with radiant fraction 0, which is as
 * before. With item 12's record (`fl`) it is that record, whose mark has
 * moved on already; otherwise a stamp per cell (Uint32), made once a run,
 * whose mark moves on each step (0 is no step). `step` names the step the
 * mark was set in, so the radiation stage reads only this step's flame.
 * The step's b.rayFate starts at 0.
 */
function flameOnce(sim, b, fl) {
  if (!(b.radiantFraction > 0)) return null;
  let rec = fl || b.flame;
  if (!rec) rec = b.flame = { stamp: new Uint32Array(sim.N), mark: 0, n: 0, cells: null, sum: null, dep: null };
  if (!fl) rec.mark += 1;
  rec.step = sim.steps;
  const fate = b.rayFate || (b.rayFate = { stamped: 0, gas: 0, solid: 0, out: 0, cleared: 0, stampedEnds: 0 });
  fate.stamped = 0;
  fate.gas = 0;
  fate.solid = 0;
  fate.out = 0;
  fate.cleared = 0;
  fate.stampedEnds = 0;
  return rec;
}

/** burnInCell, and with item 14 (without item 12) the cell, if fuel burnt there, stamped with the step's mark (plan 16.14, point 2). */
function burnInStamp(sim, b, c, fuel) {
  const burnt = burnInCell(sim, b, c, fuel);
  if (burnt > 0) b.flame.stamp[c] = b.flame.mark;
  return burnt;
}

/**
 * Item 14 without item 12 (plan 16.14, point 4): the burner's rays as
 * before, from the axis cell's centre along its `rays` directions turned by
 * the golden angle each step, each carrying radiant / rays, absorbed nowhere
 * in the axis cell and stopped at rayReach, their deposits made at once; but
 * marched by burnerMarch, so they cross the step's flame without loss. The
 * start, as fractions of the axis cell, is exactly march's. Tallies:
 * burnerRadiatedOut (J), and b.rayFate.
 */
function axisRaysClear(sim, b, rec, radiant, rays) {
  b.turn += Math.PI * (3 - Math.sqrt(5));
  const cos = Math.cos(b.turn), sin = Math.sin(b.turn);
  const i = Math.floor(b.origin[0]), j = Math.floor(b.origin[1]), k = Math.floor(b.origin[2]);
  const centre = [b.origin[0] - i, b.origin[1] - j, b.origin[2] - k];
  const fate = b.rayFate;
  for (let r = 0; r < rays; r += 1) {
    const x = b.dirs[r * 3], z = b.dirs[r * 3 + 2];
    b.dir[0] = cos * x - sin * z;
    b.dir[1] = b.dirs[r * 3 + 1];
    b.dir[2] = sin * x + cos * z;
    burnerMarch(sim, i, j, k, centre, b.dir, radiant / rays, rec, null, sim.P.rayReach, b.axis, fate);
  }
  sim.stats.burnerRadiatedOut = (sim.stats.burnerRadiatedOut || 0) + fate.out;
}

/** Item 14: the burner's stamp if it was set in this step (plan 16.14, point 3), else null. */
function flameOfStep(sim) {
  const b = sim.burner;
  const rec = b && b.radiantFraction > 0 ? b.flame : null;
  return rec && rec.step === sim.steps ? rec : null;
}

/**
 * A persistent working array on the solver, made once (review 14: each
 * step allocated about 25 arrays of N cells).
 */
function workArray(sim, name, length, Type = Float32Array) {
  sim.work ||= {};
  let a = sim.work[name];
  if (!a || a.length !== length || !(a instanceof Type)) a = sim.work[name] = new Type(length);
  return a;
}

/** A persistent copy of a field: its scratch array, filled from the field. */
function copyOf(sim, name, field) {
  const a = workArray(sim, name, field.length, field.constructor);
  a.set(field);
  return a;
}

/**
 * The conduction stage alone, for the item 17 check tool
 * (tools/porous-exchange-check.mjs; calibration plan 16.26, point 7). No run
 * calls it.
 */
export function conductionStage(sim, dt = sim.P.dt) {
  conduct(sim, dt);
}

/** The projection alone (item 19's checks, plan 16.31 point 8); no run calls it. */
export function projectStage(sim, dt) {
  project(sim, dt);
}

/**
 * Algorithm 1's stages in order, as [name, function(sim, dt)]. Exported read
 * only, for the item 17 check tool (plan 16.26, point 7): it runs the stages
 * before conduction to take a state. No run changes it.
 */
export const STAGES = [
  ["expansionStart", expansionStart],
  ["pilot", pilot],
  ["particles", particleStep],
  ["radiation", radiation],
  ["particleToGrid", (sim) => particleToGrid(sim)],
  ["expansionBeforeAdvect", expansionBeforeAdvect],
  // The heat added so far raises a pressure zone's pressure before the advection moves its gas.
  ["zones", (sim) => pressureZones(sim)],
  ["advect", advect],
  ["expansionAfterAdvect", expansionAfterAdvect],
  ["density", (sim) => updateDensity(sim, false)],
  ["buoyancy", buoyancy],
  ["sgs", subgrid],
  ["vorticity", vorticityConfinement],
  ["diffuse", diffuse],
  ["ducts", ducts],
  ["chemistry", chemistry],
  ["spray", spray],
  ["foamWet", foamWet],
  ["cullFlameFront", (sim) => cullFlameFront(sim)],
  ["conduct", conduct],
  ["walls", walls],
  ["deposition", deposition],
  ["ventLeaks", ventLeaks],
  // The leak once a step, after the heat sources (pressureZones' leakDt).
  ["density2", (sim, dt) => updateDensity(sim, true, dt)],
  ["expansionEnd", expansionEnd],
  ["boundaries", (sim) => boundaries(sim)],
  ["project", project],
];

/**
 * One frame of Algorithm 1. With `sim.profile` set to an object, each
 * stage's wall time (ms) is added to sim.profile[stage].
 */
export function step(sim, dt = sim.P.dt) {
  // Pressure zones start at ambient pressure with the gas they have when the first step begins.
  if (sim.P.pressureZones > 0 && sim.zones === undefined) zoneState(sim);
  const profile = sim.profile;
  if (profile) {
    for (const [name, fn] of STAGES) {
      const t0 = performance.now();
      fn(sim, dt);
      profile[name] = (profile[name] || 0) + performance.now() - t0;
    }
  } else {
    for (const [, fn] of STAGES) fn(sim, dt);
  }
  let maxT = sim.P.ambient;
  for (let c = 0; c < sim.N; c += 1) if (sim.kind[c] !== SOLID && sim.T[c] > maxT) maxT = sim.T[c];
  sim.stats.maxT = maxT;
  sim.time += dt;
  sim.steps += 1;
  return sim;
}

// For tools/burnout-heat-check.mjs (plan 16.33): a solid's heat capacity. The one chemistry stage it runs is chemistryStage,
// exported above for item 16, and the stage list it reads (for the report of conduct's two orders beside (c)2, 16.38) is
// STAGES, exported above for item 17. No run calls them.
export { solidCapacity };
