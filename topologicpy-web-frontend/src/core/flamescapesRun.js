/**
 * Running the Flamescapes solver (src/core/flamescapes.js) on an IFC model
 * and reading it at the walkable graph, for the Simulate step's optional
 * "Flamescapes" fire models.
 *
 * Scene. The IFC's walls, slabs, roofs, suspended ceilings, stairs and other
 * obstacles (windows, columns, railings) are inert solids; doors are left open; the
 * room contents are the paper's statistical interior fuel (Eqs. 3 to 5) on
 * every covered floor (voxelize.js). The first item to burn sits at the
 * fire origin with the fuel of the chosen fire class, lit by a burner.
 *
 * Domain. The grid holds the whole model when it fits `maxCells` at a cell
 * of at most `maxCell` metres; a larger model is clipped to a box round the
 * fire (`reach` metres across, the fire's storey and the next two up; in the
 * app's own runs, up to the ceiling or roof over the fire and the storey above,
 * fireSetup.js coversOver). Nodes outside the box are read as clear air, and
 * the result says so.
 *
 * Reading. Each graph node stands `agentHeight` above its floor; the solver
 * is read at head height above that floor (`headHeight`), in the cell there
 * or, if that cell is solid, the nearest open cell above or below it:
 *   gas temperature (degrees C);
 *   visibility, S = C / (sigma_m rho Y_soot) with C = 3 for light-reflecting
 *   signs and the mass extinction coefficient of flaming smoke sigma_m =
 *   8700 m^2/kg (Mulholland and Croarkin 2000), capped at 100 m;
 *   CO in ppm by volume;
 *   and, for the extra measures (core/tenability.js), the soot mass
 *   concentration (mg/m^3), CO2 and O2 (% by volume). Outside the grid a
 *   node reads clear air: 20.9 % O2, no CO2 and no soot.
 *
 * Forecast. The planners (forecast.js, deadline.js) need, per node and
 * frame, a dose rate that never falls and the time each node becomes
 * untenable. Here the dose rate is the convective-heat FED rate of the gas
 * temperature plus the CO FED rate of ISO 13571, ppm / 35000 per minute,
 * kept as a running maximum; a node is untenable from the first frame its
 * gas is at the threshold or, with the smoke criterion, its visibility is
 * below the limit (10 m by default; PD 7974-6 gives 5 m for small rooms and
 * 10 m for large spaces).
 */

import { DEFAULTS, NS, SPECIES, MOLAR, SOLID as SOLID_KIND, burnerRate, cellSpeed, createSolver, flameHeight, healthReadings, healthVerdict, maxFanSpeed, poolCap, step, substepsFor } from "./flamescapes.js";
import { EVANS_MIN_DENSITY, activationFrame, activationSummary, createActivation, createSuppression, evansTau, openHeads, sprinklerSetup } from "./suppression.js";
import { systemsDetect, systemsSetup, systemsSummary } from "./suppressionSystems.js";
import { detectorChambers } from "./tenability.js";
import { MATERIAL, MATERIALS, gridFor, interiorCells, interiorFuel, occupancy, raysFor, rng, snapHoles, toLocal, toWorld, volumeFractions } from "./voxelize.js";
import { coversOver, cutOff, indoors, nearGrid, openCellAt, placeItem, sealLeaves, sightThrough } from "./fireSetup.js";
import { smokeBudget } from "./smokeBudget.js";
// The CO dose and the forecast from frames live in forecast.js, so the
// forecast worker does not load the solver; re-exported here.
import { DETECTOR_VISIBILITY } from "./forecast.js";
export { CO_LIMIT, coDoseRate, forecastFromFrames } from "./forecast.js";

export const KELVIN = 273.15;
export const SOOT_EXTINCTION = 8700; // m^2 / kg, flaming smoke (Mulholland and Croarkin 2000)
export const SIGN_CONSTANT = 3; // light-reflecting signs
export const MAX_VISIBILITY = 100; // m

/** Visibility (m) through smoke of soot density rhoSoot (kg/m^3). */
export function visibility(rhoSoot, C = SIGN_CONSTANT, sigma = SOOT_EXTINCTION) {
  const K = sigma * rhoSoot;
  return K > C / MAX_VISIBILITY ? C / K : MAX_VISIBILITY;
}

/**
 * The scene for the solver: meshes tagged with materials, the grid, volume
 * fractions, occupancy, the contents and the ignition cell.
 *
 * @param {object} geometry  {walls, floors, roofs, ceilings?, stairs, obstacles, doors?, voids?} meshes in the viewer
 *                           frame; doors only when they are closed, and open windows left out of obstacles;
 *                           voids, the spaces named "open to below", are no solid: a box clipped round a
 *                           fire under one reaches the atrium's top (atriumTop);
 *                           openings: the open doors with their itemIds, cut to FDS's widths (snapHoles);
 *                           and with setup "app" only: leaves, the shut doors, shut windows and glass plates
 *                           (itemId, pane: true on a plate) made airtight; rooms, the IfcSpaces that are rooms,
 *                           which the contents stand in; openWindows, the windows left out of obstacles
 * @param {object} opts      upAxis; fire: [x, y, z] in the viewer frame; maxCells; maxCell (m);
 *                           reach (m); fireLoad (J/m^2); contentsFuel, ignitionFuel; item: {mass, area};
 *                           burner: {power (W), duration (s)}; seed;
 *                           ventilation: {terminals: [[x, y, z]] in the viewer frame, flow (m^3/s a terminal)},
 *                           the running ventilation's air terminals (ductsFor);
 *                           and two options of the materials study (tools/studies, 2026-11-15), off by
 *                           default, the app passing neither:
 *                           materialOf: (mesh, group) -> the volume-fraction slot (0 to MATERIALS - 1) of
 *                           a mesh of a group (walls, floors, roofs, ceilings, stairs, obstacles, doors),
 *                           the run passing the slots' properties as the solver's `inert`; null tags
 *                           every mesh stone, as before;
 *                           contents: null for the statistical fire load spread over the interior, as
 *                           before; {mode: "none"} for no contents; {mode: "furniture", items: [{meshes,
 *                           mass (kg of the contents fuel), id?}]} for each item's mass over the open cells
 *                           its meshes fill (furnitureContents). The first item is placed as before in
 *                           every mode, on the interior's cells, and contents under it leave the grid.
 */
/** How far in plan a fire may stand off a void's box and still be under its atrium (m). */
const ATRIUM_REACH = 1;

/**
 * The top of the atrium over a fire: the voids (spaces named "open to
 * below", in the viewer frame) whose plan box holds the fire's point, each
 * reached from the box's top or the void under it, stacked up to the
 * highest; `top` when none is.
 */
export function atriumTop(voids, axes, f, top) {
  const boxes = (voids || []).map((m) => {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    const p = m.positions;
    for (let o = 0; o + 2 < p.length; o += 3) {
      const q = toLocal({ axes }, p[o], p[o + 1], p[o + 2]);
      for (let c = 0; c < 3; c += 1) {
        if (q[c] < lo[c]) lo[c] = q[c];
        if (q[c] > hi[c]) hi[c] = q[c];
      }
    }
    return { lo, hi };
  });
  const over = boxes.filter((b) => f[0] >= b.lo[0] - ATRIUM_REACH && f[0] <= b.hi[0] + ATRIUM_REACH && f[2] >= b.lo[2] - ATRIUM_REACH && f[2] <= b.hi[2] + ATRIUM_REACH && b.hi[1] > f[1]);
  for (let grew = true; grew; ) {
    grew = false;
    for (const b of over) {
      if (b.lo[1] <= top + 0.05 && b.hi[1] > top + 0.05) {
        top = b.hi[1];
        grew = true;
      }
    }
  }
  return top;
}

/** The thickness a door's box is given through its wall (snapHoles' through axis), metres. */
export const DOOR_WALL = 0.4;

/** A door's meshes (leaf, frame, handle) together: the meshes grouped by itemId, one group per mesh without one. */
export function doorGroups(meshes) {
  const groups = new Map();
  meshes.forEach((m, q) => {
    const key = m.itemId ?? `#${q}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(m);
  });
  return [...groups.values()];
}

/** A door's box (its meshes together) in the grid's local axes, [lo0, hi0, lo1, hi1, lo2, hi2], at least DOOR_WALL thick on its thinner plan axis. */
export function doorBox(meshes, axes) {
  const b = [Infinity, -Infinity, Infinity, -Infinity, Infinity, -Infinity];
  for (const { positions: P } of meshes) {
    for (let v = 0; v < P.length; v += 3) {
      for (let e = 0; e < 3; e += 1) {
        const x = P[v + axes[e]];
        if (x < b[2 * e]) b[2 * e] = x;
        if (x > b[2 * e + 1]) b[2 * e + 1] = x;
      }
    }
  }
  const e = b[1] - b[0] <= b[5] - b[4] ? 0 : 2;  // local 1 is up
  const mid = (b[2 * e] + b[2 * e + 1]) / 2, half = Math.max(DOOR_WALL, b[2 * e + 1] - b[2 * e]) / 2;
  b[2 * e] = mid - half;
  b[2 * e + 1] = mid + half;
  return b;
}

export function buildScene(geometry, {
  upAxis = "y",
  fire,
  maxCells = 30000,
  minCell = 0.2,
  maxCell = 0.35,
  reach = null,
  storeyHeight = 3,
  // Audit C.1 (off): the design-fire burner radiates FDS's default radiant fraction, 0.35.
  fdsRadiantFraction = 0,
  fireLoad = 780e6,
  contentsFuel,
  ignitionFuel = contentsFuel,
  item = { mass: 5, area: 1 },
  burner = { temperature: 900, duration: 30 },
  designFire = null,
  ventilation = null,
  smokeExhaust = null,
  seed = 1,
  materialOf = null,
  contents = null,
  strictSeal = false,
  // How the run is set up from the model: "app" for the app's own runs (fireSetup.js); "locked", the default, is the
  // set-up of the published runs and stays as it was, bit for bit.
  setup = "locked",
  // How far over its floor the fire's point stands: the app's are the walking graph's, agentHeight up.
  fireLift = 0.75,
  // False: the open doors are given for the detectors and contents only, not cut to FDS's widths.
  snapOpenings = true,
} = {}) {
  const app = setup === "app";
  const tag = materialOf
    ? (list, material, group) => (list || []).map((m) => ({ positions: m.positions, indices: m.indices, material: materialOf(m, group) ?? material }))
    : (list, material) => (list || []).map((m) => ({ positions: m.positions, indices: m.indices, material }));
  let meshes = [
    ...tag(geometry.walls, MATERIAL.STONE, "walls"),
    ...tag(geometry.floors, MATERIAL.STONE, "floors"),
    ...tag(geometry.roofs, MATERIAL.STONE, "roofs"),
    // Suspended ceilings (IfcCovering CEILING): the heads hang from them and
    // the plume meets them, not the slab above. About 5 cm thick, they are a
    // seventh of a 0.37 m cell and snap to it as thin elements (occupancy).
    ...tag(geometry.ceilings, MATERIAL.STONE, "ceilings"),
    ...tag(geometry.stairs, MATERIAL.STONE, "stairs"),
    ...tag(geometry.obstacles, MATERIAL.STONE, "obstacles"),
    // Closed doors, when the run closes them: inert leaves in their openings.
    ...tag(geometry.doors, MATERIAL.STONE, "doors"),
  ];
  if (!meshes.length) throw new Error("The model has no walls or floors to build a fire grid from.");

  // Try the whole model; clip round the fire when the cell would be too coarse.
  let grid = gridFor(meshes, { upAxis, cell: minCell, margin: 2, headroom: 2, maxCells });
  let clipped = false, cut = null;
  // The app's box reaches the cover over the fire and over the storey above it, so both keep their ceilings; under the
  // open sky it still stands over people's heads (2 m over the fire's point, and the margin).
  const point = fire ? toLocal({ axes: grid.axes }, fire[0], fire[1], fire[2]) : null;
  // The heights below count from a point 0.75 m over the fire's floor, whatever height the graph is drawn at.
  if (app && point) point[1] += 0.75 - fireLift;
  const covers = app && fire ? coversOver(meshes, grid.axes, point, 12) : null;
  const least = covers && covers.over === null ? point[1] + 2 : -Infinity;
  if (least > -Infinity) grid = gridFor(meshes, { upAxis, cell: minCell, margin: 2, headroom: 2, maxCells, top: least });
  // What stands upright, for sightThrough.
  let upright = app ? [geometry.walls, geometry.obstacles, geometry.stairs].flatMap((l) => l || []) : null;
  if (grid.h > maxCell && fire) {
    // A square round the fire, as wide as the budget allows at maxCell,
    // over the fire's storey and the next one up.
    const height = storeyHeight * 2.5;
    const side = reach ?? Math.max(8, Math.sqrt((maxCells * maxCell ** 3) / height) - 4 * maxCell);
    const f = point;
    const box = { lo: [f[0] - side / 2, f[1] - storeyHeight * 0.5, f[2] - side / 2], hi: [f[0] + side / 2, f[1] + storeyHeight * 2, f[2] + side / 2] };
    // Under an atrium, up to its top and half a storey over, so the smoke
    // rises through it as in the building: the cells coarsen to keep the count.
    const top = atriumTop(geometry.voids, grid.axes, f, box.hi[1]);
    if (top > box.hi[1]) box.hi[1] = top + storeyHeight * 0.5;
    if (covers) box.hi[1] = Math.max(box.hi[1], (covers.over ?? -Infinity) + storeyHeight * 0.5, (covers.most ?? -Infinity) + 0.4, (covers.next ?? -Infinity) + 0.4);
    const whole = meshes;
    meshes = meshes.map((m) => clipMesh(m, grid.axes, box, app)).filter((m) => m.indices.length);
    if (app) upright = upright.map((m) => clipMesh(m, grid.axes, box, true)).filter((m) => m.indices.length);
    grid = gridFor(meshes, { upAxis, cell: minCell, margin: 2, headroom: 2, maxCells, bounds: box, top: least });
    clipped = true;
    if (app && geometry.rooms?.length) cut = cutOff(whole, grid, box);
  }
  const fraction = volumeFractions(grid, meshes, { rays: raysFor(grid) });
  const solid = strictSeal ? occupancy(grid, fraction, { strictSeal: true }) : occupancy(grid, fraction);
  // Open doors snapped to the nearest cell plane, as FDS snaps a HOLE (geometry.openings, given only when the
  // "Door widths as FDS" setting is on; voxelize.js snapHoles). Each door's box is widened through its wall to
  // DOOR_WALL, as a leaf is thinner than the wall it hangs in.
  const openings = doorGroups(geometry.openings || []).map((g) => doorBox(g, grid.axes));
  // Before them, shut doors, shut windows and glass plates (geometry.leaves) made solid along their own planes: a
  // pane beside an open door is then wall to it, and the door's own cells are cut free of the leaf next to it.
  const leaves = app && geometry.leaves?.length ? sealLeaves(grid, solid, fraction, doorGroups(geometry.leaves), { open: doorGroups(geometry.openings || []) }) : null;
  const openingsSnapped = snapOpenings && openings.length ? snapHoles(grid, solid, fraction, openings, app ? { keepJambs: true } : {}) : null;
  const sight = app ? sightThrough(upright, grid.axes, doorGroups(geometry.doors || []).filter((g) => nearGrid(grid, g))) : null;
  // Contents stand indoors only, where the model has rooms to say what indoors is.
  const inside = app && geometry.rooms?.length
    ? indoors(grid, solid, geometry.rooms, [...openings, ...doorGroups([...(geometry.doors || []), ...(geometry.openWindows || [])]).map((g) => doorBox(g, grid.axes))], cut)
    : null;
  const cells = interiorCells(grid, fraction, { ceiling: 5, layers: 2, solidMask: solid, ...(app ? { snap: grid.h, inside } : {}) });
  const fuel = interiorFuel(grid, cells, { fireLoad, heatOfCombustion: contentsFuel.heatOfCombustion, spread: 0.3, layers: 2, seed });

  // The first item: the contents cell nearest the fire origin with open air
  // above it for 1.5 m (not one inside a wall's column of cells), else the
  // open cell at the origin.
  let ignitionCell = -1;
  if (fire && app) ignitionCell = placeItem(grid, solid, cells, sight, point);
  else if (fire) {
    const [a, b, c] = toLocal(grid, fire[0], fire[1], fire[2]);
    const fi = (a - grid.origin[0]) / grid.h, fj = (b - grid.origin[1]) / grid.h, fk = (c - grid.origin[2]) / grid.h;
    const above = Math.max(1, Math.round(1.5 / grid.h));
    let best = Infinity;
    for (const cell of cells) {
      const i = cell % grid.nx, j = Math.floor(cell / grid.nx) % grid.ny, k = Math.floor(cell / (grid.nx * grid.ny));
      let open = true;
      for (let up = 1; up <= above && open; up += 1) if (j + up >= grid.ny || solid[i + grid.nx * (j + up + grid.ny * k)]) open = false;
      if (!open) continue;
      const d = (i + 0.5 - fi) ** 2 + 4 * (j + 0.5 - fj) ** 2 + (k + 0.5 - fk) ** 2;
      if (d < best) {
        best = d;
        ignitionCell = cell;
      }
    }
    if (ignitionCell < 0 || best > 9) {
      // No contents near the origin (an uncovered floor, or the origin in a
      // wall's column of cells): the nearest open cell standing on a solid
      // floor within 3 m, with open air above it.
      ignitionCell = -1;
      const reach = Math.ceil(3 / grid.h);
      const i0 = Math.floor(fi), j0 = Math.floor(fj), k0 = Math.floor(fk);
      let near = Infinity;
      for (let k = Math.max(0, k0 - reach); k <= Math.min(grid.nz - 1, k0 + reach); k += 1) {
        for (let i = Math.max(0, i0 - reach); i <= Math.min(grid.nx - 1, i0 + reach); i += 1) {
          for (let j = Math.max(1, j0 - reach); j <= Math.min(grid.ny - 2, j0 + reach); j += 1) {
            const cell = i + grid.nx * (j + grid.ny * k);
            if (solid[cell] || !solid[cell - grid.nx] || solid[cell + grid.nx]) continue;
            const d = (i + 0.5 - fi) ** 2 + 4 * (j + 0.5 - fj) ** 2 + (k + 0.5 - fk) ** 2;
            if (d < near) {
              near = d;
              ignitionCell = cell;
            }
          }
        }
      }
    }
  }
  // The first item as a t-squared design fire (fireClasses.js designFireFor):
  // a burner over its area, with no pilot and none of its fuel in the grid.
  // It stands on its own floor area: the room's statistical contents there
  // are the item, so they leave the grid (the burner heated them directly,
  // as if another item stood inside it).
  const itemFire = designFire && ignitionCell >= 0 ? itemBurner(grid, solid, ignitionCell, { ...designFire, item, fuel: ignitionFuel, radiantFraction: fdsRadiantFraction > 0 ? 0.35 : 0 }) : null;
  // The contents: the spread fire load (the app's), or the materials study's
  // none or furniture (the `contents` option).
  let pool = { cells, masses: fuel.masses };
  let summary = { cells: cells.length, area: fuel.area, mass: fuel.total, energy: fuel.energy };
  if (contents) {
    if (contents.mode === "none") {
      pool = { cells: [], masses: new Float32Array(0) };
      summary = { mode: "none", cells: 0, mass: 0, energy: 0 };
    } else if (contents.mode === "furniture") {
      const placed = furnitureContents(grid, solid, contents.items || []);
      pool = { cells: placed.cells, masses: placed.masses };
      summary = { mode: "furniture", cells: placed.cells.length, mass: placed.mass, energy: placed.mass * contentsFuel.heatOfCombustion, items: placed.items };
    } else {
      throw new Error(`Unknown contents mode: ${contents.mode}`);
    }
  }
  let contentsCells = pool.cells, contentsMasses = pool.masses;
  // The app's item lit in the grid (a metal, a battery, or growth by the solver) stands in place of its column's
  // contents too: a cell holds one fuel, so left there they burnt as the item's, two or three times its mass.
  const litInGrid = app && ignitionCell >= 0 && !itemFire;
  if (itemFire || litInGrid) {
    const under = new Set(itemFire ? itemFire.layers.flat() : contentsColumn(pool.cells, ignitionCell, grid.nx));
    const keep = [];
    for (let q = 0; q < pool.cells.length; q += 1) if (!under.has(pool.cells[q])) keep.push(q);
    contentsCells = keep.map((q) => pool.cells[q]);
    contentsMasses = keep.map((q) => pool.masses[q]);
    // The study's furniture under the first item leaves the grid with it: how much, said.
    if (contents?.mode === "furniture") summary.underItem = Math.max(0, summary.mass - contentsMasses.reduce((a, m) => a + m, 0));
  }
  return {
    grid,
    fraction,
    solid,
    ...(openingsSnapped ? { openingsSnapped } : {}),
    contents: { cells: contentsCells, masses: contentsMasses },
    contentsSummary: summary,
    ...(app ? { sight, leaves, covered: covers ? covers.over !== null : null } : {}),
    // The edges of the fire's own room, its walls, doors and windows, for its detectors (ceilingDetectors); and water past
    // burnt contents (flamescapes.js spray).
    ...(app ? { roomSight: sightThrough([geometry.walls, geometry.doors, geometry.openings, geometry.openWindows, geometry.leaves].flatMap((l) => l || []), grid.axes), wetBelow: true } : {}),
    ignition: ignitionCell >= 0 ? { cell: ignitionCell, mass: item.mass, area: item.area, ...(itemFire ? { designFire: itemFire.design } : {}) } : null,
    pilot: ignitionCell >= 0 && !itemFire ? { cells: [ignitionCell], ...burner } : null,
    ...(itemFire ? { burner: itemFire } : {}),
    ducts: ventilation ? ductsFor(grid, solid, ventilation) : null,
    ...(smokeExhaust ? (() => {
      const built = fansFor(grid, solid, smokeExhaust.fans || smokeExhaust);
      return built.list.length ? { fans: built.list, fansMeta: built } : { fans: null, fansMeta: built };
    })() : {}),
    clipped,
    fuels: { contentsFuel, ignitionFuel },
  };
}

/** The contents cells of a column from `cell` up, as far as one stands on another. */
function contentsColumn(cells, cell, nx) {
  const held = new Set(cells), column = [];
  for (let c = cell; held.has(c); c += nx) column.push(c);
  return column;
}

/**
 * Furniture as contents (the materials study's contents option): each item's
 * mass (kg of the contents fuel) over the open cells its closed meshes fill,
 * in proportion to the volume each holds (volumeFractions, the voxeliser's own
 * rays), as the contents are POROUS cells the gas flows through. Cells the
 * walls or floors made solid hold none: the item's mass goes to its open
 * cells, and the share of its volume in solid cells is reported. An item with
 * no open cell in the grid (outside a clipped grid, or inside a wall) places
 * nothing, and says so. Cells shared by items add up, one entry a cell, in
 * ascending order.
 *
 * @returns {{cells: number[], masses: Float32Array, mass: number, items: object[]}}
 */
export function furnitureContents(grid, solid, items) {
  const byCell = new Map();
  const report = [];
  const rays = raysFor(grid);
  for (const [n, item] of items.entries()) {
    const meshes = (item.meshes || []).map((m) => ({ positions: m.positions, indices: m.indices, material: 0 }));
    const f = meshes.length ? volumeFractions(grid, meshes, { rays }) : new Float32Array(0);
    const picked = [];
    let open = 0, closed = 0;
    for (let c = 0; c < f.length / MATERIALS; c += 1) {
      const v = f[c * MATERIALS];
      if (!(v > 0)) continue;
      if (solid[c]) closed += v;
      else {
        picked.push(c);
        open += v;
      }
    }
    const mass = Math.max(0, Number(item.mass) || 0);
    if (open > 0) for (const c of picked) byCell.set(c, (byCell.get(c) || 0) + (mass * f[c * MATERIALS]) / open);
    report.push({ id: item.id ?? n, mass, placed: open > 0 ? mass : 0, cells: picked.length, volume: open * grid.h ** 3, solidShare: open + closed > 0 ? closed / (open + closed) : null });
  }
  const cells = [...byCell.keys()].sort((a, b) => a - b);
  const masses = Float32Array.from(cells, (c) => byCell.get(c));
  return { cells, masses, mass: report.reduce((a, r) => a + r.placed, 0), items: report };
}

/**
 * The first item as a design fire: Q = alpha t^2 until its energy (mass
 * times heat of combustion) is spent, then nothing, released by a burner
 * (flamescapes.js createBurner) over the item's area: the open cells of its
 * row within its radius that join its own column through each other, so an
 * item beside a thin wall does not burn in the room behind it; a layer at a
 * time up to the ceiling over it, the flame filling as many layers as
 * Heskestad's mean flame height reaches. Its
 * products are the item's fuel's, soot included; its radiation is the
 * solver's own from the hot, sooty flame cells (radiant fraction 0). The
 * table has a row each second (each 1/400 of the burn, if longer), so its
 * trapezoids hold the curve's energy to within alpha/6 J a second.
 */
export function itemBurner(grid, solid, cell, { alpha, growth = null, item, fuel, radiantFraction = 0 }) {
  const { nx, ny, nz, h } = grid;
  const i0 = cell % nx, j0 = Math.floor(cell / nx) % ny, k0 = Math.floor(cell / (nx * ny));
  const radius = Math.sqrt(item.area / Math.PI);
  const reach = Math.ceil(radius / h);
  const columns = [];
  for (let k = k0 - reach; k <= k0 + reach; k += 1) {
    for (let i = i0 - reach; i <= i0 + reach; i += 1) {
      if (i < 0 || k < 0 || i >= nx || k >= nz) continue;
      if ((i === i0 && k === k0) || Math.hypot(i - i0, k - k0) * h <= radius) columns.push([i, k]);
    }
  }
  const layers = [];
  for (let j = j0; j < ny && !solid[i0 + nx * (j + ny * k0)]; j += 1) {
    const open = new Set();
    for (const [i, k] of columns) if (!solid[i + nx * (j + ny * k)]) open.add(i + nx * (j + ny * k));
    const joined = new Set([i0 + nx * (j + ny * k0)]);
    // A step off the end of a row lands in another layer, so it is never in `open`.
    for (const c of joined) for (const d of [1, -1, nx * ny, -nx * ny]) if (open.has(c + d)) joined.add(c + d);
    layers.push([...open].filter((c) => joined.has(c)));
  }
  const energy = item.mass * fuel.heatOfCombustion;
  const a = alpha * 1000;
  // A pool grows only to its steady burning rate, m''_inf (1 - exp(-k beta
  // D)) A H_c (Babrauskas 1983, poolCap), and burns at it until spent.
  const cap = fuel.liquid ? poolCap(fuel.liquid, item.area, 1) * fuel.heatOfCombustion : Infinity;
  const tGrow = Math.min(Math.cbrt((3 * energy) / a), Math.sqrt(cap / a));
  const grown = (a * tGrow ** 3) / 3;
  const tEnd = tGrow + (energy - grown) / Math.max(a * tGrow * tGrow, 1e-9);
  const row = Math.max(1, tGrow / 400);
  const hrr = [];
  for (let t = 0; t < tGrow; t += row) hrr.push([t, a * t * t]);
  hrr.push([tGrow, a * tGrow * tGrow]);
  if (tEnd > tGrow + 1e-6) hrr.push([tEnd, a * tGrow * tGrow]);
  hrr.push([tEnd + 1e-3, 0]);
  return {
    layers,
    hrr,
    // 0 by default; buildScene's fdsRadiantFraction (audit C.1, off) gives FDS's 0.35 with 16 rays.
    radiantFraction,
    rays: radiantFraction > 0 ? 16 : 0,
    fuel,
    diameter: 2 * radius,
    design: { alpha, growth, mass: item.mass, area: item.area, energy, end: tEnd, peak: a * tGrow * tGrow, pool: Boolean(fuel.liquid), wets: fuel.water?.wets !== false, foam: Boolean(fuel.liquid && fuel.water?.foam !== false) },
  };
}

/**
 * The running ventilation's air terminals on the grid: each terminal at the
 * open cell nearest its centre within two cells (a ceiling grille sits in
 * the ceiling's solid cells), once per cell; terminals outside the grid are
 * left out. One system: the IFC import does not read which system a
 * terminal belongs to, so every terminal shares one duct volume, the case
 * that spreads smoke furthest.
 *
 * @returns {{cells: Int32Array, system: Uint8Array, systems: number, flow: number, outside: number}}
 */
export function ductsFor(grid, solid, { terminals = [], flow = 0.1 } = {}) {
  const cells = [];
  const seen = new Set();
  let outside = 0;
  for (const p of terminals) {
    const [a, b, c] = toLocal(grid, p[0], p[1], p[2]);
    const i0 = Math.floor((a - grid.origin[0]) / grid.h), j0 = Math.floor((b - grid.origin[1]) / grid.h), k0 = Math.floor((c - grid.origin[2]) / grid.h);
    let best = -1, bestD = Infinity;
    for (let dk = -2; dk <= 2; dk += 1) {
      for (let dj = -2; dj <= 2; dj += 1) {
        for (let di = -2; di <= 2; di += 1) {
          const i = i0 + di, j = j0 + dj, k = k0 + dk;
          if (i < 0 || j < 0 || k < 0 || i >= grid.nx || j >= grid.ny || k >= grid.nz) continue;
          const cell = i + grid.nx * (j + grid.ny * k);
          if (solid[cell]) continue;
          const d = di * di + dj * dj + dk * dk;
          if (d < bestD) [best, bestD] = [cell, d];
        }
      }
    }
    if (best < 0) outside += 1;
    else if (!seen.has(best)) {
      seen.add(best);
      cells.push(best);
    }
  }
  return { cells: Int32Array.from(cells), system: new Uint8Array(cells.length), systems: 1, flow, outside };
}

/**
 * Place mechanical smoke-exhaust or supply fans onto solid-adjacent grid faces
 * (TASK-037 Step 2). Specs carrying explicit `faces` pass through directly;
 * specs carrying a 3D world `position` snap to the nearest open cell with an
 * adjacent solid face (preferring a ceiling +y face above the gas cell, then
 * walls, then floor) and expand to a small coplanar solid-backed face patch
 * matching `area` (default ~1 m^2, capped at 4 faces on coarse grids).
 */
export function fansFor(grid, solid, specs = []) {
  const { nx, ny, nz, h } = grid;
  const list = [];
  let outside = 0;
  let totalFlowM3s = 0;
  const isSolidAt = (i, j, k) => i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz && Boolean(solid[i + nx * (j + ny * k)]);
  // Prefer ceiling (+y) first, then horizontal walls (+x, -x, +z, -z), then floor (-y).
  const candidateFaces = [
    [1, 1],
    [0, 1],
    [0, -1],
    [2, 1],
    [2, -1],
    [1, -1],
  ];
  for (const spec of specs || []) {
    if (!spec) continue;
    const flow = Number(spec.flow);
    if (!Number.isFinite(flow) || flow === 0) continue;
    const start = spec.start === "detection" ? "detection" : Math.max(0, Number(spec.start) || 0);
    if (Array.isArray(spec.faces) && spec.faces.length) {
      list.push({ ...spec, flow, start });
      totalFlowM3s += flow;
      continue;
    }
    const p = spec.position;
    if (!Array.isArray(p) || p.length < 3) {
      outside += 1;
      continue;
    }
    const [a, b, c] = toLocal(grid, p[0], p[1], p[2]);
    const i0 = Math.floor((a - grid.origin[0]) / h);
    const j0 = Math.floor((b - grid.origin[1]) / h);
    const k0 = Math.floor((c - grid.origin[2]) / h);
    let best = null;
    let bestScore = Infinity;
    for (let dk = -3; dk <= 3; dk += 1) {
      for (let dj = -3; dj <= 3; dj += 1) {
        for (let di = -3; di <= 3; di += 1) {
          const i = i0 + di, j = j0 + dj, k = k0 + dk;
          if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) continue;
          const cell = i + nx * (j + ny * k);
          if (solid[cell]) continue;
          const d2 = di * di + dj * dj + dk * dk;
          for (let ord = 0; ord < candidateFaces.length; ord += 1) {
            const [axis, sign] = candidateFaces[ord];
            const ni = i + (axis === 0 ? sign : 0);
            const nj = j + (axis === 1 ? sign : 0);
            const nk = k + (axis === 2 ? sign : 0);
            const backed = isSolidAt(ni, nj, nk) || (axis === 1 && sign === -1 && j === 0);
            if (!backed) continue;
            // Small preference for ceiling faces at equal distance.
            const score = d2 + ord * 0.05;
            if (score < bestScore) {
              bestScore = score;
              best = { i, j, k, cell, axis, sign };
            }
          }
        }
      }
    }
    if (!best) {
      outside += 1;
      continue;
    }
    // Expand to a compact coplanar patch (up to targetFaces) sharing the same solid plane.
    const targetArea = typeof spec.area === "number" && spec.area > 0 ? spec.area : 1.0;
    const targetFaces = Math.max(1, Math.min(9, Math.round(targetArea / (h * h))));
    const faces = [{ cell: best.cell, axis: best.axis, sign: best.sign }];
    if (targetFaces > 1) {
      const tAxes = best.axis === 0 ? [1, 2] : best.axis === 1 ? [0, 2] : [0, 1];
      const candidates = [];
      for (let da = -1; da <= 1; da += 1) {
        for (let db = -1; db <= 1; db += 1) {
          if (da === 0 && db === 0) continue;
          const coords = [best.i, best.j, best.k];
          coords[tAxes[0]] += da;
          coords[tAxes[1]] += db;
          const [ii, jj, kk] = coords;
          if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) continue;
          const cell = ii + nx * (jj + ny * kk);
          if (solid[cell]) continue;
          const ni = ii + (best.axis === 0 ? best.sign : 0);
          const nj = jj + (best.axis === 1 ? best.sign : 0);
          const nk = kk + (best.axis === 2 ? best.sign : 0);
          const backed = isSolidAt(ni, nj, nk) || (best.axis === 1 && best.sign === -1 && jj === 0);
          if (!backed) continue;
          candidates.push({ cell, axis: best.axis, sign: best.sign, dist: da * da + db * db });
        }
      }
      candidates.sort((x, y) => x.dist - y.dist);
      for (const cand of candidates) {
        if (faces.length >= targetFaces) break;
        faces.push({ cell: cand.cell, axis: cand.axis, sign: cand.sign });
      }
    }
    list.push({
      id: spec.id ?? null,
      name: spec.name ?? null,
      assumed: Boolean(spec.assumed),
      faces,
      flow,
      start,
    });
    totalFlowM3s += flow;
  }
  return { list, placed: list.length, total: (specs || []).length, outside, totalFlowM3s };
}

/**
 * Keep the triangles of a mesh that overlap the box (local frame). `planOnly`
 * (the app's set-up) drops none of a mesh for its height, unless the whole
 * mesh lies a storey over or under the box: a slab the box's top cuts between
 * its two faces lost the upper one and with it, by the parity, the whole slab,
 * so the storey under it had no ceiling. In height the grid itself cuts, a few
 * cells past the box.
 */
function clipMesh(mesh, axes, box, planOnly = false) {
  const P = mesh.positions;
  const kept = [];
  let ix = mesh.indices;
  if (planOnly) {
    let lo = Infinity, hi = -Infinity;
    for (let v = axes[1]; v < P.length; v += 3) {
      if (P[v] < lo) lo = P[v];
      if (P[v] > hi) hi = P[v];
    }
    if (hi < box.lo[1] - 3 || lo > box.hi[1] + 3) ix = [];
  }
  // A triangle is kept when its bounding box overlaps the clip box on every
  // axis. Keeping only triangles with a vertex inside dropped large wall and
  // slab faces that cross the box (review 2): a dropped face leaves the ray
  // parity odd and that column of wall or slab vanishes. volumeFractions
  // clamps rays and heights to the grid, so the parts outside are harmless.
  for (let t = 0; t < ix.length; t += 3) {
    let overlaps = true;
    for (let d = 0; d < 3 && overlaps; d += planOnly ? 2 : 1) {
      const a = P[ix[t] * 3 + axes[d]], b = P[ix[t + 1] * 3 + axes[d]], c = P[ix[t + 2] * 3 + axes[d]];
      if (Math.max(a, b, c) < box.lo[d] || Math.min(a, b, c) > box.hi[d]) overlaps = false;
    }
    if (overlaps) kept.push(ix[t], ix[t + 1], ix[t + 2]);
  }
  return { ...mesh, indices: Uint32Array.from(kept) };
}

/**
 * For each graph node, the cell read at head height: the cell there, or the
 * nearest open cell within two above or below; -1 outside the grid. With
 * `sight` (sightThrough) a node whose whole column a wall made solid reads the
 * open cell beside it on its own side of the wall (openCellAt): without, it
 * read clear air in a room full of smoke. A node in the grid's outer layer,
 * which the solver holds at clean air, is then outside too.
 */
export function headCells(sim, nodes, { agentHeight = 0.75, headHeight = 1.8, sight = null } = {}) {
  const g = sim.grid;
  const n = nodes.length / 3;
  const out = new Int32Array(n).fill(-1);
  const lift = headHeight - agentHeight;
  for (let v = 0; v < n; v += 1) {
    const [a, b, c] = toLocal(g, nodes[v * 3], nodes[v * 3 + 1], nodes[v * 3 + 2]);
    const i = Math.floor((a - g.origin[0]) / g.h);
    const j0 = Math.floor((b + lift - g.origin[1]) / g.h);
    const k = Math.floor((c - g.origin[2]) / g.h);
    if (sight) {
      if (i < 1 || k < 1 || i >= g.nx - 1 || k >= g.nz - 1) continue;
      out[v] = openCellAt(g, (cell) => sim.kind[cell] === 2, sight, [a, b + lift, c]);
      continue;
    }
    if (i < 0 || k < 0 || i >= g.nx || k >= g.nz) continue;
    for (const dj of [0, -1, 1, -2, 2]) {
      const j = j0 + dj;
      if (j < 0 || j >= g.ny) continue;
      const cell = i + g.nx * (j + g.ny * k);
      if (sim.kind[cell] !== 2) {
        out[v] = cell;
        break;
      }
    }
  }
  return out;
}

/**
 * Read, at the nodes' head cells: gas temperature (C), visibility (m), CO
 * (ppm), soot (mg/m^3), CO2 and O2 (% by volume).
 */
export function readNodes(sim, cells, out = null) {
  const n = cells.length;
  const T = out?.T || new Float32Array(n);
  const vis = out?.vis || new Float32Array(n);
  const co = out?.co || new Float32Array(n);
  const soot = out?.soot || new Float32Array(n);
  const co2 = out?.co2 || new Float32Array(n);
  const o2 = out?.o2 || new Float32Array(n);
  const ambient = sim.P.ambient - KELVIN;
  for (let v = 0; v < n; v += 1) {
    const c = cells[v];
    if (c < 0) {
      T[v] = ambient;
      vis[v] = MAX_VISIBILITY;
      co[v] = 0;
      soot[v] = 0;
      co2[v] = 0;
      o2[v] = AIR_O2_PERCENT;
      continue;
    }
    T[v] = sim.T[c] - KELVIN;
    const rhoSoot = sim.rho[c] * sim.Y[c * NS + SPECIES.SOOT];
    vis[v] = visibility(rhoSoot);
    soot[v] = rhoSoot * 1e6;
    let moles = 0;
    let rest = 1;
    for (let q = 0; q < NS; q += 1) {
      moles += sim.Y[c * NS + q] / MOLAR[q];
      rest -= sim.Y[c * NS + q];
    }
    moles += Math.max(0, rest) / 0.028;
    const share = (q) => (moles > 0 ? sim.Y[c * NS + q] / MOLAR[q] / moles : 0);
    co[v] = share(SPECIES.CO) * 1e6;
    co2[v] = share(SPECIES.CO2) * 100;
    o2[v] = share(SPECIES.O2) * 100;
  }
  return { T, vis, co, soot, co2, o2 };
}

/** O2 in air, % by volume, as the solver's air (Y_O2 0.232, the rest N2) reads. */
export const AIR_O2_PERCENT = (0.232 / 0.032 / (0.232 / 0.032 + 0.768 / 0.028)) * 100;

/** How far from the fire C/VM2 puts the first smoke detector, m (Table 3.2.2.2). */
export const DETECTOR_RADIUS = 7.0;

/**
 * Virtual smoke detectors under the ceiling round the fire, where NZ C/VM2
 * (Table 3.2.2.2) puts a design's first detector: 7.0 m from the fire in
 * plan, or nearer when the room is smaller (its note 1). Along `rays`
 * directions a ray walks out from the ignition cell through the cells 1.5 m
 * above the fire's floor, and stops at the radius, before a solid cell (a
 * wall) or where the ceiling steps by more than a cell (a door's lintel or a
 * downstand: the edge of the fire's ceiling space). The detector is the top
 * open cell of that column, its centre half a cell below the ceiling (C/VM2
 * asks at least 25 mm). Only the rays that get as far as the farthest one,
 * within a cell, keep a detector: a wall beside the fire makes the room no
 * smaller, so a ray it stops at once does not put a detector over the
 * plume, which would time detection too early.
 *
 * The app's scenes know the edges of the fire's room (`roomSight`): there a
 * ray also stops at a wall or a door of the model, open or shut, as a door's
 * head can be a single cell under the ceiling, or none; and before the grid's
 * outer layer, which the solver holds at clean outside air, so that a detector
 * there never responded. Under a door's head or a beam the ceiling beside it
 * counts. With no ceiling over the fire there is no detector.
 *
 * @returns {{cells: Int32Array, distance: Float32Array}} grid cells and their distances from the fire (m)
 */
export function ceilingDetectors(scene, { radius = DETECTOR_RADIUS, rays = 16 } = {}) {
  const none = { cells: new Int32Array(0), distance: new Float32Array(0) };
  if (!scene.ignition) return none;
  const { grid: g, solid } = scene;
  const at = (i, j, k) => i + g.nx * (j + g.ny * k);
  const c0 = scene.ignition.cell;
  const i0 = c0 % g.nx, j0 = Math.floor(c0 / g.nx) % g.ny, k0 = Math.floor(c0 / (g.nx * g.ny));
  const head = Math.min(g.ny - 1, j0 + Math.max(1, Math.round(1.5 / g.h)));
  // The top open cell's height in a column, climbing from head height; -1 where a wall stands at head height.
  const top = (i, k) => {
    if (solid[at(i, head, k)]) return -1;
    let j = head;
    while (j + 1 < g.ny && !solid[at(i, j + 1, k)]) j += 1;
    return j;
  };
  const ceiling = top(i0, k0);
  if (ceiling < 0) return none;
  const { roomSight } = scene;
  const edge = roomSight ? 1 : 0;
  // A column open to the grid's top has nothing over it.
  const roofless = (j) => roomSight && j >= g.ny - 1;
  if (roofless(ceiling)) return none;
  const across = (i) => g.origin[0] + (i + 0.5) * g.h, along = (k) => g.origin[2] + (k + 0.5) * g.h, height = g.origin[1] + (head + 0.5) * g.h;
  const leaves = (i, k) => roomSight && !roomSight(height, across(i0), along(k0), across(i), along(k));
  const stride = 0.5 * g.h;
  const steps = Math.ceil(radius / stride);
  let ends = [];
  // The rays' ends under the ceiling at row `level`; `beside`, how far from the fire something lower is passed over (m).
  const cast = (level, beside) => {
    ends = [];
    for (let r = 0; r < rays; r += 1) {
      const angle = (2 * Math.PI * r) / rays;
      const di = Math.cos(angle), dk = Math.sin(angle);
      let found = -1, far = 0;
      for (let s = 0; s <= steps; s += 1) {
        const d = Math.min(radius, s * stride);
        const i = Math.floor(i0 + 0.5 + (di * d) / g.h), k = Math.floor(k0 + 0.5 + (dk * d) / g.h);
        if (i < edge || k < edge || i >= g.nx - edge || k >= g.nz - edge) break;
        const j = top(i, k);
        if (j >= 0 && j < level - 1 && d <= beside && !leaves(i, k)) continue;
        if (j < 0 || Math.abs(j - level) > 1 || roofless(j) || leaves(i, k)) break;
        found = at(i, j, k);
        far = d;
      }
      if (found >= 0) ends.push([found, far]);
    }
    return ends.reduce((m, [, d]) => Math.max(m, d), 0);
  };
  let farthest = cast(ceiling, 0);
  // Under a door's head or a beam every ray stops at once, and the detector would hang in the plume and respond at
  // once: the ceiling is then the one beside it, the highest within reach of the fire that no wall hides.
  const NARROW = 1.2;
  if (roomSight && farthest < NARROW) {
    let high = ceiling;
    const w = Math.ceil(NARROW / g.h);
    for (let k = Math.max(1, k0 - w); k <= Math.min(g.nz - 2, k0 + w); k += 1) {
      for (let i = Math.max(1, i0 - w); i <= Math.min(g.nx - 2, i0 + w); i += 1) {
        if (Math.hypot(i - i0, k - k0) * g.h <= NARROW && top(i, k) > high && !leaves(i, k)) high = top(i, k);
      }
    }
    if (roofless(high)) return none;
    if (high > ceiling + 1) farthest = cast(high, NARROW);
  }
  const seen = new Set();
  const cells = [], distance = [];
  for (const [cell, d] of ends) {
    if (d < farthest - g.h - 1e-9 || seen.has(cell)) continue;
    seen.add(cell);
    cells.push(cell);
    distance.push(d);
  }
  return { cells: Int32Array.from(cells), distance: Float32Array.from(distance) };
}

/** The nodes a run reads nothing at: outside its grid or, rarely, inside a solid with no open cell in sight. */
export const unreadNodes = (cells) => Int32Array.from([...cells.keys()].filter((v) => cells[v] < 0));

/** Node cells followed by detector cells, to be read in one go. */
export function withDetectors(cells, detectors) {
  if (!detectors.length) return cells;
  const all = new Int32Array(cells.length + detectors.length);
  all.set(cells);
  all.set(detectors, cells.length);
  return all;
}

/** Up to `max` particles in the viewer frame: [x, y, z] triples, temperatures (K) and kinds. */
export function particleSnapshot(sim, max = 3000) {
  const pr = sim.parts;
  const g = sim.grid;
  const count = Math.min(pr.n, max);
  const stride = pr.n > max ? pr.n / max : 1;
  const positions = new Float32Array(count * 3);
  const temps = new Float32Array(count);
  const kinds = new Uint8Array(count);
  for (let q = 0; q < count; q += 1) {
    const p = Math.floor(q * stride);
    const a = g.origin[0] + pr.x[p * 3] * g.h;
    const b = g.origin[1] + pr.x[p * 3 + 1] * g.h;
    const c = g.origin[2] + pr.x[p * 3 + 2] * g.h;
    positions[q * 3 + g.axes[0]] = a;
    positions[q * 3 + g.axes[1]] = b;
    positions[q * 3 + g.axes[2]] = c;
    temps[q] = pr.T[p];
    kinds[q] = pr.kind[p];
  }
  return withBurnerFlame(sim, { positions, temps, kinds });
}

/**
 * The design-fire item's flame, to draw. The solver's flame-front particles
 * come from cells where its own combustion took place (particleStep), while
 * the item's burner puts its heat and products into its cells directly, so
 * without these the item showed no flame until the room's contents caught.
 *
 * Shaped as a flame. Heskestad's mean flame height L (flameHeight, for the
 * last step's heat release over the item's diameter) is where the flame is
 * seen half the time, so a point at height z over the item's base is kept
 * with a probability falling from 1 at L / 2 to 0 at 3L / 2, one half at L;
 * and the flame narrows toward its tip, the item's footprint drawn in toward
 * its centre by 1 - z / (3L / 2), never below a fifth, and no higher than
 * the ceiling over it (its burner's layers). Coloured as the solver colours
 * its own flame: each point at its cell's gas temperature, as particleStep
 * spawns flame-front particles at their cell's, so the item burns in the
 * room's colours. The first version filled every heated cell with six points
 * at McCaffrey's centreline temperature: a straight column, too hot for the
 * colour scale, that the additive sprites summed to a pinkish white.
 *
 * About two points to a cell of the mean flame, placed afresh each frame
 * from a seed of the time (the same run draws the same flame) and never in a
 * solid cell. Drawn only: the solver never sees them, and they take nothing
 * from its random numbers. Appended to a particle snapshot in the viewer
 * frame, as flame-front particles (kind 0); the GPU's snapshot too, with
 * `temperatureOf(cell)` giving its burner cells' read-back temperatures (K).
 */
export function withBurnerFlame(sim, snapshot, temperatureOf = null) {
  const b = sim.burner;
  if (!(b?.design && b.flameCells)) return snapshot;
  const tempAt = temperatureOf || ((c) => sim.T[c]);
  const g = sim.grid;
  const { nx, ny, nz } = g;
  const base = b.cells.subarray(b.layerStart[0], b.layerStart[1]);
  // The base's centre and floor, in cells.
  let ci = 0, ck = 0;
  for (const c of base) {
    ci += (c % nx) + 0.5;
    ck += Math.floor(c / (nx * ny)) + 0.5;
  }
  ci /= base.length;
  ck /= base.length;
  const floor = Math.floor(base[0] / nx) % ny;
  const L = Math.max(flameHeight(b.flameRate, b.diameter), 0.5 * g.h) / g.h;
  const top = Math.min(1.5 * L, b.layerStart.length - 1);
  const want = Math.max(base.length, Math.round(6 * base.length * L));
  const random = rng(Math.round(sim.time * 1000) + 1);
  const count = snapshot.temps.length;
  const positions = new Float32Array((count + want) * 3);
  const temps = new Float32Array(count + want);
  const kinds = new Uint8Array(count + want);
  positions.set(snapshot.positions);
  temps.set(snapshot.temps);
  kinds.set(snapshot.kinds);
  const x = [0, 0, 0];
  let o = count;
  for (let tries = 0; o < count + want && tries < 8 * want; tries += 1) {
    const z = random() * top;
    const shrink = Math.max(0.2, 1 - z / (1.5 * L));
    // Kept as often as the flame is seen there, and as the narrowing footprint's area.
    if (random() > Math.min(1, (1.5 * L - z) / L) * shrink * shrink) continue;
    const c = base[Math.floor(random() * base.length)];
    x[0] = ci + ((c % nx) + random() - ci) * shrink;
    x[1] = floor + z;
    x[2] = ck + (Math.floor(c / (nx * ny)) + random() - ck) * shrink;
    const i = Math.floor(x[0]), j = Math.floor(x[1]), k = Math.floor(x[2]);
    if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) continue;
    const cell = i + nx * (j + ny * k);
    const T = sim.kind[cell] === SOLID_KIND ? undefined : tempAt(cell);
    if (!(T > 0)) continue;
    for (let a = 0; a < 3; a += 1) positions[o * 3 + g.axes[a]] = g.origin[a] + x[a] * g.h;
    temps[o] = T;
    o += 1;
  }
  return { positions: positions.subarray(0, o * 3), temps: temps.subarray(0, o), kinds: kinds.subarray(0, o) };
}

/**
 * The smoke as a cloud to draw: the soot density (rho Y_soot, the paper's
 * residual species) averaged over blocks of `block` cubed cells, one point at
 * the centre of each block's open cells (viewer frame), with the opacity of
 * light crossing the block, 1 - exp(-sigma_m rho_s block h) with Mulholland
 * and Croarkin's sigma_m (the visibility's own coefficient), as 0 to 255.
 * Blocks under `min` opacity are left out. The GPU passes its read-back
 * fields, so both backends draw the same cloud.
 *
 * @returns {{positions: Float32Array, opacity: Uint8Array, size: number}}
 */
export function smokeCloud(grid, rho, Y, kind, { block = 2, min = 0.03 } = {}) {
  const { nx, ny, nz, h } = grid;
  const bx = Math.ceil(nx / block), by = Math.ceil(ny / block), bz = Math.ceil(nz / block);
  const sum = new Float32Array(bx * by * bz);
  const open = new Uint16Array(bx * by * bz);
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        const c = i + nx * (j + ny * k);
        if (kind[c] === SOLID_KIND) continue;
        const b = Math.floor(i / block) + bx * (Math.floor(j / block) + by * Math.floor(k / block));
        sum[b] += rho[c] * Y[c * NS + SPECIES.SOOT];
        open[b] += 1;
      }
    }
  }
  const keep = [];
  const opacity = [];
  const depth = SOOT_EXTINCTION * block * h;
  for (let b = 0; b < sum.length; b += 1) {
    if (!open[b]) continue;
    const alpha = 1 - Math.exp(-depth * (sum[b] / open[b]));
    if (alpha < min) continue;
    keep.push(b);
    opacity.push(Math.min(255, Math.round(alpha * 255)));
  }
  const positions = new Float32Array(keep.length * 3);
  keep.forEach((b, q) => {
    const i = b % bx, j = Math.floor(b / bx) % by, k = Math.floor(b / (bx * by));
    const centre = (n, at) => (at * block + Math.min(block, n - at * block) / 2) * h;
    positions[q * 3 + grid.axes[0]] = grid.origin[0] + centre(nx, i);
    positions[q * 3 + grid.axes[1]] = grid.origin[1] + centre(ny, j);
    positions[q * 3 + grid.axes[2]] = grid.origin[2] + centre(nz, k);
  });
  return { positions, opacity: Uint8Array.from(opacity), size: block * h };
}

/**
 * The sprinklers of a run (suppression.js), or null when it has none: the
 * heads on the grid, their links, and the suppression state the solver
 * reads (sim.suppression for the CPU; the GPU copies it). Nothing of this
 * exists, and no step does any of its work, when the run has no sprinklers.
 *
 * @param {object} sprinklers  { heads (sprinklers.js records), mode: "activation" | "evans" | "spray", openOn: "estimate" | "late" }
 */
export function sprinklerRun(scene, sim, sprinklers, upAxis = "y") {
  if (!sprinklers?.heads?.length) return null;
  // A scene that burns only a prescribed burner (a validation run) has no
  // first item: the plume the estimate reads rises from the burner's axis.
  const plumeScene = scene.ignition || !sim.burner ? scene : { ...scene, ignition: { cell: sim.burner.axis } };
  const setup = sprinklerSetup(plumeScene, sprinklers.heads, { upAxis, fuel: sim.fuelMass });
  // The heads over a design-fire item: those with a column of their footprint over its base.
  let itemHeads = null;
  if (sim.burner?.design) {
    const g = scene.grid;
    const key = (c) => (c % g.nx) + g.nx * Math.floor(c / (g.nx * g.ny));
    const base = new Set(Array.from(sim.burner.cells.subarray(0, sim.burner.layerStart[1]), key));
    itemHeads = setup.heads.flatMap((hd, h) => {
      for (let q = 0; q < hd.columns.length; q += 2) if (base.has(key(hd.columns[q]))) return [h];
      return [];
    });
  }
  return {
    setup,
    state: createActivation(setup, { ambient: sim.P.ambient }),
    sup: createSuppression(sim.N, { mode: sprinklers.mode || "spray" }),
    sensors: Int32Array.from(setup.heads.map((h) => h.sensor)),
    reading: sprinklers.openOn === "late" ? "late" : "estimate",
    itemHeads,
  };
}

/**
 * Water or clean agent on a design-fire item (scene.burner), at a frame's
 * end t, for both solvers. Once a head over the item has opened, in a mode
 * with water, the item's heat release decays from its value then as Evans
 * (1993) measured for the open heads' density over it (the item is
 * prescribed, so it cannot be wetted; Evans's decay stands in for the water
 * on it, in every water mode). In a foam room the foam-water does the same
 * from its discharge; in a clean agent room the item stops when the agent
 * reaches the class A extinguishing concentration. Like the solver's caps on
 * the fuel, the water takes effect from the end of the frame a head opened in.
 */
export function itemSuppression(sim, spr, sys, t) {
  const b = sim.burner;
  if (!b?.design) return;
  // Water acts on an item it wets (Evans's decay); not on oil, which it throws out.
  if (spr && b.design.wets !== false && spr.sup.mode !== "activation" && spr.itemHeads?.length) {
    const open = new Set(spr.sup.open);
    let w = 0;
    for (const h of spr.itemHeads) {
      if (!open.has(h)) continue;
      const hd = spr.setup.heads[h];
      w += (hd.flowLpm || 0) / 60 / Math.max(hd.coverage || 0, 1e-9);
    }
    if (w >= EVANS_MIN_DENSITY) {
      const tau = evansTau(w);
      if (!b.suppression) b.suppression = { start: t, tau, q: burnerRate(b, t), by: "water" };
      else if (tau < b.suppression.tau) {
        // A further head: decay faster from now on, from the rate reached so far.
        const s = b.suppression;
        s.first ??= s.start;
        s.q *= Math.exp(-(t - s.start) / s.tau);
        s.start = t;
        s.tau = tau;
      }
    }
  }
  if (sys) {
    b.room ??= sys.room[b.axis] || 0;
    const rec = b.room ? sys.rooms[b.room - 1] : null;
    if (rec && Number.isFinite(rec.t0)) {
      if (rec.system === "clean-agent") {
        // A pool's vapour needs heptane's concentration, as in the solver's flooded().
        const ext = b.design.pool ? rec.extB ?? rec.extA : rec.extA;
        if (rec.design >= ext) b.stopAt = Math.min(b.stopAt ?? Infinity, rec.t0 + (rec.discharge * ext) / rec.design);
      } else if (b.design.pool) {
        // Class B liquid pool under NFPA 11 foam-water sprinklers (6.5 L/(min m^2) per
        // NFPA 11-2021 6.5.2.2.1; control 1.05 L/m^2, extinguish 3.2 L/m^2 per Back and
        // Farley 2020): follow the foam blanket curve (blanketAt) rather than Class A
        // Evans water decay. Class K cooking oil (design.foam === false) is excluded.
        if (b.design.foam !== false && (!b.foam || rec.t0 < b.foam.t0)) {
          b.foam = { t0: rec.t0, control: rec.control, extinguish: rec.extinguish, rate: rec.rate, by: "foam" };
          b.stopAt = Math.min(b.stopAt ?? Infinity, rec.t0 + rec.extinguish);
        }
      } else if (b.design.wets !== false && !b.suppression && t >= rec.t0 && rec.rate / 60 >= EVANS_MIN_DENSITY) {
        b.suppression = { start: t, tau: evansTau(rec.rate / 60), q: burnerRate(b, t), by: "foam" };
      }
    }
  }
}

/** What a design-fire item did in a run, for its card, or null without one. */
export function itemResult(sim) {
  const b = sim.burner;
  if (!b?.design) return null;
  return {
    ...b.design,
    released: b.released,
    suppressed: b.foam?.by ?? b.suppression?.by ?? null,
    suppressedAt: b.foam?.t0 ?? b.suppression?.first ?? b.suppression?.start ?? null,
    stoppedAt: Number.isFinite(b.stopAt) ? b.stopAt : null,
  };
}

/**
 * One frame of the sprinklers: their links step on the gas at their sensor
 * cells (K) and its speed (m/s), and the heads that open are opened in the
 * suppression state. Returns what the frame reports.
 */
export function sprinklerFrame(run, { t0, t1, T, u, hrr }) {
  const opened = activationFrame(run.setup, run.state, { t0, t1, T, u, hrr, reading: run.reading });
  const changed = opened.length ? openHeads(run.sup, run.setup, opened) : null;
  return { opened, changed, open: run.sup.open.slice(), water: run.sup.columns.reduce((a, c) => a + c.flux, 0) };
}

/**
 * The rooms of a run flooded with clean agent or blanketed with foam
 * (suppressionSystems.js), or null when it has none: each room's cells,
 * detectors and parameters, and the arrays the solver reads (sim.systems
 * for the CPU; the GPU copies them). Nothing of this exists, and no step
 * does any of its work, when the run has no such rooms.
 *
 * @param {object} systems  { rooms: [{id, name, system: "clean-agent" | "foam", footprint, floor, ceiling (or cells), params}] }
 */
export function systemsRun(scene, sim, systems, upAxis = "y") {
  if (!systems?.rooms?.length) return null;
  return systemsSetup(scene, systems, { upAxis, fuelMass: sim.fuelMass });
}

/** One frame of the systems' detection: the visibility at their detectors (m) at the frame's end. */
export function systemsFrame(sys, { t1, vis }) {
  const detected = systemsDetect(sys, { t1, vis });
  return { detected, discharged: sys.rooms.filter((r) => Number.isFinite(r.t0) && r.t0 <= t1).map((r) => r.id) };
}

/** What a run's systems did, for its card. */
export function systemsResult(sys, opts) {
  return { rooms: systemsSummary(sys, opts) };
}

/** What a run's sprinklers came to, for its card. */
export function sprinklerResult(run) {
  return {
    mode: run.sup.mode,
    reading: run.reading,
    heads: activationSummary(run.setup, run.state),
    open: run.sup.open.slice(),
    covered: run.sup.tau.reduce((a, t) => a + (t > 0 ? 1 : 0), 0),
    columns: run.sup.columns.length,
    stats: { ...run.sup.stats },
    plumeHeight: run.setup.plume?.H ?? null,
  };
}

/**
 * Run the solver to `horizon` seconds, calling onFrame every `frameSeconds`
 * with the node readings, the frame's mean heat release rate (kW), the
 * particles and, with `smoke`, the smoke cloud (smokeCloud), and the
 * visibility at the virtual ceiling detectors (ceilingDetectors) as
 * `detectors`. Returns the frames stacked: T, vis, co, soot, co2, o2 as
 * Float32Array(K n), the detectors' visibility as Float32Array(K D), and
 * `detectorDistance`. With `sensorGas` (validation runs), each frame's
 * `sprinklers` also carries the gas at the heads' sensor cells, `gas`
 * {T (K), u (m/s)}. With `systems` (systemsRun), each frame's `systems`
 * says which rooms were detected in it and which have discharged, and the
 * result's `systems.rooms` when each was detected, discharged and what it did.
 * The result's `smoke` says where the soot the run made went (smokeBudget.js).
 * With `detectorEntryLag` (off by default) the ceiling detectors and the
 * systems' detectors read the smoke in their chambers, which follows the
 * smoke at their cells with Heskestad's entry lag at the gas speed there
 * (tenability.js chamberStep, a frame at a time): `detectors` and
 * `detectorVis` are then the chambers' visibility.
 * With `inspect` (the materials study, tools/studies), inspect(sim, {k, time,
 * reading, hrr}) is called after each healthy frame, to read the solver's
 * state (its trees, its heat ledger); it must change nothing.
 */
export function runScene(scene, { nodes, upAxis = "y", agentHeight = 0.75, headHeight = 1.8, horizon = 300, frameSeconds = 5, embers = false, dt = DEFAULTS.dt, onFrame = null, shouldStop = null, particles = 3000, smoke = false, solverOptions = {}, profileInto = null, keep = true, sprinklers = null, sensorGas = false, systems = null, detectorEntryLag = false, inspect = null } = {}) {
  const sim = createSolver(scene, { contentsFuel: scene.fuels.contentsFuel, ignitionFuel: scene.fuels.ignitionFuel, embers, dt, seed: 1, ...solverOptions });
  // Per-stage timing for the benchmark (tools/fire-bench.mjs).
  if (profileInto) sim.profile = profileInto;
  const spr = sprinklerRun(scene, sim, sprinklers, upAxis);
  if (spr) sim.suppression = spr.sup;
  const sys = systemsRun(scene, sim, systems, upAxis);
  if (sys) sim.systems = sys;
  const cells = headCells(sim, nodes, { agentHeight, headHeight, sight: scene.sight });
  const n = cells.length;
  const detectors = ceilingDetectors(scene);
  const D = detectors.cells.length;
  const K = Math.max(1, Math.round(horizon / frameSeconds));
  // With keep, every frame is stacked (K x n); without, one frame's buffers
  // are reused and onFrame must copy what it keeps (the worker does).
  const rows = keep ? K : 1;
  const T = new Float32Array(rows * n);
  const vis = new Float32Array(rows * n);
  const co = new Float32Array(rows * n);
  const soot = new Float32Array(rows * n);
  const co2 = new Float32Array(rows * n);
  const o2 = new Float32Array(rows * n);
  const detectorVis = new Float32Array(rows * D);
  // The detectors' chambers, only with the entry lag: none of this exists without it.
  const chambers = detectorEntryLag ? { ceiling: detectorChambers(D), systems: sys ? detectorChambers(sys.detectorCells.length) : null } : null;
  const speedsAt = (list) => Float64Array.from(list, (c) => (c >= 0 ? cellSpeed(sim, c) : 0));
  const hrr = new Float32Array(K);
  let released = 0;
  // Proposals A and B: each frame's steps cut by the frame before's fastest
  // gas, and each frame checked; a run that fails stops with why and when.
  let speed = 0, mostSubsteps = 1, health = null, frames = K;
  for (let k = 0; k < K; k += 1) {
    const end = (k + 1) * frameSeconds;
    const fanSpeed = sim.fans ? maxFanSpeed(sim) : 0;
    const substeps = substepsFor(sim.P, sim.grid.h, Math.max(speed, fanSpeed), dt);
    mostSubsteps = Math.max(mostSubsteps, substeps);
    while (sim.time < end - 1e-9) {
      step(sim, Math.min(dt / substeps, end - sim.time));
      if (shouldStop?.()) return null;
    }
    const reading = healthReadings(sim, sim.grid, sim.P, sim.V);
    speed = reading.maxSpeed;
    const verdict = healthVerdict(reading, sim.stats.released + sim.stats.pilotHeat, sim.fans ? sim.stats.fanHeatOut : 0);
    if (!verdict.ok) {
      health = failedHealth(sim.grid, verdict, end, reading);
      frames = k;
      break;
    }
    const row = keep ? k : 0;
    const at = (a) => a.subarray(row * n, (row + 1) * n);
    const frame = readNodes(sim, cells, { T: at(T), vis: at(vis), co: at(co), soot: at(soot), co2: at(co2), o2: at(o2) });
    const atDetectors = detectorVis.subarray(row * D, (row + 1) * D);
    if (D) {
      const read = readNodes(sim, detectors.cells);
      atDetectors.set(chambers ? chambers.ceiling.step(read.soot, speedsAt(detectors.cells), frameSeconds) : read.vis);
    }
    // Trigger detection-started mechanical smoke exhaust on the first frame
    // any ceiling detector (or, without detectors, any head cell) crosses the
    // smoke detection visibility threshold.
    if (sim.fans && !Number.isFinite(sim.detectedAt)) {
      const probe = D ? atDetectors : frame.vis;
      for (let q = 0; q < probe.length; q += 1) {
        if (probe[q] <= DETECTOR_VISIBILITY) {
          sim.detectedAt = end;
          break;
        }
      }
    }
    hrr[k] = (sim.stats.released - released) / frameSeconds / 1000;
    released = sim.stats.released;
    let sprinkled = null;
    if (spr) {
      const gas = readNodes(sim, spr.sensors).T;
      const Tk = Float64Array.from(gas, (t) => t + KELVIN);
      const u = Float64Array.from(spr.sensors, (c) => (c >= 0 ? cellSpeed(sim, c) : 0));
      sprinkled = sprinklerFrame(spr, { t0: end - frameSeconds, t1: end, T: Tk, u, hrr: hrr[k] });
      if (sensorGas) sprinkled.gas = { T: Tk, u };
    }
    let flooded = null;
    if (sys) {
      const read = readNodes(sim, sys.detectorCells);
      flooded = systemsFrame(sys, { t1: end, vis: chambers ? chambers.systems.step(read.soot, speedsAt(sys.detectorCells), frameSeconds) : read.vis });
    }
    itemSuppression(sim, spr, sys, end);
    // The materials study's reading of the state each frame (tools/studies): it reads and changes nothing.
    if (inspect) inspect(sim, { k, time: end, reading, hrr: hrr[k] });
    onFrame?.({
      k,
      time: end,
      T: frame.T,
      vis: frame.vis,
      co: frame.co,
      soot: frame.soot,
      co2: frame.co2,
      o2: frame.o2,
      detectors: atDetectors,
      sprinklers: sprinkled && { opened: sprinkled.opened, open: sprinkled.open, water: sprinkled.water, ...(sprinkled.gas ? { gas: sprinkled.gas } : {}) },
      ...(flooded ? { systems: flooded } : {}),
      hrr: hrr[k],
      maxT: sim.stats.maxT - KELVIN,
      embers: sim.stats.embersSpawned,
      spots: sim.stats.spotIgnitions,
      burnt: sim.stats.burnt,
      particles: particles ? particleSnapshot(sim, particles) : null,
      smoke: smoke ? smokeCloud(sim.grid, sim.rho, sim.Y, sim.kind) : null,
    });
  }
  const inGrid = cells.reduce((a, c) => a + (c >= 0 ? 1 : 0), 0);
  // A failed run keeps the frames before the failure only.
  const cut = (a, per) => (frames < K ? a.slice(0, frames * per) : a);
  const out = { n, K: frames, frameSeconds, horizon: frames * frameSeconds, hrr: cut(hrr, 1), stats: { ...sim.stats }, inGrid, detectorDistance: detectors.distance, sprinklers: spr ? sprinklerResult(spr) : null };
  out.health = health || { ok: true, maxSpeed: +speed.toFixed(2), substeps: mostSubsteps };
  // The app's set-up: which places it read nothing at (fireCoverage.js unreadPlaces).
  if (scene.sight) out.unread = unreadNodes(cells);
  // How much of the smoke it made the run still holds or let out (smokeBudget.js), when it made any.
  const made = smokeOf(sim);
  if (made) out.smoke = made;
  // Only when the run has systems, so a run without them keeps its result's shape.
  if (sys) out.systems = systemsResult(sys);
  // Likewise a design-fire first item.
  const item = itemResult(sim);
  if (item) out.designFire = item;
  // A prescribed burner's totals (J), only when the scene has one.
  if (sim.burner) out.burner = { released: sim.burner.released, convective: sim.burner.convective, radiant: sim.burner.radiant, cells: sim.burner.cells.length };
  // Mechanical smoke exhaust / supply fan summary, only when fans are active.
  if (sim.fans) {
    out.fans = {
      count: sim.fans.list.length,
      faces: sim.fans.faceCount,
      detectedAt: Number.isFinite(sim.detectedAt) ? sim.detectedAt : null,
      massOut: sim.stats.fanMassOut,
      volumeOut: sim.stats.fanVolumeOut,
      heatOut: sim.stats.fanHeatOut,
      sootOut: sim.stats.fanSootOut,
      blocked: sim.stats.fanBlocked,
      list: sim.fans.list.map((f) => ({ id: f.id, name: f.name, flow: f.flow, area: f.area, start: f.start, onAt: Number.isFinite(f.onAt) ? f.onAt : null, effectiveFlow: f.effectiveFlow, assumed: f.assumed })),
    };
  }
  return keep ? { ...out, T: cut(T, n), vis: cut(vis, n), co: cut(co, n), soot: cut(soot, n), co2: cut(co2, n), o2: cut(o2, n), detectorVis: cut(detectorVis, D) } : out;
}

/** The soot in the gas (kg) of a solver's fields: the CPU's own, or the GPU's read back. */
export function sootInGas({ kind, rho, Y }, V) {
  let mass = 0;
  for (let c = 0; c < kind.length; c += 1) if (kind[c] !== SOLID_KIND) mass += rho[c] * V * Y[c * NS + SPECIES.SOOT];
  return mass;
}

/** Where the smoke a CPU run made has gone (smokeBudget.js), from the tallies the solver keeps and its last state. */
export const smokeOf = (sim) =>
  smokeBudget({ made: sim.stats.sootReleased, gas: sootInGas(sim, sim.V), walls: sim.stats.sootDeposited, left: sim.stats.sootLeft + (sim.stats.fanSootOut || 0) });

/**
 * A failed run's health, for the result (proposal A): why (non-finite,
 * temperature, speed or energy), when (the end of the frame that failed, s),
 * the value that failed (K, m/s or J), the cell and its centre in the viewer
 * frame, and the frame's readings.
 */
export function failedHealth(grid, verdict, time, reading) {
  const c = verdict.cell;
  let position = null;
  if (c >= 0) {
    const i = c % grid.nx, j = Math.floor(c / grid.nx) % grid.ny, k = Math.floor(c / (grid.nx * grid.ny));
    position = toWorld(grid, grid.origin[0] + (i + 0.5) * grid.h, grid.origin[1] + (j + 0.5) * grid.h, grid.origin[2] + (k + 0.5) * grid.h);
  }
  const round = (x, d = 1) => (Number.isFinite(x) ? +x.toFixed(d) : null);
  return {
    ok: false,
    reason: verdict.reason,
    time,
    value: round(verdict.value),
    cell: c,
    position: position && position.map((x) => +x.toFixed(2)),
    readings: { maxT: round(reading.maxT), maxSpeed: round(reading.maxSpeed, 2), gasHeat: round(reading.gasHeat, 0), nonFinite: reading.nonFinite },
  };
}
