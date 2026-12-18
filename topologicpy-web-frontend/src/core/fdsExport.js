/**
 * A Flamescapes scene as an FDS input (FDS work list item 3, 2026-12-01).
 *
 * The FDS mesh is the scene's own grid, cell for cell, so FDS's results can be
 * read back onto the same cells (fdsImport, item 4). Axes: the scene's local
 * frame is the viewer's (x, y up, z), which is IFC's (X, Z, -Y); FDS takes
 * X = x, Y = -z, Z = y, a proper rotation that gives back IFC's own axes.
 *
 *   - solid cells, merged into as few OBST boxes as a greedy sweep finds;
 *   - the domain's sides open (VENT ... SURF_ID='OPEN'), the floor closed, as
 *     the solver's boundaries are;
 *   - the burner: a VENT on the slab or floor where its base rests on solid
 *     (or domain bottom), and a thin OBST burning on top where it floats over
 *     gas, its heat release the scene's prescribed table (HRRPUA at the peak,
 *     RAMP_Q of the rest);
 *   - the fuel: FDS's simple chemistry with the scene fuel's heat of
 *     combustion and yields (FUEL='PROPANE' carries them; its own formula only
 *     sets the stoichiometry);
 *   - output for replay: PLOT3D of temperature, soot density and the CO, CO2
 *     and O2 volume fractions every frame (the app's node readings; visibility
 *     follows from soot as the app's does), and DEVCs at the given points.
 *
 * Only the scene's up axis "y" is supported, the app's.
 */

/** The solver's default inert solid (flamescapes.js INERT[0]). */
const INERT_STONE = Object.freeze({ name: "stone", rho: 2700, c: 800, k: 2.5, eps: 0.9 });

/** Local (x, y up, z) to FDS (X, Y, Z), and back. */
export const toFds = ([x, y, z]) => [x, -z, y];
export const fromFds = ([X, Y, Z]) => [X, Z, -Y];

const at = (grid, i, j, k) => i + grid.nx * (j + grid.ny * k);

/**
 * Solid cells merged into boxes: a greedy sweep that grows each box along i,
 * then j, then k while every cell it adds is solid and not yet taken. Returns
 * [i0, i1, j0, j1, k0, k1] with exclusive ends.
 */
export function solidBoxes(grid, solid) {
  const { nx, ny, nz } = grid;
  const taken = new Uint8Array(nx * ny * nz);
  const free = (i, j, k) => solid[at(grid, i, j, k)] && !taken[at(grid, i, j, k)];
  const boxes = [];
  for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) {
    if (!free(i, j, k)) continue;
    let i1 = i + 1;
    while (i1 < nx && free(i1, j, k)) i1 += 1;
    let j1 = j + 1;
    const row = (jj, kk) => { for (let a = i; a < i1; a += 1) if (!free(a, jj, kk)) return false; return true; };
    while (j1 < ny && row(j1, k)) j1 += 1;
    let k1 = k + 1;
    const slab = (kk) => { for (let b = j; b < j1; b += 1) if (!row(b, kk)) return false; return true; };
    while (k1 < nz && slab(k1)) k1 += 1;
    for (let c = k; c < k1; c += 1) for (let b = j; b < j1; b += 1) for (let a = i; a < i1; a += 1) taken[at(grid, a, b, c)] = 1;
    boxes.push([i, i1, j, j1, k, k1]);
  }
  return boxes;
}

/** A box of cells [i0, i1, j0, j1, k0, k1] as FDS XB (x0, x1, y0, y1, z0, z1). */
export function boxXB(grid, [i0, i1, j0, j1, k0, k1]) {
  const [ox, oy, oz] = grid.origin, h = grid.h;
  return [ox + i0 * h, ox + i1 * h, -(oz + k1 * h), -(oz + k0 * h), oy + j0 * h, oy + j1 * h];
}

/** The FDS cell (I, J, K, 1-based) of a scene cell (i, j, k): J runs along -z. */
export const fdsCell = (grid, i, j, k) => [i + 1, grid.nz - k, j + 1];

const num = (x) => (Math.abs(x) < 5e-7 ? "0" : String(+x.toFixed(6)));
const xb = (v) => v.map(num).join(",");

/**
 * The FDS input for a scene.
 *   scene: { grid, solid, burner } as buildScene and itemBurner make them;
 *   options: chid, title, horizon (s), frameSeconds (PLOT3D and DEVC step),
 *   devices: [{ id, xyz: local [x, y, z], quantity }] (FDS quantities).
 */
export function fdsInput(scene, { chid = "flamescapes", title = "Flamescapes scene", horizon = 300, frameSeconds = 5, devices = [] } = {}) {
  const { grid, solid, burner } = scene;
  if (grid.upAxis && grid.upAxis !== "y") throw new Error(`fdsInput: up axis ${grid.upAxis} is not supported (only "y")`);
  const lines = [];
  const add = (s) => lines.push(s);
  add(`&HEAD CHID='${chid}', TITLE='${title.replace(/'/g, "")}' /`);
  add(`&MESH IJK=${grid.nx},${grid.nz},${grid.ny}, XB=${xb(boxXB(grid, [0, grid.nx, 0, grid.ny, 0, grid.nz]))} /`);
  add(`&TIME T_END=${num(horizon)} /`);
  add(`&DUMP DT_DEVC=${num(frameSeconds)}, DT_PL3D=${num(frameSeconds)}, PLOT3D_QUANTITY(1:5)='TEMPERATURE','DENSITY','VOLUME FRACTION','VOLUME FRACTION','VOLUME FRACTION', PLOT3D_SPEC_ID(2:5)='SOOT','CARBON MONOXIDE','CARBON DIOXIDE','OXYGEN' /`);
  if (burner) {
    const fuel = burner.fuel || {};
    const y = fuel.yields || {};
    add(`&REAC FUEL='PROPANE', HEAT_OF_COMBUSTION=${num((fuel.heatOfCombustion || 46.0e6) / 1000)}, SOOT_YIELD=${num(y.soot ?? 0.01)}, CO_YIELD=${num(y.co ?? 0.005)} /`);
    const peak = Math.max(...burner.hrr.map((r) => r[1]));
    const base = burner.layers?.[0] || [];
    const area = base.length * grid.h * grid.h;
    if (peak > 0 && area > 0) {
      add(`&SURF ID='BURNER', HRRPUA=${num(peak / 1000 / area)}, RAMP_Q='fire', COLOR='RED' /`);
      // One row per printed time: FDS needs T strictly increasing, and a
      // table whose last step lands on its growth time repeated a T.
      const rows = [];
      for (const [t, q] of burner.hrr) {
        const T = num(t);
        if (rows.length && rows[rows.length - 1][0] === T) rows[rows.length - 1][1] = q;
        else rows.push([T, q]);
      }
      for (const [T, q] of rows) add(`&RAMP ID='fire', T=${T}, F=${num(q / peak)} /`);
      const onSolid = new Uint8Array(grid.nx * grid.ny * grid.nz);
      const floating = new Uint8Array(grid.nx * grid.ny * grid.nz);
      for (const c of base) {
        const j = Math.floor(c / grid.nx) % grid.ny;
        // A burner base resting on the domain floor or a solid slab must be a VENT on that face;
        // FDS overwrites a zero-thickness OBST coplanar with a solid face as INERT (0 kW released).
        if (j === 0 || solid[c - grid.nx]) onSolid[c] = 1;
        else floating[c] = 1;
      }
      for (const box of solidBoxes(grid, onSolid)) {
        const v = boxXB(grid, box);
        add(`&VENT XB=${xb([v[0], v[1], v[2], v[3], v[4], v[4]])}, SURF_ID='BURNER' /`);
      }
      for (const box of solidBoxes(grid, floating)) {
        const v = boxXB(grid, box);
        add(`&OBST XB=${xb([v[0], v[1], v[2], v[3], v[4], v[4]])}, SURF_IDS='BURNER','INERT','INERT' /`);
      }
    }
  }
  // The solid's material, as the solver's walls conduct it (one cell thick,
  // its far face exposed): without SURF_ID FDS takes INERT walls held at
  // ambient, which cool the gas far more. scene.wall overrides the default
  // stone ({name, rho, c J/(kg K), k, eps}).
  const wall = scene.wall || INERT_STONE;
  add(`&MATL ID='${wall.name || "WALL"}', DENSITY=${num(wall.rho)}, SPECIFIC_HEAT=${num(wall.c / 1000)}, CONDUCTIVITY=${num(wall.k)}, EMISSIVITY=${num(wall.eps ?? 0.9)} /`);
  add(`&SURF ID='WALL', MATL_ID='${wall.name || "WALL"}', THICKNESS=${num(grid.h)}, BACKING='EXPOSED' /`);
  for (const box of solidBoxes(grid, solid)) add(`&OBST XB=${xb(boxXB(grid, box))}, SURF_ID='WALL' /`);
  for (const side of ["XMIN", "XMAX", "YMIN", "YMAX", "ZMAX"]) add(`&VENT MB='${side}', SURF_ID='OPEN' /`);
  for (const d of devices) add(`&DEVC ID='${d.id}', XYZ=${xb(toFds(d.xyz))}, QUANTITY='${d.quantity || "TEMPERATURE"}' /`);
  add("&TAIL /");
  return lines.join("\n") + "\n";
}
