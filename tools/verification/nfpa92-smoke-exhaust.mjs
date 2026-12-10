#!/usr/bin/env node
/**
 * TASK-037 Step 3: Frozen verification suite comparing Flamescapes mechanical
 * smoke-exhaust fans against NFPA 92 (2021) Chapter 5 SI equations, with
 * secondary comparison (non-gating) against CIBSE Guide E (4th ed., 2019) and
 * BRE BR 368 (Morgan et al. 1999).
 *
 * Usage (run through agent-tools/runlong.sh on a quiet machine):
 *   node tools/verification/nfpa92-smoke-exhaust.mjs --dry-run
 *   node tools/verification/nfpa92-smoke-exhaust.mjs --pilot [--json out.json]
 *   node tools/verification/nfpa92-smoke-exhaust.mjs [--walls adiabatic|gypsum|both] [--cells 0.34|0.27|both] [--cases A1,B2,...] [--json out.json]
 *
 * Governance rules (frozen Wed 2026-12-09):
 *   - Run pilot (B2, 1000 kW, 12 m3/s, 0.34 m, adiabatic) first to measure wall
 *     time and report the extrapolated 40-run estimate before launching the rest.
 *   - Bands are judged ONLY on the adiabatic set (K_s = 1.0 targets). The gypsum
 *     set is reported side by side against its measured K_s as comparison only.
 *   - CIBSE Guide E (2019) and BRE BR 368 (1999) targets are reported side by
 *     side as comparison only, not pass/fail.
 *   - Only if every frozen band passes on the adiabatic set may the outcome be
 *     called "verified against NFPA 92" (never "calibrated" or "validated").
 */
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  DEFAULTS,
  INERT,
  NS,
  SOLID,
  SPECIES,
  createSolver,
  healthReadings,
  healthVerdict,
  maxFanSpeed,
  step,
  substepsFor,
} from "../../topologicpy-web-frontend/src/core/flamescapes.js";
import { fuelsFor } from "../../topologicpy-web-frontend/src/core/fireClasses.js";
import { MATERIALS } from "../../topologicpy-web-frontend/src/core/voxelize.js";
import { WALL_MATERIALS } from "../../topologicpy-web-frontend/src/core/wallMaterials.js";

// ------------------------------------------------------------ frozen matrix

export const BOX = Object.freeze({
  width: 12.0, // x (m)
  depth: 12.0, // z (m)
  height: 10.0, // y (m)
  burnerSize: 1.0, // 1.0 m x 1.0 m square floor burner (D_eq = sqrt(4/pi) = 1.128 m)
  radiantFraction: 0.30, // chi_c = 1 - 0.30 = 0.70 (NFPA 92 Sec. 5.5.1.1 default)
  rampSeconds: 10,
  horizon: 300,
  steadyFrom: 200,
  steadyStep: 5,
  makeupWidth: 10.0, // 4 symmetric openings, 10 m wide x 1.0 m high -> 40 m^2 total
  makeupHeight: 1.0,
  singleVentSize: 2.0, // 2.0 m x 2.0 m centered ceiling vent -> 4.0 m^2, gamma = 1.0
  splitVentSize: 1.0, // four 1.0 m x 1.0 m ceiling vents -> 4.0 m^2 total, 5.0 m apart
  splitCenters: Object.freeze([
    [3.5, 3.5],
    [3.5, 8.5],
    [8.5, 3.5],
    [8.5, 8.5],
  ]),
  ambientK: DEFAULTS.ambient, // 293.15 K (20 C)
  rho0: 1.204, // kg/m^3 at 20 C
  cp: 1.005, // kJ/(kg K)
  g: 9.81, // m/s^2
});

export const CASES = Object.freeze([
  Object.freeze({ id: "A1", qKw: 500, vM3s: 8, inlets: 1, role: "steady" }),
  Object.freeze({ id: "A2", qKw: 500, vM3s: 12, inlets: 1, role: "steady" }),
  Object.freeze({ id: "A3", qKw: 500, vM3s: 18, inlets: 1, role: "plughole_strong" }),
  Object.freeze({ id: "B1", qKw: 1000, vM3s: 8, inlets: 1, role: "steady" }),
  Object.freeze({ id: "B2", qKw: 1000, vM3s: 12, inlets: 1, role: "steady" }),
  Object.freeze({ id: "B3", qKw: 1000, vM3s: 18, inlets: 1, role: "plughole_single" }),
  Object.freeze({ id: "C1", qKw: 2000, vM3s: 8, inlets: 1, role: "below_flame" }),
  Object.freeze({ id: "C2", qKw: 2000, vM3s: 12, inlets: 1, role: "steady" }),
  Object.freeze({ id: "C3", qKw: 2000, vM3s: 18, inlets: 1, role: "steady" }),
  Object.freeze({ id: "B3-split", qKw: 1000, vM3s: 18, inlets: 4, role: "plughole_split" }),
]);

// ------------------------------------------------ engineering equation targets

/**
 * NFPA 92 (2021) Chapter 5 SI equations:
 *   Eq. 5.5.1.1d: z_l = 0.166 Q_c^(2/5)
 *   Eq. 5.5.1.1e: m = 0.071 Q_c^(1/3) z^(5/3) + 0.0018 Q_c (z >= z_l)
 *   Eq. 5.5.1.1f: m = 0.032 Q_c^(3/5) z                    (z < z_l)
 *   Sec. 5.5.5:   T_s = T_o + (K_s Q_c) / (m c_p); V = m / rho_s
 *   Eq. 5.6.3b:   V_max = 4.16 gamma d^(5/2) ((T_s - T_o) / T_o)^(1/2)
 */
export function nfpa92Targets(qKw, vM3s, { inlets = 1, ksSizing = 1.0, chiC = 0.70, H = BOX.height } = {}) {
  const { ambientK: To, rho0, cp } = BOX;
  const Qc = chiC * qKw;
  const m = rho0 * vM3s - (ksSizing * Qc) / (cp * To);
  if (!(m > 0)) return null;
  const Ts = To + (ksSizing * Qc) / (m * cp);
  const TsPlug = To + (0.5 * Qc) / (m * cp); // NFPA 92 Sec. 5.5.5.2 (K_s = 0.5)
  const zl = 0.166 * Math.pow(Qc, 0.4);
  const mAtZl = 0.032 * Math.pow(Qc, 0.6) * zl;
  let z;
  if (m >= mAtZl) {
    const rem = m - 0.0018 * Qc;
    z = rem > 0 ? Math.pow(rem / (0.071 * Math.pow(Qc, 1 / 3)), 3 / 5) : 0;
  } else {
    z = m / (0.032 * Math.pow(Qc, 0.6));
  }
  const d = Math.max(0, H - z);
  const gamma = 1.0; // Sec. 5.6.4: centered >= 2 diameters from nearest wall
  const vMaxSingleKs05 = d > 0 ? 4.16 * gamma * Math.pow(d, 2.5) * Math.sqrt(Math.max(0, (TsPlug - To) / To)) : 0;
  const vMaxSingleKs1 = d > 0 ? 4.16 * gamma * Math.pow(d, 2.5) * Math.sqrt(Math.max(0, (Ts - To) / To)) : 0;
  const vPerInlet = vM3s / inlets;
  return {
    Qc,
    mKgS: m,
    zl,
    z,
    d,
    TsC: Ts - 273.15,
    TsPlugC: TsPlug - 273.15,
    vMaxSingleKs05,
    vMaxSingleKs1,
    vPerInlet,
    ratioKs05: vMaxSingleKs05 > 0 ? vPerInlet / vMaxSingleKs05 : Infinity,
    sMinM: 0.9 * Math.sqrt(vPerInlet), // NFPA 92 Eq. 5.6.2b / CIBSE Guide E (2019) Eq. (10.2) p. 10-3
  };
}

/**
 * Secondary comparison (non-gating):
 *   - CIBSE Guide E (4th ed., June 2019): Sec. 6.7.3.1 Eq. (6.12) p. 6-8 (far-field
 *     axisymmetric plume with Zukoski/Heskestad virtual origin z_0 = -1.02 D_s + 0.083 Q_p^(2/5)),
 *     Sec. 6.7.3.2 Eq. (6.15) p. 6-8 (near-field Thomas perimeter plume),
 *     Sec. 10.2.2.5 Eqs. (10.1) to (10.3) p. 10-3 (plugholing & volumetric flow).
 *   - BRE BR 368 (Morgan et al. 1999): Sec. 5.1 Eqs. (5.4), (5.5), (5.6a), (5.6b) p. 25,
 *     and Sec. 5.10 Eq. (5.13) p. 34 (M_CRIT away from wall).
 */
export function ukSecondaryTargets(qKw, vM3s, { inlets = 1, ks = 1.0, chiC = 0.70, H = BOX.height } = {}) {
  const { ambientK: To, rho0, cp, g, burnerSize, singleVentSize, splitVentSize } = BOX;
  const Qf = chiC * qKw;
  const Df = Math.sqrt((4 * burnerSize * burnerSize) / Math.PI); // equivalent fire diameter (m)
  const perimeter = 4 * burnerSize;
  const m = rho0 * vM3s - (ks * Qf) / (cp * To);
  if (!(m > 0)) return null;
  const Tl = To + (ks * Qf) / (m * cp);
  const thetaL = Math.max(0, Tl - To);
  // Virtual origin: BR 368 Eq. (5.5) / (5.6b) p. 25 (CIBSE Guide E Eq. 6.13 p. 6-8 prints Q*^(5/3) erratum).
  const y0 = -1.02 * Df + 0.083 * Math.pow(Qf, 0.4);
  // Far-field Zukoski: CIBSE Guide E Eq. (6.12) p. 6-8 & BR 368 Eq. (5.4) p. 25
  const zZukoski = y0 + Math.pow(m / (0.071 * Math.pow(Qf, 1 / 3)), 3 / 5);
  // Heskestad form: BR 368 Eq. (5.6a) p. 25 -> M = 0.071 Qf^0.33 (y-y0)^1.67 + 0.071*0.026 Qf
  const remH = m - 0.071 * 0.026 * Qf;
  const zHeskestadBr368 = remH > 0 ? y0 + Math.pow(remH / (0.071 * Math.pow(Qf, 0.33)), 1 / 1.67) : 0;
  // Near-field Thomas: CIBSE Guide E Eq. (6.15) p. 6-8 -> m = 0.19 p z^(3/2)
  const zNearThomas = Math.pow(m / (0.19 * perimeter), 2 / 3);
  const d = Math.max(0, H - zHeskestadBr368);
  const ventSide = inlets === 4 ? splitVentSize : singleVentSize;
  const Wv = Math.sqrt((4 * ventSide * ventSide) / Math.PI); // equivalent circular vent diameter (m)
  // BR 368 Sec. 5.10 Eq. (5.13) p. 34 (away from wall)
  const mCritBr368 = d > 0 ? (2.05 * rho0 * Math.sqrt(g * To * thetaL) * d * d * Math.sqrt(Wv)) / Tl : 0;
  const mPerInlet = m / inlets;
  return {
    y0,
    zZukoski,
    zHeskestadBr368,
    zNearThomas,
    mCritBr368KgS: mCritBr368,
    mPerInletKgS: mPerInlet,
    ratioBr368: mCritBr368 > 0 ? mPerInlet / mCritBr368 : Infinity,
  };
}

// ------------------------------------------------------- atrium scene builder

function buildAtriumScene(caseSpec, h, wallMode) {
  const inX = Math.round(BOX.width / h);
  const inY = Math.round(BOX.height / h);
  const inZ = Math.round(BOX.depth / h);
  // 1-cell solid walls/floor/ceiling around the interior + 1-cell open ambient apron on sides
  const pad = 1;
  const nx = inX + 2 + 2 * pad;
  const ny = inY + 2; // j = 0 solid floor, j = 1..inY interior, j = inY+1 solid ceiling
  const nz = inZ + 2 + 2 * pad;
  const N = nx * ny * nz;
  const solid = new Uint8Array(N);
  const fraction = new Float32Array(N * MATERIALS);
  const at = (i, j, k) => i + nx * (j + ny * k);

  const iLo = pad, iHi = pad + inX + 1;
  const kLo = pad, kHi = pad + inZ + 1;
  const jFloor = 0, jCeil = inY + 1;

  const makeupLow = Math.round(1.0 / h); // 1 m from each corner -> 10 m centered opening
  const makeupRows = Math.max(1, Math.round(BOX.makeupHeight / h));

  for (let k = kLo; k <= kHi; k += 1) {
    for (let j = jFloor; j <= jCeil; j += 1) {
      for (let i = iLo; i <= iHi; i += 1) {
        const isWall = i === iLo || i === iHi || j === jFloor || j === jCeil || k === kLo || k === kHi;
        if (!isWall) continue;
        // Cut four symmetric low-level make-up air openings on the four vertical walls
        const inMakeY = j >= 1 && j <= makeupRows;
        const onXWall = (i === iLo || i === iHi) && k >= kLo + 1 + makeupLow && k <= kHi - 1 - makeupLow;
        const onZWall = (k === kLo || k === kHi) && i >= iLo + 1 + makeupLow && i <= iHi - 1 - makeupLow;
        if (inMakeY && (onXWall || onZWall)) continue;
        const c = at(i, j, k);
        solid[c] = 1;
        fraction[c * MATERIALS] = 1;
      }
    }
  }

  const grid = {
    nx,
    ny,
    nz,
    h,
    cells: N,
    origin: [-(pad + 1) * h, -h, -(pad + 1) * h],
    axes: [0, 1, 2],
  };

  // Axisymmetric floor burner centered at (6, 0, 6) in interior coordinates
  const cx = BOX.width / 2, cz = BOX.depth / 2;
  const halfB = BOX.burnerSize / 2;
  const burnerCells = [];
  for (let k = kLo + 1; k <= kHi - 1; k += 1) {
    const zCoord = (k - (kLo + 1) + 0.5) * h;
    if (Math.abs(zCoord - cz) > halfB) continue;
    for (let i = iLo + 1; i <= iHi - 1; i += 1) {
      const xCoord = (i - (iLo + 1) + 0.5) * h;
      if (Math.abs(xCoord - cx) > halfB) continue;
      burnerCells.push(at(i, 1, k));
    }
  }
  const { contentsFuel, ignitionFuel } = fuelsFor("A");
  const qW = caseSpec.qKw * 1000;
  const burner = {
    cells: burnerCells,
    hrr: [
      [0, 0],
      [BOX.rampSeconds, qW],
      [BOX.horizon + 10, qW],
    ],
    radiantFraction: BOX.radiantFraction,
    rays: 16,
    fuel: contentsFuel,
  };

  // Ceiling exhaust vent(s) on top interior gas row (j = inY) into solid ceiling (j = inY + 1)
  const makeVentFaces = (vx, vz, size) => {
    const half = size / 2;
    const faces = [];
    for (let k = kLo + 1; k <= kHi - 1; k += 1) {
      const zCoord = (k - (kLo + 1) + 0.5) * h;
      if (Math.abs(zCoord - vz) > half) continue;
      for (let i = iLo + 1; i <= iHi - 1; i += 1) {
        const xCoord = (i - (iLo + 1) + 0.5) * h;
        if (Math.abs(xCoord - vx) > half) continue;
        faces.push({ cell: at(i, inY, k), axis: 1, sign: 1 });
      }
    }
    return faces;
  };

  const fans =
    caseSpec.inlets === 4
      ? BOX.splitCenters.map(([vx, vz], idx) => ({
          id: `EF-${idx + 1}`,
          faces: makeVentFaces(vx, vz, BOX.splitVentSize),
          flow: caseSpec.vM3s / 4,
          start: 0,
        }))
      : [
          {
            id: "EF-1",
            faces: makeVentFaces(cx, cz, BOX.singleVentSize),
            flow: caseSpec.vM3s,
            start: 0,
          },
        ];

  const scene = {
    grid,
    fraction,
    solid,
    contents: { cells: [], masses: new Float32Array(0) },
    ignition: null,
    pilot: null,
    fuels: { contentsFuel, ignitionFuel },
    burner,
    fans,
  };

  const gypsum = WALL_MATERIALS.gypsum;
  const gypsumInert = [
    {
      ...INERT[0],
      name: "gypsum 16 mm",
      rho: gypsum.rho,
      c: gypsum.c,
      k: gypsum.k,
      eps: gypsum.eps,
      layers: [{ thickness: 0.016, rho: gypsum.rho, c: gypsum.c, k: gypsum.k }],
    },
    ...INERT.slice(1),
  ];
  const adiabaticInert = [{ ...INERT[0], name: "adiabatic", eps: 0 }, ...INERT.slice(1)];

  const solverOptions =
    wallMode === "adiabatic"
      ? {
          contentsFuel,
          ignitionFuel,
          dt: DEFAULTS.dt,
          seed: 1,
          flameRadiantOnce: 1,
          wallConvection: 0,
          wallConvectionFds: 0,
          wallLayers: 0,
          inert: adiabaticInert,
        }
      : {
          contentsFuel,
          ignitionFuel,
          dt: DEFAULTS.dt,
          seed: 1,
          flameRadiantOnce: 1,
          wallConvectionFds: 1,
          wallLayers: 1,
          inert: gypsumInert,
        };

  // Four quadrant corner vertical columns (away from center plume) for HGL integral
  const cornerCoords = [
    [2.5, 2.5],
    [2.5, 9.5],
    [9.5, 2.5],
    [9.5, 9.5],
  ];
  const columns = cornerCoords.map(([x, z]) => {
    const i = iLo + 1 + Math.min(inX - 1, Math.max(0, Math.floor(x / h)));
    const k = kLo + 1 + Math.min(inZ - 1, Math.max(0, Math.floor(z / h)));
    const cells = [];
    for (let j = 1; j <= inY; j += 1) cells.push(at(i, j, k));
    return cells;
  });

  return { scene, solverOptions, columns, inY, h };
}

/**
 * Standard NIST / Janssens two-zone integral interface height z_int (m) from a
 * vertical temperature profile T(y) (K) at cell centers y = (j + 0.5) h.
 */
export function janssensInterfaceHeight(profileK, h) {
  const n = profileK.length;
  const H = n * h;
  const Tmin = Math.min(...profileK);
  const Tmax = Math.max(...profileK);
  if (Tmax - Tmin < 2.0) return H;
  let I1 = 0, I2 = 0;
  for (let j = 0; j < n; j += 1) {
    I1 += profileK[j] * h;
    I2 += (1 / profileK[j]) * h;
  }
  const Tl = Tmin;
  const den = I1 + I2 * Tl * Tl - 2 * Tl * H;
  if (!(Math.abs(den) > 1e-12)) return H;
  // Janssens and Tran (1992) two-zone integral interface height
  let z = (Tl * (I1 * I2 - H * H)) / den;
  if (!Number.isFinite(z)) z = H / 2;
  return Math.max(0, Math.min(H, z));
}

function runCase(caseSpec, h, wallMode) {
  const tStart = performance.now();
  const { scene, solverOptions, columns, inY } = buildAtriumScene(caseSpec, h, wallMode);
  const sim = createSolver(scene, solverOptions);
  const dt = sim.P.dt;

  const profSum = new Float64Array(inY);
  const sootProfSum = new Float64Array(inY);
  let samples = 0;
  let exTempSum = 0, exSootSum = 0;
  let fanHeatAt200 = 0, releasedAt200 = 0, convectiveAt200 = 0;
  let speed = maxFanSpeed(sim);
  let health = { ok: true };

  for (let tEnd = BOX.steadyStep; tEnd <= BOX.horizon + 1e-6; tEnd += BOX.steadyStep) {
    const substeps = substepsFor(sim.P, sim.grid.h, Math.max(speed, maxFanSpeed(sim)), dt);
    while (sim.time < tEnd - 1e-9) {
      step(sim, Math.min(dt / substeps, tEnd - sim.time));
    }
    const reading = healthReadings(sim, sim.grid, sim.P, sim.V);
    speed = reading.maxSpeed;
    const verdict = healthVerdict(reading, sim.stats.released + sim.stats.pilotHeat, sim.stats.fanHeatOut);
    if (!verdict.ok) {
      health = { ok: false, reason: verdict.reason, time: tEnd, value: verdict.value };
      break;
    }
    if (Math.abs(tEnd - BOX.steadyFrom) < 1e-6) {
      fanHeatAt200 = sim.stats.fanHeatOut;
      releasedAt200 = sim.stats.released;
      convectiveAt200 = sim.burner?.convective ?? (1 - BOX.radiantFraction) * sim.stats.released;
    }
    if (tEnd >= BOX.steadyFrom - 1e-6) {
      samples += 1;
      for (let j = 0; j < inY; j += 1) {
        let tj = 0, sj = 0;
        for (const col of columns) {
          const c = col[j];
          tj += sim.T[c];
          sj += sim.Y[c * NS + SPECIES.SOOT];
        }
        profSum[j] += tj / columns.length;
        sootProfSum[j] += sj / columns.length;
      }
      // Mean exhaust cell T and soot across all fan faces
      let exT = 0, exS = 0, exN = 0;
      for (const fan of sim.fans.list) {
        for (let q = 0; q < fan.cells.length; q += 1) {
          const c = fan.cells[q];
          exT += sim.T[c];
          exS += sim.Y[c * NS + SPECIES.SOOT];
          exN += 1;
        }
      }
      exTempSum += exT / Math.max(1, exN);
      exSootSum += exS / Math.max(1, exN);
    }
  }

  const wallSeconds = +((performance.now() - tStart) / 1000).toFixed(2);
  const profileK = Array.from(profSum, (v) => v / Math.max(1, samples));
  const sootProf = Array.from(sootProfSum, (v) => v / Math.max(1, samples));
  const zInt = janssensInterfaceHeight(profileK, h);
  const jCut = Math.min(inY - 1, Math.max(0, Math.floor(zInt / h)));
  let upperT = 0, upperS = 0, upperN = 0;
  for (let j = jCut; j < inY; j += 1) {
    upperT += profileK[j];
    upperS += sootProf[j];
    upperN += 1;
  }
  const layerTK = upperN ? upperT / upperN : BOX.ambientK;
  const layerSoot = upperN ? upperS / upperN : 0;
  const exhaustTK = exTempSum / Math.max(1, samples);
  const exhaustSoot = exSootSum / Math.max(1, samples);
  const peakTK = Math.max(...profileK);

  const dConv = (sim.burner?.convective ?? (1 - BOX.radiantFraction) * sim.stats.released) - convectiveAt200;
  const dFanHeat = sim.stats.fanHeatOut - fanHeatAt200;
  const measuredKs = dConv > 0 ? dFanHeat / dConv : null;
  const dRel = sim.stats.released - releasedAt200;
  const finalReading = healthReadings(sim, sim.grid, sim.P, sim.V);
  const heatLedgerResidual =
    sim.stats.released > 0
      ? Math.abs(finalReading.gasHeat + sim.stats.fanHeatOut + sim.stats.shellHeat + sim.stats.radiated - sim.stats.released) / sim.stats.released
      : 0;
  let wallHeat = 0;
  const wallA = sim.grid.h * sim.grid.h;
  const W = sim.wall;
  if (W) {
    for (let w = 0; w < W.cells.length; w += 1) {
      const s = W.meta[w] >> 2;
      const oT = w * W.n;
      const oC = s * W.n;
      for (let q = 0; q < W.n; q += 1) wallHeat += W.C[oC + q] * wallA * (W.T[oT + q] - sim.P.ambient);
    }
  }
  for (let c = 0; c < sim.N; c += 1) {
    if (sim.kind[c] === SOLID && (!W || W.index[c] < 0)) wallHeat += sim.inertC[c] * (sim.Ts[c] - sim.P.ambient);
  }
  const heatLedgerResidualCorrected =
    sim.stats.released > 0
      ? Math.abs(
          finalReading.gasHeat +
            wallHeat +
            sim.stats.fanHeatOut +
            sim.stats.shellHeat +
            (sim.stats.radiatedOut ?? 0) +
            (sim.stats.burnerRadiatedOut ?? 0) -
            (sim.stats.released + sim.stats.pilotHeat),
        ) / sim.stats.released
      : 0;

  return {
    id: caseSpec.id,
    role: caseSpec.role,
    qKw: caseSpec.qKw,
    vM3s: caseSpec.vM3s,
    inlets: caseSpec.inlets,
    h,
    cells: scene.grid.cells,
    wallMode,
    wallSeconds,
    health,
    zInt: +zInt.toFixed(3),
    layerTC: +(layerTK - 273.15).toFixed(2),
    peakTC: +(peakTK - 273.15).toFixed(2),
    exhaustTC: +(exhaustTK - 273.15).toFixed(2),
    exhaustTempRatio: layerTK > BOX.ambientK + 0.5 ? +((exhaustTK - BOX.ambientK) / (layerTK - BOX.ambientK)).toFixed(3) : null,
    exhaustPeakRatio: peakTK > BOX.ambientK + 0.5 ? +((exhaustTK - BOX.ambientK) / (peakTK - BOX.ambientK)).toFixed(3) : null,
    exhaustSootRatio: layerSoot > 1e-9 ? +(exhaustSoot / layerSoot).toFixed(3) : null,
    measuredKs: measuredKs !== null ? +measuredKs.toFixed(3) : null,
    fanMassOutKg: +sim.stats.fanMassOut.toFixed(2),
    fanVolumeOutM3: +sim.stats.fanVolumeOut.toFixed(2),
    fanHeatOutMJ: +(sim.stats.fanHeatOut / 1e6).toFixed(3),
    fanBlocked: sim.stats.fanBlocked,
    steadyReleasedMJ: +(dRel / 1e6).toFixed(3),
    heatLedgerResidual: +heatLedgerResidual.toFixed(4),
    heatLedgerResidualCorrected: +heatLedgerResidualCorrected.toFixed(4),
    nfpa92: nfpa92Targets(caseSpec.qKw, caseSpec.vM3s, { inlets: caseSpec.inlets, ksSizing: 1.0 }),
    nfpa92MeasuredKs: measuredKs && measuredKs > 0.1 ? nfpa92Targets(caseSpec.qKw, caseSpec.vM3s, { inlets: caseSpec.inlets, ksSizing: Math.min(1.0, measuredKs) }) : null,
    ukSecondary: ukSecondaryTargets(caseSpec.qKw, caseSpec.vM3s, { inlets: caseSpec.inlets, ks: wallMode === "adiabatic" ? 1.0 : Math.min(1.0, measuredKs || 0.7) }),
  };
}

// ----------------------------------------------------------------------- CLI

const args = process.argv.slice(2);
const hasFlag = (name) => args.includes(name);
const flagVal = (name, fallback = null) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : fallback;
};

const dryRun = hasFlag("--dry-run");
const pilot = hasFlag("--pilot");
const wallsArg = pilot ? "adiabatic" : flagVal("--walls", "both");
const cellsArg = pilot ? "0.34" : flagVal("--cells", "both");
const casesArg = pilot ? "B2" : flagVal("--cases", null);
const jsonOut = flagVal("--json", null);

const wallModes = wallsArg === "both" ? ["adiabatic", "gypsum"] : [wallsArg];
const cellSizes = cellsArg === "both" ? [0.34, 0.27] : cellsArg.split(",").map(Number);
const selectedCases = casesArg ? CASES.filter((c) => casesArg.split(",").includes(c.id)) : CASES;

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const solverFile = "topologicpy-web-frontend/src/core/flamescapes.js";
const solverSha256 = createHash("sha256").update(await readFile(path.join(root, solverFile))).digest("hex");

if (dryRun) {
  console.log(`TASK-037 Step 3 dry-run: ${selectedCases.length} cases x ${wallModes.length} wall modes x ${cellSizes.length} grids = ${selectedCases.length * wallModes.length * cellSizes.length} planned runs`);
  console.log("| Case | Q (kW) | V (m3/s) | Inlets | NFPA 92 z (m) | NFPA 92 V/Vmax(Ks=0.5) | BR 368 Heskestad z (m) | BR 368 m/Mcrit | CIBSE Zukoski z (m) |");
  console.log("| --- | --- | --- | --- | --- | --- | --- | --- | --- |");
  for (const c of selectedCases) {
    const n = nfpa92Targets(c.qKw, c.vM3s, { inlets: c.inlets });
    const u = ukSecondaryTargets(c.qKw, c.vM3s, { inlets: c.inlets });
    console.log(
      `| ${c.id} | ${c.qKw} | ${c.vM3s} | ${c.inlets} | ${n.z.toFixed(2)} | ${n.ratioKs05.toFixed(2)} | ${u.zHeskestadBr368.toFixed(2)} | ${u.ratioBr368.toFixed(2)} | ${u.zZukoski.toFixed(2)} |`,
    );
  }
  for (const h of cellSizes) {
    const sample = buildAtriumScene(selectedCases[0], h, "adiabatic");
    console.log(`Grid h=${h} m: ${sample.scene.grid.nx}x${sample.scene.grid.ny}x${sample.scene.grid.nz} = ${sample.scene.grid.cells} cells, burner=${sample.scene.burner.cells.length} cells, singleVent=${sample.scene.fans[0].faces.length} faces`);
  }
  process.exit(0);
}

const results = [];
for (const wallMode of wallModes) {
  for (const h of cellSizes) {
    for (const c of selectedCases) {
      const r = runCase(c, h, wallMode);
      results.push(r);
      console.log(
        `${wallMode} h=${h} ${r.id}: z=${r.zInt} m (NFPA92 ${r.nfpa92.z.toFixed(2)} m) ` +
          `T_layer=${r.layerTC} C T_ex=${r.exhaustTC} C Ks=${r.measuredKs} health=${r.health.ok ? "ok" : r.health.reason} (${r.wallSeconds} s)`,
      );
    }
  }
}

let pilotEstimate = null;
if (pilot && results.length === 1) {
  const t034 = results[0].wallSeconds;
  // 0.27 m grid scales ~ (0.34/0.27)^3 cells * (0.34/0.27) CFL steps = (0.34/0.27)^4 ~= 2.51x
  const scale027 = Math.pow(0.34 / 0.27, 4);
  const est40s = Math.round(20 * t034 + 20 * t034 * scale027);
  pilotEstimate = {
    pilotWallSeconds: t034,
    scale027Factor: +scale027.toFixed(2),
    estimated40RunsSeconds: est40s,
    estimated40RunsMinutes: +(est40s / 60).toFixed(1),
  };
  console.log(`PILOT ESTIMATE: B2(0.34m adiabatic)=${t034} s -> 40 runs est ~${est40s} s (${pilotEstimate.estimated40RunsMinutes} min)`);
}

if (jsonOut) {
  const payload = {
    suite: "TASK-037 Step 3 NFPA 92 (2021) smoke exhaust verification",
    generated: new Date().toISOString(),
    node: process.version,
    solver: { file: solverFile, sha256: solverSha256 },
    pilot,
    pilotEstimate,
    box: BOX,
    results,
  };
  await writeFile(path.resolve(jsonOut), `${JSON.stringify(payload, null, 2)}\n`);
  console.log(`wrote ${path.resolve(jsonOut)}`);
}
