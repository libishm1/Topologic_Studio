/**
 * Three stages of the CPU solver (flamescapes.js) that give the same numbers,
 * bit for bit, with less repeated work: the velocity's back-trace, the
 * conserved transport and the pressure projection. They do the solver's own
 * arithmetic in its own order; what they leave out is work done again and
 * again for the same answer. The transport and the projection cover the
 * default options; flamescapes.js keeps its general code for the others
 * (conserveMass, twoStepCO, fluxLimiter, porousRate, densityProjection, fans).
 */
import { NS, POROUS, SOLID, SPECIES, Y_O2_AIR, gasDensity, topology, workArray, zonePressure } from "./flamescapes.js";

/** Trilinear sample of a face field (flamescapes.js sampleFace), its two repeated factors worked out once. */
function sampleFace(F, dx, dy, dz, x, y, z) {
  x = Math.min(Math.max(x, 0), dx - 1.001);
  y = Math.min(Math.max(y, 0), dy - 1.001);
  z = Math.min(Math.max(z, 0), dz - 1.001);
  const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z);
  const fx = x - i, fy = y - j, fz = z - k;
  const gx = 1 - fx, gy = 1 - fy;
  const b = i + dx * (j + dy * k), sk = dx * dy;
  const c00 = F[b] * gx + F[b + 1] * fx;
  const c10 = F[b + dx] * gx + F[b + dx + 1] * fx;
  const c01 = F[b + sk] * gx + F[b + sk + 1] * fx;
  const c11 = F[b + sk + dx] * gx + F[b + sk + dx + 1] * fx;
  return (c00 * gy + c10 * fy) * (1 - fz) + (c01 * gy + c11 * fy) * fz;
}

/**
 * Every face's velocity carried back along the step's starting flow (advect):
 * a midpoint back-trace in cell units from (u, v, w), the copies of the
 * velocity at the step's start, into sim.u, sim.v and sim.w.
 *
 * A back-trace starts at a face centre, where sampleFace's trilinear weights
 * are 0, 1/2 or 1. Away from the domain's sides (where it clamps) the start's
 * velocity is read here with sampleFace's own products and sums, less the
 * terms it weights 0: the same numbers (but for the sign of an exact zero).
 * At the midpoint the three components are sampled at the same three
 * coordinates, whole or less a half cell, so each is clamped, floored and
 * weighted once for all three.
 */
export function traceVelocity(sim, dt, u, v, w) {
  const { nx, ny, nz, h } = sim.grid;
  const s = dt / h, hs = 0.5 * s;
  const U = sim.u, V = sim.v, W = sim.w;
  const u1 = nx + 1, uk = u1 * ny, vk = nx * (ny + 1), wk = nx * ny;
  const su = (x, y, z) => sampleFace(u, nx + 1, ny, nz, x, y - 0.5, z - 0.5);
  const sv = (x, y, z) => sampleFace(v, nx, ny + 1, nz, x - 0.5, y, z - 0.5);
  const sw = (x, y, z) => sampleFace(w, nx, ny, nz + 1, x - 0.5, y - 0.5, z);
  // The clamps of a coordinate as it is (its own component's faces) and less a half (the other two's).
  const X = nx + 1 - 1.001, Xh = nx - 1.001, Y = ny + 1 - 1.001, Yh = ny - 1.001, Z = nz + 1 - 1.001, Zh = nz - 1.001;
  let a = 0, b = 0, c = 0;  // the velocity at (x, y, z), left here so that nothing is allocated
  const midpoint = (x, y, z) => {
    const xh = Math.min(Math.max(x - 0.5, 0), Xh), yh = Math.min(Math.max(y - 0.5, 0), Yh), zh = Math.min(Math.max(z - 0.5, 0), Zh);
    x = Math.min(Math.max(x, 0), X);
    y = Math.min(Math.max(y, 0), Y);
    z = Math.min(Math.max(z, 0), Z);
    const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z), ih = Math.floor(xh), jh = Math.floor(yh), kh = Math.floor(zh);
    const fx = x - i, fy = y - j, fz = z - k, hx = xh - ih, hy = yh - jh, hz = zh - kh;
    const gx = 1 - fx, gy = 1 - fy, gz = 1 - fz, qx = 1 - hx, qy = 1 - hy, qz = 1 - hz;
    let q = i + u1 * jh + uk * kh;
    a = ((u[q] * gx + u[q + 1] * fx) * qy + (u[q + u1] * gx + u[q + u1 + 1] * fx) * hy) * qz + ((u[q + uk] * gx + u[q + uk + 1] * fx) * qy + (u[q + uk + u1] * gx + u[q + uk + u1 + 1] * fx) * hy) * hz;
    q = ih + nx * j + vk * kh;
    b = ((v[q] * qx + v[q + 1] * hx) * gy + (v[q + nx] * qx + v[q + nx + 1] * hx) * fy) * qz + ((v[q + vk] * qx + v[q + vk + 1] * hx) * gy + (v[q + vk + nx] * qx + v[q + vk + nx + 1] * hx) * fy) * hz;
    q = ih + nx * jh + wk * k;
    c = ((w[q] * qx + w[q + 1] * hx) * qy + (w[q + nx] * qx + w[q + nx + 1] * hx) * hy) * gz + ((w[q + wk] * qx + w[q + wk + 1] * hx) * qy + (w[q + wk + nx] * qx + w[q + wk + nx + 1] * hx) * hy) * fz;
  };
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i <= nx; i += 1) {
        const y = j + 0.5, z = k + 0.5;
        if (i >= 1 && i <= nx - 1 && j <= ny - 2 && k <= nz - 2) {
          const bv = i - 1 + nx * j + vk * k, bw = i - 1 + nx * j + wk * k;
          const v0 = v[bv] * 0.5 + v[bv + 1] * 0.5, v1 = v[bv + nx] * 0.5 + v[bv + nx + 1] * 0.5;
          const w0 = w[bw] * 0.5 + w[bw + 1] * 0.5, w1 = w[bw + wk] * 0.5 + w[bw + wk + 1] * 0.5;
          a = u[i + u1 * j + uk * k];
          b = v0 * 0.5 + v1 * 0.5;
          c = w0 * 0.5 + w1 * 0.5;
        } else {
          a = su(i, y, z);
          b = sv(i, y, z);
          c = sw(i, y, z);
        }
        midpoint(i - hs * a, y - hs * b, z - hs * c);
        U[i + u1 * j + uk * k] = sampleFace(u, nx + 1, ny, nz, i - s * a, y - s * b - 0.5, z - s * c - 0.5);
      }
    }
  }
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j <= ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        const x = i + 0.5, z = k + 0.5;
        if (i <= nx - 2 && j >= 1 && j <= ny - 1 && k <= nz - 2) {
          const bu = i + u1 * (j - 1) + uk * k, bw = i + nx * (j - 1) + wk * k;
          const u0 = u[bu] * 0.5 + u[bu + 1] * 0.5, uu = u[bu + u1] * 0.5 + u[bu + u1 + 1] * 0.5;
          a = u0 * 0.5 + uu * 0.5;
          b = v[i + nx * j + vk * k];
          c = (w[bw] * 0.5 + w[bw + nx] * 0.5) * 0.5 + (w[bw + wk] * 0.5 + w[bw + wk + nx] * 0.5) * 0.5;
        } else {
          a = su(x, j, z);
          b = sv(x, j, z);
          c = sw(x, j, z);
        }
        midpoint(x - hs * a, j - hs * b, z - hs * c);
        V[i + nx * j + vk * k] = sampleFace(v, nx, ny + 1, nz, x - s * a - 0.5, j - s * b, z - s * c - 0.5);
      }
    }
  }
  for (let k = 0; k <= nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      for (let i = 0; i < nx; i += 1) {
        const x = i + 0.5, y = j + 0.5;
        if (i <= nx - 2 && j <= ny - 2 && k >= 1 && k <= nz - 1) {
          const bu = i + u1 * j + uk * (k - 1), bv = i + nx * j + vk * (k - 1);
          const u0 = u[bu] * 0.5 + u[bu + 1] * 0.5, uu = u[bu + uk] * 0.5 + u[bu + uk + 1] * 0.5;
          a = u0 * 0.5 + uu * 0.5;
          b = (v[bv] * 0.5 + v[bv + nx] * 0.5) * 0.5 + (v[bv + vk] * 0.5 + v[bv + vk + nx] * 0.5) * 0.5;
          c = w[i + nx * j + wk * k];
        } else {
          a = su(x, y, k);
          b = sv(x, y, k);
          c = sw(x, y, k);
        }
        midpoint(x - hs * a, y - hs * b, k - hs * c);
        W[i + nx * j + wk * k] = sampleFace(w, nx, ny, nz + 1, x - s * a - 0.5, y - s * b - 0.5, k - s * c);
      }
    }
  }
}

/** The kinds of a line's cells in transportLines: gas or porous, outside the domain (ambient air), solid. */
const OPEN = 0, OUTSIDE = 1, SHUT = 2;

/**
 * The conserved transport (flamescapes.js transportGas, which says what it
 * does) with van Leer's limiter: each sweep takes one grid line at a time
 * through a small buffer, its faces' fluxes first and then its cells, so that
 * nothing the size of the grid is cleared and scattered into. A line's cells
 * depend on no other line, so the lines' order changes nothing.
 */
export function transportLines(sim, dt, u, v, w) {
  const { nx, ny, nz, h } = sim.grid;
  const N = sim.N, kind = sim.kind, simY = sim.Y, simT = sim.T;
  const rho = workArray(sim, "gasRho", N, Float64Array), Y = workArray(sim, "gasY", N * NS, Float64Array);
  // The densities at the step's start (transportGas says why each sweep reads them).
  const rho0 = workArray(sim, "gasRho0", N, Float64Array), ry0 = workArray(sim, "gasRY0", N * NS, Float64Array);
  for (let c = 0; c < N; c += 1) {
    if (kind[c] === SOLID) continue;
    const r = gasDensity(simT[c], simY, c * NS) * zonePressure(sim, c);
    rho[c] = r;
    rho0[c] = r;
    for (let q = c * NS; q < c * NS + NS; q += 1) {
      Y[q] = simY[q];
      ry0[q] = r * Y[q];
    }
  }
  const rhoA = sim.rho0, s = dt / h, least = 0.01 * rhoA;
  // A line's cells, from 2 on, with two cells of the air outside before and after them; its faces, face a before cell a.
  const longest = Math.max(nx, ny, nz);
  const kindL = workArray(sim, "lineKind", longest + 4, Uint8Array), rhoL = workArray(sim, "lineRho", longest + 4, Float64Array), YL = workArray(sim, "lineY", (longest + 4) * NS, Float64Array);
  const mass = workArray(sim, "lineMass", longest + 1, Float64Array), part = workArray(sim, "linePart", (longest + 1) * NS, Float64Array), moved = workArray(sim, "lineMoved", longest + 1, Float64Array);
  let clamped = 0;
  // The mass the floor adds is summed in the cells' order in the grid, as transportGas sums it.
  const floored = [];
  const outside = (n) => {
    for (const p of [0, 1, n + 2, n + 3]) {
      kindL[p] = OUTSIDE;
      rhoL[p] = rhoA;
      YL.fill(0, p * NS, p * NS + NS);
      YL[p * NS + SPECIES.O2] = Y_O2_AIR;
    }
  };
  // One line of n cells: its first cell and the stride between them, and the same of its faces' velocities.
  const line = (n, first, stride, vel, face, faceStride, ground) => {
    for (let a = 0, c = first; a < n; a += 1, c += stride) {
      const p = a + 2;
      if (kind[c] === SOLID) {
        kindL[p] = SHUT;
        continue;
      }
      kindL[p] = OPEN;
      rhoL[p] = rho[c];
      const o = p * NS, from = c * NS;
      for (let q = 0; q < NS; q += 1) YL[o + q] = Y[from + q];
    }
    for (let a = 0, f = face; a <= n; a += 1, f += faceStride) {
      const vf = vel[f], o = a * NS, ahead = vf > 0;
      const from = ahead ? a + 1 : a + 2, to = ahead ? a + 2 : a + 1;
      if (vf === 0 || (a === 0 && ground) || kindL[from] === SHUT || kindL[to] === SHUT) {
        mass[a] = 0;
        moved[a] = 0;
        for (let q = 0; q < NS; q += 1) part[o + q] = 0;
        continue;
      }
      const reach = Math.abs(vf) * s;
      if (reach > 1) clamped += 1;
      const courant = Math.min(1, reach), left = 1 - courant, back = ahead ? a : a + 3;
      moved[a] = ahead ? courant : -courant;
      const slope = kindL[back] !== SHUT;
      const rd = rhoL[from];
      let rf = rd;
      if (slope) {
        const dr = rhoL[to] - rd;
        // Where the slope turns, the limiter is 0 and nothing is added; a value that is no number is carried on, as there.
        if (dr !== 0) {
          const q = (rd - rhoL[back]) / dr;
          if (q > 0 || !(q > -Infinity) || !(Math.abs(dr) < Infinity)) rf += 0.5 * ((q + Math.abs(q)) / (1 + Math.abs(q))) * left * dr;
        }
      }
      const m = ahead ? courant * rf : -(courant * rf);
      mass[a] = m;
      const of = from * NS, ot = to * NS, ob = back * NS;
      for (let q = 0; q < NS; q += 1) {
        const yd = YL[of + q];
        let yf = yd;
        if (slope) {
          const dy = YL[ot + q] - yd;
          if (dy !== 0) {
            const t = (yd - YL[ob + q]) / dy;
            if (t > 0 || !(t > -Infinity)) yf += 0.5 * ((t + Math.abs(t)) / (1 + Math.abs(t))) * left * dy;
          }
        }
        part[o + q] = m * yf;
      }
    }
    for (let a = 0, c = first; a < n; a += 1, c += stride) {
      const p = a + 2;
      if (kindL[p] === SHUT) continue;
      const before = rhoL[p], d = moved[a + 1] - moved[a];
      let after = before + (mass[a] - mass[a + 1]) + rho0[c] * d;
      if (after < least) {
        floored.push(c, (least - after) * sim.V);
        after = least;
      }
      const o = c * NS, ol = p * NS, of = a * NS;
      for (let q = 0; q < NS; q += 1) Y[o + q] = Math.min(1, Math.max(0, (before * YL[ol + q] + ry0[o + q] * d + (part[of + q] - part[of + NS + q])) / after));
      rho[c] = after;
    }
  };
  const settle = () => {
    if (!floored.length) return;
    const order = Array.from({ length: floored.length / 2 }, (_, q) => 2 * q).sort((p, q) => floored[p] - floored[q]);
    for (const q of order) sim.stats.massFloor += floored[q + 1];
    floored.length = 0;
  };
  const alongX = () => {
    outside(nx);
    for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) line(nx, nx * (j + ny * k), 1, u, (nx + 1) * (j + ny * k), 1, false);
    settle();
  };
  const alongY = () => {
    outside(ny);
    for (let k = 0; k < nz; k += 1) for (let i = 0; i < nx; i += 1) line(ny, i + nx * ny * k, nx, v, i + nx * (ny + 1) * k, nx, true);
    settle();
  };
  const alongZ = () => {
    outside(nz);
    for (let j = 0; j < ny; j += 1) for (let i = 0; i < nx; i += 1) line(nz, i + nx * j, nx * ny, w, i + nx * j, nx * ny, false);
    settle();
  };
  // The order of the axes turns about each step, as transportGas's.
  if (sim.steps % 2 === 0) {
    alongX();
    alongY();
    alongZ();
  } else {
    alongZ();
    alongY();
    alongX();
  }
  sim.stats.courantClamped += clamped;
  for (let c = 0; c < N; c += 1) {
    if (kind[c] === SOLID) continue;
    for (let q = c * NS; q < c * NS + NS; q += 1) simY[q] = Y[q];
    simT[c] = (gasDensity(1, simY, c * NS) * zonePressure(sim, c)) / rho[c];
  }
}

/**
 * What the projection needs of the cells' kinds, which change only when a cell
 * burns out: each face's weight (the product of its two cells' factors: the
 * porous multiplier in a porous cell, 1 elsewhere and outside the domain, 0 in
 * a solid and at the ground), and each colour's cells in two lists, those with
 * six open neighbours at weight 1 (`plain`) and the rest with their links'
 * weights (`beta`, six each) and their sum (`wsum`). Kept with the topology
 * they were made from.
 */
function projectionLinks(sim, topo) {
  const pv = sim.P.porousVelocity;
  const kept = sim.work?.links;
  if (kept && kept.topo === topo && kept.pv === pv) return kept;
  const { nx, ny, nz } = sim.grid;
  const N = sim.N, kind = sim.kind, wk = nx * ny;
  const factor = workArray(sim, "linkFactor", N, Float64Array);
  let porous = false;
  for (let c = 0; c < N; c += 1) {
    const slow = pv < 1 && kind[c] === POROUS;
    porous ||= slow;
    factor[c] = kind[c] === SOLID ? 0 : slow ? pv : 1;
  }
  const wu = workArray(sim, "linkU", sim.u.length, Float64Array), wv = workArray(sim, "linkV", sim.v.length, Float64Array), ww = workArray(sim, "linkW", sim.w.length, Float64Array);
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      const c = nx * (j + ny * k), f = (nx + 1) * (j + ny * k);
      for (let i = 0; i <= nx; i += 1) wu[f + i] = (i > 0 ? factor[c + i - 1] : 1) * (i < nx ? factor[c + i] : 1);
    }
  }
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j <= ny; j += 1) {
      const c = nx * (j + ny * k), f = nx * (j + (ny + 1) * k);
      for (let i = 0; i < nx; i += 1) wv[f + i] = j === 0 ? 0 : factor[c + i - nx] * (j < ny ? factor[c + i] : 1);
    }
  }
  for (let k = 0; k <= nz; k += 1) {
    const c = wk * k;
    for (let q = 0; q < wk; q += 1) ww[c + q] = (k > 0 ? factor[c + q - wk] : 1) * (k < nz ? factor[c + q] : 1);
  }
  const colours = topo.colours.map((list) => {
    const plain = [], rest = [], beta = [], wsum = [];
    for (let q = 0; q < list.length; q += 1) {
      const c = list[q], i = c % nx, j = Math.floor(c / nx) % ny, k = Math.floor(c / wk);
      const fu = i + (nx + 1) * (j + ny * k), fv = i + nx * (j + (ny + 1) * k);
      const w0 = wu[fu + 1], w1 = wu[fu], w2 = wv[fv + nx], w3 = wv[fv], w4 = ww[c + wk], w5 = ww[c];
      if (topo.mask[c] === 63 && w0 === 1 && w1 === 1 && w2 === 1 && w3 === 1 && w4 === 1 && w5 === 1) {
        plain.push(c);
        continue;
      }
      const sum = w0 + w1 + w2 + w3 + w4 + w5;
      rest.push(c);
      beta.push(w0, w1, w2, w3, w4, w5);
      wsum.push(sum > 0 ? sum : 1);
    }
    return { plain: Int32Array.from(plain), rest: Int32Array.from(rest), beta: Float64Array.from(beta), wsum: Float64Array.from(wsum) };
  });
  return (sim.work.links = { topo, pv, porous, wu, wv, ww, colours });
}

/**
 * The pressure projection (flamescapes.js project, which says what it does)
 * with its weights kept from step to step. Cells of one colour never read
 * each other, so taking the plain ones first changes nothing.
 */
export function projectKept(sim, dt) {
  const { P } = sim;
  const { nx, ny, nz, h } = sim.grid;
  const N = sim.N, U = sim.u, V = sim.v, W = sim.w, kind = sim.kind, p = sim.p, wk = nx * ny;
  const topo = topology(sim);
  const { porous, wu, wv, ww, colours } = projectionLinks(sim, topo);
  // Zero the faces of solid cells and of the ground.
  for (let f = 0; f < U.length; f += 1) if (wu[f] === 0) U[f] = 0;
  for (let f = 0; f < V.length; f += 1) if (wv[f] === 0) V[f] = 0;
  for (let f = 0; f < W.length; f += 1) if (ww[f] === 0) W[f] = 0;
  const div = workArray(sim, "div", N);
  div.fill(0);
  for (let k = 0, c = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      const u0 = (nx + 1) * (j + ny * k), v0 = nx * (j + (ny + 1) * k);
      for (let i = 0; i < nx; i += 1, c += 1) {
        if (kind[c] === SOLID) continue;
        const fu = u0 + i, fv = v0 + i;
        div[c] = (wu[fu + 1] * U[fu + 1] - wu[fu] * U[fu] + wv[fv + nx] * V[fv + nx] - wv[fv] * V[fv] + ww[c + wk] * W[c + wk] - ww[c] * W[c]) / h;
      }
    }
  }
  const scale = (sim.rho0 * h * h) / dt;
  // The gas's expansion, less each sealed region's mean (project).
  if (P.expansion > 0 && sim.work.expand) {
    const D = sim.work.expand, { region, sealed } = topo;
    const sum = new Float64Array(sealed.length), cells = new Float64Array(sealed.length);
    for (let c = 0; c < N; c += 1) {
      const r = region[c];
      if (r >= 0 && sealed[r]) {
        sum[r] += D[c];
        cells[r] += 1;
      }
    }
    const used = workArray(sim, "expandUsed", N, Float64Array);
    for (let c = 0; c < N; c += 1) {
      const r = region[c];
      used[c] = r < 0 ? 0 : sealed[r] ? D[c] - sum[r] / cells[r] : D[c];
      div[c] -= used[c];
    }
  }
  const settle = (P.projectionTolerance * sim.rho0 * h) / dt;
  const mask = topo.mask;
  const [o0, o1, o2, o3, o4, o5] = topo.offsets;
  // The weighted sum starts from 0 and the plain one from its first term: they differ only where every term is a
  // negative zero, and adding a negative zero changes nothing, so each keeps the sign project gives it.
  const zero = porous ? 0 : -0;
  sim.stats.sweeps = 0;
  for (let sweep = 0; sweep < P.projection; sweep += 1) {
    let change = 0;
    for (const { plain, rest, beta, wsum } of colours) {
      for (let q = 0; q < plain.length; q += 1) {
        const c = plain[q];
        const next = (zero + p[c + o0] + p[c + o1] + p[c + o2] + p[c + o3] + p[c + o4] + p[c + o5] - scale * div[c]) / 6;
        const d = Math.abs(next - p[c]);
        if (d > change) change = d;
        p[c] = next;
      }
      for (let q = 0, b = 0; q < rest.length; q += 1, b += 6) {
        const c = rest[q], m = mask[c];
        let sum = 0;
        if (m & 1) sum += beta[b] * p[c + o0];
        if (m & 2) sum += beta[b + 1] * p[c + o1];
        if (m & 4) sum += beta[b + 2] * p[c + o2];
        if (m & 8) sum += beta[b + 3] * p[c + o3];
        if (m & 16) sum += beta[b + 4] * p[c + o4];
        if (m & 32) sum += beta[b + 5] * p[c + o5];
        const next = (sum - scale * div[c]) / wsum[q];
        const d = Math.abs(next - p[c]);
        if (d > change) change = d;
        p[c] = next;
      }
    }
    sim.stats.sweeps = sweep + 1;
    if (sweep >= 3 && change < settle) break;
  }
  const k2 = dt / (sim.rho0 * h);
  for (let k = 0; k < nz; k += 1) {
    for (let j = 0; j < ny; j += 1) {
      const c = nx * (j + ny * k), f = (nx + 1) * (j + ny * k);
      for (let i = 0; i <= nx; i += 1) {
        const x = wu[f + i];
        if (x !== 0) U[f + i] = x * (U[f + i] - k2 * ((i < nx ? p[c + i] : 0) - (i > 0 ? p[c + i - 1] : 0)));
      }
    }
  }
  for (let k = 0; k < nz; k += 1) {
    for (let j = 1; j <= ny; j += 1) {
      const c = nx * (j + ny * k), f = nx * (j + (ny + 1) * k);
      for (let i = 0; i < nx; i += 1) {
        const x = wv[f + i];
        if (x !== 0) V[f + i] = x * (V[f + i] - k2 * ((j < ny ? p[c + i] : 0) - p[c + i - nx]));
      }
    }
  }
  for (let k = 0; k <= nz; k += 1) {
    for (let q = 0; q < wk; q += 1) {
      const f = q + wk * k, x = ww[f];
      if (x !== 0) W[f] = x * (W[f] - k2 * ((k < nz ? p[f] : 0) - (k > 0 ? p[f - wk] : 0)));
    }
  }
}
