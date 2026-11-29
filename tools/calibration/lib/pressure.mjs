/**
 * What --pressure-stats records of a run (validation-suite.mjs; plan 16.61,
 * item 1): the pressure step's sweeps and the divergence error it leaves,
 * read from the solver's state after each step. It reads and changes
 * nothing, and enters no statistic.
 *
 * After each step (the projection is the step's last stage, so the flow and
 * expandUsed are as it left them):
 *   - the sweeps the step used (sim.stats.sweeps), their sum and largest, and
 *     the steps that used all the solver allows (sim.P.projection);
 *   - the largest |div u - D| over the open cells, in 1/s, D being the
 *     expansion the step asked of the flow (the solver's expandUsed; 0 with
 *     the expansion off). A grid with porous cells, whose projection weights
 *     its faces, is given no divergence (null).
 *
 *   const rec = pressureRecorder(sim, grid, h, F);   // F: the solver module (SOLID, POROUS)
 *   ... after each F.step(sim, dt): rec.read();
 *   run.pressure = rec.result();
 */

export function pressureRecorder(sim, grid, h, F) {
  const pstat = { steps: 0, sweepSum: 0, sweepMax: 0, atCap: 0, divMax: 0, divMaxAt: null, divSum: 0, porous: false };
  const read = () => {
    const { nx, ny, nz } = grid;
    const sw = sim.stats.sweeps;
    pstat.steps += 1;
    pstat.sweepSum += sw;
    if (sw > pstat.sweepMax) pstat.sweepMax = sw;
    if (sw >= sim.P.projection) pstat.atCap += 1;
    const used = sim.P.expansion > 0 && sim.work?.expand ? sim.work.expandUsed : null;
    let worst = 0;
    const { u, v, w, kind } = sim;
    const SOLID = F.SOLID, POROUS = F.POROUS, wk = nx * ny;
    for (let k = 0; k < nz; k += 1) for (let j = 0; j < ny; j += 1) {
      // The row's first cell, and its first u, v and w faces (validation-suite.mjs uAt, vAt, wAt).
      const c0 = nx * (j + ny * k), u0 = (nx + 1) * (j + ny * k), v0 = nx * (j + (ny + 1) * k);
      for (let i = 0; i < nx; i += 1) {
        const cc = c0 + i;
        if (kind[cc] === SOLID) continue;
        if (kind[cc] === POROUS) pstat.porous = true;
        const d = (u[u0 + i + 1] - u[u0 + i] + v[v0 + i + nx] - v[v0 + i] + w[cc + wk] - w[cc]) / h - (used ? used[cc] : 0);
        const e = d < 0 ? -d : d;
        if (e > worst) worst = e;
      }
    }
    pstat.divSum += worst;
    if (worst > pstat.divMax) (pstat.divMax = worst), (pstat.divMaxAt = sim.time);
  };
  const result = () => ({
    projection: sim.P.projection,
    projectionTolerance: sim.P.projectionTolerance,
    steps: pstat.steps,
    sweepsMean: pstat.steps ? +(pstat.sweepSum / pstat.steps).toFixed(2) : null,
    sweepsMax: pstat.sweepMax,
    stepsAtCap: pstat.atCap,
    divergenceLeftMax: pstat.porous ? null : +pstat.divMax.toPrecision(4),
    divergenceLeftMaxAt: pstat.porous || pstat.divMaxAt == null ? null : +pstat.divMaxAt.toFixed(2),
    divergenceLeftMeanOfStepMax: pstat.porous || !pstat.steps ? null : +(pstat.divSum / pstat.steps).toPrecision(4),
    unit: "1/s",
    porous: pstat.porous,
  });
  return { read, result };
}
