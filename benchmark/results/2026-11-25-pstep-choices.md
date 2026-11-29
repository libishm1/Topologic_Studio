# Item 1 of plan 16.61 (the pressure step): the choices where the plan is silent

Written and committed before any result of the two arms. The rule is the plan's (16.61, item 1) and is not changed here.

## The arms

- Both: `--datasets atf,nbs --wall-layers --leakage --solver-rev 98ca598 --pressure-stats --jobs 6`, one cell per suite process, 0.34 m first, then 0.27 m.
- A: the solver's pressure settings as they are (`projection` 30, `projectionTolerance` 0.001 m/s).
- B: `--solver projection=500,projectionTolerance=1e-5`. The suite's `--solver` option already forwards both to the solver's parameters; no new flag was needed for that.
- No solver file is changed. The solver is taken from git at 98ca598 in both arms.

## What is logged (`--pressure-stats`, new)

- Sweeps: the solver's own `stats.sweeps` after each step; per run the mean, the largest, and the number of steps that used every sweep allowed.
- Divergence left: after each step, the largest |div u - D| over the open cells, in 1/s. `div u` is from the face velocities as the pressure step leaves them (it is the step's last stage); D is the expansion the step asked of the flow (the solver's `expandUsed`: each cell's expansion less a sealed region's mean). Per run: the largest over the run, when it happened, and the mean over steps of each step's largest.
- The measurement is in the suite, not the solver, and only reads. Without the flag nothing is computed.

## The reading

1. **Misses**: the devices of both series (every tree) where the measurement reaches 60 °C and the model does not, by the tool of 16.54 (`tenability-times.mjs`, as it stands on its branch). "Do not rise": arm B's count is at most arm A's, on each cell.
2. **The far trees**: NBS trees 3, 4 and 5 (corridor) and 8 (target room); tree 1 is in the burn room. ATF trees B, C, F and G; tree A, 2 m from the burner, is the first.
3. **The median**: over the far trees' devices where both cross and the measured crossing is resolved (the tool's "pair"), model time over measured time, both series together, one median per cell and arm. Each arm's own pairs are used. The middle value, or the mean of the two middle ones. The medians by series, and on the pairs common to both arms, are reported beside it and judge nothing.
4. **Moves toward 1 by at least a fifth of its distance in the logarithm**: |ln(median B)| is at most 0.8 of |ln(median A)|. If the median crosses 1 this is said beside the result.
5. **The layer depth's word**: the suite's own final word for `hglDepth` on the cell, as it prints it for these two series, every test. Each series' own tier is reported beside it.
6. **Supports the cause**: 1, 4 and 5 hold on both cells. If arm B is too slow for 0.27 m (over 6 hours), only 0.34 m is run and the report says the rule could not be completed.

## Time

The wall time of each suite process is reported with its jobs. Another agent's work shares the computer, so wall times are indicative.
