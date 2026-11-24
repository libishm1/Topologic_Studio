# Choices of the 16.55 reducers, written before any stored series is read (2026-11-24)

Plan section 16.55 fixes what is compared. This file fixes what it leaves open, for `tools/calibration/lib/tenability-species.mjs`. It was written and committed with the reducers and their check (`lib/tenability-species.test.mjs`, 18 tests on made-up series) while the storing runs were still running. No stored series of a full run had been opened, read or reduced. The command was tried once on the 30 s check file of one test (`2026-11-24-species-check-nistnrc03-cap30-on.json`) with its output thrown away, to see that it ends without an error.

Nothing is retyped that the app or the suite has: the dose is `tenability.js asphyxiantRate`, the closure rule is `forecast.js forecastFromFrames`, visibility is `flamescapesRun.js visibility`, the statistics are `lib/stats.mjs` through the suite's `summarise()`, the crossing and the rule for times are `lib/crossing.mjs`. That file and its tests came unchanged from branch `flamescapes/tenability-quantities` by `git cherry-pick 43dc492` (here f3ec917), which also brought `tenability-times.mjs` and the tenability choices file as they stood at that commit.

## σ_E

1. **CO: 0.19.** The guide's scatter-plot input for carbon monoxide concentration (`Utilities/Python/FDS_validation_scatterplot_inputs.csv` at 193faff: 19 %).
2. **O₂ by height: 0.08,** the suite's for O₂.
3. **The dose's ratio at the run's end: 0.19.** The guide gives none for a dose. CO's is taken because CO leads the dose. An assumption of this project.
4. **Every time (the dose's 0.3, visibility's 10 m): 0.07,** as 16.56 took for its times (the guide gives none for a time).

## The series and the window

5. **The model at a measured time** is the mean of its 1 s readings within half the measured interval, as the suite reads a point. The compared times run from 1 s to the run's end.
   - CO's peak: inside the window the test's CO₂ takes (NIST/NRC: the run; FSE: the guide's last 60 s).
   - The dose and the time to 10 m: the whole run. The dose is zero at the first compared time and summed by the trapezium rule.
6. **A dry reading.** From the stored fields, each second and before the mean: the wet volume fraction is Y / M / mol with the solver's molar masses; the dry one is the wet one over 1 less water's wet fraction. The measured series are taken as they are both times. The stricter word of wet and dry decides, cell by cell. Soot is not a gas fraction and has no dry reading.

## CO

7. **A measured peak of zero or less has no ratio** (the statistic takes logarithms). It is counted as "zero" and is in none of the three readings. It is not a miss. So NIST/NRC's five tests whose CO reads zero fall out of "all pairs" as well.
8. The three readings: every positive peak; peaks at or above 0.0001; at or above 0.0002. The strictest of the three, each wet and dry, decides.

## The asphyxiant dose

9. **"Share a point"** means the same x, y and z in the data file for an O₂ point, a CO₂ point and a CO entry. In cells, the three stored sites must name the same stored cell; if not, the point is set aside as "cells differ" and reported. This gives NIST/NRC's upper point and FSE's front and rear.
10. **The measured series.** Volume fractions become ppm (CO) and % (CO₂, O₂). A measured O₂ under 0.01 is a dead channel, as in the suite, and counts as missing. Missing samples are bridged by a straight line. A point with more than a fifth of any one analyser's compared samples missing is left out. Negative CO and CO₂ are taken as zero.
11. **A measured CO of zero throughout** enters as zero: the measured dose is then the oxygen term's alone. Such points are flagged, and the dose is read with them and without them; the stricter decides.
12. **The ratio at the run's end** is formed only where the measured dose there is at least 0.03 (16.55's draft). The time to 0.3 takes 16.54's four outcomes; a measured crossing within three measured intervals of the first compared time is unresolved.

## The time to a visibility of 10 m

13. **The level.** Visibility is 3 / K in the app, so 10 m is K = 0.3 m⁻¹, and over one metre an obscuration of 100 × (1 − e^−0.3) = 25.918 %.
14. **K_m.** 8700 m²/kg at NIST/NRC's 632.8 nm (decision 3: unchanged inside 553 to 713 nm, times 632.8 / λ outside, which is 6256 at 880 nm).
15. **The laser.** Measured: the data file's obscuration in %/m against 25.918. Model: 100 × (1 − exp(−K_m × the mean soot density of the path's stored cells)), the suite's own form.
16. **FSE's soot probes.** The measurement is a soot mass fraction, so a density is needed: the mass fraction times the density of air (101 325 Pa, 0.02896 kg/mol) at the probe's own measured temperature (`TFSampPtRh`, `TRSampPtRh`), times 8700, against 0.3 m⁻¹. The model's K is 8700 times its stored soot density there.
17. **A measurement that begins late gives no time.** If a probe's first sample comes more than three measured intervals after the first compared time, the point is set aside as "measurement begins late". Known from the data file alone: FSE's soot has 22 samples among about 116 compared times in each heptane test, so FSE will most likely give no time, and the quantity will rest on NIST/NRC's laser.

## The words

18. **A value quantity** (CO, O₂ by height, the dose's ratio): the suite's `summarise()` on its pairs (unweighted and with the guide's 10 bins, 12.6's rule and the protocol's, every run and with the 2026-11-12 rule), and each series weighted alike (calibrated only with three series in band and the series-alike pooled statistic in band; indicative with it in the indicative band). The strictest decides.
19. **A time quantity:** `lib/crossing.mjs readQuantity`, which is 16.54's rule, every run and with the 2026-11-12 rule, under the three weightings: six words, the strictest decides.

## O₂ by height

20. Head height is an analyser 1.5 to 2.0 m over the floor in the data file; low is below 1.5 m. UL FSRI and the chairs are each read alone. NIST/NRC's low analyser (0.50 m) is shown beside them and pooled with nothing: 16.55's table names UL FSRI and the chairs only. The three thresholds are 14.8's (all pairs; 0.005; the series' own figure).

## The model alone at 1.8 m

21. **Frames** every 5 s, the app's default, each read from the stored 1 s series at its own second as the app reads a cell at a frame's end: °C, visibility by the app's function, CO in ppm, CO₂ and O₂ in %, wet. The stored moles per kg take nitrogen at 0.028014 kg/mol where the app takes 0.028; the readings differ by under 0.04 %.
22. **The closures** are `forecastFromFrames`' own: once as the app runs it, and once with each criterion alone (the others switched off through its options; for the asphyxiant dose alone the temperature is set to zero so that no heat dose sums; for the heat dose alone CO is zero and CO₂ and O₂ are absent). The time is the app's label: the start of the frame at which the criterion is first met. "First" is every criterion whose time alone equals the app's.
23. **CO₂'s 2 %:** the first time the 1 s wet series is at or above 2 %, by a straight line. A stopped run is reported up to its stop and flagged.

## The pairs check

24. A stored file agrees with the saved one when every one of its runs is there with the same health and the same pairs (by quantity and device), each number equal as stored, and no run of the same series and cell is in the saved file alone. The saved files: 13.B's `-sealed` merges; `2026-11-21-validation-r8-034.json`; the chairs' own files.
