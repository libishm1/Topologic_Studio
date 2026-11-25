# Smoke, CO, O₂ and the asphyxiant dose: the solver on the site (13.B), 0.34 and 0.27 m (plan 16.55)

Made on 2026-11-25 from the four storing runs of the 13.B arm, with the reducers committed at af8da94 before any of these files was opened. Tables: `2026-11-24-species-results-13b-<cell>.txt` and `.json` (and `-chairs-`); O₂ by height: `2026-11-24-o2-by-height.txt`. No solver ran for this. Every device here is under the ceiling except O₂ at 1.84 m.

**The word is "not calibrated" for every quantity on both cells.** With two series from one laboratory, or one series, no other word was open to most of them; the numbers are below whatever the word.

## 1. The pairs check

| Stored file | Saved file | Runs | Pairs | Differences |
| --- | --- | --- | --- | --- |
| `species-13b-034` | `2026-11-13-validation-13b-034-sealed` | 178 | 3893 | 0 |
| `species-13b-027` | `2026-11-13-validation-13b-027-sealed` | 178 | 3838 | **167** |
| `species-13b-027` | `2026-11-13-validation-13b-027-sealed-pockets` | 178 | 3838 | 0 |
| `species-13b-chairs-034` | `2026-11-13-validation-fsri-chairs` | 13 | 427 | 0 |
| `species-13b-chairs-027` | `2026-11-13-validation-fsri-chairs` | 13 | 427 | 0 |

- **On 0.27 m the stored file does not agree with the `-sealed` merge.** All 167 differences are in Steckler's 55 runs (layer temperature, layer depth, and one head-height pair that the saved file alone has) and in one NBS run (100Z, tree 8). They are the trees that 13.22 ends below a pocket: the suite has carried that rule since 2026-11-13, and the `-sealed` merge predates it.
- It agrees to every stored digit with `-sealed-pockets`, which the plan itself names as 13.B with 13.22 on 0.27 m (13.31). The reductions below were made on that agreement. No run that differs carries a gas analyser or a smoke meter.
- On 0.34 m no tree has a pocket, and the `-sealed` merge agrees.

## 2. CO, peak volume fraction

Devices: NIST/NRC `CO-3` (3.22 m, 10 tests), FSE front and rear (2.08 m, 3 tests). σ_E 0.19. n / δ / σ_M, pooled.

| Reading | 0.34 m wet | 0.34 m dry | 0.27 m wet | 0.27 m dry |
| --- | --- | --- | --- | --- |
| every positive pair | 9 / 2.16 / 1.87 | 9 / 2.23 / 1.83 | 9 / 1.89 / 1.83 | 9 / 1.93 / 1.79 |
| measured at or above 0.0001 | 8 / 1.56 / 1.83 | 8 / 1.60 / 1.79 | 8 / 1.39 / 1.80 | 8 / 1.42 / 1.75 |
| measured at or above 0.0002 | 6 / 1.24 / 1.94 | 6 / 1.33 / 1.91 | 6 / 1.04 / 1.88 | 6 / 1.09 / 1.85 |

- **The scatter, 1.7 to 1.9, is the finding; the bias means little beside it.** With the guide's 10 bins the bias is 0.25 to 0.48: the bins weigh the few large measured values, and there the model is far too low.
- **Two regimes that do not belong in one number.** In NIST/NRC the model reads 0.6 to 2.9 times the measured peak where one was measured (0.00009 to 0.00044 measured; 0.00012 to 0.00031 in the model). In FSE's heptane tests it reads 0.01 to 0.7 times: test ISOHept26 measured 0.020 and 0.044 and the model has 0.0005. That is the fixed yield in a fire short of air, as 16.55 said before the result.
- **Seven of sixteen devices give no ratio.** Five NIST/NRC tests measured zero. FSE's methane test measured 0.00003 to 0.00004 and the model's methane has no CO at all.
- Dry reads 3 to 16 % above wet. The floors move the bias and leave the scatter.

## 3. The time to a visibility of 10 m (NIST/NRC's laser, 3.62 m)

Obscuration of 25.92 %/m; K_m 8700 m²/kg at 632.8 nm; σ_E 0.07.

| Cell | Pairs | Early closures | Misses | δ / σ_M pooled | With 10 bins |
| --- | --- | --- | --- | --- | --- |
| 0.34 m | 8 | 2 | 0 | 0.69 / 0.10 | 0.68 / 0.12 |
| 0.27 m | 8 | 2 | 0 | 0.64 / 0.12 | 0.63 / 0.11 |

- **The model reaches 10 m about a third too soon, steadily.** Measured 116 to 228 s; model 81 to 141 s. The scatter is small: this is a bias, of the size and sign of the obscuration's own (1.6 times).
- In tests 1 and 7 (the 0.4 MW fires) the measurement never reaches 25.92 %/m in 600 s and the model does, at about 215 s. No miss.
- **FSE's soot probes give no time,** as the choices expected. The measured soot begins at 455 s and 475 s.
- One series: not calibrated by rule, and outside the band besides. The heptane yield's ± 0.0033 on 0.0149 (± 22 %) stands beside this bias.

## 4. The asphyxiant dose

Points: NIST/NRC's upper point (10 tests); FSE front and rear in two tests. FSE's ISOHept26 is left out: its measured O₂ falls below 0.01 in 54 of 120 samples, which the suite's rule takes as a dead channel.

**The ratio at the run's end** (9 points with a measured dose of at least 0.03), n / δ / σ_M pooled: 0.34 m wet 9 / 537 / 2.77, dry 9 / 511 / 2.81; 0.27 m wet 9 / 66 / 2.21, dry 9 / 48 / 2.15.

- **These figures are FSE's, and they are oxygen's.** In NIST/NRC the ratio is 1.0 to 3.0 on 0.34 m and 0.9 to 2.1 on 0.27 m (five points). In FSE it is 15 to 1470 on 0.34 m and 3.6 to 370 on 0.27 m: at the probes the model has almost no oxygen left where 10 to 14 % was measured, and the app's low-oxygen term then sums a dose of tens to hundreds. The suite's own O₂ pairs say the same (ISONG3: a drop of 0.204 to 0.209 against 0.071 to 0.075 measured).
- A measured CO of zero throughout (five NIST/NRC points) changes nothing here: those points fall under the 0.03 floor.

**The time to 0.3.** 0.34 m: 3 pairs, 2 early closures, no miss; δ 0.46 wet, 0.51 dry. 0.27 m: wet 3 pairs, δ 0.62; dry 2 pairs and 1 miss of 3 (NIST/NRC test 13: the wet model crosses at 519 s against 541 s measured, the dry one does not cross). Too few to carry a statistic; by 16.54's rule not calibrated.

## 5. O₂ by height

The pairs are the saved files' own (the check above shows them equal), so the figures are those of `2026-11-24-o2-by-height.txt`. n / δ / σ_M pooled.

| | 0.34 m | 0.27 m |
| --- | --- | --- |
| UL FSRI at 1.84 m, every pair | 360 / 2.00 / 0.60 | 360 / 1.32 / 0.36 |
| the same, above the analyser's own figure | 216 / 1.36 / 0.50 | 216 / 1.12 / 0.35 |
| UL FSRI at 0.64 m, above the 0.005 floor | 159 / 1.00 / 0.24 | 159 / 0.96 / 0.24 |
| chairs at 1.84 m | 52 / 1.74 / 0.39 | 52 / 1.45 / 0.37 |

One series at a time: not calibrated by rule. At 0.64 m every pair without a floor gives a bias of 10 to 44, the ratio of near-zero drops that 14.7 was written for.

## 6. The model alone at each tree's 1.8 m cell (reported, not judged)

Which of the app's closures comes first, and the median time of each where it is met. 541 cells in the eight series (FSE has no tree), 52 in the chairs. Times are the app's frame labels, 5 s apart.

| Series (cells) | First, 0.34 m | First, 0.27 m | Median closure, 0.34 / 0.27 m |
| --- | --- | --- | --- |
| UL FSRI (364) | temperature in all | temperature in all | 5 / 10 s |
| Steckler (55) | temperature in all | temperature in all | 15 / 10 s |
| NIST/NRC (60) | temperature 51, with visibility in the same frame 9 | temperature 46, same frame 9, visibility 5 | 120 / 145 s |
| ATF (30) | temperature 22, none 8 | temperature 23, none 7 | 65 / 60 s |
| NBS (12) | temperature 8, visibility 4 | temperature 8, visibility 4 | 130 / 95 s |
| WTC (12) | temperature and visibility together 12 | together 8, temperature 3, visibility 1 | 5 / 5 s |
| UL/NIST vents (8) | temperature 6, with the heat dose 2 | temperature 7, with the heat dose 1 | 5 / 5 s |
| chairs (52) | visibility 24, with temperature 28 | visibility 30, with temperature 22 | 155 / 160 s |

- **In the prescribed-fire tests the gas temperature closes a place first almost everywhere.** Six of the eight series burn methane with no soot, so visibility cannot close anything in them.
- **With a sooty fuel visibility comes first or with temperature:** in every chair cell, in WTC, in a third of NBS. The chairs burn the app's own fuel, which is the app's case.
- **The asphyxiant dose is never first.** Where it reaches 0.3 at all, its median time in each series is later than that series' median closure (for example 205 s against 5 s in UL FSRI on 0.34 m). The heat dose is first only together with temperature, in three cells.
- CO₂ passes 2 % at 1.8 m in 369 of 541 cells on 0.34 m (median 44 s) and 368 on 0.27 m (58 s).

## 7. Where the code met 16.55 differently

- **The saved file for 0.27 m** is the `-sealed-pockets` merge, not `-sealed` (section 1).
- **FSE's soot probes** were set aside for want of a measured temperature at the probe's own point (the thermocouple is 2 cm away in the data file and the reducer asks for the same point), not by the late-start rule. The late-start rule would set them aside as well. The reducer was not changed after the result.
- **The dead-channel rule removes a real reading.** ISOHept26's oxygen under 1 % is most likely real in a fire short of air, and the rule taken from the suite drops the point. It was fixed before the result and stands; the dose there would be very large on both sides.
- **A model value of zero has no ratio either.** FSE's methane test measured a little CO and the model has none; the pair falls out of the statistic as the zero measurements do.
- **The dose under the ceiling is mostly an oxygen comparison** in FSE, not a CO one. 16.55 framed it as inheriting CO's caveat; it inherits O₂'s bias more.

## 8. R8 beside 13.B on 0.34 m (added 2026-11-25)

R8 is 13.B's flags with items 10, 11, 14 and 8 (`--surface-ray-start --surface-emit-floor --flame-radiant-once --gas-radiation`). Tables: `2026-11-24-species-results-r8-034.txt` and `.json`, and `-r8-chairs-034`.

**The pairs check.** `species-r8-034` beside `2026-11-21-validation-r8-034`: 178 runs, 3886 pairs, 0 differences. `species-r8-chairs-034` beside `2026-11-21-validation-r8-chairs-034`: 13 runs, 427 pairs, 0 differences.

**The stopped run.** FSE's ISOHept26 stops in R8 (16.52) and is left out. It costs CO its two largest measured peaks (0.020 and 0.044). It costs the dose nothing: that test was already out in 13.B for its oxygen channel. Its soot probe gave no time in either arm. FSE has no tree, so no 1.8 m cell is lost.

**The word is "not calibrated" for every quantity in R8 too.**

| Quantity | 13.B | R8 | What moved |
| --- | --- | --- | --- |
| CO, every positive pair, wet | 9 / 2.16 / 1.87 | 7 / 1.15 / 0.75 | the stopped test's two pairs are gone; see below |
| CO, the same, dry | 9 / 2.23 / 1.83 | 7 / 1.23 / 0.73 | |
| CO, measured at or above 0.0001, wet and dry | 8 / 1.56 / 1.83 and 1.60 / 1.79 | 6 / 0.87 / 0.61 and 0.93 / 0.59 | |
| CO, measured at or above 0.0002, wet and dry | 6 / 1.24 / 1.94 and 1.33 / 1.91 | 4 / 0.77 / 0.71 and 0.84 / 0.70 | |
| Time to visibility 10 m | 8 pairs, 2 early, 0 miss; 0.69 / 0.10 | 8 pairs, 2 early, 0 miss; 0.68 / 0.13 | nothing: each time moves by 9 s at most |
| Dose ratio at the end, wet and dry | 9 / 537 / 2.77 and 511 / 2.81 | 9 / 150 / 2.42 and 120 / 2.41 | FSE's oxygen term falls, and stays enormous |
| Time to a dose of 0.3, wet and dry | 3 pairs, 2 early, 0 miss; 0.46 and 0.51 | 3 pairs, 2 early, 0 miss; 0.50 and 0.56 | the three model times come 2 to 37 s later |
| O₂ at 1.84 m, UL FSRI, every pair | 360 / 2.00 / 0.60 | 360 / 1.81 / 0.54 | a tenth lower |
| the same, above the analyser's own figure | 216 / 1.36 / 0.50 | 216 / 1.27 / 0.45 | |
| O₂ at 0.64 m, UL FSRI, above the 0.005 floor | 159 / 1.00 / 0.24 | 159 / 1.01 / 0.23 | nothing |
| O₂ at 1.84 m, chairs | 52 / 1.74 / 0.39 | 52 / 1.73 / 0.39 | nothing |

- **CO did not improve; a test dropped out.** On the seven devices both arms keep, 13.B reads 1.18 / 0.72 wet and 1.26 / 0.69 dry, against R8's 1.15 / 0.75 and 1.23 / 0.73. Device by device the model's peak changes by 8 % at most, but for FSE's rear probe in ISOHept25 (15 % lower). The fall from 2.16 / 1.87 is the loss of the two pairs where the model was 40 to 85 times too low. Item 8 does not touch the fixed yield.
- **The dose's ratio.** NIST/NRC's five points read 0.9 to 2.7 in R8 against 1.0 to 3.0. FSE's four read 12 to 1200 against 15 to 1470; the front probe of the methane test falls most (a model dose of 134 to 15), which is the model's oxygen there, not its CO.
- **Dry against wet** changes no word in R8 either. The floors move CO's bias from 1.15 to 0.77 and leave its scatter between 0.6 and 0.75.

**What closes first at 1.8 m, model alone.** Almost as 13.B.

| | 13.B | R8 |
| --- | --- | --- |
| temperature alone | 506 of 541 | 499 |
| temperature and visibility in the same frame | 21 | 22 |
| visibility alone | 4 | 6 |
| temperature with the heat dose | 2 | 2 |
| never in the run | 8 | 12 |
| asphyxiant dose first | 0 | 0 |

- The four cells that no longer close are in ATF (8 to 12 of 30): item 8 cools the far corridor, as 16.56 found for the temperature's misses.
- Median closure by series is within 5 s of 13.B's, but ATF's (65 to 50 s among the cells that still close).
- The chairs are unchanged: visibility first in 24 cells and with temperature in 28, median closure 155 s.
