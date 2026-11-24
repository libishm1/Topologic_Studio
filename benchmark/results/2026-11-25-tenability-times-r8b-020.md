# The tenability quantities on the saved results (plan 16.54)

Made by `tools/calibration/tenability-times.mjs`. The choices where the plan is silent: `benchmark/results/2026-11-24-tenability-choices.md`. Each cell of a statistic is delta / sigma_M.

## Time to 60 °C at head height (`headCrossing60`)

| Result | Cell | Devices | Pairs | Unresolved | Early closures | Misses | Neither | Misses' share | Pooled | 10-bin weighted | Series alike | With the rule | Series in band | Word: pooled | Word: series alike | Word: rule | Strictest of six |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r8b-020 | 0.2 | 882 | 270 | 599 | 1 | 8 | 4 | 0.9 % (8 of 877) | 1.37 / 0.60 | 1.56 / 0.55 | 1.75 / 0.69 | 1.37 / 0.60 (270) | 0 of 4 | not calibrated | not calibrated | not calibrated | not calibrated |

### By series: pairs, delta / sigma_M, and early closures, misses, neither

| Result | nistnrc | atf | wtc | ulnist | nbs | fsri |
| --- | --- | --- | --- | --- | --- | --- |
| r8b-020 | 58: 1.29 / 0.26; 0, 0, 0 | 20: 1.13 / 0.63; 1, 4, 4 | 0: n/a / n/a; 0, 0, 0 | 0: n/a / n/a; 0, 0, 0 | 15: 3.44 / 0.54; 0, 4, 0 | 177: 1.26 / 0.61; 0, 0, 0 |

## Time to a heat dose of 0.3 at head height (`headHeatDose`)

| Result | Cell | Devices | Pairs | Unresolved | Early closures | Misses | Neither | Misses' share | Pooled | 10-bin weighted | Series alike | With the rule | Series in band | Word: pooled | Word: series alike | Word: rule | Strictest of six |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r8b-020 | 0.2 | 882 | 782 | 50 | 5 | 36 | 9 | 4.2 % (36 of 868) | 0.97 / 0.41 | 1.20 / 0.39 | 1.00 / 0.66 | 0.97 / 0.41 (782) | 0 of 6 | not calibrated | not calibrated | not calibrated | not calibrated |

### By series: pairs, delta / sigma_M, and early closures, misses, neither

| Result | nistnrc | atf | wtc | ulnist | nbs | fsri |
| --- | --- | --- | --- | --- | --- | --- |
| r8b-020 | 55: 1.29 / 0.15; 4, 0, 0 | 19: 1.04 / 0.44; 1, 2, 8 | 1: 0.40 / n/a; 0, 0, 0 | 3: 0.35 / 0.21; 0, 0, 0 | 10: 1.97 / 0.20; 0, 8, 1 | 694: 0.93 / 0.39; 0, 26, 0 |

## Part B: what the dose and the deadline inherit

| Result | Peak rise, same devices | Model's peak over measured, in °C (median) | Time to 60 °C | Its time ratio (q1, median, q3) | Time to dose 0.3 | Its time ratio (q1, median, q3) | Summed dose at the end, model over measured (q1, median, q3; n) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| r8b-020 | 1.34 / 0.36 (882) | 1.21 | 1.37 / 0.60 | 0.79, 1.11, 1.43 | 0.97 / 0.41 | 0.67, 0.84, 1.12 | 0.81, 1.47, 4.61; 882 |

## The files, and the tool's check against each file's stored head-height pairs

| Result | Files | Runs | Stopped | Not represented | Check: same, differ, absent |
| --- | --- | --- | --- | --- | --- |
| r8b-020 | `2026-11-24-validation-r8b-020.json` | 178 | fse/ISONG3@0.2 (speed at 48 s) | 3 | 882, 0, 0 |
