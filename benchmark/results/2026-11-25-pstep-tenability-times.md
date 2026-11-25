# The tenability quantities on the saved results (plan 16.54)

Made by `tools/calibration/tenability-times.mjs`. The choices where the plan is silent: `benchmark/results/2026-11-24-tenability-choices.md`. Each cell of a statistic is delta / sigma_M.

## Time to 60 °C at head height (`headCrossing60`)

| Result | Cell | Devices | Pairs | Unresolved | Early closures | Misses | Neither | Misses' share | Pooled | 10-bin weighted | Series alike | With the rule | Series in band | Word: pooled | Word: series alike | Word: rule | Strictest of six |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A-034 | 0.34 | 55 | 34 | 7 | 1 | 9 | 4 | 18.0 % (9 of 50) | 2.27 / 1.13 | 1.43 / 0.99 | 2.44 / 1.16 | 2.27 / 1.13 (34) | 0 of 2 | not calibrated | not calibrated | not calibrated | not calibrated |
| B-034 | 0.34 | 55 | 34 | 7 | 1 | 9 | 4 | 18.0 % (9 of 50) | 2.29 / 1.14 | 1.44 / 1.01 | 2.45 / 1.18 | 2.29 / 1.14 (34) | 0 of 2 | not calibrated | not calibrated | not calibrated | not calibrated |
| A-027 | 0.27 | 55 | 36 | 7 | 1 | 7 | 4 | 14.0 % (7 of 50) | 2.07 / 1.18 | 1.51 / 1.18 | 2.17 / 1.20 | 2.07 / 1.18 (36) | 0 of 2 | not calibrated | not calibrated | not calibrated | not calibrated |
| B-027 | 0.27 | 55 | 36 | 7 | 1 | 7 | 4 | 14.0 % (7 of 50) | 2.10 / 1.20 | 1.50 / 1.19 | 2.20 / 1.23 | 2.10 / 1.20 (36) | 0 of 2 | not calibrated | not calibrated | not calibrated | not calibrated |

### By series: pairs, delta / sigma_M, and early closures, misses, neither

| Result | atf | nbs |
| --- | --- | --- |
| A-034 | 20: 1.57 / 0.89; 1, 4, 4 | 14: 3.96 / 1.41; 0, 5, 0 |
| B-034 | 20: 1.57 / 0.90; 1, 4, 4 | 14: 4.03 / 1.44; 0, 5, 0 |
| A-027 | 20: 1.26 / 0.84; 1, 4, 4 | 16: 3.90 / 1.50; 0, 3, 0 |
| B-027 | 20: 1.28 / 0.86; 1, 4, 4 | 16: 3.96 / 1.54; 0, 3, 0 |

## Time to a heat dose of 0.3 at head height (`headHeatDose`)

| Result | Cell | Devices | Pairs | Unresolved | Early closures | Misses | Neither | Misses' share | Pooled | 10-bin weighted | Series alike | With the rule | Series in band | Word: pooled | Word: series alike | Word: rule | Strictest of six |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A-034 | 0.34 | 55 | 25 | 6 | 1 | 14 | 9 | 31.1 % (14 of 45) | 0.93 / 0.48 | 0.80 / 0.47 | 0.93 / 0.48 | 0.93 / 0.48 (25) | 0 of 2 | not calibrated | not calibrated | not calibrated | not calibrated |
| B-034 | 0.34 | 55 | 25 | 6 | 1 | 14 | 9 | 31.1 % (14 of 45) | 0.92 / 0.47 | 0.79 / 0.47 | 0.93 / 0.47 | 0.92 / 0.47 (25) | 0 of 2 | not calibrated | not calibrated | not calibrated | not calibrated |
| A-027 | 0.27 | 55 | 28 | 6 | 2 | 11 | 8 | 24.4 % (11 of 45) | 0.83 / 0.53 | 0.68 / 0.53 | 0.81 / 0.53 | 0.83 / 0.53 (28) | 0 of 2 | not calibrated | not calibrated | not calibrated | not calibrated |
| B-027 | 0.27 | 55 | 28 | 6 | 2 | 11 | 8 | 24.4 % (11 of 45) | 0.83 / 0.54 | 0.68 / 0.53 | 0.81 / 0.54 | 0.83 / 0.54 (28) | 0 of 2 | not calibrated | not calibrated | not calibrated | not calibrated |

### By series: pairs, delta / sigma_M, and early closures, misses, neither

| Result | atf | nbs |
| --- | --- | --- |
| A-034 | 15: 0.91 / 0.47; 1, 6, 8 | 10: 0.97 / 0.51; 0, 8, 1 |
| B-034 | 15: 0.90 / 0.46; 1, 6, 8 | 10: 0.96 / 0.52; 0, 8, 1 |
| A-027 | 18: 0.87 / 0.52; 2, 3, 7 | 10: 0.77 / 0.57; 0, 8, 1 |
| B-027 | 18: 0.88 / 0.53; 2, 3, 7 | 10: 0.76 / 0.56; 0, 8, 1 |

## Part B: what the dose and the deadline inherit

| Result | Peak rise, same devices | Model's peak over measured, in °C (median) | Time to 60 °C | Its time ratio (q1, median, q3) | Time to dose 0.3 | Its time ratio (q1, median, q3) | Summed dose at the end, model over measured (q1, median, q3; n) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A-034 | 1.16 / 0.80 (55) | 1.03 | 2.27 / 1.13 | 0.42, 1.00, 3.00 | 0.93 / 0.48 | 0.56, 0.74, 1.20 | 0.15, 0.72, 3.67; 55 |
| B-034 | 1.17 / 0.80 (55) | 1.05 | 2.29 / 1.14 | 0.42, 0.98, 2.89 | 0.92 / 0.47 | 0.55, 0.75, 1.21 | 0.15, 0.71, 3.70; 55 |
| A-027 | 1.75 / 1.10 (55) | 1.24 | 2.07 / 1.18 | 0.37, 1.12, 2.26 | 0.83 / 0.53 | 0.42, 0.64, 1.20 | 0.19, 1.55, 7.53; 55 |
| B-027 | 1.76 / 1.12 (55) | 1.21 | 2.10 / 1.20 | 0.36, 1.23, 2.35 | 0.83 / 0.54 | 0.42, 0.64, 1.22 | 0.19, 1.53, 7.42; 55 |

## The files, and the tool's check against each file's stored head-height pairs

| Result | Files | Runs | Stopped | Not represented | Check: same, differ, absent |
| --- | --- | --- | --- | --- | --- |
| A-034 | `2026-11-25-pstep-A-034.json` | 9 | none | 0 | 55, 0, 0 |
| B-034 | `2026-11-25-pstep-B-034.json` | 9 | none | 0 | 55, 0, 0 |
| A-027 | `2026-11-25-pstep-A-027.json` | 9 | none | 0 | 55, 0, 0 |
| B-027 | `2026-11-25-pstep-B-027.json` | 9 | none | 0 | 55, 0, 0 |
