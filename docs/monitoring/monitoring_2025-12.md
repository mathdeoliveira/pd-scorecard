# Monitoring report, 2025-12

**Overall status: act.** Synthetic data; every number illustrates the method.

## Triggers

| Check | Value | Review at | Act at | Status | Note |
|---|---|---|---|---|---|
| PSI of the grade mix | 0.005 | 0.100 | 0.250 | ok |  |
| Largest variable PSI (CSI) | 0.006 | 0.100 | 0.250 | ok | bureau_score |
| Gini drop against development, in points | +8.0 | +5.0 | +10.0 | review | on ever90_m12, 2024-10 to 2024-12 |
| Grades failing the Jeffreys test | 2 | 2 | 3 | review | matured live vintages |
| Early indicators above the band (FPD30, Ever30 MOB 3) | 2 | 1 | 2 | act | 2 means two vintages in a row |
| Hosmer-Lemeshow p-value | 3.2e-08 | 0.050 | 0.010 | act | matured live vintages |

## Stability: applicants of 2024-12 against development

| Variable | PSI | Status |
|---|---|---|
| grade mix | 0.005 | ok |
| bureau_score | 0.006 | ok |
| revolving_utilization | 0.003 | ok |
| inquiries_90d | 0.004 | ok |
| credit_history_months | 0.004 | ok |
| monthly_income | 0.001 | ok |
| employment | 0.000 | ok |
| debt_to_income | 0.001 | ok |

## Early indicators of the live vintages

| Vintage | Indicator | Loans | Expected | Observed | Upper band | Above |
|---|---|---|---|---|---|---|
| 2024-07 | fpd30 | 1265 | 1.68% | 1.26% | 2.39% |  |
| 2024-07 | ever30_m3 | 1265 | 3.26% | 2.45% | 4.24% |  |
| 2024-07 | ever30_m6 | 1265 | 6.55% | 6.25% | 7.91% |  |
| 2024-07 | ever90_m12 | 1265 | 7.04% | 6.80% | 8.45% |  |
| 2024-08 | fpd30 | 1218 | 1.65% | 1.89% | 2.37% |  |
| 2024-08 | ever30_m3 | 1218 | 3.22% | 3.20% | 4.21% |  |
| 2024-08 | ever30_m6 | 1218 | 6.47% | 7.31% | 7.86% |  |
| 2024-08 | ever90_m12 | 1218 | 6.94% | 7.96% | 8.37% |  |
| 2024-09 | fpd30 | 1213 | 1.65% | 2.14% | 2.37% |  |
| 2024-09 | ever30_m3 | 1213 | 3.22% | 3.96% | 4.21% |  |
| 2024-09 | ever30_m6 | 1213 | 6.47% | 7.42% | 7.85% |  |
| 2024-09 | ever90_m12 | 1213 | 6.94% | 8.16% | 8.37% |  |
| 2024-10 | fpd30 | 1183 | 1.66% | 2.20% | 2.39% |  |
| 2024-10 | ever30_m3 | 1183 | 3.23% | 5.07% | 4.23% | yes |
| 2024-10 | ever30_m6 | 1183 | 6.49% | 9.47% | 7.89% | yes |
| 2024-10 | ever90_m12 | 1183 | 6.96% | 9.47% | 8.41% | yes |
| 2024-11 | fpd30 | 1224 | 1.69% | 2.78% | 2.41% | yes |
| 2024-11 | ever30_m3 | 1224 | 3.27% | 4.58% | 4.27% | yes |
| 2024-11 | ever30_m6 | 1224 | 6.58% | 8.91% | 7.97% | yes |
| 2024-11 | ever90_m12 | 1224 | 7.06% | 9.72% | 8.50% | yes |
| 2024-12 | fpd30 | 1254 | 1.65% | 3.43% | 2.36% | yes |
| 2024-12 | ever30_m3 | 1254 | 3.22% | 5.02% | 4.20% | yes |
| 2024-12 | ever30_m6 | 1254 | 6.48% | 10.85% | 7.84% | yes |
| 2024-12 | ever90_m12 | 1254 | 6.94% | 12.20% | 8.35% | yes |

## Discrimination on the latest readable vintages

| Indicator | Vintages | Loans | Events | Gini | Gini in development | Drop (points) |
|---|---|---|---|---|---|---|
| fpd30 | 2024-10 to 2024-12 | 3661 | 103 | 0.294 | 0.305 | +1.2 |
| ever30_m3 | 2024-10 to 2024-12 | 3661 | 179 | 0.277 | 0.302 | +2.5 |
| ever30_m6 | 2024-10 to 2024-12 | 3661 | 357 | 0.262 | 0.314 | +5.2 |
| ever90_m12 | 2024-10 to 2024-12 | 3661 | 384 | 0.250 | 0.330 | +8.0 |

## Calibration on the matured live vintages

| Grade | Loans | Mean PD | Observed | Jeffreys p | Passes |
|---|---|---|---|---|---|
| A | 107 | 1.73% | 2.80% | 0.186 | yes |
| B | 754 | 2.86% | 2.92% | 0.447 | yes |
| C | 1723 | 4.63% | 5.40% | 0.067 | yes |
| D | 2382 | 6.97% | 8.69% | 0.001 | no |
| E | 2391 | 10.39% | 14.26% | 0.000 | no |
