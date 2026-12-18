# Monitoring report, 2025-01

**Overall status: act.** Synthetic data; every number illustrates the method.

## Triggers

| Check | Value | Review at | Act at | Status | Note |
|---|---|---|---|---|---|
| PSI of the grade mix | 0.005 | 0.100 | 0.250 | ok |  |
| Largest variable PSI (CSI) | 0.006 | 0.100 | 0.250 | ok | bureau_score |
| Gini drop against development, in points | +8.2 | +5.0 | +10.0 | review | on ever30_m3, 2024-08 to 2024-10 |
| Grades failing the Jeffreys test | - | 2 | 3 | n/a | no live vintage at MOB 12 yet |
| Early indicators above the band (FPD30, Ever30 MOB 3) | 2 | 1 | 2 | act | 2 means two vintages in a row |
| Hosmer-Lemeshow p-value | - | 0.050 | 0.010 | n/a | no live vintage at MOB 12 yet |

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
| 2024-08 | fpd30 | 1218 | 1.65% | 1.89% | 2.37% |  |
| 2024-08 | ever30_m3 | 1218 | 3.22% | 3.20% | 4.21% |  |
| 2024-09 | fpd30 | 1213 | 1.65% | 2.14% | 2.37% |  |
| 2024-09 | ever30_m3 | 1213 | 3.22% | 3.96% | 4.21% |  |
| 2024-10 | fpd30 | 1183 | 1.66% | 2.20% | 2.39% |  |
| 2024-10 | ever30_m3 | 1183 | 3.23% | 5.07% | 4.23% | yes |
| 2024-11 | fpd30 | 1224 | 1.69% | 2.78% | 2.41% | yes |

## Discrimination on the latest readable vintages

| Indicator | Vintages | Loans | Events | Gini | Gini in development | Drop (points) |
|---|---|---|---|---|---|---|
| fpd30 | 2024-09 to 2024-11 | 3620 | 86 | 0.266 | 0.305 | +3.9 |
| ever30_m3 | 2024-08 to 2024-10 | 3614 | 147 | 0.220 | 0.302 | +8.2 |
| ever30_m6 | 2024-07 to 2024-07 | 1265 | 79 | 0.207 | 0.314 | +10.7 |

## Calibration on the matured live vintages

No live vintage has reached month 12 yet: the early indicators lead.
