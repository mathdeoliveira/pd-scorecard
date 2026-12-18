# Model card: application PD scorecard, version 0.4.0

Generated from the study on 2026-12-17, synthetic dataset seed 42 (72,000 applications). Every number below comes from synthetic data and illustrates the method; none describes a real lender.

## 1. Model details

| Item | Value |
|---|---|
| Type | Logistic regression on WoE (scorecard with points), L2 alpha 1.0 |
| Output | Score (points), 12-month PD and grade A to G on the master scale |
| Calibration | Platt on the test sample, anchored to the development central tendency (vintages weighted equally) |
| Variables | 7 of 15 candidates: bureau_score, revolving_utilization, inquiries_90d, credit_history_months, monthly_income, employment, debt_to_income |
| Points scale | 600 points at odds 50:1, 20 points to double the odds |
| Code | `pdscore.build_model`; decisions in `docs/decisions.md` |

## 2. Intended use

- **For:** ranking and pricing personal-loan applications at origination, setting the approval cut-off by grade, stage-1 provision input and reason codes for declines.
- **Not for:** behaviour scoring of loans already on book, collections, limit management, other products or populations outside the development window. The PD is a long-run level: for provisions in a downturn, use the re-calibrated level (`recalibrate`).

## 3. Data and target

| Sample | Loans | Vintages | Bad rate |
|---|---|---|---|
| train | 19,128 | 2023-01-01 to 2024-06-01 | 8.4% |
| test | 8,153 | 2023-01-01 to 2024-06-01 | 8.5% |
| out of time | 8,943 | 2024-07-01 to 2024-12-01 | 10.7% |

- **Target:** 90+ days past due at any month end up to month 12 on book (ever 90 at MOB 12). The same definition is written in SQL in `pdscore/sql/modeling_table.sql`; the alternatives below in `pdscore/sql/target_definitions.sql`.
- **Why 90 days:** of the loans 30+ days late by MOB 6, 79% reached 90+ within 12 months (60+: 92%); 90 days is also the default definition of the provision and capital rules.
- **Why 12 months:** a 6-month window catches 52% of the 12-month bads and a 9-month one 80%; 12 months matches the 12-month PD of stage 1.
- **Indeterminates** (30-89 days, never 90+, 3.6% of development) are kept as goods: the model scores every applicant.
- **Population:** booked loans only, the only ones with an outcome. Applications the legacy policy declined have no performance (no reject inference in this version).
- **Split:** the last 6 vintages are out of time; the rest is split at random, 70% train and 30% test.

Alternative targets, each with the scorecard refitted on it (out of time):

| Target | Bad rate (dev) | Bads in train | Gini on itself | Gini on chosen |
|---|---|---|---|---|
| ever 30+ by MOB 12 | 12.0% | 2,304 | 0.324 | 0.315 |
| ever 60+ by MOB 12 | 9.8% | 1,863 | 0.320 | 0.317 |
| ever 90+ by MOB 6 | 4.4% | 837 | 0.285 | 0.299 |
| ever 90+ by MOB 9 | 6.8% | 1,292 | 0.304 | 0.319 |
| ever 90+ by MOB 12 | 8.4% | 1,609 | 0.307 | 0.307 |
| over 90+ by MOB 12 | 6.8% | 1,292 | 0.308 | 0.322 |

## 4. Variables and statistical tests

Production coefficients are L2-penalized; the GLM columns refit the same WoE without penalty (statsmodels) to read significance and redundancy.

| Variable | IV | Coefficient | GLM coef. [95% CI] | Wald p | LR p | VIF |
|---|---|---|---|---|---|---|
| bureau_score | 0.204 | -0.751 | -0.751 [-0.878, -0.623] | 8.3e-31 | 1.1e-32 | 1.13 |
| revolving_utilization | 0.100 | -0.574 | -0.582 [-0.752, -0.413] | 1.8e-11 | 2.8e-11 | 1.13 |
| inquiries_90d | 0.093 | -0.625 | -0.628 [-0.798, -0.457] | 5.3e-13 | 8.2e-13 | 1.07 |
| credit_history_months | 0.059 | -0.611 | -0.613 [-0.827, -0.399] | 2.1e-08 | 2.2e-08 | 1.08 |
| monthly_income | 0.030 | -0.557 | -0.579 [-0.890, -0.267] | 2.7e-04 | 2.3e-04 | 1.04 |
| employment | 0.029 | -1.000 | -1.030 [-1.343, -0.717] | 1.2e-10 | 8.6e-11 | 1.02 |
| debt_to_income | 0.014 | -0.712 | -0.730 [-1.155, -0.306] | 7.5e-04 | 8.1e-04 | 1.01 |

McFadden pseudo R2 0.047; AIC 10,540 on 19,128 loans. Largest gap between the penalized and the GLM coefficients: 0.031.

**Redevelopment candidate.** 13 variables built from the raw bureau history as of the application date (inquiry windows, utilization averages and trends, recent delinquency; catalog in `docs/feature_catalog.md`). The scorecard refitted with them (v2) keeps 3 and reaches an out-of-time Gini of 0.317 against 0.307: gain +0.010 [-0.004, +0.024], below the rule: this version stays.

## 5. Performance

| Sample | Gini [95% CI] | KS | Brier | Bad rate | Mean PD |
|---|---|---|---|---|---|
| train | 0.331 [0.304, 0.355] | 0.247 | 0.0748 | 8.41% | 8.45% |
| test | 0.328 [0.292, 0.371] | 0.242 | 0.0753 | 8.46% | 8.37% |
| oot | 0.307 [0.273, 0.337] | 0.242 | 0.0931 | 10.67% | 8.73% |

- Out-of-time Gini gain over the bureau score alone: +0.055 [+0.028, +0.085] (paired bootstrap).
- PSI of the grade mix, development vs out of time: 0.005.
- Hosmer-Lemeshow by PD decile: test p = 0.642; out of time p = 3.7e-10.
- Jeffreys test by grade, out of time: 2 of 7 grades fail (D, E).

## 6. Challengers

Acceptance rule fixed before scoring: OOT Gini gain and OOT log-loss gain, both with the 95% paired-bootstrap interval above zero.

| Challenger | OOT Gini | Gain [95% CI] | Result |
|---|---|---|---|
| logistic_raw | 0.329 | +0.022 [+0.007, +0.036] | passes: to independent validation |
| boosting_monotone | 0.314 | +0.007 [-0.010, +0.022] | rejected |
| boosting_free | 0.308 | +0.001 [-0.017, +0.018] | rejected |
| lightgbm_monotone | 0.323 | +0.016 [-0.001, +0.029] | rejected |
| xgboost_monotone | 0.322 | +0.015 [-0.001, +0.030] | rejected |
| catboost_monotone | 0.333 | +0.026 [+0.011, +0.040] | passes: to independent validation |

## 7. Explainability

- **Customer reasons:** the scorecard's reason codes (gap to the best bin of each variable), turned into text by a template or by AI under a faithfulness check.
- **Challenger reasons (TreeSHAP, LightGBM):** on 1,586 out-of-time declines, the scorecard's main reason is among the challenger's top 3 drivers in 95% of cases; the top 3 overlap by 78%; the challenger's main driver is a variable the scorecard does not use in 0.1%.

## 8. Limitations

- Synthetic data: the relationships were written by hand and the true PD is known.
- Fitted on booked loans only; the effect of approving the declined is not observed.
- The PD level follows the development window and lags a downturn by about a year (see the Jeffreys and Hosmer-Lemeshow results out of time).
- Economics in the impact study are illustrative (LGD 60%, net margin 20%).

## 9. Monitoring plan

Run monthly with `pdscore monitor --as-of YYYY-MM`: stability, early indicators of the live vintages, Gini on the latest readable vintages and calibration on the matured ones, each against these levels.

| Indicator | Review | Act (re-calibrate or redevelop) |
|---|---|---|
| PSI of the grade mix, development vs month | above 0.10 | above 0.25 |
| PSI of each scorecard variable (CSI) | above 0.10 | above 0.25 |
| Gini, 3 latest readable vintages with 100+ events | 5 points below development | 10 points below |
| Grades failing the Jeffreys test | 2 grades | 3 grades or more |
| Early indicators (FPD30, Ever30 at MOB 3) vs expected band | 1 vintage above | 2 in a row |
| Hosmer-Lemeshow p-value on the latest matured vintages | below 0.05 | below 0.01 |

## 10. Sign-off

| Role | Name | Date |
|---|---|---|
| Model owner |  |  |
| Independent validation |  |  |
| Risk committee |  |  |

Portfolio project: no real sign-off. The table shows where each approval would go.
