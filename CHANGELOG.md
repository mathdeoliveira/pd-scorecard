# Changelog

## 0.4.0 (2026-12)

- Raw bureau history (`pdscore.history.generate_history`): dated inquiries and monthly
  bureau snapshots (revolving limit and balance, worst delinquency across tradelines) for
  the same applicants, from 12 months before the application to 2 months after. It rebuilds
  `inquiries_90d` and `revolving_utilization` exactly, and part of the default shock that no
  application variable explains moves it. The application data are unchanged.
- Feature engineering as of the application date (`pdscore.features`): 13 variables
  (inquiry windows, utilization averages, maximum and trend, balance growth, worst and
  recent delinquency), the same in SQL (`sql/features.sql`) and tested row by row, plus a
  test that floods the tables with post-decision records and checks nothing moves.
- Scorecard v2 on the application and engineered variables, judged against the production
  scorecard by the challengers' rule, and a leakage check: the same variables built from
  the whole table, measured in development and on what production sees.
- Feature catalog (`docs/feature_catalog.md`, also written by `pdscore build --out`).

## 0.3.0 (2026-12)

- Population and target study (`pdscore.target`): population funnel from applications to
  the modeling sample, point of no return (how many loans 30+, 60+ and 90+ go on to 90+),
  maturity curve and monthly hazard, five alternative targets with the scorecard refitted on
  each, and the indeterminates test. The candidate targets are also written in SQL
  (`sql/target_definitions.sql`) and tested against Python. Two new decisions in the log.
- Monthly monitoring report (`pdscore.monitoring`, `pdscore monitor --as-of YYYY-MM`):
  PSI of the grade mix and CSI of every variable on the month's applicants, early indicators
  of the live vintages against the expected band, Gini on the latest readable vintages,
  Jeffreys and Hosmer-Lemeshow on the matured ones, and each trigger of the model card with a
  status. `--history` shows every trigger month by month from go-live.
- Model card: why 90 days and 12 months, the alternatives table, the CSI trigger and how to
  run the monitoring.
- README organized by the model life cycle.

## 0.2.0 (2026-12)

- Challengers: LightGBM, XGBoost and CatBoost with monotonic constraints from the binning,
  next to the scikit-learn ones; early stopping on a slice of train only.
- Statistical reading of the scorecard: unpenalized binomial GLM (statsmodels) with Wald and
  likelihood-ratio tests, confidence intervals and VIF; Hosmer-Lemeshow test by PD decile on
  the test sample and out of time.
- Reason codes against TreeSHAP of the LightGBM challenger: global importance and agreement
  of the top reasons on the out-of-time declines; new chart and app panel.
- Target and vintage curves in SQL (`src/pdscore/sql/`, DuckDB) from raw `applications` and
  `performance` tables, tested row by row against the Python pipeline.
- Model card generated from the study for every version (`docs/model_card.md`,
  `pdscore build --out`).
- MLflow tracking (`pdscore build --mlflow`): run per study, nested runs per challenger, the
  model logged as a pyfunc and reloaded to measure serving parity.
- New optional extras: `sql` (DuckDB, PyArrow) and `tracking` (MLflow). LightGBM, XGBoost,
  CatBoost and statsmodels are now core dependencies.

## 0.1.0 (2026-12)

First public version.

- Synthetic personal-loan applications over 24 vintages, with channel drift, a downturn,
  selection by a legacy policy and the true PD kept for evaluation only.
- Monotonic WoE binning, IV and correlation selection, sign check, points scaling.
- Platt calibration anchored to the development central tendency; master scale A to G.
- Validation: Gini and KS with bootstrap intervals, Brier, log-loss, Jeffreys test by
  grade, PSI, Gini by vintage.
- Machine-learning challengers judged by a rule logged before scoring.
- Business impact: strategy curve, swap set, approval at equal risk, cut-off at maximum KS
  against the cut-off with the best simulated result, break-even rate and expected loss by
  grade; stability across 20 synthetic datasets.
- Portfolio performance: monthly delinquency buckets for the first 12 months on book, FPD30,
  Ever and Over 30/60/90 by month on book, vintage report and curves, roll-rate matrix as a
  Markov chain with an out-of-time backtest.
- Provisions (PDD) by stage, simplified from IFRS 9 and CMN Resolution 4,966: 12-month PD
  in stage 1, lifetime PD from roll rates in stage 2, PD 1 in stage 3.
- Bottom line: revenue, credit loss and result per 100 lent, current policy against the
  scorecard at the same volume and at the same risk; shown first in the README and the app.
- Backtest before and after the model on the same vintages (FPD30, Ever/Over, PDD, result),
  against the bureau cut to the same volume; early warning by vintage from a rate card by
  grade; calibrated against re-calibrated PD (matured window and early read); outlook table
  with alert levels; policy segments from a constrained tree with segment monitoring.
- Reason codes, template and Claude writers (English and Brazilian Portuguese), replay of
  recorded answers, faithfulness check and planted-error test of the check.
- Streamlit interface: model, calibration and price, portfolio and provisions, backtest and
  outlook, business impact and policy segments, explain a decision.
- CLI `pdscore`, case study script, CI on Python 3.12 and 3.13.
