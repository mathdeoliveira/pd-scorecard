# Changelog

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
