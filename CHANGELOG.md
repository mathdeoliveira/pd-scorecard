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
- Business impact: strategy curve, swap set, approval at equal risk, break-even rate and
  expected loss by grade; stability across 20 synthetic datasets.
- Reason codes, template and Claude writers (English and Brazilian Portuguese), replay of
  recorded answers, faithfulness check and planted-error test of the check.
- Streamlit interface: model, calibration and price, business impact, explain a decision.
- CLI `pdscore`, case study script, CI on Python 3.12 and 3.13.
