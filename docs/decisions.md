# Decision log

| ID | Stage | Decision | Why | Evidence |
|---|---|---|---|---|
| D01 | data | Target: 90+ days past due within 12 months on book | Booked loans only (the only ones with an outcome); last 6 vintages held out of time. | train=19128, test=8153, oot=8943 |
| D02 | selection | Keep debt_to_income despite low IV | Required by the credit policy (affordability). It still has to pass the correlation and sign checks. | debt_to_income IV=0.014 |
| D03 | selection | Drop 7 weak variable(s): negative_records, term_months, active_loans, months_at_job, housing, channel, requested_amount | Information value below 0.02: too little separation to earn a place. | negative_records IV=0.000, term_months IV=0.000, active_loans IV=0.004, months_at_job IV=0.016, housing IV=0.017, channel IV=0.018, requested_amount IV=0.018 |
| D04 | selection | Drop registry_past_due_ratio (correlated with credit_history_months) | WoE correlation above 0.6; the stronger variable stays. | r=0.64; IV registry_past_due_ratio=0.058, credit_history_months=0.059 |
| D05 | fit | Scorecard with 7 variables | Logistic regression on WoE (L2, alpha=1.0); all coefficients negative as required. | bureau_score=-0.751, revolving_utilization=-0.574, inquiries_90d=-0.625, credit_history_months=-0.611, monthly_income=-0.557, employment=-1.000, debt_to_income=-0.712 |
| D06 | calibration | Platt scaling on the test sample | The scorecard is fitted on train; the slope and level are re-estimated on data it did not see. | intercept=-0.015, slope=0.981 |
| D07 | calibration | Anchor the PD to the development central tendency | Average of the vintage bad rates, each vintage weighted equally, so the PD does not follow only the latest months. | central tendency=8.43%; intercept shift=-0.012 |
| D08 | challengers | Acceptance rule fixed before scoring the challengers | OOT Gini gain over the champion with the 95% paired-bootstrap interval entirely above +0.00 and an OOT log-loss gain whose interval is entirely above zero. Otherwise the champion stays: simpler and explainable. | challengers: logistic_raw, boosting_monotone, boosting_free |
| D09 | challengers | logistic_raw: passes the rule | Logistic regression on all raw features (one-hot, missing flags, standardized). Next step: independent validation before it replaces the champion. | OOT Gini 0.329; gain +0.022 [+0.007, +0.036]; log-loss gain +0.0024 [+0.0009, +0.0037] |
| D10 | challengers | boosting_monotone: rejected | Gradient boosting with monotonic constraints taken from the binning | OOT Gini 0.314; gain +0.007 [-0.010, +0.022]; log-loss gain +0.0004 [-0.0013, +0.0020] |
| D11 | challengers | boosting_free: rejected | Gradient boosting without constraints | OOT Gini 0.308; gain +0.001 [-0.017, +0.018]; log-loss gain +0.0001 [-0.0017, +0.0020] |
