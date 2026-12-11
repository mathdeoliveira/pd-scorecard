# Decision log

| ID | Stage | Decision | Why | Evidence |
|---|---|---|---|---|
| D01 | data | Target: 90+ days past due within 12 months on book | Booked loans only (the only ones with an outcome); last 6 vintages held out of time. | train=19121, test=8150, oot=8949 |
| D02 | selection | Drop 5 weak variable(s): negative_records, term_months, active_loans, housing, requested_amount | Information value below 0.02: too little separation to earn a place. | negative_records IV=0.000, term_months IV=0.000, active_loans IV=0.008, housing IV=0.011, requested_amount IV=0.013 |
| D03 | selection | Drop registry_past_due_ratio (correlated with credit_history_months) | WoE correlation above 0.6; the stronger variable stays. | r=0.86; IV registry_past_due_ratio=0.059, credit_history_months=0.077 |
| D04 | fit | Scorecard with 9 variables | Logistic regression on WoE (L2, alpha=1.0); all coefficients negative as required. | bureau_score=-0.719, inquiries_90d=-0.611, revolving_utilization=-0.524, credit_history_months=-0.614, employment=-1.010, months_at_job=-0.635, monthly_income=-0.578, debt_to_income=-0.724, channel=-0.668 |
| D05 | calibration | Platt scaling on the test sample | The scorecard is fitted on train; the slope and level are re-estimated on data it did not see. | intercept=-0.403, slope=0.833 |
| D06 | calibration | Anchor the PD to the development central tendency | Average of the vintage bad rates, each vintage weighted equally, so the PD does not follow only the latest months. | central tendency=8.36%; intercept shift=+0.016 |
| D07 | challengers | Acceptance rule fixed before scoring the challengers | OOT Gini gain over the champion with the 95% paired-bootstrap interval entirely above +0.00 and an OOT log-loss gain whose interval is entirely above zero. Otherwise the champion stays: simpler and explainable. | challengers: logistic_raw, boosting_monotone, boosting_free |
| D08 | challengers | logistic_raw: passes the rule | Logistic regression on all raw features (one-hot, missing flags, standardized). Next step: independent validation before it replaces the champion. | OOT Gini 0.341; gain +0.015 [+0.001, +0.028]; log-loss gain +0.0015 [+0.0002, +0.0029] |
| D09 | challengers | boosting_monotone: rejected | Gradient boosting with monotonic constraints taken from the binning | OOT Gini 0.319; gain -0.008 [-0.020, +0.007]; log-loss gain -0.0013 [-0.0027, +0.0001] |
| D10 | challengers | boosting_free: rejected | Gradient boosting without constraints | OOT Gini 0.308; gain -0.018 [-0.035, -0.003]; log-loss gain -0.0023 [-0.0038, -0.0008] |
