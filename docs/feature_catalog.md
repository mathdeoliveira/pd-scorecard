# Feature catalog

Variables built from the raw bureau history (`pdscore/features.py`, and the same in `pdscore/sql/features.sql`). Synthetic data.

**Available at the decision:** inquiries strictly before the application date (the lender's own inquiry, on that date, is out); bureau months whose reference month ended before the application month. Windows run back from the application date. Thin-file applicants have no bureau rows, so their bureau variables are missing and get a bin of their own.

IV on the train sample. *IV if leaky* is the same variable built from the whole table, including what happened after the decision: the gap is the leak.

| Variable | Source | Window | Definition | Missing | IV | IV if leaky | In v2 |
|---|---|---|---|---|---|---|---|
| `inq_30d` | inquiries | 30 days | inquiries in the 30 days before | 0% | 0.034 | 1.192 | yes |
| `inq_180d` | inquiries | 180 days | inquiries in the 180 days before | 0% | 0.036 | 0.426 |  |
| `inq_365d` | inquiries | 365 days | inquiries in the 365 days before | 0% | 0.020 | 0.178 |  |
| `inq_recent_share` | inquiries | 90 / 365 days | share of the year's inquiries made in the last 90 days | 0% | 0.059 | 0.311 |  |
| `util_avg_3m` | bureau_monthly | 3 months | mean revolving balance over limit, last 3 months | 37% | 0.096 | 0.771 |  |
| `util_avg_12m` | bureau_monthly | 12 months | mean revolving balance over limit, last 12 months | 37% | 0.076 | 0.129 |  |
| `util_max_12m` | bureau_monthly | 12 months | highest revolving balance over limit, last 12 months | 37% | 0.068 | 0.427 |  |
| `util_trend_6m` | bureau_monthly | 6 months | mean utilization of months 1-3 minus months 4-6 | 37% | 0.083 | 2.972 |  |
| `balance_growth_6m` | bureau_monthly | 6 months | revolving balance last month over 6 months ago, minus 1 | 38% | 0.086 | 2.027 | yes |
| `worst_dpd_3m` | bureau_monthly | 3 months | worst delinquency bucket on any tradeline, last 3 months | 21% | 0.051 | 1.980 |  |
| `worst_dpd_12m` | bureau_monthly | 12 months | worst delinquency bucket on any tradeline, last 12 months | 21% | 0.079 | 1.332 |  |
| `months_since_delinquent` | bureau_monthly | 12 months | months since the last month late on any tradeline | 81% | 0.027 | 1.558 | yes |
| `delinquent_months_12m` | bureau_monthly | 12 months | months late on any tradeline, last 12 months | 21% | 0.079 | 1.317 |  |
