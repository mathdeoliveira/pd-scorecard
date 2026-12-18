-- Engineered variables from the raw bureau history, as of the application date.
--
-- Inputs
--   applications(application_id, application_date, vintage)
--   inquiries(application_id, inquiry_date, source)
--   bureau_monthly(application_id, reference_month, revolving_limit, revolving_balance,
--                  worst_dpd_bucket)
--
-- Point-in-time rule: an inquiry counts only if it happened strictly before the application
-- date (the lender's own inquiry, on that date, is out), and a bureau snapshot counts only if
-- its reference month ended before the application month. Windows run back from the
-- application date. Same definitions as pdscore/features.py, tested row by row.

WITH inq AS (
    SELECT
        i.application_id,
        date_diff('day', i.inquiry_date, a.application_date) AS days
    FROM inquiries AS i
    JOIN applications AS a USING (application_id)
    WHERE i.inquiry_date < a.application_date
),
inq_features AS (
    SELECT
        application_id,
        COUNT(*) FILTER (WHERE days <= 30) AS inq_30d,
        COUNT(*) FILTER (WHERE days <= 90) AS inquiries_90d_rebuilt,
        COUNT(*) FILTER (WHERE days <= 180) AS inq_180d,
        COUNT(*) FILTER (WHERE days <= 365) AS inq_365d
    FROM inq
    GROUP BY application_id
),
snap AS (
    SELECT
        b.application_id,
        date_diff('month', b.reference_month, date_trunc('month', a.application_date)) AS k,
        b.revolving_balance,
        b.revolving_balance / b.revolving_limit AS util,
        b.worst_dpd_bucket
    FROM bureau_monthly AS b
    JOIN applications AS a USING (application_id)
),
bureau_features AS (
    SELECT
        application_id,
        MAX(util) FILTER (WHERE k = 1) AS revolving_utilization_rebuilt,
        AVG(util) FILTER (WHERE k <= 3) AS util_avg_3m,
        AVG(util) AS util_avg_12m,
        MAX(util) AS util_max_12m,
        AVG(util) FILTER (WHERE k <= 3) - AVG(util) FILTER (WHERE k BETWEEN 4 AND 6)
            AS util_trend_6m,
        MAX(revolving_balance) FILTER (WHERE k = 1) AS b1,
        MAX(revolving_balance) FILTER (WHERE k = 6) AS b6,
        MAX(worst_dpd_bucket) FILTER (WHERE k <= 3) AS worst_dpd_3m,
        MAX(worst_dpd_bucket) AS worst_dpd_12m,
        MIN(k) FILTER (WHERE worst_dpd_bucket >= 1) AS months_since_delinquent,
        COUNT(*) FILTER (WHERE worst_dpd_bucket >= 1) AS delinquent_months_12m
    FROM snap
    WHERE k BETWEEN 1 AND 12
    GROUP BY application_id
)
SELECT
    a.application_id,
    COALESCE(i.inq_30d, 0) AS inq_30d,
    COALESCE(i.inq_180d, 0) AS inq_180d,
    COALESCE(i.inq_365d, 0) AS inq_365d,
    CASE WHEN COALESCE(i.inq_365d, 0) > 0
        THEN i.inquiries_90d_rebuilt / i.inq_365d END AS inq_recent_share,
    b.util_avg_3m,
    b.util_avg_12m,
    b.util_max_12m,
    b.util_trend_6m,
    CASE WHEN b.b6 > 0 THEN LEAST(GREATEST(b.b1 / b.b6 - 1, -1.0), 5.0) END
        AS balance_growth_6m,
    b.worst_dpd_3m,
    b.worst_dpd_12m,
    b.months_since_delinquent,
    b.delinquent_months_12m,
    COALESCE(i.inquiries_90d_rebuilt, 0) AS inquiries_90d_rebuilt,
    b.revolving_utilization_rebuilt
FROM applications AS a
LEFT JOIN inq_features AS i USING (application_id)
LEFT JOIN bureau_features AS b USING (application_id)
ORDER BY a.application_id;
