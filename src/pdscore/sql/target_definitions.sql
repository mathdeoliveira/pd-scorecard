-- Candidate targets for the application PD, one row per booked loan, read from the monthly
-- delinquency history. Used to compare definitions before choosing one.
--
-- Inputs
--   performance(application_id, mob, dpd_bucket)   -- 0 current, 1 1-30, 2 31-60, 3 61-90, 4 90+
--
-- ever X by MOB k : more than X days past due at any month end up to MOB k
-- over X at MOB k : more than X days past due at the end of MOB k
-- indeterminate   : reached 30+ within 12 months but never 90+ (the grey zone)

WITH observed AS (
    -- Only loans with the whole 12-month window: every target is fully observed.
    SELECT application_id
    FROM performance
    GROUP BY application_id
    HAVING COUNT(DISTINCT mob) = 12
),
worst AS (
    SELECT
        application_id,
        MAX(dpd_bucket) AS worst_m12,
        MAX(CASE WHEN mob <= 6 THEN dpd_bucket END) AS worst_m6,
        MAX(CASE WHEN mob <= 9 THEN dpd_bucket END) AS worst_m9,
        MAX(CASE WHEN mob = 12 THEN dpd_bucket END) AS bucket_m12
    FROM performance
    JOIN observed USING (application_id)
    GROUP BY application_id
)
SELECT
    application_id,
    worst_m12 >= 2 AS ever30_m12,
    worst_m12 >= 3 AS ever60_m12,
    worst_m6 >= 4 AS ever90_m6,
    worst_m9 >= 4 AS ever90_m9,
    worst_m12 >= 4 AS ever90_m12,
    bucket_m12 >= 4 AS over90_m12,
    worst_m12 BETWEEN 2 AND 3 AS indeterminate
FROM worst
ORDER BY application_id;
