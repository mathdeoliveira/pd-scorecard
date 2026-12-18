-- Modeling table for the application PD: one row per booked loan, features as of the
-- application, target read from the monthly performance history.
--
-- Inputs
--   applications(application_id, vintage, <features>, approved_legacy, booked, ...)
--   performance(application_id, mob, dpd_bucket)   -- 0 current, 1 1-30, 2 31-60, 3 61-90, 4 90+
-- Parameter
--   $oot_start: first vintage of the out-of-time window
--
-- Target: bad_12m = reached 90+ days past due (bucket 4) at any month end up to MOB 12.

WITH first_90 AS (
    SELECT application_id, MIN(mob) AS mob_bad
    FROM performance
    WHERE dpd_bucket = 4 AND mob <= 12
    GROUP BY application_id
),
first_payment AS (
    -- FPD30: the first installment is late at MOB 1 and still unpaid, 31+ days, at MOB 2.
    SELECT
        application_id,
        MAX(CASE WHEN mob = 1 THEN dpd_bucket END) AS bucket_m1,
        MAX(CASE WHEN mob = 2 THEN dpd_bucket END) AS bucket_m2
    FROM performance
    GROUP BY application_id
),
observed AS (
    -- A loan enters only with its 12 months of history: the target is fully observed.
    SELECT application_id
    FROM performance
    GROUP BY application_id
    HAVING COUNT(DISTINCT mob) = 12
)
SELECT
    a.* EXCLUDE (approved_legacy, booked),
    f.mob_bad IS NOT NULL AS bad_12m,
    f.mob_bad,
    (p.bucket_m1 >= 1 AND p.bucket_m2 >= 2) AS fpd30,
    CASE WHEN a.vintage >= $oot_start THEN 'oot' ELSE 'development' END AS sample
FROM applications AS a
JOIN observed AS o USING (application_id)
JOIN first_payment AS p USING (application_id)
LEFT JOIN first_90 AS f USING (application_id)
WHERE a.booked
ORDER BY a.application_id;
