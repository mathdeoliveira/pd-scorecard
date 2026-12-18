-- Ever 30, ever 90 and over 90 by vintage and month on book, from the monthly history.
-- "Ever X at MOB k": more than X days late at any month end up to k (a running maximum).
-- "Over X at MOB k": more than X days late at the end of month k.

WITH running AS (
    SELECT
        a.vintage,
        p.application_id,
        p.mob,
        p.dpd_bucket,
        MAX(p.dpd_bucket) OVER (
            PARTITION BY p.application_id
            ORDER BY p.mob
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS worst_so_far
    FROM performance AS p
    JOIN applications AS a USING (application_id)
)
SELECT
    vintage,
    mob,
    AVG(CASE WHEN worst_so_far >= 2 THEN 1.0 ELSE 0.0 END) AS ever30,
    AVG(CASE WHEN worst_so_far >= 4 THEN 1.0 ELSE 0.0 END) AS ever90,
    AVG(CASE WHEN dpd_bucket >= 4 THEN 1.0 ELSE 0.0 END) AS over90
FROM running
GROUP BY vintage, mob
ORDER BY vintage, mob;
