"""Raw bureau history behind the application: inquiries and monthly tradeline snapshots.

A lender does not receive ``inquiries_90d`` or ``revolving_utilization`` ready-made. It
receives events and snapshots, and builds the variables itself. This module draws those raw
tables for the same applicants as :func:`pdscore.data.generate_applications`:

* ``applications``: one row per application with its ``application_date`` (a day inside the
  vintage month).
* ``inquiries``: one row per credit inquiry with its date, from 12 months before the
  application to 2 months after. The last 90 days before the application add up exactly to
  ``inquiries_90d``. The lender's own inquiry falls on the application date, and the
  inquiries after it are what the applicant did next: neither was known at the decision.
* ``bureau_monthly``: one row per applicant and reference month, from 12 months before the
  application month to 2 months after, with the revolving limit and balance and the worst
  delinquency bucket across tradelines (0 current to 4 for 90+). The month before the
  application holds exactly ``revolving_utilization``. Thin-file applicants have no rows.

**What the history carries.** Part of the default risk is a shock the application snapshot
does not show (``Latent.shock``). In the history it moves three things, each with its own
noise: utilization climbs over the last months, inquiries bunch up in the last 90 days
against the 9 months before, and recent delinquency shows up on other tradelines. Variables
built from the trajectory can recover part of it; the snapshot cannot.

**What leaks.** The rows after the application reflect the outcome: applicants who go on to
default shop for more credit, run their cards up and fall behind elsewhere. A variable that
reads them looks excellent in development and is not available when the decision is made.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import polars as pl

from pdscore.data import LegacyPolicy, _draw, _sigmoid

#: Months of bureau history before the application month, and months recorded after it.
HISTORY_MONTHS = 12
AFTER_MONTHS = 2
#: Days of inquiry history before the application, and days recorded after it.
HISTORY_DAYS = 365
AFTER_DAYS = 60

_SEVERITY = np.array([0.60, 0.25, 0.10, 0.05])  # 1-30, 31-60, 61-90, 90+ when late


@dataclass(frozen=True)
class History:
    applications: pl.DataFrame
    inquiries: pl.DataFrame
    bureau_monthly: pl.DataFrame


def generate_history(
    n: int = 72_000,
    seed: int = 42,
    start: date = date(2023, 1, 1),
    months: int = 24,
    policy: LegacyPolicy | None = None,
) -> History:
    """Raw tables for the applicants of ``generate_applications(n, seed, ...)``."""
    frame, lat = _draw(n, seed, start, months, policy)
    rng = np.random.default_rng([seed, 2])
    ids = frame["application_id"].to_numpy()
    vintages = frame["vintage"].to_list()
    day = rng.integers(0, 28, n)
    app_dates = [v + timedelta(days=int(d)) for v, d in zip(vintages, day, strict=True)]
    r = lat.shock / 0.55  # standardized hidden risk
    outcome_bad = lat.bad & lat.booked  # only booked loans have a known future

    # Inquiries -----------------------------------------------------------------------
    def signal() -> np.ndarray:
        return np.asarray(0.6 * r + 0.8 * rng.normal(size=n), dtype=np.float64)

    r_inq = signal()
    base = np.exp(0.6 - 0.30 * lat.z + 0.25 * (lat.channel == 2))
    older = rng.poisson(3.0 * base * np.exp(-0.45 * r_inq))
    after = rng.poisson(0.3 + 1.2 * outcome_bad)
    recent = lat.inquiries_90d.astype(np.int64)
    rows_id: list[np.ndarray] = []
    rows_days: list[np.ndarray] = []
    rows_source: list[np.ndarray] = []
    for count, low, high, source in (
        (recent, 1, 90, "market"),
        (older, 91, HISTORY_DAYS, "market"),
        (after, -AFTER_DAYS, -1, "market"),
        (np.ones(n, dtype=np.int64), 0, 0, "own"),
    ):
        idx = np.repeat(np.arange(n), count)
        rows_id.append(idx)
        rows_days.append(rng.integers(low, high + 1, len(idx)))
        rows_source.append(np.full(len(idx), source))
    idx = np.concatenate(rows_id)
    days_before = np.concatenate(rows_days)
    app_day = np.asarray(app_dates, dtype="datetime64[D]")
    inquiries = pl.DataFrame(
        {
            "application_id": ids[idx],
            "inquiry_date": app_day[idx] - days_before.astype("timedelta64[D]"),
            "source": np.concatenate(rows_source),
        }
    ).sort("application_id", "inquiry_date")

    # Monthly bureau snapshots ----------------------------------------------------------
    r_util, r_del = signal(), signal()
    has_file = ~lat.thin
    has_card = has_file & ~np.isnan(lat.utilization)
    limit = np.where(
        has_card, np.round(rng.lognormal(np.log(4_000) + 0.30 * lat.z, 0.5, n), -2), np.nan
    )
    slope = 0.012 * r_util  # utilization change per month toward the application
    k = np.arange(-AFTER_MONTHS, HISTORY_MONTHS + 1)  # months before the application month
    util = lat.utilization[:, None] - slope[:, None] * (k[None, :] - 1)
    util = util + rng.normal(0.0, 0.03, (n, len(k))) * (k[None, :] != 1)
    util = util + 0.15 * outcome_bad[:, None] * (k[None, :] <= 0)
    util = np.clip(util, 0.0, 1.5)
    weight = np.select([k <= 3, k <= 6], [1.0, 0.6], 0.3)
    p_late = _sigmoid(-4.0 - 0.7 * lat.z[:, None] + 0.7 * r_del[:, None] * weight[None, :])
    p_late = np.where(k[None, :] <= 0, np.maximum(p_late, 0.35 * outcome_bad[:, None]), p_late)
    late = rng.random((n, len(k))) < p_late
    severity = 1 + np.searchsorted(np.cumsum(_SEVERITY), rng.random((n, len(k))), side="right")
    worst = np.where(late, np.minimum(severity, 4), 0)

    keep = np.flatnonzero(has_file)
    # The application date falls inside its vintage month, so months count from the vintage.
    vintage_month = np.asarray(vintages, dtype="datetime64[M]")
    ref = (vintage_month[keep][:, None] - k[None, :].astype("timedelta64[M]")).astype(
        "datetime64[D]"
    )
    m = len(k)
    card = has_card[keep]
    lim = np.repeat(limit[keep], m)
    bal = np.where(np.repeat(card, m), np.round(util[keep].ravel() * lim, 2), np.nan)
    bureau = pl.DataFrame(
        {
            "application_id": np.repeat(ids[keep], m),
            "reference_month": ref.ravel(),
            "revolving_limit": lim,
            "revolving_balance": bal,
            "worst_dpd_bucket": worst[keep].ravel().astype(np.int64),
        },
        nan_to_null=True,
    ).sort("application_id", "reference_month")

    applications = pl.DataFrame(
        {"application_id": ids, "application_date": app_dates, "vintage": vintages}
    )
    return History(applications, inquiries, bureau)
