"""Historical thermal summaries over a rolling window."""

import numpy as np


def ticks(count, total):
    # LCM(5,6,7,8,9). Sums and central pairs stay exact below 2**53.
    assert np.all((count >= 5) & (count <= 9))
    return total * (2520 // count)


def celsius(units):
    return units / 2520 * 0.00341802 + 149.0 - 273.15


def prior(support, year, number_of_sites):
    training = support[
        (support.year < year) & (support.year >= year - 3) & support.exact_c.notna()
    ].copy()
    assert sorted(training.year.unique()) == list(range(year - 3, year))
    assert training.date.max() < str(year)
    daily = training.groupby("date").id.transform("size")
    complete = training[daily == number_of_sites].copy()
    summary = training.groupby("id").ticks.agg(["count", "median"])
    summary["median"] = celsius(summary["median"])
    summary["complete_median"] = celsius(complete.groupby("id").ticks.median())
    summary["complete_mean"] = celsius(complete.groupby("id").ticks.mean())
    assert len(summary) == number_of_sites and np.isfinite(summary.to_numpy()).all()
    summary["year"] = year
    summary["complete_dates"] = complete.date.nunique()
    return summary.reset_index()
