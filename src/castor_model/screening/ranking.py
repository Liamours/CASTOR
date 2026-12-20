"""Paired seasonal rankings. Last axis always follows ascending numeric ID."""

import warnings

import numpy as np
from scipy.stats import rankdata


def median(a, axis=0):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered")
        return np.nanmedian(a, axis=axis)


def rmse(delta):
    return np.sqrt(np.mean(np.square(delta)))


def ranks(a):
    assert np.isfinite(a).all()
    lo = rankdata(-a, method="min", axis=-1).astype(np.intp)
    hi = rankdata(-a, method="max", axis=-1).astype(np.intp)
    order = np.argsort(-a, axis=-1, kind="stable")
    return (lo + hi) / 2, lo, hi, order.argsort(axis=-1) + 1


def comparison(left, right):
    x, y = ranks(left)[0], ranks(right)[0]
    return dict(
        spearman=float(np.corrcoef(x, y)[0, 1])
        if x.size and np.ptp(x) and np.ptp(y)
        else None,
        median_absolute_shift=float(np.median(abs(x - y))) if x.size else None,
    )


def ids_text(ids):
    return "|".join(map(str, ids))


def ties(ids, lo, hi, k):
    crossing = (lo <= k) & (hi > k)
    return ids_text(ids[crossing]), int(
        k - lo[crossing][0] + 1
    ) if crossing.any() else 0


def overlaps(ids, left, right):
    _, a, b, x = ranks(left)
    _, c, d, y = ranks(right)
    for k in range(1, len(ids)):
        leave = ids[(x <= k) & (y > k)]
        enter = ids[(x > k) & (y <= k)]
        lt, ls = ties(ids, a, b, k)
        rt, rs = ties(ids, c, d, k)
        yield dict(
            k=k,
            shared=k - len(leave),
            fraction=1 - len(leave) / k,
            replaced=len(leave),
            leaving=ids_text(leave),
            entering=ids_text(enter),
            left_ties=lt,
            left_places=ls,
            right_ties=rt,
            right_places=rs,
        )
