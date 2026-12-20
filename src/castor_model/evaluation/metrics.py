"""Decision metrics for paired, finite lists. Exact ties and stable numeric keys."""

import numpy as np
from scipy.stats import rankdata


def membership(x, k):
    assert x.ndim == 1 and 0 < k <= len(x) and np.isfinite(x).all()
    cut = np.partition(x, -k)[-k]
    top = x > cut
    tie = x == cut
    return top + tie * ((k - top.sum()) / tie.sum())


def extreme(a, b, k, sign):
    # For maximum overlap, spend A's tie slots on B's fixed members first, then its
    # tie set, then nonmembers. Reverse that order for minimum. Resolve B last.
    first = np.lexsort((sign * b, -a))[:k]
    inside = np.zeros(len(a), bool)
    inside[first] = True
    second = np.lexsort((sign * inside, -b))[:k]
    return int(inside[second].sum())


def score(ids, y, p, k):
    ids = np.asarray(ids)
    assert len(ids) == len(y) == len(p) == len(set(ids))
    left = np.lexsort((ids, -y))[:k]
    right = np.lexsort((ids, -p))[:k]
    obs, pred = membership(y, k), membership(p, k)
    lo, hi = extreme(obs, pred, k, 1), extreme(obs, pred, k, -1)
    shared = len(set(left) & set(right))
    fraction = obs @ pred
    assert lo <= shared <= hi and lo - 1e-9 <= fraction <= hi + 1e-9
    y_rank = rankdata(-y)
    p_rank = rankdata(-p)
    rho = (
        np.corrcoef(y_rank, p_rank)[0, 1]
        if np.ptp(y_rank) and np.ptp(p_rank)
        else np.nan
    )
    return dict(
        n=len(y),
        k=k,
        shared=shared,
        lower=lo,
        upper=hi,
        fractional=fraction,
        observed_boundary=np.count_nonzero((obs > 0) & (obs < 1)),
        predicted_boundary=np.count_nonzero((pred > 0) & (pred < 1)),
        uniform=k * k / len(ids),
        loss=y[left].mean() - y[right].mean(),
        bias=(p - y).mean(),
        rmse=np.mean((p - y) ** 2) ** 0.5,
        mae=abs(p - y).mean(),
        spearman=rho,
        observed_ids="|".join(map(str, ids[left])),
        predicted_ids="|".join(map(str, ids[right])),
    )
