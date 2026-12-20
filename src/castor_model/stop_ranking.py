"""Paired seasonal rankings. Last axis always follows ascending numeric ID."""

import warnings

import numpy as np
from scipy.stats import rankdata

from castor_model.heat_baseline import st_b10_dn_to_celsius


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


def indices(dates, cfg):
    rng = np.random.Generator(np.random.PCG64(cfg["seed"]))
    strata = np.array([d[:7] for d in dates])
    return np.column_stack(
        [
            rng.choice(g, (cfg["draws"], g.size))
            for s in np.unique(strata)
            if (g := np.flatnonzero(strata == s)).size
        ]
    )


def resample(cube, draws):
    """Return complete samples only, plus a per-attempt support mask."""
    samples = np.concatenate(
        [
            median(cube[chunk], 1)
            for chunk in np.array_split(draws, max(1, len(draws) // 50))
        ]
    )
    complete = np.isfinite(samples).all(axis=(1, 2))
    return samples[complete].transpose(0, 2, 1), complete, np.isnan(samples).any(axis=2)


def frequencies(positions):
    n = positions.shape[1]
    return np.array(
        [np.bincount(r, minlength=n + 1)[1:].cumsum() / len(r) for r in positions.T]
    )


def fractional(lo, hi):
    """Equal expected credit for possible positions. No identifier enters this statistic."""
    n = lo.shape[1]
    rows = []
    for a, b in zip(lo.T, hi.T):
        w = 1 / (b - a + 1)
        diff = np.bincount(a, weights=w, minlength=n + 2) - np.bincount(
            b + 1, weights=w, minlength=n + 2
        )
        rows.append(np.cumsum(np.cumsum(diff[1 : n + 1])) / len(a))
    return np.clip(np.round(rows, 12), 0, 1)


def later_status(ident, later, observed):
    return dict(
        later_rank=later.get(ident),
        later_missing=int(ident not in observed),
        later_comparable=int(ident in later),
    )


def replacements(positions, reference):
    shared = np.maximum(positions, reference)
    n = len(reference)
    return np.arange(1, n + 1) - np.array(
        [np.bincount(r, minlength=n + 1)[1:].cumsum() for r in shared]
    )


def stress(dates, cube, ids, methods, rows, curves):
    base = median(cube)
    years = []
    for kind, groups in (
        ("year", [d[:4] for d in dates]),
        ("month", [d[5:7] for d in dates]),
        ("date", dates),
    ):
        for group in sorted(set(groups)):
            alt = median(cube[np.array(groups) != group])
            ok = np.isfinite(alt).all(axis=1)
            current = np.full_like(base, np.nan)
            for m, method in enumerate(methods):
                x, y = base[ok, m], alt[ok, m]
                current[ok, m] = ranks(y)[0]
                a, b = ranks(x)[0], ranks(y)[0]
                meta = dict(
                    omit=kind,
                    value=group,
                    method=method,
                    n=int(ok.sum()),
                    lost=ids_text(ids[~ok]),
                )
                for j, i in enumerate(ids[ok]):
                    rows.append(
                        dict(
                            **meta,
                            id=i,
                            reference_rank=a[j],
                            rank=b[j],
                            shift=b[j] - a[j],
                        )
                    )
                stats = comparison(x, y)
                for row in overlaps(ids[ok], x, y):
                    curves.append(dict(**meta, **stats, **row))
                if ok.sum() < 2:
                    curves.append(
                        dict(
                            **meta,
                            **stats,
                            **{
                                k: None
                                for k in next(
                                    overlaps(np.arange(2), np.arange(2), np.arange(2))
                                )
                            },
                        )
                    )
            if kind == "year":
                years.append(current)
    return np.array(years)


def summarize(
    name, dates, cube, ids, methods, later, cfg, rows, counts, observed, years=None
):
    draws = indices(dates, cfg)
    samples, good, _ = resample(cube, draws)
    n = int(good.sum())
    info = dict(
        history=name,
        attempts=len(good),
        complete=n,
        max_mcse=0.5 / np.sqrt(n) if n else None,
    )
    base = median(cube)
    for m, method in enumerate(methods):
        key = dict(history=name, method=method, complete=n)
        mid, lo, hi, det = ranks(base[:, m])
        support = np.isfinite(cube[:, :, m]).sum(axis=0)
        freq = neutral = None
        if n:
            r, low, high, pos = ranks(samples[:, m])
            pct = np.percentile(r, cfg["percentiles"], axis=0, method="linear")
            freq, best, worst = map(frequencies, (pos, low, high))
            neutral = fractional(low, high)
            assert np.allclose(neutral.sum(axis=0), np.arange(1, len(ids) + 1))
            changes = replacements(pos, det)
            delta = np.percentile(changes, cfg["percentiles"], axis=0, method="linear")
            assert np.all(worst <= freq) and np.all(freq <= best)
            assert np.allclose(freq.sum(axis=0), np.arange(1, len(ids) + 1))
        for k in range(1, len(ids)):
            counts.append(
                dict(
                    **key,
                    k=k,
                    p05=delta[0, k - 1] if n else None,
                    median=delta[1, k - 1] if n else None,
                    p95=delta[2, k - 1] if n else None,
                    mean=changes[:, k - 1].mean() if n else None,
                )
            )
        for j, ident in enumerate(ids):
            yr = years[:, j, m] if years is not None else np.array([])
            yr = yr[np.isfinite(yr)]
            common = dict(
                **key,
                id=ident,
                support=support[j],
                heat=st_b10_dn_to_celsius(base[j, m]),
                rank=mid[j],
                first=lo[j],
                last=hi[j],
                position=det[j],
                p05=pct[0, j] if n else None,
                median=pct[1, j] if n else None,
                p95=pct[2, j] if n else None,
                omitted_year_min=yr.min() if yr.size else None,
                omitted_year_max=yr.max() if yr.size else None,
                omitted_years_ranked=yr.size,
                **later_status(ident, later, observed),
            )
            for k in range(1, len(ids)):
                rows.append(
                    dict(
                        **common,
                        k=k,
                        fractional=neutral[j, k - 1] if n else None,
                        inclusion=freq[j, k - 1] if n else None,
                        favorable=best[j, k - 1] if n else None,
                        unfavorable=worst[j, k - 1] if n else None,
                    )
                )
    return info, freq, neutral
