"""Forward validation of historical, optical and residual models."""

import numpy as np

from castor_model.benchmarks.history import celsius


def center(x):
    return x - x.mean(axis=-1, keepdims=True)


def design(annual, heat, optical, year):
    prior = (annual < year) & (annual >= year - 3)
    history = heat[prior]
    x = center(celsius(history))
    last = heat[annual == year - 1]
    assert len(history) >= 2 and len(last) > 0
    features = [
        center(celsius(history.mean(0))),
        x.std(0),
        center(celsius(last.mean(0))),
        center(celsius(np.median(history, axis=0))),
    ]
    base = np.column_stack(features)
    current = optical[annual == year]
    return np.concatenate(
        [np.broadcast_to(base, (*current.shape[:2], 4)), current], axis=2
    )


def lgb_predict(x, y, target, leaves, iterations, spec):
    import lightgbm as lgb

    model = lgb.LGBMRegressor(
        objective="regression",
        num_leaves=leaves,
        learning_rate=spec["rate"],
        n_estimators=iterations,
        min_child_samples=spec["minimum_leaf"],
        random_state=42,
        n_jobs=2,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )
    model.fit(x, y)
    v = model.booster_.predict(target.reshape(-1, x.shape[1]), num_threads=2)
    return center(v.reshape(target.shape[:2]))


def residual(x, labels, mask):
    return x[mask].reshape(-1, x.shape[-1]), (labels[mask] - x[mask, :, 0]).ravel()


def fit(year, x, annual, observed, *, spec, weights, device="cuda"):
    from tabicl import TabICLRegressor

    train = annual < year - 1
    valid = annual == year - 1
    test = annual == year
    assert train.any() and valid.any() and test.any()
    assert len(observed) == sum(train | valid) and np.all(
        annual[: len(observed)] < year
    )
    xt, yt = residual(x, observed, np.flatnonzero(train))
    xv = x[valid]
    truth = observed[np.flatnonzero(valid)] - xv[:, :, 0]

    def mse(val):
        return float(np.mean((truth - val) ** 2))

    index = 4 + spec["optical"].index("enhanced")
    blends = [
        dict(weight=w, mse=mse(w * (xv[:, :, index] - xv[:, :, 0])))
        for w in spec["weights"]
    ]
    candidates = [
        dict(leaves=leaves, rounds=t, mse=mse(lgb_predict(xt, yt, xv, leaves, t, spec)))
        for leaves in spec["leaves"]
        for t in spec["iterations"]
    ]
    best = min(candidates, key=lambda e: e["mse"])
    alpha = min(blends, key=lambda e: e["mse"])["weight"]
    xf, yf = residual(x, observed, np.flatnonzero(train | valid))
    query = x[test]
    base = query[:, :, 0]
    optical = query[:, :, index]
    results = dict(
        prior_mean=base,
        prior_median=query[:, :, 3],
        last_year=query[:, :, 2],
        optical=optical,
        blend=base + alpha * (optical - base),
        boost_residual=base
        + lgb_predict(xf, yf, query, best["leaves"], best["rounds"], spec),
    )
    assert len(xf) <= 4096
    seeds = []
    for seed in spec["seeds"]:
        learner = TabICLRegressor(
            model_path=weights,
            allow_auto_download=False,
            random_state=seed,
            n_estimators=spec["ensemble"],
            device=device,
            batch_size=1,
        )
        learner.fit(xf, yf)
        estimates = np.stack([learner.predict(day) for day in query]).astype(float)
        seeds.append(base + center(estimates))
        del learner
    results["tabicl_residual"] = np.mean(seeds, axis=0)
    assert list(results) == spec["outputs"]
    return (
        results,
        np.array(seeds),
        dict(
            train=len(xt),
            validation=truth.size,
            refit=len(xf),
            test=base.size,
            validation_year=year - 1,
            weight=alpha,
            tree=best,
            blend_trials=blends,
            tree_trials=candidates,
        ),
    )
