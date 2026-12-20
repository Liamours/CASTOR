"""Spatial partitions and tabular regression benchmarks."""

import numpy as np

models = ("ols", "boost", "enhanced", "context_boost", "tabicl")


def partitions(a, design, *, block_columns, folds=5):
    f = a["fold"]
    stops = a["target"]
    good = stops >= 0
    for i in range(folds if design == "rotation" else 1):
        where = good.copy()
        if design == "rotation":
            where[good] = f[stops[good]] == i
            val = f == (i + 1) % folds
            train = (f != i) & ~val
        elif design == "district":
            train = a["eligible"] & (f != 0)
            val = a["eligible"] & (f == 0)
        else:
            raise ValueError("Unknown split")
        if not where.any():
            continue
        target, join = np.unique(stops[where], return_inverse=True)
        sets = [set(a["block"][ix]) for ix in [train, val, target]]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        if design == "district":
            blocks = np.array(sorted(sets[0] | sets[1]))
            near = np.array(sorted(sets[2]))
            assert (
                (np.abs(blocks[:, None] // block_columns - near // block_columns) > 1)
                | (np.abs(blocks[:, None] % block_columns - near % block_columns) > 1)
            ).all()
        yield i, np.flatnonzero(train), np.flatnonzero(val), target, where, join


def predict_tree(x, y, train, val, target, seed, params, signs):
    import lightgbm as lgb

    settings = params["monotonic_lightgbm"].copy()
    patience = settings.pop("early_stopping_rounds")
    constraints = signs + [0] * (x.shape[1] - len(signs))
    reg = lgb.LGBMRegressor(
        **settings,
        monotone_constraints=constraints,
        n_jobs=2,
        random_state=seed,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )
    reg.fit(
        x[train],
        y[train],
        eval_set=[(x[val], y[val])],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(patience, verbose=False, first_metric_only=True)],
    )
    return reg.booster_.predict(x[target], num_threads=2), reg.best_iteration_


def predict_ols(x, y, train, target):
    from sklearn.linear_model import LinearRegression

    x = x.astype(np.float64)
    center, scale = x[train].mean(0), x[train].std(0)
    if not np.all(scale > 0):
        raise ValueError("Degenerate training features")
    reg = LinearRegression().fit(
        (x[train] - center) / scale, y[train].astype(np.float64)
    )
    assert reg.rank_ == x.shape[1]
    return reg.predict((x[target] - center) / scale)


def tabular(
    a, parts, *, seeds, params, signs, context_size, model_path, ensemble, device="cuda"
):
    from tabicl import TabICLRegressor

    x, y = a["features"], a["observed"]
    full = np.column_stack([x, a["extra"]])
    p = {
        m: np.full(
            (len(seeds) if m in ("context_boost", "tabicl") else 1, len(a["target"])),
            np.nan,
        )
        for m in models
    }
    for i, train, val, test, where, join in parts:
        p["ols"][0, where] = predict_ols(x, y, train, test)[join]
        for m, features in [("boost", x), ("enhanced", full)]:
            z, _ = predict_tree(features, y, train, val, test, seeds[0], params, signs)
            p[m][0, where] = z[join]
        for j, seed in enumerate(seeds):
            context = np.random.default_rng(seed + i * 100).choice(
                train, context_size, replace=False
            )
            z, _ = predict_tree(x, y, context, val, test, seed, params, signs)
            p["context_boost"][j, where] = z[join]
            reg = TabICLRegressor(
                model_path=model_path,
                allow_auto_download=False,
                n_estimators=ensemble,
                random_state=seed,
                device=device,
                batch_size=1,
            )
            reg.fit(x[context], y[context])
            p["tabicl"][j, where] = reg.predict(x[test])[join]
            del reg
    return p
