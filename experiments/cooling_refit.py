"""New fit of the cooling model behind the project effects (Task 4), and a check of the cause.

Same pixels, blocks and folds as Tasks 1 and 4. ``tuned`` keeps the inputs and signs of
``air_cooling_model.Cooling`` and tunes three learners on inner block folds. ``limited forest`` is the
Shandas random forest with the same inputs and no signs.

    python experiments/cooling_refit.py --features features.npz --pixels pixel_table_af.csv \
        --task1 predictions_af.csv --out DIR --stamp YYMMDD
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.dirname(__file__))

from air_cooling_model import DIGITS, SEED, Cooling, columns, signs  # noqa: E402
from air_temperature_model import BLOCK_M, N_BOOT, N_INNER, N_OUTER, RF_GRID, score  # noqa: E402
from castor_model.evaluation.splits import assign_spatial_block_ids, make_spatial_group_kfold  # noqa: E402

GRID = {
    "line": [(a,) for a in np.logspace(-3, 1, 9)],
    "boosted": [(n, leaves, leaf, share) for n in (150, 400) for leaves in (6, 15) for leaf in (40, 120) for share in (0.2, 0.5)],
    "forest": [(m, leaf) for m in (0.15, 0.35, 0.7) for leaf in (2, 8, 25)],
}


class Tuned:
    """Three learners with fixed signs, tuned and weighted on inner block folds."""

    def __init__(self, seed=SEED, chosen=None):
        self.seed, self.chosen = seed, chosen

    def _one(self, kind, cfg, X, y):
        if kind == "line":
            m = Ridge(alpha=cfg[0] * len(y), positive=True, max_iter=2000).fit(self._design(X), y)
            return lambda Z: m.predict(self._design(Z))
        if kind == "boosted":
            import lightgbm as lgb

            m = lgb.LGBMRegressor(n_estimators=cfg[0], learning_rate=0.03, num_leaves=cfg[1], min_child_samples=cfg[2], colsample_bytree=cfg[3], subsample=0.7, subsample_freq=1, monotone_constraints=self.sign.tolist(), random_state=self.seed, n_jobs=1, verbose=-1).fit(X, y)
        else:
            m = RandomForestRegressor(200, max_features=cfg[0], min_samples_leaf=cfg[1], monotonic_cst=self.sign, random_state=self.seed, n_jobs=1).fit(X, y)
        return m.predict

    def _design(self, X):
        z = (X.to_numpy(float) - self.mu) / self.sd
        free = z[:, self.sign == 0]
        return np.column_stack([z[:, self.sign != 0] * self.sign[self.sign != 0], free, -free])

    def fit(self, X, y, blocks):
        self.sign = signs(X.columns)
        self.mu, sd = X.to_numpy(float).mean(0), X.to_numpy(float).std(0)
        self.sd = np.where(sd > 1e-3, sd, np.inf)
        if self.chosen is None:
            best = {}
            splits = make_spatial_group_kfold(blocks, n_splits=N_INNER)
            for kind, grid in GRID.items():
                for cfg in grid:
                    p = np.zeros(len(y))
                    for tr, te in splits:
                        p[te] = self._one(kind, cfg, X.iloc[tr], y[tr])(X.iloc[te])
                    e = np.mean((y - p) ** 2)
                    if kind not in best or e < best[kind][0]:
                        best[kind] = (e, cfg, p)
            P = np.column_stack([v[2] for v in best.values()])
            # Weights sum to 1: a heavy extra row holds the sum.
            w = nnls(np.vstack([P, 1e4 * np.ones(P.shape[1])]), np.r_[y, 1e4])[0]
            self.chosen = {k: (v[1], float(a)) for (k, v), a in zip(best.items(), w / w.sum())}
        self.parts = [(a, self._one(k, cfg, X, y)) for k, (cfg, a) in self.chosen.items() if a > 0]
        return self

    def cover(self, X):
        return sum(a * f(X) for a, f in self.parts)


def limited(X, y, blocks, Xt):
    """The Shandas forest and its grid on the inputs of the cooling model."""
    splits, best = make_spatial_group_kfold(blocks, n_splits=N_INNER), (np.inf, None)

    def forest(cfg, n):
        return RandomForestRegressor(n, max_features=cfg[0], min_samples_leaf=cfg[1], max_depth=cfg[2], n_jobs=1, random_state=SEED)

    for cfg in RF_GRID:
        p = np.zeros(len(y))
        for tr, te in splits:
            p[te] = forest(cfg, 100).fit(X[tr], y[tr]).predict(X[te])
        best = min(best, (float(np.mean((y - p) ** 2)), cfg), key=lambda v: v[0])
    return forest(best[1], 500).fit(X, y).predict(Xt), best[1]


def fold(job):
    X, xy, y, blocks, tr, te = job
    now = Cooling(position=False).fit(X.iloc[tr], xy[tr], y[tr]).predict(X.iloc[te], xy[te])
    m = Tuned().fit(X.iloc[tr], y[tr], blocks[tr])
    f, cfg = limited(X.to_numpy(float)[tr], y[tr], blocks[tr], X.to_numpy(float)[te])
    return te, now, m.cover(X.iloc[te]), f, {"tuned": m.chosen, "limited_forest": cfg}


def survey(a):
    z = np.load(a.features)
    names = list(map(str, z["names"]))
    t = pd.read_csv(a.pixels)
    cube = z["X"]
    # Task 1 names the canopy layer ``canopy_share_2m`` in its newer file.
    pick = [names.index(c if c in names else c.replace("canopy", "canopy_share_2m")) for c in columns()]
    X = pd.DataFrame({c: cube[i][t.row, t.col] for c, i in zip(columns(), pick)}).astype(float).round(DIGITS)
    ok = X.notna().all(axis=1).to_numpy()
    return X[ok].reset_index(drop=True), t[ok].reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for n in ("features", "pixels", "task1", "out"):
        p.add_argument("--" + n, required=True)
    p.add_argument("--stamp", default="YYMMDD")
    p.add_argument("--jobs", type=int, default=5)
    a = p.parse_args()
    X, t = survey(a)
    y, xy = t.air_temp_c.to_numpy(), t[["x", "y"]].to_numpy() / 1000
    blocks = np.asarray(assign_spatial_block_ids(t.x, t.y, block_size_m=BLOCK_M))
    folds = make_spatial_group_kfold(blocks, n_splits=N_OUTER)
    old = t[["row", "col"]].merge(pd.read_csv(a.task1), on=["row", "col"], how="left", validate="1:1")
    assert np.allclose(old.air_temp_c, y) and (old.block == blocks).all()
    pred = {"shandas_rf_189_inputs": old.shandas_rf.to_numpy()} | {k: np.full(len(y), np.nan) for k in ("current", "tuned", "limited_forest")}
    chosen = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for te, now, new, f, cfg in pool.map(fold, [(X, xy, y, blocks, tr, te) for tr, te in folds]):
            pred["current"][te], pred["tuned"][te], pred["limited_forest"][te] = now, new, f
            chosen.append(cfg)
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    draws = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(N_BOOT)]
    err = {k: np.array([np.sqrt(np.mean((y[i] - v[i]) ** 2)) for i in draws]) for k, v in pred.items()}
    rows = []
    for k, v in pred.items():
        r = {"model": k, "pixels": len(y), "blocks": len(groups), **score(y, v), "rmse_low": np.quantile(err[k], 0.025), "rmse_high": np.quantile(err[k], 0.975)}
        for ref in ("current", "shandas_rf_189_inputs"):
            cut = 1 - err[k] / err[ref]
            r |= {f"rmse_cut_vs_{ref}": 1 - score(y, v)["rmse"] / score(y, pred[ref])["rmse"], f"cut_low_{ref}": np.quantile(cut, 0.025), f"cut_high_{ref}": np.quantile(cut, 0.975)}
        rows.append(r)
    d = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, f"cooling_refit-{a.stamp}")
    d.round(4).to_csv(stem + "_scores.csv", index=False)
    pd.concat([t[["row", "col", "x", "y", "air_temp_c"]].assign(block=blocks), pd.DataFrame(pred)], axis=1).to_csv(stem + "_predictions.csv", index=False)
    json.dump({"seed": SEED, "grid": GRID, "forest_grid": RF_GRID, "chosen_per_fold": chosen}, open(stem + "_settings.json", "w"), indent=1, default=float)
    print(d.round(3).T.to_string())
    for c in chosen:
        print(c)


if __name__ == "__main__":
    main()
