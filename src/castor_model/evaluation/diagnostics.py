"""Diagnostics and provenance checks independent of training packages."""

import numpy as np


def diagnostic(x, test, fold):
    selected = np.random.default_rng(42 + fold).choice(test, 1024, replace=False)
    base = x[selected].copy()
    probe = base.copy()
    probe[:, 0] = np.minimum(probe[:, 0] + 0.05, 1)
    assert np.all(probe[:, 0] >= base[:, 0])
    return base, probe


def check_shard(meta, model, seed, fold, digest):
    if (meta["model"], meta["seed"], meta["test_fold"], meta["build"]) != (
        model,
        seed,
        fold,
        digest,
    ):
        raise ValueError("Stale or mismatched benchmark shard")


def check_time(meta, log):
    if (
        abs(meta["seconds"] - log[(meta["model"], meta["seed"], meta["test_fold"])])
        > 0.0051
    ):
        raise ValueError("Unexpected timing log")
