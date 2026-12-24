"""Harder planning test: the effect of a tree depends on its surroundings and residents.

Task 9 gives each tree the same effect everywhere, so sorting by benefit per rupiah is
optimal. Here cooling follows a curve of the tree cover around each home, weighted by
residents, and the true curve is unknown. Curves, methods and pass bar were written down
before the first run (see ``CURVES`` and ``CHECK_CURVES``). Scores have no unit.

    python experiments/planning_interactions.py --candidates CSV --features NPZ \
        --population TIF --config experiments/configs/bandung_plan.json --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from castor_plan import allocate, case, load_sites, options, prepare, unit_value
from numba import njit

SEED = 20261224
HOME_M = 60.0  # Gaussian weight of tree cover around a home
CANOPY_COOLING = 0.449  # cooling index per m2 of crown (Task 4)
LEVELS = (0.25, 0.5, 1.0)
# (type, value): 0 straight, 1 threshold (cover), 2 diminishing (scale)
CURVES = {"straight": (0, 0.0), "threshold": (1, 0.4), "diminishing": (2, 0.3)}
CHECK_CURVES = {"threshold 30%": (1, 0.3), "threshold 50%": (1, 0.5), "diminishing, faster": (2, 0.15), "diminishing, slower": (2, 0.6)}
STEEPER = 6.0


# ---------------------------------------------------------------- benefit


@njit(cache=True)
def curve(kind, v, c):
    """Relative cooling at tree cover ``c``; 0 without trees and 1 at full cover."""
    c = min(c, 1.0)
    if kind == 0:
        return c
    if kind == 1:
        low = 1.0 / (v + STEEPER * (1.0 - v))
        return low * (c + (STEEPER - 1.0) * max(c - v, 0.0))
    return (1.0 - np.exp(-c / v)) / (1.0 - np.exp(-1.0 / v))


@njit(cache=True)
def gain(s, n, C, P):
    """Added score when option ``s`` grows by ``n`` units."""
    people, start, cell, weight, kinds, vals, lam, chord, carbon = P[:9]
    g = 0.0
    for e in range(start[s], start[s + 1]):
        j = cell[e]
        c1 = C[j] + weight[e] * n
        h = 0.0
        for k in range(len(kinds)):
            if lam[k] == 0.0:
                continue
            if kinds[k] == 3:
                h += lam[k] * chord[j] * (c1 - C[j])
            else:
                h += lam[k] * (curve(kinds[k], vals[k], c1) - curve(kinds[k], vals[k], C[j]))
        g += people[j] * h
    return g + carbon[s] * n


@njit(cache=True)
def grow(s, n, C, P):
    start, cell, weight = P[1], P[2], P[3]
    for e in range(start[s], start[s + 1]):
        C[cell[e]] += weight[e] * n


@njit(cache=True)
def rate(s, q, C, P, M):
    """Best benefit per rupiah of growing ``s`` to one of the levels, and that level."""
    cap, unit, fixed = M[0], M[1], M[2]
    best, to = 0.0, 0
    for f in LEVELS:
        n = int(np.ceil(cap[s] * f))
        if n <= q[s]:
            continue
        r = gain(s, n - q[s], C, P) / (unit[s] * (n - q[s]) + (fixed[s] if q[s] == 0 else 0.0))
        if r > best:
            best, to = r, n
    return best, to


@njit(cache=True)
def touch(s, q, C, P, M, r, to, mark, stamp):
    """Recalculate the options that share a cell with ``s``."""
    start, cell, cstart, copt = P[1], P[2], P[9], P[10]
    for e in range(start[s], start[s + 1]):
        j = cell[e]
        for i in range(cstart[j], cstart[j + 1]):
            o = copt[i]
            if mark[o] != stamp:
                mark[o] = stamp
                r[o], to[o] = rate(o, q, C, P, M)
    if mark[s] != stamp:
        mark[s] = stamp
        r[s], to[s] = rate(s, q, C, P, M)


@njit(cache=True)
def greedy(q, C, left, P, M, r, to, mark, stamp):
    """Adaptive greedy: fund the best step, then recalculate its surroundings."""
    unit, fixed, site, used = M[1], M[2], M[3], M[4]
    least = (unit + fixed).min()
    while left >= min(least, unit.min()):
        s, b = -1, 0.0
        for i in range(len(r)):
            if r[i] > b and (used[site[i]] == -1 or used[site[i]] == i):
                f = fixed[i] if q[i] == 0 else 0.0
                if f + unit[i] <= left:
                    s, b = i, r[i]
        if s < 0:
            break
        f = fixed[s] if q[s] == 0 else 0.0
        n = min(to[s] - q[s], int((left - f) // unit[s]))
        left -= f + unit[s] * n
        q[s] += n
        used[site[s]] = s
        grow(s, n, C, P)
        stamp += 1
        touch(s, q, C, P, M, r, to, mark, stamp)
    return left, stamp


@njit(cache=True)
def value(q, C0, P):
    C, g = C0.copy(), 0.0
    for s in np.flatnonzero(q):
        g += gain(s, q[s], C, P)
        grow(s, q[s], C, P)
    return g, C


@njit(cache=True)
def begin(q, C0, budget, P, M):
    """Working arrays for a plan."""
    unit, fixed, site, used = M[1], M[2], M[3], M[4]
    used[:] = -1
    g, C = value(q, C0, P)
    left = budget
    for s in np.flatnonzero(q):
        used[site[s]] = s
        left -= fixed[s] + unit[s] * q[s]
    r, to = np.zeros(len(q)), np.zeros(len(q), np.int64)
    for s in range(len(q)):
        r[s], to[s] = rate(s, q, C, P, M)
    return g, C, left, r, to


@njit(cache=True)
def improve(q, C0, budget, P, M, x, y, rounds, seed, repair, PS, best_k):
    """Remove part of a plan and rebuild it; keep the result when it is better.

    ``repair`` True: CASTOR, rebuild with the adaptive greedy rule. False: iterated local
    search, exchange with sampled projects. With ``best_k`` the lowest share over the
    curves decides.
    """
    np.random.seed(seed)
    unit, fixed, site, used = M[1], M[2], M[3], M[4]

    def_k = len(best_k)
    g, C, left, r, to = begin(q, C0, budget, P, M)

    score = low_share(q, C0, PS, best_k) if def_k else g
    mark, stamp = np.zeros(len(q), np.int64), 0
    for _ in range(rounds):
        q0, C1, left0, r0, to0, used0 = q.copy(), C.copy(), left, r.copy(), to.copy(), used.copy()
        funded = np.flatnonzero(q)
        c = funded[np.random.randint(len(funded))]
        how = np.random.random()
        if not repair:
            drop = np.array([c])
        elif how < 0.6:
            d = np.random.uniform(100.0, 700.0)
            near = (x[funded] - x[c]) ** 2 + (y[funded] - y[c]) ** 2 < d * d
            drop = funded[near]
        else:
            share = np.random.uniform(0.002, 0.04)
            drop = funded[np.random.random(len(funded)) < share]
        for s in drop:
            left += fixed[s] + unit[s] * q[s]
            grow(s, -q[s], C, P)
            q[s], used[site[s]] = 0, -1
        for s in drop:
            stamp += 1
            touch(s, q, C, P, M, r, to, mark, stamp)
        if repair:
            # A small random change of the order avoids rebuilding the same plan.
            for s in drop:
                if np.random.random() < 0.3:
                    r[s] = 0.0
            left, stamp = greedy(q, C, left, P, M, r, to, mark, stamp)
        else:
            for _ in range(20):
                s, b = -1, 0.0
                for i in np.random.randint(0, len(q), 60):
                    if q[i] == 0 and used[site[i]] == -1 and fixed[i] + unit[i] <= left and r[i] > b:
                        s, b = i, r[i]
                if s < 0:
                    break
                n = min(to[s], int((left - fixed[s]) // unit[s]))
                left -= fixed[s] + unit[s] * n
                q[s], used[site[s]] = n, s
                grow(s, n, C, P)
                stamp += 1
                touch(s, q, C, P, M, r, to, mark, stamp)
        new = low_share(q, C0, PS, best_k) if def_k else value(q, C0, P)[0]
        if new > score:
            score = new
        else:
            q, C, left, r, to = q0, C1, left0, r0, to0
            used[:] = used0
    return q, score


@njit(cache=True)
def low_share(q, C0, PS, best_k):
    low = np.inf
    people, start, cell, weight, kinds, vals, lam, chord, carbon = PS[:9]
    C, extra = C0.copy(), 0.0
    for s in np.flatnonzero(q):
        grow(s, q[s], C, PS)
        extra += carbon[s] * q[s]
    for k in range(len(kinds)):
        h = 0.0
        for j in range(len(C)):
            h += people[j] * (curve(kinds[k], vals[k], C[j]) - curve(kinds[k], vals[k], C0[j]))
        low = min(low, (lam[k] * h + extra) / best_k[k])
    return low


# ---------------------------------------------------------------- problem


class Problem:
    """Options, residents and the links between them."""

    def __init__(self, a, weight_m=HOME_M):
        from affine import Affine
        from pyproj import CRS, Transformer
        from scipy.ndimage import gaussian_filter
        import rasterio

        config = json.load(open(a.config))
        sites, config, _, _ = prepare(load_sites(a.candidates, config), config)
        self.o = o = options(sites, case(config))
        self.names = sites.district.dropna().unique()
        z = np.load(a.features)
        crs, t = CRS.from_wkt(str(z["crs"])), Affine(*z["transform"])
        names = [str(n) for n in z["names"]]
        tree = np.nan_to_num(z["X"][names.index(a.canopy_name)].astype(float))
        around = gaussian_filter(tree, weight_m / t.a)
        to = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        x, y = to.transform(sites.lon.to_numpy(), sites.lat.to_numpy())
        self.x, self.y = np.asarray(x)[o.site], np.asarray(y)[o.site]
        with rasterio.open(a.population) as src:
            p = src.read(1).astype(float)
            r, c = np.nonzero(p > 0)
            lon, lat = src.xy(r, c)
        px, py = map(np.asarray, to.transform(np.asarray(lon), np.asarray(lat)))
        col, row = ((px - t.c) / t.a).astype(int), ((py - t.f) / t.e).astype(int)
        ok = (row >= 0) & (row < tree.shape[0]) & (col >= 0) & (col < tree.shape[1])
        ok[ok] = z["mask"][row[ok], col[ok]]
        self.people, self.px, self.py = p[r, c][ok], px[ok], py[ok]
        self.C0 = np.clip(around[row[ok], col[ok]], 0, 1)
        # A unit adds crown-equivalent area, spread over the site and seen within weight_m.
        crown = (o.cooling / CANOPY_COOLING).to_numpy()
        size = np.maximum(sites.length_m.fillna(0).to_numpy()[o.site], np.sqrt(sites.area_m2.fillna(0).to_numpy()[o.site]))
        wide = np.sqrt(weight_m**2 + size**2 / 12)
        from scipy.spatial import cKDTree

        near = cKDTree(np.column_stack([self.px, self.py])).query_ball_point(np.column_stack([self.x, self.y]), 3 * wide)
        n = np.array([len(v) for v in near])
        self.start = np.r_[0, np.cumsum(n)]
        self.cell = np.array([j for v in near for j in v], np.int64)
        who = np.repeat(np.arange(len(o)), n)
        d2 = (self.px[self.cell] - self.x[who]) ** 2 + (self.py[self.cell] - self.y[who]) ** 2
        self.weight = crown[who] * np.exp(-d2 / (2 * wide[who] ** 2)) / (2 * np.pi * wide[who] ** 2)
        order = np.argsort(self.cell, kind="stable")
        self.copt = who[order].astype(np.int64)
        self.cstart = np.r_[0, np.cumsum(np.bincount(self.cell, minlength=len(self.people)))]
        self.cap = o.cap.to_numpy().astype(np.int64)
        self.unit, self.fixed = o.unit.to_numpy(float), o.fixed.to_numpy(float)
        self.site = pd.factorize(o.site)[0].astype(np.int64)
        self.config = config
        # Everything built: the scale for cooling (per curve) and carbon.
        self.all, _ = allocate(o, unit_value(o, 0.5), 1e15)
        self.all = self.all.astype(np.int64)

    def cover(self, q):
        add = np.repeat(q, np.diff(self.start)) * self.weight
        return self.C0 + np.bincount(self.cell, add, len(self.people))

    def cooling(self, q, kv):
        f = np.vectorize(lambda c: curve(kv[0], kv[1], c), otypes=[float])
        return float(self.people @ (f(self.cover(q)) - f(self.C0)))

    def money(self, q):
        return float(self.unit @ q + self.fixed @ (q > 0))

    def pack(self, curves, lam, w, chord=None):
        """Arguments for the compiled functions; score = w x cooling + (1 - w) x carbon."""
        kinds = np.array([k for k, _ in curves], np.int64)
        vals = np.array([v for _, v in curves], float)
        scale = np.array([self.cooling(self.all, kv) if kv[0] != 3 else 1.0 for kv in curves])
        carbon = self.o.carbon.to_numpy(float)
        P = (self.people, self.start, self.cell, self.weight, kinds, vals, w * np.asarray(lam, float) / scale, np.zeros(len(self.people)) if chord is None else chord, (1 - w) * carbon / (carbon @ self.all), self.cstart, self.copt)
        return P

    def money_arrays(self):
        return (self.cap, self.unit, self.fixed, self.site, np.full(self.site.max() + 1, -1, np.int64))

    def check(self, q, budget):
        assert self.money(q) <= budget + 1, "over budget"
        assert (q >= 0).all() and (q <= self.cap).all(), "over capacity"
        assert np.bincount(self.site[q > 0]).max(initial=0) <= 1, "two projects at one site"

    # ------------------------------------------------------------ methods

    def sort_once(self, P, budget):
        """Simple sorting by benefit per rupiah, calculated once."""
        r = np.array([gain(s, self.cap[s], self.C0, P) for s in range(len(self.cap))])
        return self.take(np.argsort(-r / (self.fixed + self.unit * self.cap), kind="stable"), budget)

    def take(self, order, budget):
        q, left, used = np.zeros(len(self.cap), np.int64), budget, set()
        least = (self.unit + self.fixed).min()
        for s in order:
            if left < least:
                break
            n = min(self.cap[s], int((left - self.fixed[s]) // self.unit[s]))
            if n >= 1 and self.site[s] not in used:
                q[s] = n
                left -= self.fixed[s] + self.unit[s] * n
                used.add(self.site[s])
        return q

    def hottest(self, budget):
        surface = np.nan_to_num(self.o.surface.to_numpy(float), nan=-99)
        best = (self.o.cooling * self.o.cap / self.o.cost).to_numpy()
        return self.take(np.lexsort((-best, -surface)), budget)

    def adaptive(self, P, budget, q=None):
        q = np.zeros(len(self.cap), np.int64) if q is None else q.copy()
        M = self.money_arrays()
        _, C, left, r, to = begin(q, self.C0, budget, P, M)
        greedy(q, C, left, P, M, r, to, np.zeros(len(q), np.int64), 0)
        return q

    def relaxed(self, kv, w, budget, steps=300):
        """Upper bound for a curve without a threshold, and a plan rounded from it.

        Frank-Wolfe on fractional projects: each step solves a fractional knapsack.
        """
        assert kv[0] in (0, 2)
        P = self.pack([kv], [1.0], w)
        lam, carbon = P[6][0], P[8]
        full = self.fixed + self.unit * self.cap
        who = np.repeat(np.arange(len(self.cap)), np.diff(self.start))
        dx = 1e-6
        x, bound, best = np.zeros(len(self.cap)), np.inf, None

        def f(C):
            return np.minimum(C, 1) if kv[0] == 0 else (1 - np.exp(-np.minimum(C, 1) / kv[1])) / (1 - np.exp(-1 / kv[1]))

        def slope(C):
            return np.where(C < 1, 1.0 if kv[0] == 0 else np.exp(-C / kv[1]) / kv[1] / (1 - np.exp(-1 / kv[1])), 0.0)

        for t in range(steps):
            C = self.C0 + np.bincount(self.cell, (x * self.cap)[who] * self.weight, len(self.people))
            F = lam * self.people @ (f(C) - f(self.C0)) + carbon @ (x * self.cap)
            grad = self.cap * (lam * np.bincount(who, (self.people * slope(C))[self.cell] * self.weight, len(x)) + carbon)
            order = np.argsort(-grad / full)
            spent = np.cumsum(full[order])
            v = np.zeros(len(x))
            v[order] = np.clip((budget - (spent - full[order])) / full[order], 0, 1)
            bound = min(bound, F + grad @ (v - x))
            best = grad
            x += (v - x) * 2 / (t + 2)
        del dx
        return bound, self.take(np.argsort(-best / full, kind="stable"), budget)

    def chord(self, kv):
        """Straight line from the cover now to the cover with every project built."""
        C = self.cover(self.all)
        f = np.vectorize(lambda c: curve(kv[0], kv[1], c), otypes=[float])
        return (f(C) - f(self.C0)) / np.maximum(C - self.C0, 1e-9) / self.cooling(self.all, kv)

    def castor(self, curves, lam, w, budget, seconds, seed, best_k=None):
        """Several starting plans, then repeated removal and repair of parts."""
        P = self.pack(curves, lam, w)
        PS = self.pack(curves, np.ones(len(curves)), w)
        best_k = np.zeros(0) if best_k is None else np.asarray(best_k, float)

        def score(q):
            return low_share(q, self.C0, PS, best_k) if len(best_k) else value(q, self.C0, P)[0]

        starts = [self.sort_once(P, budget), self.adaptive(P, budget)]
        for kv in curves:
            if kv[0] == 1:  # look ahead: value a cell as if its whole surroundings were planted
                starts.append(self.adaptive(P, budget, self.adaptive(self.pack([(3, 0.0)], [1.0], w, self.chord(kv)), budget)))
            else:
                starts.append(self.relaxed(kv, w, budget, 100)[1])
        starts.sort(key=score, reverse=True)
        return self.search(starts[0], P, budget, seconds, seed, True, PS, best_k)

    def search(self, q, P, budget, seconds, seed, repair, PS=None, best_k=np.zeros(0)):
        t0, M, i = time.time(), self.money_arrays(), 0
        q = q.copy()
        while time.time() - t0 < seconds:
            q, score = improve(q, self.C0, budget, P, M, self.x, self.y, 20 if repair else 200, seed * 100_003 + i, repair, PS or P, best_k)
            i += 1
        self.check(q, budget)
        return q


# ---------------------------------------------------------------- experiment

PROBLEM = None


def start_worker(a):
    global PROBLEM
    PROBLEM = Problem(a)


def total(p, q, kv, w):
    return value(q, p.C0, p.pack([kv], [1.0], w))[0]


def one(job):
    """One method, budget, weight and curve (``None``: the curve is unknown)."""
    p, (method, name, w, budget, seconds, seed, best) = PROBLEM, job
    t0 = time.time()
    kv = CURVES.get(name)
    P = p.pack([kv], [1.0], w) if kv else None
    bound = np.nan
    if method == "hottest areas first":
        q = p.hottest(budget)
    elif method == "Task 9 plan":
        q = allocate(p.o, unit_value(p.o, 0.5), budget)[0].astype(np.int64)
    elif method == "simple sorting":
        q = p.sort_once(P, budget)
    elif method == "adaptive greedy":
        q = p.adaptive(P, budget)
    elif method == "iterated local search":
        q = p.search(p.sort_once(P, budget), P, budget, seconds, seed, False)
    elif method == "CASTOR":
        q = p.castor([kv], [1.0], w, budget, seconds, seed)
    elif method == "upper bound":
        bound, q = p.relaxed(kv, w, budget)
    else:  # unknown curve: try several mixes of the curves, keep the best lowest share
        ks = list(CURVES.values())
        mixes = [np.array(m, float) / sum(m) for m in ((1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (1, 4, 1), (1, 1, 4), (1, 3, 3), (1, 6, 2))]
        PS = p.pack(ks, np.ones(3), w)
        plans = [p.castor(ks, m, w, budget, seconds / 12, seed + i, best) for i, m in enumerate(mixes)]
        i = int(np.argmax([low_share(v, p.C0, PS, np.asarray(best)) for v in plans]))
        q = p.search(plans[i], p.pack(ks, mixes[i], w), budget, seconds / 3, seed, True, PS, np.asarray(best))
    p.check(q, budget)
    return job, q, time.time() - t0, bound


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--canopy-name", default="canopy_share_2m_30m")
    ap.add_argument("--population", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stamp", default="YYMMDD")
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--budgets", type=float, nargs="+", default=[10e9, 50e9, 100e9])
    ap.add_argument("--weights", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, f"planning_interactions-{a.stamp}")
    start_worker(a)
    p = PROBLEM
    print(len(p.o), "possible projects,", round(p.people.sum()), "residents in", len(p.people), "cells,", len(p.cell), "links", flush=True)
    fixed = ("hottest areas first", "Task 9 plan")
    jobs = []
    for w in a.weights:
        for b in a.budgets:
            jobs += [(m, "any", w, b, 0, 0, None) for m in fixed]
            for k in CURVES:
                jobs += [(m, k, w, b, 0, 0, None) for m in ("simple sorting", "adaptive greedy")]
                jobs += [(m, k, w, b, a.seconds, SEED + s, None) for m in ("iterated local search", "CASTOR") for s in range(a.seeds)]
                if k != "threshold":
                    jobs.append(("upper bound", k, w, b, 0, 0, None))
    with ProcessPoolExecutor(a.jobs, initializer=start_worker, initargs=(a,)) as pool:
        done = list(pool.map(one, jobs))
        best = {(k, w, b): max(total(p, q, CURVES[k], w) for (_, _, w1, b1, *_), q, *_ in done if (w1, b1) == (w, b)) for k in CURVES for w in a.weights for b in a.budgets}
        jobs = [("CASTOR, unknown curve", "all", w, b, a.seconds, SEED + s, tuple(best[k, w, b] for k in CURVES)) for w in a.weights for b in a.budgets for s in range(a.seeds)]
        done += list(pool.map(one, jobs))
    # The best result of a check curve is known only from the plans at hand.
    other = Problem(a, 100.0)
    rows, carbon = [], p.o.carbon.to_numpy()
    tests = {**{k: (p, v) for k, v in {**CURVES, **CHECK_CURVES}.items()}, **{f"{k}, 100 m": (other, v) for k, v in CURVES.items()}}
    for (m, k, w, b, s, seed, _), q, sec, bound in done:
        row = {"cooling_weight": w, "budget_bn_rp": b / 1e9, "method": m, "planned_for": k, "seed": seed, "seconds": sec, "spent_rp": p.money(q), "sites": int((q > 0).sum()), "units": int(q.sum()), "carbon_t": q @ carbon, "districts": p.o.district[q > 0].nunique(), "upper_bound": bound}
        row |= {"score " + n: total(v[0], q, v[1], w) for n, v in tests.items()}
        rows.append(row)
    d = pd.DataFrame(rows)
    group = d.groupby(["cooling_weight", "budget_bn_rp"])
    for n in tests:
        d["share " + n] = d["score " + n] / group["score " + n].transform("max")
    d["lowest_share"] = d[["share " + n for n in CURVES]].min(axis=1)
    d["lowest_share_check"] = d[["share " + n for n in tests if n not in CURVES]].min(axis=1)
    d.to_csv(stem + "_plans.csv", index=False, float_format="%.6g")
    np.savez_compressed(stem + "_quantities.npz", q=np.array([v[1] for v in done]), site=p.o.site.to_numpy())
    json.dump({"seed": SEED, "curves": CURVES, "check_curves": CHECK_CURVES, "steeper": STEEPER, "home_m": HOME_M, "seconds": a.seconds, "seeds": a.seeds, "budgets": a.budgets, "weights": a.weights}, open(stem + "_settings.json", "w"), indent=2)
    pd.set_option("display.width", 250)
    print(d.groupby(["cooling_weight", "budget_bn_rp", "planned_for", "method"])[["share " + n for n in CURVES] + ["lowest_share", "lowest_share_check", "sites", "units"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
