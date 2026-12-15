"""Individual TOPSIS bounds, shared-weight thresholds and ranking frequencies."""

import csv
from itertools import pairwise, product
from math import sqrt

import numpy as np
from scipy.optimize import brentq


def _write(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def closeness(a, b, q):
    """q is the square of the multiplicative weight factor, shared across cities."""
    positive = np.sqrt(q @ a.T)
    negative = np.sqrt(q @ b.T)
    return negative / (positive + negative)


def coordinate(a, b, radius, maximize):
    """A13-A16. Start at the lower corner and update the two dot products in O(1)."""
    lo, hi = (1 - radius) ** 2, (1 + radius) ** 2
    q = np.full(len(a), lo, dtype=float)
    den, num = a @ q, b @ q
    sense = 1 if maximize else -1
    updates = 0
    while True:
        previous = updates
        for j in range(len(q)):
            marginal = sense * (b[j] * den - a[j] * num)
            if marginal == 0:
                continue
            step = (hi if marginal > 0 else lo) - q[j]
            if step == 0:
                continue
            new_den, new_num = den + step * a[j], num + step * b[j]
            if sense * (new_num / new_den - num / den) > 0:
                q[j] = hi if marginal > 0 else lo
                den, num = new_den, new_num
                updates += 1
                if updates >= 2 ** len(q):
                    raise ArithmeticError("Coordinate search exceeded the vertex count")
        if updates == previous:
            return closeness(a, b, q), updates


def individual_bounds(a, b, signs, radius, cities, out, logger):
    """Compare the initial distance inequalities, coordinate search and all corners."""
    scores = closeness(a, b, (1 + radius * signs) ** 2)
    _write(
        out / f"A7_vertices_{100 * radius:g}.csv",
        ["vertex", *(f"s{j + 1}" for j in range(signs.shape[1])), *cities],
        ([k + 1, *s, *scores[k]] for k, s in enumerate(signs)),
    )
    rows = []
    for i, city in enumerate(cities):
        dp, dn = sqrt(a[i].sum()), sqrt(b[i].sum())
        initial = [(1 + z) * dn / ((1 - z) * dp + (1 + z) * dn) for z in (-radius, radius)]
        low, nlow = coordinate(a[i], b[i], radius, False)
        high, nhigh = coordinate(a[i], b[i], radius, True)
        vlow, vhigh = scores[:, i].min(), scores[:, i].max()
        error = max(abs(low - vlow), abs(high - vhigh))
        if error > 1e-12 or vlow < initial[0] - 1e-12 or vhigh > initial[1] + 1e-12:
            raise ArithmeticError(f"Invalid individual bounds for {city}")
        rows.append([radius, city, *initial, low, high, vlow, vhigh, error, nlow, nhigh])
        logger.info("A7 %s radius=%g updates=%d/%d max_error=%.3g", city, radius, nlow, nhigh, error)
    return rows


def _cross_polynomial(a, b, i, k, s):
    """A18. Separate lower (constant) and upper (times t) coordinates."""
    mask = s > 0

    def parts(v):
        return v[mask].sum(), v[~mask].sum()

    return np.convolve(parts(b[i]), parts(a[k])) - np.convolve(parts(b[k]), parts(a[i]))


def pair_thresholds(a, b, signs, order, cities, out, logger):
    """An individual interval crossing gives a lower bound, a vertex tie an upper bound."""
    roots, summary = [], []
    for i, k in pairwise(order):
        pair = [cities[i], cities[k]]

        def gap(alpha, i=i, k=k):
            scores = closeness(a, b, (1 + alpha * signs) ** 2)
            return scores[:, i].min() - scores[:, k].max()

        # Both individual ranges expand monotonically as the box expands.
        end = np.nextafter(1.0, 0.0)
        guarantee = brentq(gap, 0.0, end, xtol=1e-14) if gap(end) <= 0 else None
        best, direction = None, ""
        for vertex, s in enumerate(signs, start=1):
            code = "".join("+" if v > 0 else "-" for v in s)
            coeff = _cross_polynomial(a, b, i, k, s)
            ts = sorted(
                float(t.real) for t in np.roots(coeff) if np.isreal(t) and t.real >= 1 and np.isfinite(t)
            )
            # t = ((1+alpha)/(1-alpha))^2. Empty slots mean no admissible root.
            radii = [(sqrt(t) - 1) / (sqrt(t) + 1) for t in ts]
            pad = [None] * (2 - len(ts))
            roots.append([*pair, vertex, code, *coeff, *ts, *pad, *radii, *pad])
            if radii and (best is None or radii[0] < best):
                best, direction = radii[0], code
                best_signs = s
        if best is not None:
            tie = closeness(a, b, (1 + best * best_signs) ** 2)
            if abs(tie[i] - tie[k]) > 1e-11 or guarantee is None or best < guarantee - 1e-11:
                raise ArithmeticError(f"Threshold check failed for {pair}")
        summary.append(
            [
                *pair,
                None if guarantee is None else 100 * guarantee,
                None if best is None else 100 * best,
                direction,
            ]
        )
        logger.info("A7 %s vs %s guarantee=%s vertex=%s direction=%s", *pair, guarantee, best, direction)
    _write(
        out / "A7_directional_roots.csv",
        ["higher", "lower", "vertex", "direction", "c2", "c1", "c0", "t1", "t2", "radius1", "radius2"],
        roots,
    )
    _write(
        out / "A7_radii.csv", ["higher", "lower", "guaranteed_pct", "vertex_pct", "direction"], summary
    )


def monte_carlo(a, b, order, radius, cities, trials, seed, out, logger):
    """A20. Reset PCG64 for each radius. Each row is a common perturbation."""
    rng = np.random.Generator(np.random.PCG64(seed))
    delta = rng.uniform(-radius, radius, size=(trials, a.shape[1]))
    scores = closeness(a, b, (1 + delta) ** 2)
    changed = np.any(np.argsort(-scores, axis=1, kind="stable") != order, axis=1)
    inversions = [int(np.count_nonzero(scores[:, k] > scores[:, i])) for i, k in pairwise(order)]
    count = int(changed.sum())
    counts = [radius, trials, count, 100 * count / trials, *inversions]
    q = np.quantile(scores, [0.025, 0.975], axis=0, method="linear")
    quantiles = [[radius, city, scores[:, i].mean(), *q[:, i]] for i, city in enumerate(cities)]
    _write(
        out / f"A8_mc_{100 * radius:g}.csv",
        ["trial", *(f"delta{j + 1}" for j in range(a.shape[1])), *cities, "changed"],
        ([i + 1, *d, *scores[i], int(changed[i])] for i, d in enumerate(delta)),
    )
    logger.info("A8 radius=%g seed=%d rng=PCG64 trials=%d changed=%d", radius, seed, trials, count)
    return counts, quantiles


def solve(r, w, config, out, logger):
    """Run the bounded-weight experiments on the benefit-scaled matrix."""
    cities = config["cities"]
    radii = config["radii"]
    r, w = np.asarray(r, dtype=float), np.asarray(w, dtype=float)
    if (
        r.shape != (len(cities), w.size)
        or w.ndim != 1
        or not np.all((r >= 0) & (r <= 1))
        or not np.all(w >= 0)
        or not np.isfinite(w).all()
        or not all(0 <= x < 1 for x in radii)
    ):
        raise ValueError("Invalid matrix, weights or radius")
    a = (w * (1 - r)) ** 2
    b = (w * r) ** 2
    if np.any(a.sum(axis=1) <= 0):
        raise ValueError("A13 requires nonzero distances to the positive ideal")
    base = closeness(a, b, np.ones_like(w))
    order = np.argsort(-base, kind="stable")
    if np.any(np.diff(base[order]) == 0):
        raise ValueError("Thresholds require a strict baseline ranking")
    signs = np.array(list(product((-1, 1), repeat=w.size)), dtype=int)
    bounds, counts, quantiles = [], [], []
    pair_thresholds(a, b, signs, order, cities, out, logger)
    for radius in radii:
        rows = individual_bounds(a, b, signs, radius, cities, out, logger)
        bounds.extend(rows)
        stats, intervals = monte_carlo(
            a, b, order, radius, cities, config["trials"], config["seed"], out, logger
        )
        counts.append(stats)
        quantiles.extend(intervals)
    _write(
        out / "A7_bounds.csv",
        [
            "radius",
            "city",
            "initial_lower",
            "initial_upper",
            "search_lower",
            "search_upper",
            "vertex_lower",
            "vertex_upper",
            "max_error",
            "updates_lower",
            "updates_upper",
        ],
        bounds,
    )
    _write(
        out / "A8_counts.csv",
        [
            "radius",
            "trials",
            "changed",
            "changed_pct",
            *(f"{cities[k]}_over_{cities[i]}" for i, k in pairwise(order)),
        ],
        counts,
    )
    _write(out / "A8_quantiles.csv", ["radius", "city", "mean", "p025", "p975"], quantiles)
