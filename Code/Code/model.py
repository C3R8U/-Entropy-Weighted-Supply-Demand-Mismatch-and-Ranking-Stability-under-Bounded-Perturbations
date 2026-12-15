"""Entropy weighting, ideal distances, dimension profiles and matching."""

from collections import Counter
from itertools import product

import numpy as np
from inputs import J, save
from scipy.special import xlogy
from scipy.stats import rankdata, spearmanr


def entropy(x):
    if not np.isfinite(x).all() or (x < 0).any() or (x.sum(0) <= 0).any():
        raise ValueError("Every indicator needs a positive total and nonnegative observations")
    share = x / x.sum(0)
    e = -xlogy(share, share).sum(0) / np.log(len(x))
    d = np.maximum(0.0, 1 - e)
    if d.sum() <= 1e-14:
        raise ValueError("No discrimination across cities")
    return share, e, d, d / d.sum()


def scale(x):
    span = np.ptp(x, axis=0)
    if np.any(span == 0):
        raise ValueError("A constant column cannot be range-scaled in this design")
    return (x - x.min(0)) / span


def topsis(r, w):
    v = r * w
    pos, neg = v.max(0), v.min(0)
    dp = np.linalg.norm(v - pos, axis=1)
    dn = np.linalg.norm(v - neg, axis=1)
    if np.any(dp + dn <= 0):
        raise ValueError("Coincident ideals")
    return np.vstack([v, pos, neg]), dp, dn, dn / (dp + dn)


def composite(r, w, cols):
    ix = np.asarray(cols) - 1
    return r[:, ix] @ (w[ix] / w[ix].sum())


def match(c, gap, shortage, surplus, power, decay):
    if min(shortage, surplus, decay) <= 0 or power <= 1:
        raise ValueError("Invalid penalty parameters")
    penalty = shortage * np.maximum(-gap, 0) ** power + surplus * np.maximum(gap, 0) ** power
    return penalty, c * np.exp(-decay * penalty)


def baseline(x, cfg):
    r = scale(x)
    p, e, d, w = entropy(x)
    v, dp, dn, c = topsis(r, w)
    supply = composite(r, w, range(1, 6))
    demand = composite(r, w, range(6, 10))
    gap = supply - demand
    penalty, adjusted = match(c, gap, **cfg["penalty"])
    return {
        "x": x,
        "r": r,
        "p": p,
        "e": e,
        "d": d,
        "w": w,
        "v": v,
        "dp": dp,
        "dn": dn,
        "c": c,
        "supply": supply,
        "demand": demand,
        "gap": gap,
        "penalty": penalty,
        "adjusted": adjusted,
    }


def matrix(path, rows, values, key="city"):
    save(path, [key, *J], ([label, *v] for label, v in zip(rows, values, strict=True)))


def ordering(cities, score, smaller=False):
    signed = np.asarray(score) * (1 if smaller else -1)
    groups = []
    for v in sorted(set(signed)):
        groups.append(" = ".join(cities[i] for i in np.flatnonzero(signed == v)))
    return " > ".join(groups)


def report_baseline(b, cfg, out, tables):
    cities, names = cfg["cities"], cfg["indicators"]
    x, r, w = b["x"], b["r"], b["w"]
    group = ["Supply"] * 5 + ["Demand"] * 4
    mass = np.repeat([w[:5].sum(), w[5:].sum()], [5, 4])
    local = w / mass
    matrix(out / "A1_means.csv", cities, x)
    save(
        out / "A1_entropy.csv",
        ["indicator", *cities, "entropy", "divergence"],
        ([k, *b["p"][:, j], b["e"][j], b["d"][j]] for j, k in enumerate(J)),
    )
    save(
        out / "A1_weights.csv",
        ["indicator", "criterion", "criterion_pct", "local_pct", "weight_pct"],
        zip(J, group, 100 * mass, 100 * local, 100 * w),
    )
    save(
        tables / "Table1.csv",
        ["indicator", "name", *cities, "entropy", "divergence", "local_pct", "weight_pct"],
        (
            [k, names[j], *x[:, j], b["e"][j], b["d"][j], 100 * local[j], 100 * w[j]]
            for j, k in enumerate(J)
        ),
    )
    save(
        tables / "Figure2.csv",
        ["indicator", "name", "entropy", "weight_pct", "criterion"],
        zip(J, names, b["e"], 100 * w, group),
    )
    matrix(out / "A2_minmax.csv", cities, r)
    matrix(out / "A3_weighted.csv", [*cities, "Positive", "Negative"], b["v"])
    save(
        out / "A4_distances.csv",
        ["city", "d_plus", "d_minus", "closeness", "rank"],
        zip(cities, b["dp"], b["dn"], b["c"], rankdata(-b["c"], method="min")),
    )
    save(
        out / "A4_matching.csv",
        ["city", "supply", "demand", "gap", "penalty", "matching", "rank"],
        zip(
            cities,
            b["supply"],
            b["demand"],
            b["gap"],
            b["penalty"],
            b["adjusted"],
            rankdata(-b["adjusted"], method="min"),
        ),
    )
    dims = cfg["dimensions"]
    if sorted(j for group in dims.values() for j in group) != list(range(1, 10)):
        raise ValueError("The four dimensions must partition J1 to J9")
    scores = np.array([composite(r, w, g) for g in dims.values()])
    save(
        out / "A6_dimensions.csv",
        ["dimension", "indicators", "weight_pct", *cities],
        (
            [name, "+".join(J[k - 1] for k in g), 100 * w[np.array(g) - 1].sum(), *s]
            for (name, g), s in zip(dims.items(), scores)
        ),
    )
    save(tables / "Figure3.csv", ["dimension", *cities], ([name, *s] for name, s in zip(dims, scores)))
    return scores


def comparisons(b, cfg, out, tables):
    cities = cfg["cities"]
    r, w, x = b["r"], b["w"], b["x"]
    positive = [*cities, "Positive", "Negative"]
    h = np.array(cfg["ahp"], float)
    if not np.all(h > 0):
        raise ValueError("AHP importances must be positive")
    H = h[:, None] / h
    aw = h / h.sum()
    n = len(h)
    eig = np.linalg.eigvals(H).real.max()
    ci = max(0.0, (eig - n) / (n - 1))
    matrix(out / "A9_judgment.csv", J, H, "indicator")
    save(out / "A9_weights.csv", ["indicator", "importance", "weight"], zip(J, h, aw))
    save(
        out / "A9_consistency.csv",
        ["lambda_max", "ci", "ri", "cr"],
        [[eig, ci, cfg["ri"], ci / cfg["ri"]]],
    )
    _, ap, an, ac = topsis(r, aw)
    save(out / "A9_ahp.csv", ["city", "d_plus", "d_minus", "closeness"], zip(cities, ap, an, ac))
    g = (1 - r) * w
    matrix(out / "A9_losses.csv", cities, g)
    utility, regret = g.sum(1), g.max(1)
    v = cfg["vikor_v"]
    q = v * scale(utility) + (1 - v) * scale(regret)
    save(
        out / "A9_vikor.csv",
        ["city", "utility_loss", "max_regret", "Q", "rank"],
        zip(cities, utility, regret, q, rankdata(q, method="min")),
    )
    rho = cfg["grey_rho"]
    distance = abs(1 - r)
    xi = (distance.min() + rho * distance.max()) / (distance + rho * distance.max())
    grade = xi @ w
    save(
        out / "A10_grey.csv",
        ["city", *J, "grade", "equal_weight_grade"],
        ([c, *row, score, row.mean()] for c, row, score in zip(cities, xi, grade)),
    )

    vector = x / np.linalg.norm(x, axis=0)
    mean = x / x.mean(0)
    matrix(out / "A11_vector.csv", cities, vector)
    matrix(out / "A11_mean.csv", cities, mean)
    p, e, d, wr = entropy(r)
    save(
        out / "A11_entropy.csv",
        ["indicator", *cities, "entropy", "divergence", "weight_pct"],
        ([key, *p[:, j], e[j], d[j], 100 * wr[j]] for j, key in enumerate(J)),
    )
    protocols = [("Minmax", r, w), ("Vector", vector, w), ("Mean", mean, w), ("Reweighted", r, wr)]
    distances, methods = [], []
    for name, y, weights in protocols:
        z, dp, dn, score = topsis(y, weights)
        if name != "Minmax":
            matrix(out / f"A11_{name.lower()}_weighted.csv", positive, z)
        distances.extend([name, *row] for row in zip(cities, dp, dn, score))
        methods.append((name, score, False))
    save(out / "A11_distances.csv", ["method", "city", "d_plus", "d_minus", "closeness"], distances)
    methods.extend([("AHP-TOPSIS", ac, False), ("VIKOR", q, True), ("Grey", grade, False)])
    data = []
    for name, score, smaller in methods:
        corr = spearmanr(b["c"], -score if smaller else score).statistic
        data.append([name, *score, ordering(cities, score, smaller), corr, "min" if smaller else "max"])
    head = ["method", *cities, "ranking", "spearman", "preferred"]
    for path in [out / "A13_methods.csv", tables / "Table3.csv"]:
        save(path, head, data)


def sensitivity(b, cfg, out, tables):
    cities = cfg["cities"]
    keys = ("shortage", "surplus", "power", "decay")
    params = tuple(cfg["penalty"][k] for k in keys)

    def result(v):
        m, a = match(b["c"], b["gap"], *v)
        return [*v, *a, ordering(cities, a), *m]

    grid = [result(values) for values in product(*(cfg["grid"][k] for k in keys))]
    header = [*keys, *cities, "ranking", *(f"penalty_{city}" for city in cities)]
    save(out / "A12_sensitivity.csv", ["id", *header], ([i, *row] for i, row in enumerate(grid, 1)))
    counts = Counter(row[7] for row in grid)
    save(
        out / "A12_ranks.csv",
        ["ranking", "count", "share_pct"],
        [[rank, k, 100 * k / len(grid)] for rank, k in counts.most_common()]
        + [["Total", len(grid), 100]],
    )
    one_way = [params]
    for i, key in enumerate(keys):
        for value in cfg["grid"][key]:
            if value != params[i]:
                one_way.append((*params[:i], value, *params[i + 1 :]))
    one_way.append(tuple(cfg["joint"]))
    save(tables / "Table5.csv", header[:8], (result(v)[:8] for v in one_way))
    return counts
