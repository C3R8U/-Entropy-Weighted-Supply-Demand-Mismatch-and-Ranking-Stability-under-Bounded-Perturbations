"""Temporal and indicator-definition sensitivity. The baseline inputs stay fixed."""

from itertools import product

import numpy as np
from inputs import J, keyed, read, save
from model import baseline, composite, entropy, match, ordering, scale, topsis


def evaluate(panel, cfg, data, out):
    cities, years = cfg["cities"], cfg["years"]
    keys = list(product(cities, years))

    def records(name):
        rows = keyed(read(data / name), lambda z: (z["city"], int(z["year"])), keys)

        def col(field):
            x = np.array([float(rows[k][field]) for k in keys]).reshape(len(cities), len(years))
            if not np.isfinite(x).all() or np.min(x) <= 0:
                raise ValueError(field)
            return x

        return col

    edu = records("education.csv")
    econ = records("economy.csv")
    if not np.array_equal(
        econ("industrial_enterprises"), sum(econ(k) for k in ("large", "medium", "small", "micro"))
    ):
        raise ValueError("Inconsistent enterprise counts")
    production = econ("secondary_gva_100m_cny") / econ("gdp_100m_cny")
    labour = econ("secondary_employment_10k") / econ("employment_10k")
    mfg = econ("urban_manufacturing_employment_10k")
    if (np.maximum(production, labour) > 1).any() or (mfg > econ("urban_unit_employment_10k")).any():
        raise ValueError("Check units of employment or value added")
    indicators = [edu("schools"), edu("enrolment_10k"), (production + labour) / 2, mfg]
    save(
        out / "A5_city_year.csv",
        [
            "city",
            "year",
            "secondary_gdp_share",
            "secondary_employment_share",
            "schools",
            "enrolment_10k",
            "industrial_mix",
            "urban_manufacturing_employment_10k",
        ],
        (
            [*k, *vals]
            for k, vals in zip(keys, zip(*(x.ravel() for x in [production, labour, *indicators])))
        ),
    )
    scores, weights, values = [], [], []

    def register(name, b, ids):
        scores.append(
            [name, *b["c"], ordering(cities, b["c"]), *b["adjusted"], ordering(cities, b["adjusted"])]
        )
        weights.extend([name, code, w] for code, w in zip(ids, b["w"], strict=True))
        values.extend(
            [name, city, key, value]
            for city, row in zip(cities, b["x"])
            for key, value in zip(ids, row, strict=True)
        )

    means = panel.mean(axis=1)
    register("Baseline", baseline(means, cfg), J)
    for i, year in enumerate(years):
        register(str(year), baseline(panel[:, i, :], cfg), J)
        register("Without_" + str(year), baseline(np.delete(panel, i, axis=1).mean(1), cfg), J)
    observed = np.stack(indicators, axis=-1).mean(1)
    ix = [2, 3, 5, 6]
    for name, cols in [
        ("Education", [0, 1]),
        ("Structure", [2]),
        ("Employment", [3]),
        ("Demand", [2, 3]),
        ("Combined", range(4)),
    ]:
        x = means.copy()
        for k in cols:
            x[:, ix[k]] = observed[:, k]
        register(name, baseline(x, cfg), J)
    # Reduced four-indicator exercise uses only the city statistics.
    r = scale(observed)
    w = entropy(observed)[-1]
    c = topsis(r, w)[-1]
    gap = composite(r, w, [1, 2]) - composite(r, w, [3, 4])
    adjusted = match(c, gap, **cfg["penalty"])[1]
    register("Public_four", {"c": c, "adjusted": adjusted, "w": w, "x": observed}, [J[k] for k in ix])
    save(
        out / "A5_scenarios.csv",
        [
            "case",
            *(f"C_{i}" for i in cities),
            "closeness_order",
            *(f"A_{i}" for i in cities),
            "matching_order",
        ],
        scores,
    )
    save(out / "A5_weights.csv", ["case", "indicator", "weight"], weights)
    save(out / "A5_values.csv", ["case", "city", "indicator", "mean"], values)
