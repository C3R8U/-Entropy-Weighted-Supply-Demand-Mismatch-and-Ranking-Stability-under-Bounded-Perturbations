"""City-year data, component aggregation and data-quality checks."""

import csv
from itertools import product

import numpy as np

J = [f"J{i}" for i in range(1, 10)]
COMPOSITE = (0, 1, 4, 5, 7)
DIRECT = {2: "schools", 3: "student_scale", 6: "employment_capacity", 8: "industrial_transfer"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def keyed(rows, key, required):
    index = {key(row): row for row in rows}
    if len(rows) != len(index) or set(index) != set(required):
        raise ValueError("Duplicate, missing or unexpected record keys")
    return index


def quality(panel, cfg, out):
    """A6 checks are applied to separate copies so that no raw record is edited."""
    cities, years = cfg["cities"], cfg["years"]
    changes = []
    for city, year, indicator, action in cfg["entry_tests"]:
        x = panel.copy()
        i, t, j = cities.index(city), years.index(year), J.index(indicator)
        if action == "interpolate" and 0 < t < len(years) - 1:
            x[i, t, j] = np.nan
            initial = None
            x[i, t, j] = (x[i, t - 1, j] + x[i, t + 1, j]) / 2
        elif action == "decimal_shift":
            initial = x[i, t, j] * 10
            x[i, t, j] = initial / 10
        else:
            raise ValueError("Unknown edit rule or missing neighbour")
        changes.append([city, year, indicator, initial, x[i, t, j], action, x[i, t, j] - panel[i, t, j]])
    save(
        out / "A6_entry_checks.csv",
        ["city", "year", "indicator", "before", "after", "rule", "difference_from_input"],
        changes,
    )
    x = panel.reshape(-1, 9)
    lo, hi = np.quantile(x, [0.25, 0.75], axis=0)
    pad = cfg["iqr_factor"] * (hi - lo)
    z = (x - x.mean(0)) / x.std(0, ddof=1)
    save(
        out / "A6_screening.csv",
        [
            "city",
            "year",
            "indicator",
            "value",
            "lower_fence",
            "upper_fence",
            "z_score",
            "iqr_flag",
            "sd_flag",
        ],
        (
            [
                city,
                year,
                J[j],
                x[i, j],
                lo[j] - pad[j],
                hi[j] + pad[j],
                z[i, j],
                int(not lo[j] - pad[j] <= x[i, j] <= hi[j] + pad[j]),
                int(abs(z[i, j]) > cfg["sd_limit"]),
            ]
            for i, (city, year) in enumerate(product(cities, years))
            for j in range(9)
        ),
    )


def aggregate(folder, cfg, out):
    cities, years = cfg["cities"], cfg["years"]
    keys = list(product(cities, years))
    direct = keyed(read(folder / "direct.csv"), lambda r: (r["city"], int(r["year"])), keys)
    parts = keyed(
        read(folder / "components.csv"),
        lambda r: (r["city"], int(r["year"]), r["indicator"], int(r["component"])),
        product(cities, years, [J[j] for j in COMPOSITE], (1, 2)),
    )
    beta = np.asarray(cfg["component_weights"])
    if beta.shape != (2,) or min(beta) < 0 or not np.isclose(beta.sum(), 1):
        raise ValueError("Invalid component weights")
    panel = np.empty((len(keys), 9))
    records = []
    for i, key in enumerate(keys):
        for j, col in DIRECT.items():
            panel[i, j] = float(direct[key][col])
        for j in COMPOSITE:
            pair = np.array([float(parts[(*key, J[j], k)]["value"]) for k in (1, 2)])
            if (pair < 0).any() or not np.isfinite(pair).all():
                raise ValueError(f"Invalid component at {key}")
            panel[i, j] = beta @ pair
            records.append([*key, J[j], *pair, panel[i, j]])
    if not np.isfinite(panel).all() or (panel < 0).any() or np.any(panel[:, 2] != np.floor(panel[:, 2])):
        raise ValueError("Expected finite nonnegative measures and integer school counts")
    save(out / "A0_components.csv", ["city", "year", "indicator", "part_1", "part_2", "value"], records)
    save(out / "A0_annual.csv", ["city", "year", *J], ([*k, *v] for k, v in zip(keys, panel)))
    panel = panel.reshape(len(cities), len(years), 9)
    quality(panel, cfg, out)
    return panel
