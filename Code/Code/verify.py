"""Independent checks on exported records. Run after reproduce.py."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from inputs import aggregate, read, save
from model import baseline, entropy, topsis


def verify(data, root):
    out = root / "outputs"
    run = json.loads((root / "logs" / "run.json").read_text(encoding="utf8"))
    cfg = run["config"]
    cities = cfg["cities"]
    records = []

    def compare(name, a, b, tol=1e-12):
        err = np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))
        if not err <= tol:
            raise ArithmeticError(f"{name} error {err} exceeds {tol}")
        records.append([name, err, tol, "pass"])

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    for path in run["inputs"]:
        if digest(data / path) != run["inputs"][path]:
            raise ValueError(f"Input changed: {path}")
    for path, expected in run["outputs"].items():
        if digest(root / path) != expected:
            raise ValueError(f"Output changed: {path}")
    if "booklet_sha256" in run and digest(root / "Study.pdf") != run["booklet_sha256"]:
        raise ValueError("Study.pdf changed")
    with TemporaryDirectory() as temp:
        panel = aggregate(data / "Case", cfg, Path(temp))
    means = panel.mean(axis=1)
    # A0 describes a symmetric annual example and two proportional components.
    annual_step = 0.03 * means
    annual_step[:, [2, 3, 6, 8]] = [1, 0.2, 1, 1]
    compare("midpoint", panel[:, 1], means)
    compare("annual decrement", means - panel[:, 0], annual_step)
    compare("annual increment", panel[:, 2] - means, annual_step)
    parts = read(out / "A0_components.csv")
    for i, scale in [(1, 0.98), (2, 1.02)]:
        compare(
            "component " + str(i),
            [float(r["part_" + str(i)]) for r in parts],
            [float(r["value"]) * scale for r in parts],
        )
    b = baseline(means, cfg)
    w, r = b["w"], b["r"]
    compare("weight sum", w.sum(), 1)
    compare("weight invariance under unit changes", entropy(means * np.arange(1, 10))[-1], w)
    compare("distance invariance under weight scaling", topsis(r, w * 7)[3], b["c"])
    compare(
        "weighted scores",
        topsis(r, w)[3],
        [v["closeness"] for v in read(root / "tables" / "Table2.csv")],
    )
    # A deterministic input change must propagate through entropy and TOPSIS.
    alt = means.copy()
    alt[0, 0] *= 0.95
    if np.allclose(baseline(alt, cfg)["c"], b["c"]):
        raise ValueError("Closeness did not respond to the test edit")
    records.append(["input response", 0, 0, "pass"])

    # Re-evaluate with explicitly renormalised weights rather than q dot products.
    def explicit(delta):
        weights = (1 + delta) * w
        weights /= weights.sum(1)[:, None]
        scores = []
        for row in r:
            dp = np.linalg.norm(weights * (1 - row), axis=1)
            dn = np.linalg.norm(weights * row, axis=1)
            scores.append(dn / (dp + dn))
        return np.array(scores).T

    counts = read(out / "A8_counts.csv")
    for rad in cfg["radii"]:
        tag = f"{rad * 100:g}"
        vertices = np.loadtxt(out / f"A7_vertices_{tag}.csv", delimiter=",", skiprows=1)
        compare("vertices " + tag, vertices.shape, [2 ** len(w), 1 + len(w) + len(cities)], 0)
        compare("distinct vertices " + tag, len(np.unique(vertices[:, 1:10], axis=0)), 2**9, 0)
        compare("endpoint scores " + tag, explicit(rad * vertices[:, 1:10]), vertices[:, 10:])
        draws = np.loadtxt(out / f"A8_mc_{tag}.csv", delimiter=",", skiprows=1)
        compare("trial numbers " + tag, draws[:, 0], np.arange(1, cfg["trials"] + 1), 0)
        delta = np.random.Generator(np.random.PCG64(cfg["seed"])).uniform(-rad, rad, (cfg["trials"], 9))
        compare("random sequence " + tag, delta, draws[:, 1:10], 0)
        scores = explicit(delta)
        compare("all closeness scores " + tag, scores, draws[:, 10:13])
        order = np.argsort(-b["c"])
        changed = (np.diff(scores[:, order], axis=1) > 0).any(1)
        compare("order changes " + tag, changed, draws[:, 13], 0)
        compare(
            "count " + tag,
            changed.sum(),
            next(s["changed"] for s in counts if float(s["radius"]) == rad),
            0,
        )
        for i, city in enumerate(cities):
            rec = next(
                s
                for s in read(out / "A8_quantiles.csv")
                if float(s["radius"]) == rad and s["city"] == city
            )
            compare(
                "quantiles " + tag + " " + city,
                np.percentile(scores[:, i], [2.5, 97.5]),
                [rec["p025"], rec["p975"]],
            )
    roots = read(out / "A7_directional_roots.csv")
    compare("directional record count", len(roots), (len(cities) - 1) * 2**9, 0)
    differences = []
    for rec in roots:
        for field in ["radius1", "radius2"]:
            if rec[field]:
                alpha = float(rec[field])
                delta = np.array([[alpha if k == "+" else -alpha for k in rec["direction"]]])
                scores = explicit(delta)[0]
                differences.append(
                    scores[cities.index(rec["higher"])] - scores[cities.index(rec["lower"])]
                )
    compare("all admissible vertex ties", differences, 0, 1e-10)
    rows = read(out / "A12_sensitivity.csv")
    fields = ["shortage", "surplus", "power", "decay"]
    compare(
        "grid coverage",
        len({tuple(v[k] for k in fields) for v in rows}),
        math.prod(len(cfg["grid"][k]) for k in fields),
        0,
    )
    for city, i in zip(cities, range(3)):
        gap = b["gap"][i]
        alt = [
            b["c"][i]
            * math.exp(
                -float(s["decay"])
                * float(s["shortage" if gap < 0 else "surplus"])
                * abs(gap) ** float(s["power"])
            )
            for s in rows
        ]
        compare("parameter grid " + city, alt, [s[city] for s in rows])
    folder = root / "logs"
    save(folder / "validation.csv", ["check", "max_absolute_error", "tolerance", "status"], records)
    print(f"{len(records)} checks passed. Input and output hashes verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent.parent / "Data")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent / "Run")
    args = parser.parse_args()
    verify(args.data, args.output)
