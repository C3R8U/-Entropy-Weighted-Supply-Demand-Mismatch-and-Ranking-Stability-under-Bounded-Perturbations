"""Optional post-run comparison. No model stage reads these values."""

import argparse
import csv
from collections import Counter
from decimal import Decimal as D
from pathlib import Path

from docx import Document
from openpyxl import load_workbook

parser = argparse.ArgumentParser(description="Post-run table and figure checks")
parser.add_argument("paper", type=Path)
parser.add_argument("workbook", type=Path)
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent / "Run")
args = parser.parse_args()
root = args.output
dest = root / "checks"
dest.mkdir(exist_ok=True)
data = Document(args.paper)
workbook = load_workbook(args.workbook, read_only=True, data_only=True)


def read(f):
    with (root / "tables" / f).open(encoding="utf8") as fp:
        return list(csv.DictReader(fp))


def rank(s):
    return " > ".join({"昆": "Kunming", "玉": "Yuxi", "曲": "Qujing"}[i] for i in s.split("＞"))


cities = ["Kunming", "Yuxi", "Qujing"]
results = []


def check(table, key, field, val, actual, precision=None):
    if field == "ranking":
        v = rank(val)
        results.append([table, key, field, v, actual, "", "", int(v == actual)])
        return
    v = D(str(val))
    delta = D(str(actual)) - v
    n = precision if precision is not None else -v.as_tuple().exponent
    eps = D("0.5") * D(10) ** (-n) + D("1e-12") if n > 0 else D(0)
    results.append([table, key, field, v, actual, delta, eps, int(abs(delta) <= eps)])


for i, t in enumerate(data.tables, 1):
    name = "Table" + str(i)
    rows = read(name + ".csv")
    for j, (r, row) in enumerate(zip(rows, t.rows[1:], strict=True)):
        a = [c.text.strip() for c in row.cells]
        if i == 1:
            fields = cities + ["entropy", "divergence", "local_pct", "weight_pct"]
            nums = a[1:]
            key = r["indicator"]
        if i == 2:
            fields = ["closeness", "p025", "p975", "supply", "demand", "penalty", "matching"]
            nums = [a[1], *a[2].split("–"), *a[3:]]
            key = r["city"]
        if i == 3:
            fields = cities + ["ranking", "spearman"]
            nums = a[1:]
            key = r["method"]
        if i == 4:
            fields = ["search_lower", "search_upper", "vertex_lower", "vertex_upper", "max_error"]
            nums = [*a[2].split("–"), *a[3].split("–"), a[4]]
            key = r["city"] + " " + r["radius"]
        if i == 5:
            fields = list(r.keys())
            nums = a
            key = str(j + 1)
        for field, v in zip(fields, nums, strict=True):
            check(name, key, field, v, r[field])
for i in (2, 3):
    name = "Figure" + str(i)
    for r, ref in zip(read(name + ".csv"), list(workbook[f"Figure {i}"].values)[1:], strict=True):
        for k, col in enumerate(["entropy", "weight_pct"] if i == 2 else cities):
            check(
                name,
                r["indicator" if i == 2 else "dimension"],
                col,
                ref[k + 1],
                r[col],
                2 if i == 2 else 3,
            )
workbook.close()
with (dest / "article.csv").open("w", encoding="utf8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["item", "row", "column", "reported", "computed", "difference", "tolerance", "match"])
    w.writerows(results)
print(Counter((r[0], r[-1]) for r in results))
for row in results:
    if not row[-1]:
        print(row)
