"""Optional post-run comparison. No model stage reads these values."""

import argparse
import csv
from collections import Counter
from decimal import Decimal as D
from functools import cache
from pathlib import Path

from docx import Document

parser = argparse.ArgumentParser(description="Post-run appendix checks")
parser.add_argument("appendix", type=Path)
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent / "Run")
args = parser.parse_args()
ROOT = args.output
DOC = Document(args.appendix)
TABLES = [[[c.text.strip() for c in row.cells] for row in t.rows[1:]] for t in DOC.tables]
CITY = {"昆明": "Kunming", "玉溪": "Yuxi", "曲靖": "Qujing"}
LABEL = {
    **CITY,
    "正理想解": "Positive",
    "负理想解": "Negative",
    "教育资源利用": "Utilisation of educational resources",
    "相对技能匹配": "Relative skill matching",
    "产业吸纳能力": "Industrial absorption capacity",
    "专业结构覆盖": "Professional structure coverage",
    "极差": "Minmax",
    "向量": "Vector",
    "均值": "Mean",
    "重算熵权": "Reweighted",
    "（a）极差归一化": "Minmax",
    "（a）向量归一化": "Vector",
    "（a）均值归一化": "Mean",
    "（b）重算熵权": "Reweighted",
    "层次分析法预设情景": "AHP-TOPSIS",
    "多准则妥协解排序法": "VIKOR",
    "灰色关联度法": "Grey",
}
J = [f"J{i}" for i in range(1, 10)]
C = list(CITY.values())
RESULT = []


@cache
def rows(filename):
    with (ROOT / "outputs" / (filename + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def get(name, **keys):
    found = [row for row in rows(name) if all(row[key] == value for key, value in keys.items())]
    assert len(found) == 1, (name, keys, len(found))
    return found[0]


def ranking(chinese):
    return " > ".join(next(v for k, v in CITY.items() if k.startswith(s)) for s in chinese.split("＞"))


def check(table, key, column, ref, actual, filename, exact=False, category=False):
    if category:
        delta = tol = ""
        ok = ref == actual
        mode = "category"
    else:
        value = D(str(ref))
        delta = D(str(actual)) - value
        assert value.is_finite() and delta.is_finite()
        mode = "exact" if exact or value.as_tuple().exponent >= 0 else "rounded"
        tol = D(0) if mode == "exact" else D("0.5") * D(10) ** value.as_tuple().exponent + D("1e-12")
        ok = abs(delta) <= tol
    RESULT.append([table, key, column, ref, actual, delta, tol, int(ok), mode, filename + ".csv"])


def compare(table, key, fields, refs, row, name):
    for field, ref in zip(fields, refs, strict=True):
        if field == "ranking":
            check(table, key, field, ranking(ref), row[field], name, category=True)
        elif ref == "缺失":
            check(
                table,
                key,
                field,
                "Missing",
                "Missing" if row[field] == "" else row[field],
                name,
                category=True,
            )
        else:
            check(
                table,
                key,
                field,
                ref,
                row[field],
                name,
                exact=field
                in (
                    "trials",
                    "changed",
                    "count",
                    "rank",
                    "importance",
                    "updates_lower",
                    "updates_upper",
                ),
            )


for city, year, *vals in TABLES[0]:
    name = "A0_annual"
    compare("A0-1", CITY[city] + " " + year, J, vals, get(name, city=CITY[city], year=year), name)
for city, year, *pairs in TABLES[2]:
    name = "A0_components"
    for j, pair in zip(["J1", "J2", "J5", "J6", "J8"], pairs, strict=True):
        entry = get(name, city=CITY[city], year=year, indicator=j)
        compare(
            "A0-3",
            " ".join([CITY[city], year, j]),
            ["part_1", "part_2"],
            [z.strip() for z in pair.split("/")],
            entry,
            name,
        )

dist = ["d_plus", "d_minus", "closeness"]
specs = [
    (3, "A1-1", "A1_means", "city", J),
    (4, "A1-2", "A1_entropy", "indicator", C + ["entropy", "divergence"]),
    (5, "A1-3", "A1_weights", "indicator", ["local_pct", "weight_pct"]),
    (6, "A2", "A2_minmax", "city", J),
    (7, "A3", "A3_weighted", "city", J),
    (8, "A4-1", "A4_distances", "city", dist + ["rank"]),
    (9, "A4-2", "A4_matching", "city", ["supply", "demand", "gap", "penalty", "matching"]),
    (12, "A6-2", "A6_dimensions", "dimension", C),
    (17, "A9-1", "A9_judgment", "indicator", J),
    (18, "A9-2", "A9_weights", "indicator", ["importance", "weight"]),
    (19, "A9-3", "A9_ahp", "city", dist),
    (20, "A9-4", "A9_losses", "city", J),
    (21, "A9-5", "A9_vikor", "city", ["utility_loss", "max_regret", "Q", "rank"]),
    (22, "A10", "A10_grey", "city", J + ["grade"]),
    (23, "A11-1", "A11_vector", "city", J),
    (24, "A11-2", "A11_mean", "city", J),
    (25, "A11-3", "A11_entropy", "indicator", C + ["entropy", "divergence", "weight_pct"]),
    (26, "A11-4", "A11_vector_weighted", "city", J),
    (27, "A11-5", "A11_mean_weighted", "city", J),
    (28, "A11-6", "A11_reweighted_weighted", "city", J),
    (35, "A13-2", "A13_methods", "method", C + ["ranking", "spearman"]),
]
for n, table, name, key, fields in specs:
    assert len(rows(name)) == len(TABLES[n])
    for label, *values in TABLES[n]:
        ident = LABEL.get(label, label)
        compare(table, ident, fields, values[1:] if n == 5 else values, get(name, **{key: ident}), name)

for cityyear, indicator, before, after, remark in TABLES[11]:
    name = "A6_entry_checks"
    city, year = cityyear.split("，")
    current = get(name, city=CITY[city], year=year, indicator=indicator)
    compare(
        "A6-1",
        " ".join([CITY[city], year, indicator]),
        ["before", "after"],
        [before, after],
        current,
        name,
    )


def radius(v):
    return str(D(v.rstrip("%")) / 100)


for percent, city, *vals in TABLES[13]:
    name = "A7_bounds"
    line = get(name, radius=radius(percent), city=CITY[city])
    compare(
        "A7-1",
        percent + " " + CITY[city],
        [
            "search_lower",
            "search_upper",
            "vertex_lower",
            "vertex_upper",
            "max_error",
            "updates_lower",
            "updates_upper",
        ],
        vals[:-1] + vals[-1].split("/"),
        line,
        name,
    )
for pair, g, v, signs in TABLES[14]:
    name = "A7_radii"
    higher, lower = [CITY[i] for i in pair.split("—")]
    key = higher + " vs " + lower
    line = get(name, higher=higher, lower=lower)
    compare("A7-2", key, ["guaranteed_pct", "vertex_pct"], [g, v], line, name)
    for j, s, o in zip(J, signs.replace("−", "-").split(), line["direction"], strict=True):
        check("A7-2", key, j + "_sign", int(s + "1"), int(o + "1"), name, exact=True)
for percent, *values in TABLES[15]:
    name = "A8_counts"
    compare(
        "A8-1",
        percent,
        ["trials", "changed", "changed_pct", "Yuxi_over_Kunming", "Qujing_over_Yuxi"],
        values,
        get(name, radius=radius(percent)),
        name,
    )
for percent, city, *values in TABLES[16]:
    name = "A8_quantiles"
    compare(
        "A8-2",
        percent + " " + CITY[city],
        ["mean", "p025", "p975"],
        values,
        get(name, radius=radius(percent), city=CITY[city]),
        name,
    )
for m, city, *values in TABLES[29]:
    name = "A11_distances"
    compare(
        "A11-7",
        LABEL[m] + " " + CITY[city],
        dist,
        values,
        get(name, method=LABEL[m], city=CITY[city]),
        name,
    )

for rank, *values in TABLES[30]:
    if rank == "其他排名":
        name = "A12_sensitivity"
        known = {ranking(v[0]) for v in TABLES[30][:2]}
        other = sum(row["ranking"] not in known for row in rows(name))
        line = {"count": other, "share_pct": 100 * other / len(rows(name))}
        label = "Other"
    else:
        name = "A12_ranks"
        label = "Total" if rank == "合计" else ranking(rank)
        line = get(name, ranking=label)
    compare("A12", label, ["count", "share_pct"], values, line, name)
for n in [31, 32, 33]:
    for idx, *values in TABLES[n]:
        name = "A12_sensitivity"
        compare(
            f"A12-{n - 30}",
            idx,
            ["shortage", "surplus", "power", "decay"] + C + ["ranking"],
            values,
            get(name, id=idx),
            name,
        )

assert all(str(x).isascii() for row in RESULT for x in row), "Non-English value"
assert len({tuple(r[:3]) for r in RESULT}) == len(RESULT)
fn = ROOT / "checks" / "appendix.csv"
fn.parent.mkdir(parents=True, exist_ok=True)
with fn.open("w", encoding="utf-8", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(
        [
            "table",
            "row",
            "column",
            "reported",
            "computed",
            "difference",
            "tolerance",
            "match",
            "rule",
            "result_file",
        ]
    )
    out.writerows(RESULT)
print(len(RESULT), Counter(r[8] for r in RESULT), len({r[0] for r in RESULT}))
print(Counter(r[0] for r in RESULT))
print(sum(r[7] == 0 for r in RESULT), "mismatches")
for row in RESULT:
    if not row[7]:
        print(*row)
