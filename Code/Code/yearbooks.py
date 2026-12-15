"""Optional import from the 2023, 2024 and 2025 Yunnan Statistical Yearbook ZIP releases."""

import argparse
import io
import re
from pathlib import Path
from zipfile import ZipFile

from inputs import save

CITIES = ["Kunming", "Yuxi", "Qujing"]
FIELDS = {
    "2-6": {2: "gdp_100m_cny", 4: "secondary_gva_100m_cny", 7: "industry_gva_100m_cny"},
    "8-6": {2: "industrial_enterprises", 3: "large", 4: "medium", 5: "small", 6: "micro"},
    "15-11": {2: "employment_10k", 4: "secondary_employment_10k"},
    "15-13": {2: "urban_unit_employment_10k", 5: "urban_manufacturing_employment_10k"},
}


def blocks(archive, year):
    import openpyxl
    import xlrd

    with ZipFile(archive) as z:
        for entry in z.namelist():
            name = entry.split("/")[-1]
            if "MACOSX" in entry or not name.endswith((".xls", ".xlsx")):
                continue
            if year < 2024 and not any(re.match(key + r"\s", name) for key in FIELDS):
                continue
            if name.endswith(".xls"):
                sheet = xlrd.open_workbook(file_contents=z.read(entry)).sheet_by_index(0)
                yield [sheet.row_values(i) for i in range(min(25, sheet.nrows))]
            else:
                wb = openpyxl.load_workbook(io.BytesIO(z.read(entry)), read_only=True, data_only=True)
                for sheet in wb:
                    if year == 2024 and not any(sheet.title.startswith(key) for key in FIELDS):
                        continue
                    yield list(sheet.iter_rows(max_row=25, max_col=15, values_only=True))
                wb.close()


def extract(archive, year):
    records = {city: {} for city in CITIES}
    for content in blocks(archive, year):
        head = "".join(str(z) for row in content[:3] for z in row if z)
        code = re.search(r"^(2-6|8-6|15-11|15-13)(?!\d)", head.strip())
        if not code or "续表" in head or "continued" in head.lower():
            continue
        fields = FIELDS[code[1]].copy()
        # Spacer columns move between editions. Use the first matching header
        # for the sector amount, before the percentage breakdown on its right.
        for idx, label in {
            "2-6": {4: "第二产业"},
            "15-11": {4: "第二产业"},
            "15-13": {5: "制造业"},
            "8-6": {2: "企业单位数"},
        }[code[1]].items():
            physical = min(
                k
                for row in content[:11]
                for k, cell in enumerate(row)
                if re.sub(r"\s", "", str(cell)).startswith(label)
            )
            fields[physical] = fields.pop(idx)
        print(year, head[:50])
        for row in content:
            if len(row) < 2 or str(row[1]).strip() not in records:
                continue
            rec = records[str(row[1]).strip()]
            for index, key in fields.items():
                if key in rec:
                    raise ValueError(f"Duplicate field in {head}")
                v = float(row[index])
                rec[key] = int(v) if code[1] == "8-6" else round(v, 8)
    fields = [key for group in FIELDS.values() for key in group.values()]
    for city, rec in records.items():
        if set(rec) != set(fields):
            raise ValueError((city, year, set(fields) - set(rec)))
        if sum(rec[k] for k in ["large", "medium", "small", "micro"]) != rec["industrial_enterprises"]:
            raise ValueError("Enterprise size breakdown does not reconcile")
        if not (
            0 < rec["industry_gva_100m_cny"] <= rec["secondary_gva_100m_cny"] <= rec["gdp_100m_cny"]
            and 0 < rec["urban_manufacturing_employment_10k"] <= rec["urban_unit_employment_10k"]
            and 0 < rec["secondary_employment_10k"] <= rec["employment_10k"]
        ):
            raise ValueError("Sector totals out of bounds")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs=3, type=Path, metavar="ZIP")
    parser.add_argument("--output", type=Path, default=Path("economy.csv"))
    args = parser.parse_args()
    panels = {y: extract(p, y) for y, p in zip([2022, 2023, 2024], args.archives)}
    keys = [s for group in FIELDS.values() for s in group.values()]
    save(
        args.output,
        ["city", "year", *keys],
        (
            [city, year, *(panel[city][k] for k in keys)]
            for city in CITIES
            for year, panel in panels.items()
        ),
    )
