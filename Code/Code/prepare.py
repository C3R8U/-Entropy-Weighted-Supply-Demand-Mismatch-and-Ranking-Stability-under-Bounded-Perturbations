"""Optional import of the two annual input tables in appendix A0."""

import argparse
from pathlib import Path

from inputs import COMPOSITE, DIRECT, J, save


def extract(path, folder):
    from docx import Document

    names = {"\u6606\u660e": "Kunming", "\u7389\u6eaa": "Yuxi", "\u66f2\u9756": "Qujing"}
    doc = Document(path)
    a, c = doc.tables[0], doc.tables[2]

    def rows(table, keys):
        if [cell.text.strip() for cell in table.rows[0].cells][2:] != keys or len(table.rows) != 10:
            raise ValueError("Expected the A0 annual input layout")
        for row in table.rows[1:]:
            city, year, *vals = [cell.text.strip() for cell in row.cells]
            yield names[city], int(year), vals

    direct, parts = [], []
    for city, year, values in rows(a, J):
        amounts = [float(values[j]) for j in DIRECT]
        direct.append(
            [city, year, *(int(v) if v.is_integer() and i != 1 else v for i, v in enumerate(amounts))]
        )
    for city, year, values in rows(c, [J[k] for k in COMPOSITE]):
        for j, cell in zip(COMPOSITE, values, strict=True):
            left, right = cell.split("/")
            for k, item in enumerate([left, right], 1):
                parts.append([city, year, J[j], k, item.strip()])
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "direct.csv", ["city", "year", *DIRECT.values()], direct)
    save(folder / "components.csv", ["city", "year", "indicator", "component", "value"], parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("Case"))
    args = parser.parse_args()
    extract(args.document, args.folder)
