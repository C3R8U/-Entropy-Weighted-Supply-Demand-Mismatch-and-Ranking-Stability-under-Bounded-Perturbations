"""Compact typeset tables and graphics from the current run."""

from inputs import read
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

INK, BLUE, SOFT, GREY = "#142D43", "#126697", "#EFF5F8", "#42596F"


def booklet(root, cfg):
    W, H = A4
    x = 37
    width = W - 2 * x
    c = Canvas(str(root / "Study.pdf"), pagesize=A4, invariant=True, pageCompression=1)
    c.setTitle("Supply, demand and ranking stability in Central Yunnan")
    c.setAuthor("")

    def text(X, y, s, size=10, face="Helvetica", colour=INK, right=False):
        c.setFillColor(HexColor(colour))
        c.setFont(face, size)
        (c.drawRightString if right else c.drawString)(X, H - y, str(s))

    def line(y):
        c.setStrokeColor(HexColor("#BCD0DA"))
        c.setLineWidth(0.6)
        c.line(x, H - y, W - x, H - y)

    def page(num, title, sub):
        text(
            x,
            36,
            "CENTRAL YUNNAN     /     VOCATIONAL EDUCATION AND INDUSTRIAL DEMAND",
            8.5,
            "Helvetica-Bold",
            BLUE,
        )
        text(W - x, 36, "2022 - 2024", 8.5, "Helvetica-Bold", BLUE, True)
        line(47)
        text(x, 82, title, 24, "Times-Bold")
        para(104, sub)
        line(H - 45)
        text(
            x,
            H - 28,
            "Three-city study     /     Annual example and statistical comparisons",
            8.5,
            "Helvetica",
            GREY,
        )
        text(W - x, H - 28, f"{num:02d}    /    05", 8.5, "Helvetica-Bold", BLUE, True)

    def para(y, s, size=10.2):
        for st in simpleSplit(s, "Helvetica", size, width - 1):
            text(x, y, st, size, "Helvetica", GREY)
            y += size * 1.42
        return y

    def heading(y, s):
        text(x, y, s, 12, "Helvetica-Bold", BLUE)

    def image(name, y):
        im = ImageReader(str(root / "figures" / (name + ".png")))
        a, b = im.getSize()
        ht = width * b / a
        c.drawImage(im, x, H - y - ht, width, ht)

    def table(y, head, records, widths, left=(0,), size=9.4, step=20):
        widths = [width * w / sum(widths) for w in widths]
        for i, row in enumerate([head, *records]):
            if not i or i % 2 == 0:
                c.setFillColor(HexColor(INK if not i else SOFT))
                c.rect(x, H - y - step, width, step, stroke=0, fill=1)
            x0 = x
            for j, (cell, n) in enumerate(zip(row, widths, strict=True)):
                f = "Helvetica-Bold" if not i else "Helvetica"
                s = size if i else size - 0.25
                s = min(s, s * (n - 10) / max(0.01, stringWidth(str(cell), f, s)))
                if s < 7:
                    raise ValueError(f"Cell too narrow for {cell}")
                text(
                    x0 + 5 if j in left else x0 + n - 5,
                    y + step * 0.5 + s * 0.35,
                    cell,
                    s,
                    f,
                    "#FFFFFF" if not i else INK,
                    j not in left,
                )
                x0 += n
            y += step
        line(y)
        return y

    def t(i):
        return read(root / "tables" / f"Table{i}.csv")

    def o(s):
        return read(root / "outputs" / (s + ".csv"))

    def fmt(v, n=3):
        return f"{float(v):.{n}f}"

    def cols(r, keys, n=3):
        return [fmt(r[k], n) for k in keys]

    cities = cfg["cities"]
    t2 = t(2)
    first = max(t2, key=lambda z: float(z["closeness"]))["city"]
    best = max(t2, key=lambda z: float(z["matching"]))["city"]
    page(
        1,
        "Supply, demand and ranking stability",
        f"{first} has the highest overall closeness. After the asymmetric penalty for mismatch, {best} ranks first. The baseline uses the supplementary annual example. Page 5 tests the effect of replacing selected inputs with public statistics.",
    )
    heading(164, "Figure 1     Evaluation framework")
    image("Figure1", 177)
    heading(459, "Table 2     Overall performance and supply-demand matching")
    alpha = float(t2[0]["radius"])
    records = [
        [
            v["city"],
            fmt(v["closeness"]),
            fmt(v["p025"]) + " - " + fmt(v["p975"]),
            *cols(v, ["supply", "demand", "penalty", "matching"]),
        ]
        for v in t2
    ]
    table(
        474,
        ["City", "Closeness", "Central 95%", "Supply", "Demand", "Penalty", "Matching"],
        records,
        [71, 66, 105, 62, 62, 62, 70],
        step=23,
    )
    para(
        588,
        f"The interval spans the 2.5th and 97.5th percentiles of {cfg['trials']:,} common-weight draws with a ±{alpha:.0%} perturbation. It describes variation under a specified distribution of weights.",
    )
    heading(653, "How to interpret the two scores")
    para(
        676,
        "Closeness compares a city with the best and worst observed combinations. The matching index also discounts the gap between its supply and demand scores. The two scores therefore answer different questions.",
    )
    para(
        738,
        "The gap is measured on a relative scale. It cannot be converted to a headcount of missing workers or graduates.",
    )
    c.showPage()

    weights = t(1)
    top = sorted(weights, key=lambda z: -float(z["weight_pct"]))[:2]
    share = sum(float(z["weight_pct"]) for z in weights[:5])
    page(
        2,
        "Where the weights come from",
        f"The five supply indicators carry {share:.2f}% of the total weight and the four demand indicators carry {100 - share:.2f}%. Weights reflect dispersion across three city means.",
    )
    heading(148, "Figure 2     Entropy and final indicator weights")
    image("Figure2", 158)
    heading(450, "Table 1     Three-year means, entropy and weights")
    records = []
    for j, z in enumerate(weights):
        n = 0 if j in (2, 6, 8) else (1 if j == 3 else 3)
        records.append(
            [
                z["indicator"] + "   " + z["name"],
                *cols(z, cities, n),
                *cols(z, ["entropy", "divergence", "local_pct", "weight_pct"], 2),
            ]
        )
    y = table(
        465,
        ["Indicator", *cities, "Entropy", "1 - E", "Local %", "Final %"],
        records,
        [145, 54, 48, 49, 49, 41, 56, 53],
        size=9,
        step=21,
    )
    para(
        y + 23,
        "Local weights sum to 100% within each criterion. Final weights sum to 100% across all nine indicators before rounding. J3 counts schools. J4, J7 and J9 retain the units of the annual example.",
    )
    para(
        y + 68,
        f"{top[0]['name']} and {top[1]['name'].lower()} together receive {sum(float(z['weight_pct']) for z in top):.2f}% of the total weight. The reference set comprises only the three cities shown here.",
    )
    c.showPage()

    page(
        3,
        "Dimensions and alternative rankings",
        "Each dimension combines range-scaled indicators using the entropy weights within its group. The group definitions are analytical assumptions. Full precision is retained until display.",
    )
    heading(150, "Figure 3     Four dimensions of alignment")
    image("Figure3", 163)
    para(
        404,
        "The four groups, in display order, are J3/J4/J5, J2/J8, J7/J9 and J1/J6. The skill score measures a weighted profile of teacher quality and skill demand. It does not measure a placement rate.",
        9.5,
    )
    heading(456, "Table 3     Normalisation protocols and alternative methods")
    records = [[v["method"], *cols(v, cities), v["ranking"], fmt(v["spearman"], 2)] for v in t(3)]
    y = table(
        469,
        ["Method", *cities, "Ranking", "Spearman"],
        records,
        [90, 58, 53, 55, 169, 65],
        left=(0, 4),
        step=21,
    )
    para(
        y + 23,
        "The first three rows hold raw-data weights fixed. The fourth recomputes entropy after range scaling. Each matrix uses its own column extrema. Lower Q is preferred for VIKOR. All other scores are maximised.",
    )
    para(
        y + 79,
        "AHP uses the prescribed reciprocal judgement matrix. Grey relational grades use the baseline entropy weights. Equal-weight grades are also provided in A10_grey.csv.",
    )
    c.showPage()

    page(
        4,
        "How stable is the baseline order?",
        "Individual extrema use the full perturbation box. The central portion of the distribution comes from draws of a shared weight vector for all three cities.",
    )
    heading(146, "Exact and empirical ranges")
    image("Intervals", 157)
    heading(375, "Table 4     Coordinate search and exhaustive vertex enumeration")
    t4 = t(4)
    records = [
        [
            f"{float(v['radius']):.0%}",
            v["city"],
            *cols(v, ["search_lower", "search_upper", "vertex_lower", "vertex_upper", "max_error"], 6),
        ]
        for v in t4
    ]
    y = table(
        389,
        ["Radius", "City", "Search low", "Search high", "Vertex low", "Vertex high", "Max. error"],
        records,
        [48, 70, 70, 74, 70, 74, 73],
        left=(0, 1),
        step=19,
    )
    lines = o("A7_radii")
    heading(y + 29, "Pairwise stability under common weights")
    y = table(
        y + 41,
        ["City pair", "Guarantee", "Vertex tie", "Direction, J1 to J9"],
        [
            [
                v["higher"] + " / " + v["lower"],
                fmt(v["guaranteed_pct"], 4) + "%",
                fmt(v["vertex_pct"], 4) + "%",
                "  ".join(v["direction"]),
            ]
            for v in lines
        ],
        [142, 97, 97, 140],
        step=20,
    )
    para(
        y + 20,
        "The guarantee is a sufficient radius. The first common vertex tie provides an upper bound for the continuous tie radius. Overlapping individual ranges alone do not establish a reversal.",
        9.6,
    )
    counts = o("A8_counts")
    para(
        y + 70,
        " ".join(
            f"At ±{float(v['radius']):.0%}, {int(v['changed']):,} of {int(v['trials']):,} draws changed the order ({float(v['changed_pct']):.3f}%)."
            for v in counts
        ),
    )
    c.showPage()

    page(
        5,
        "Which assumptions change the leader?",
        "Changing the penalty parameters tests the matching rule. Replacing selected inputs with public statistics tests the choice of measures. The two exercises keep different quantities fixed.",
    )
    heading(151, "Table 5     Penalty settings and matching scores")
    records = [
        [*cols(v, ["shortage", "surplus", "power", "decay"], 1), *cols(v, cities), v["ranking"]]
        for v in t(5)
    ]
    y = table(
        165,
        ["Shortage", "Surplus", "Power", "Decay", *cities, "Matching order"],
        records,
        [57, 49, 44, 44, 54, 43, 46, 146],
        left=(7,),
        size=9,
        step=19,
    )
    ranks = o("A12_ranks")
    para(
        y + 23,
        f"In the joint grid, {ranks[0]['count']} of {ranks[-1]['count']} settings ({fmt(ranks[0]['share_pct'], 2)}%) yield {ranks[0]['ranking']}. The last row above changes several settings at once.",
    )
    heading(458, "Alternative measures from city statistics")
    labels = {
        "Baseline": "Baseline",
        "Education": "Schools and enrolment",
        "Structure": "Industrial structure",
        "Employment": "Manufacturing employment",
        "Demand": "Both demand measures",
        "Combined": "All four replacements",
        "Public_four": "Four public measures only",
    }
    records = [
        [labels[v["case"]], *cols(v, ["A_" + s for s in cities]), v["matching_order"]]
        for v in o("A5_scenarios")
        if v["case"] in labels
    ]
    y = table(
        473,
        ["Matching scores", *cities, "Matching order"],
        records,
        [148, 58, 52, 58, 151],
        left=(0, 4),
        size=9.1,
        step=20,
    )
    para(
        y + 23,
        "The structure measure averages the secondary sector's output and employment shares. Manufacturing employment covers urban units. School coverage varies across education releases. These definitions differ from the nine-indicator baseline.",
    )
    para(
        y + 85,
        "The last row uses a smaller model. Scores across models are on different relative scales. Compare the rankings within each row.",
    )
    c.showPage()
    c.save()
