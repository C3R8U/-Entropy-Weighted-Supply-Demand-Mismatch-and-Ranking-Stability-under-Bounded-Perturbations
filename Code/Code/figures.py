"""Publication graphics from the in-memory evaluation and the current solver run."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from inputs import read
from matplotlib.patches import FancyBboxPatch

INK = "#162D44"
BLUE, ORANGE, SLATE = "#10659A", "#B54C0B", "#465B74"
LINES = [BLUE, ORANGE, SLATE]
FILLS = ["#E4F2F9", "#FCEADA", "#E6EBF0"]
HATCH = ["///", "...", "xxx"]


def export(fig, doc, name):
    fig.savefig(doc / (name + ".png"), dpi=340, facecolor="white", metadata={"Software": None})
    fig.savefig(
        doc / (name + ".pdf"), metadata={"Creator": None, "Producer": None, "CreationDate": None}
    )
    plt.close(fig)


def framework(cfg):
    fig, ax = plt.subplots(figsize=(11, 5.25))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 11), ylim=(0, 5.25))
    ax.axis("off")

    def box(x, y, w, h, fill, c="#FFFFFF"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.07", fc=fill, ec=c, lw=0.8
            )
        )

    def label(x, y, t, size=10, c=INK, bold=False, ha="center"):
        ax.text(
            x, y, t, fontsize=size, color=c, fontweight="bold" if bold else "normal", ha=ha, va="center"
        )

    def arrow(x, y, u, v):
        ax.annotate(
            "",
            (u, v),
            (x, y),
            arrowprops={"arrowstyle": "-|>", "lw": 1.35, "color": SLATE, "shrinkA": 0, "shrinkB": 0},
        )

    for k, (x, start, end, title) in enumerate(
        [(0.14, 0, 5, "Vocational education supply"), (7.90, 5, 9, "Industrial demand")]
    ):
        box(x, 1.37, 2.96, 3.7, FILLS[k])
        label(x + 1.48, 4.74, title, 11, LINES[k], True)
        for j in range(start, end):
            y = 4.10 - (j - start) * (2.2 / (end - start - 1))
            label(x + 0.22, y, f"J{j + 1}", 10, LINES[k], True, "left")
            label(x + 0.63, y, cfg["indicators"][j], 10, INK, False, "left")
    arrow(3.10, 4.64, 3.55, 4.64)
    arrow(7.90, 4.64, 7.45, 4.64)
    for i, (head, sub) in enumerate(
        [
            ("Three-year means", "Raw entropy weights and range scaling"),
            ("TOPSIS evaluation", "Distances to both ideals and closeness"),
            ("Ranking stability", "Bounds, shared vertices and random draws"),
            ("Supply and demand", "Directional gap and asymmetric penalty"),
        ]
    ):
        y = 4.65 - i * 0.96
        box(3.57, y - 0.39, 3.86, 0.78, "#F3F6F8", "#C6D3DF")
        label(5.5, y + 0.13, head, 11, INK, True)
        label(5.5, y - 0.15, sub, 9, SLATE)
        if i < 3:
            arrow(5.5, y - 0.39, 5.5, y - 0.57)
    arrow(5.5, 1.37, 5.5, 1.04)
    box(0.14, 0.16, 10.72, 0.85, INK)
    label(5.5, 0.72, "Performance, matching and sensitivity to assumptions", 12, "white", True)
    label(
        5.5,
        0.38,
        "Compare alternative rankings before drawing conclusions for education and industrial policy.",
        10,
        "#DDEAF1",
    )
    return fig


def grid(ax):
    ax.grid(axis="y", lw=0.65, color="#D5DEE7")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.spines[["left", "bottom"]].set_linewidth(0.65)


def weights(b, cfg):
    fig, (ax, bx) = plt.subplots(
        2, 1, figsize=(11, 5.4), sharex=True, gridspec_kw={"height_ratios": [0.85, 1]}
    )
    fig.subplots_adjust(left=0.086, right=0.99, bottom=0.163, top=0.87, hspace=0.12)
    for a in (ax, bx):
        grid(a)
        a.axvline(4.5, color="#758999", ls=(0, (3, 3)), lw=1)
    x = np.arange(9)
    for k, (idx, head) in enumerate(
        [(x[:5], "(a) Vocational education supply"), (x[5:], "(b) Industrial demand")]
    ):
        ax.text(
            idx.mean(),
            1.121,
            head,
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color=LINES[k],
            transform=ax.get_xaxis_transform(),
        )
        ax.plot(
            [idx[0] - 0.4, idx[-1] + 0.4],
            [1.047] * 2,
            color=LINES[k],
            lw=1.7,
            clip_on=False,
            transform=ax.get_xaxis_transform(),
        )
        ax.plot(idx, b["e"][idx], color=LINES[k], marker=["o", "D"][k], mfc="white", mew=1.4, lw=1.7)
        bars = bx.bar(
            idx, b["w"][idx] * 100, width=0.64, facecolor=FILLS[k], ec=LINES[k], lw=1, hatch=HATCH[k]
        )
        bx.bar_label(bars, padding=4, fmt="%.2f", fontsize=10)
        for i in idx:
            ax.annotate(
                f"{b['e'][i]:.2f}", (i, b["e"][i]), (0, 8), textcoords="offset points", ha="center"
            )
    ax.set(xlim=(-0.55, 8.55), ylim=(0.65, 1.09), yticks=[0.7, 0.8, 0.9, 1], ylabel=r"Entropy  $E_j$")
    bx.set(ylim=(0, 25.3), yticks=range(0, 26, 5), ylabel="Weight (%)")
    labels = [s.replace(" ", "\n", 1) for s in cfg["indicators"]]
    labels[2] = "Number of\nschools"
    labels[7] = "Skill demand\nlevel"
    bx.set_xticks(x, labels, fontsize=9)
    return fig


def dimensions(dims, cfg):
    fig, ax = plt.subplots(figsize=(10, 4.35))
    fig.subplots_adjust(left=0.078, right=0.985, top=0.85, bottom=0.174)
    grid(ax)
    for k, name in enumerate(cfg["cities"]):
        bars = ax.bar(
            np.arange(4) + (k - 1) * 0.233,
            dims[:, k],
            0.224,
            label=name,
            ec=LINES[k],
            facecolor=FILLS[k],
            lw=1,
            hatch=HATCH[k],
        )
        ax.bar_label(bars, padding=4, fmt="%.3f", fontsize=9)
    ax.set(ylim=(0, 1.075), xlim=(-0.52, 3.52), ylabel="Dimension score")
    ax.set_xticks(
        range(4), [s.rsplit(" ", 1)[0] + "\n" + s.rsplit(" ", 1)[1] for s in cfg["dimensions"]]
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, frameon=False)
    return fig


def intervals(b, cfg, out):
    rows = read(out / "A7_bounds.csv")
    qs = read(out / "A8_quantiles.csv")
    fig, axes = plt.subplots(1, len(cfg["radii"]), figsize=(10, 3.6), squeeze=False, sharex=True)
    fig.subplots_adjust(left=0.11, right=0.975, top=0.82, bottom=0.245, wspace=0.32)
    for ax, radius in zip(axes[0], cfg["radii"]):
        grid(ax)
        ax.grid(visible=False, axis="y")
        ax.grid(visible=True, axis="x", lw=0.6, color="#D5DEE7")
        ax.set_title(f"±{radius:.0%} perturbation", fontsize=12, weight="bold", pad=14)
        for k, city in enumerate(cfg["cities"]):
            y = 2 - k

            def row(data, radius=radius, city=city):
                return next(m for m in data if float(m["radius"]) == radius and m["city"] == city)

            r, q = row(rows), row(qs)
            lo, hi = float(r["vertex_lower"]), float(r["vertex_upper"])
            ax.plot([lo, hi], [y, y], color=LINES[k], marker="|", markersize=10, lw=1.3)
            ax.plot(
                [float(q["p025"]), float(q["p975"])],
                [y, y],
                lw=7,
                solid_capstyle="butt",
                color=LINES[k],
                alpha=0.68,
            )
            ax.scatter(b["c"][k], y, color=INK, edgecolor="white", s=54, zorder=4)
        ax.set(ylim=(-0.47, 2.48), yticks=[2, 1, 0], yticklabels=cfg["cities"], xlabel="Closeness")
        ax.spines["left"].set_visible(False)
    fig.text(
        0.52,
        0.03,
        "Thin range with end caps = exact bounds        Thick range = central 95% of draws        Dot = baseline",
        ha="center",
        fontsize=9.5,
        color=SLATE,
    )
    return fig


def draw(b, dims, cfg, figures, out):
    with mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.labelsize": 11,
            "axes.edgecolor": SLATE,
            "xtick.color": INK,
            "ytick.color": INK,
            "hatch.linewidth": 0.48,
            "pdf.fonttype": 42,
        }
    ):
        export(framework(cfg), figures, "Figure1")
        export(weights(b, cfg), figures, "Figure2")
        export(dimensions(dims, cfg), figures, "Figure3")
        export(intervals(b, cfg, out), figures, "Intervals")
