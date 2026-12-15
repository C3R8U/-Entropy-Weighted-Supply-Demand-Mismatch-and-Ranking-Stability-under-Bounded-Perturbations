"""Run the full study from four city-level CSV files."""

import argparse
import datetime
import hashlib
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import scipy
from inputs import aggregate, read, save
from model import baseline, comparisons, report_baseline, sensitivity
from scenarios import evaluate
from solver import solve

HERE = Path(__file__).resolve().parent


def hardware():
    cpu = platform.processor()
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as k:
                cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return {
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "architecture": platform.machine(),
        "os": platform.system() + " " + platform.release(),
        "compute": "CPU, float64",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
    }


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(b, cfg, out, tables):
    stats = read(out / "A8_quantiles.csv")
    bands = {v["city"]: v for v in stats if float(v["radius"]) == max(cfg["radii"])}
    save(
        tables / "Table2.csv",
        ["city", "closeness", "radius", "p025", "p975", "supply", "demand", "penalty", "matching"],
        (
            [
                city,
                b["c"][i],
                bands[city]["radius"],
                bands[city]["p025"],
                bands[city]["p975"],
                *(b[k][i] for k in ("supply", "demand", "penalty", "adjusted")),
            ]
            for i, city in enumerate(cfg["cities"])
        ),
    )
    fields = [
        "radius",
        "city",
        "search_lower",
        "search_upper",
        "vertex_lower",
        "vertex_upper",
        "max_error",
    ]
    save(tables / "Table4.csv", fields, ([v[k] for k in fields] for v in read(out / "A7_bounds.csv")))


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf8"))
    if cfg["generator"] != "PCG64" or cfg["trials"] < 1:
        raise ValueError("This protocol requires PCG64 and positive trials")
    data = (args.data or HERE / cfg["data_dir"]).resolve()
    root = (args.output or HERE / cfg["output_dir"]).resolve()
    if root in (HERE, data) or root in HERE.parents or root in data.parents:
        raise ValueError("Select a separate results directory")
    out, tables, logs, figures = [root / d for d in ("outputs", "tables", "logs", "figures")]
    for d in (out, tables, logs, figures):
        d.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(logs / "experiment.log", "w", encoding="utf8"),
            logging.StreamHandler(),
        ],
        force=True,
    )
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logger = logging.getLogger("study")
    started = time.perf_counter()
    command = ["python", "reproduce.py"]
    for key, directory in [("--config", args.config), ("--data", data), ("--output", root)]:
        try:
            rel = os.path.relpath(directory, HERE)
        except ValueError:
            rel = str(directory)
        command.extend([key, Path(rel).as_posix()])
    if args.no_plots:
        command.append("--no-plots")
    metadata = {
        "utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "environment": hardware(),
        "config": cfg,
        "command": command,
        "inputs": {p.relative_to(data).as_posix(): sha(p) for p in sorted(data.rglob("*.csv"))},
        "source": {p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
        "config_hash": sha(args.config),
    }
    logger.info("Study started | %s", metadata["environment"])
    panel = aggregate(data / "Case", cfg, out)
    logger.info("A0 %s city-year-indicator tensor", panel.shape)
    b = baseline(panel.mean(1), cfg)
    dims = report_baseline(b, cfg, out, tables)
    logger.info("A1-A4 C=%s A=%s", b["c"], b["adjusted"])
    evaluate(panel, cfg, data / "Statistics", out)
    logger.info("A5-A6 definition and entry checks complete")
    solve(b["r"], b["w"], cfg, out, logger)
    comparisons(b, cfg, out, tables)
    counts = sensitivity(b, cfg, out, tables)
    summary(b, cfg, out, tables)
    logger.info("A9-A13 rankings %s", dict(counts))
    if not args.no_plots:
        from figures import draw

        draw(b, dims, cfg, figures, out)
        from booklet import booklet

        booklet(root, cfg)
        metadata["booklet_sha256"] = sha(root / "Study.pdf")
    metadata["elapsed_seconds"] = time.perf_counter() - started
    metadata["outputs"] = {
        p.relative_to(root).as_posix(): sha(p)
        for folder in (out, tables, figures)
        for p in sorted(folder.glob("*"))
        if p.is_file()
    }
    (logs / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
    logger.info(
        "Completed %d files in %.2f seconds", len(metadata["outputs"]), metadata["elapsed_seconds"]
    )


if __name__ == "__main__":
    try:
        run()
    except Exception:
        logging.getLogger("study").exception("Study stopped")
        sys.exit(1)
