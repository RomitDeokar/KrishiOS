"""Audit coverage or run the isolated multi-crop optical gap benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import yaml

from krishios_ml.yield_.gap_benchmark import evaluate_fold, hash_id, method_metrics, metrics
from krishios_ml.yield_.gap_data import (
    DISTRICT,
    WEATHER_COLS,
    cohort,
    make_examples,
    optical_table,
)
from krishios_ml.yield_labels.dataset import KEYS


def load(path):
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "labels", "calendar", "weather", "optical", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory; benchmark outputs are immutable")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not args.audit_only:
        names = [f["name"] for f in cfg["folds"]]
        seeds = cfg["seeds"]
        if (
            not names
            or len(set(names)) != len(names)
            or not seeds
            or len(set(seeds)) != len(seeds)
            or any(not 0 <= s < 2**31 for s in seeds)
            or cfg["tree_rounds"] <= 0
            or cfg["gru_epochs"] < 0
        ):
            parser.error("Configure unique folds, valid seeds, and positive LightGBM rounds")
        if cfg["gru_epochs"]:
            try:
                import torch
            except ImportError:
                parser.error("Install PyTorch for GRU experiments or set gru_epochs: 0")
            torch.set_num_threads(1)
    weather_files = (
        sorted(args.weather.glob("*.parquet")) if args.weather.is_dir() else [args.weather]
    )
    if not weather_files:
        parser.error("No weather parquet files were found")
    daily = pd.concat(
        [load(p)[[DISTRICT, "date", *WEATHER_COLS]] for p in weather_files], ignore_index=True
    )
    selected, rejected = cohort(
        load(args.labels), load(args.calendar), crops=cfg["crops"], tiers=cfg["tiers"]
    )
    optical = optical_table(load(args.optical), cfg["monthly_publication_lag_days"])
    rows, rejected_weather = make_examples(
        selected,
        optical,
        daily,
        min_quality=cfg["min_good_share"],
        weather_lag=cfg["weather_publication_lag_days"],
    )
    args.out.mkdir(parents=True)

    def write(name, frame):
        frame.to_csv(args.out / f"{name}.csv", index=False)

    packages = {}
    for dependency in ("pandas", "numpy", "lightgbm", "torch", "pyarrow"):
        try:
            packages[dependency] = version(dependency)
        except PackageNotFoundError:
            continue
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    status = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=False
    )
    metadata = {
        "config": cfg,
        "audit_only": args.audit_only,
        "packages": packages,
        "git_commit": git.stdout.strip() or None,
        "git_dirty": bool(status.stdout.strip()),
        "inputs": {
            str(p): checksum(p) for p in [args.labels, args.calendar, args.optical, *weather_files]
        },
    }
    (args.out / "run.json").write_text(
        json.dumps({**metadata, "run_id": hash_id(metadata)}, indent=2) + "\n", encoding="utf-8"
    )
    write(
        "exclusions",
        pd.concat([rejected, pd.DataFrame(rejected_weather)], ignore_index=True).reindex(
            columns=[*KEYS, "cutoff", "reason"]
        ),
    )
    coverage = pd.DataFrame(
        [
            {
                "crop": r.crop,
                "season": r.season,
                "state": r.state,
                "year": r.year,
                "cutoff": r.cutoff,
                "n": 1,
                "optical_slots": len(r.dates),
                "usable_slots": int(np.isfinite(r.optical[:, 0]).sum()),
                "measured_low_slots": int(r.measured_low.sum()),
                "clean": int(r.clean),
                "has_contiguous_low": int((r.measured_low[:-1] & r.measured_low[1:]).any()),
                "has_history": int(r.history[2] > 0),
            }
            for r in rows
        ],
        columns=[
            "crop",
            "season",
            "state",
            "year",
            "cutoff",
            "n",
            "optical_slots",
            "usable_slots",
            "measured_low_slots",
            "clean",
            "has_contiguous_low",
            "has_history",
        ],
    )
    keys = ["crop", "season", "state", "year", "cutoff"]
    write("coverage", coverage.groupby(keys, as_index=False).sum())
    if args.audit_only:
        return
    predictions, masks, split, diagnostics = [], [], [], []
    for spec in cfg["folds"]:
        p, m, s, d = evaluate_fold(rows, spec, cfg)
        predictions.extend(p)
        masks.extend(m)
        split.extend(s)
        diagnostics.extend(d)
    write(
        "mask_diagnostics",
        pd.DataFrame(diagnostics, columns=["fold", "crop", "cutoff", "reason", "draws"]),
    )
    write("split_manifest", pd.DataFrame(split))
    write("masks", pd.DataFrame(masks))
    frame = pd.DataFrame(predictions)
    write("predictions", frame)
    scores, paired = metrics(frame, cfg["bootstrap_draws"], cfg["seeds"][0])
    write("mae", scores)
    write("paired_mae", paired)
    write("method_mae", method_metrics(frame, cfg["bootstrap_draws"], cfg["seeds"][0]))
    print(f"{len(rows)} examples; {len(frame)} predictions; {len(paired)} paired metric rows")
    if paired.empty:
        print("No matched gap comparisons. Inspect coverage and mask diagnostics before scoring.")


if __name__ == "__main__":
    main()
