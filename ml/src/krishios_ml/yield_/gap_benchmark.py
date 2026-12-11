"""Frozen joint holdouts, shared evaluation masks, and paired forecast metrics."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from itertools import groupby

import numpy as np
import pandas as pd

from krishios_ml.yield_.data import HISTORY_LAG
from krishios_ml.yield_.gap_models import OpticalGate, SequenceModel, Tree
from krishios_ml.yield_.gaps import paired_masks, pattern_library


def hash_id(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


def partition(rows, spec):
    states = set(spec["holdout_states"])
    train_until, test_from, test_until = [
        int(spec[k]) for k in ("train_until", "test_from", "test_until")
    ]
    if not states or not train_until + HISTORY_LAG <= test_from <= test_until:
        raise ValueError("Fold needs held-out states and a test period after the label lag")
    calibration = set(spec.get("gate_calibration_states", []))
    if states & calibration:
        raise ValueError("Gate calibration and test states must be disjoint")
    train = [r for r in rows if r.state not in (states | calibration) and r.year <= train_until]
    test = [r for r in rows if r.state in states and test_from <= r.year <= test_until]
    train_tasks = {(r.crop, r.season, r.cutoff) for r in train}
    test_tasks = {(r.crop, r.season, r.cutoff) for r in test}
    if not train or len({r.crop for r in test}) < 2 or test_tasks - train_tasks:
        raise ValueError(
            f"Fold {spec['name']} needs >=2 test crops and source support for each task"
        )
    return train, test


def longest_gap(slots):
    return max(
        (len(list(g)) for _, g in groupby(enumerate(slots), lambda p: p[0] - p[1])), default=0
    )


def evaluate_fold(rows, spec, cfg):
    train, test = partition(rows, spec)
    gate_states = set(spec.get("gate_calibration_states", []))
    calibration = [r for r in rows if r.state in gate_states and r.year <= spec["train_until"]]
    if gate_states:

        def tasks(subset):
            return {(r.crop, r.season, r.cutoff) for r in subset}

        if not tasks(test) <= tasks(calibration) <= tasks(train):
            raise ValueError("Gate calibration needs source and calibration support for each task")
    library = pattern_library(train)
    split = [
        {
            "fold": spec["name"],
            "split": name,
            "example_id": r.id,
            "crop": r.crop,
            "state": r.state,
            "year": r.year,
            "cutoff": r.cutoff,
            "issuance": str(r.issuance.date()),
        }
        for name, subset in (("train", train), ("gate_calibration", calibration), ("test", test))
        for r in subset
    ]
    predictions, masks, checks = [], [], Counter()
    for seed in cfg["seeds"]:

        def draw(r, purpose, seed=seed):
            rng = np.random.default_rng(int(hash_id([seed, spec["name"], purpose, r.id]), 16))
            return paired_masks(library.get(r.mask_key, ()), r.stages, r.season_id, rng)

        conditions = {
            k: [] for k in ("clean", "natural", "random_gap", "quality_gap", "stage_scattered")
        }
        for r in test:
            if not r.clean:
                conditions["natural"].append((r, ()))
                continue
            conditions["clean"].append((r, ()))
            draws = draw(r, "test")
            if draws is None:
                checks[(r.crop, r.cutoff, "no_compatible_donor")] += 1
                continue
            for condition, slots in draws.items():
                if slots is None:
                    checks[(r.crop, r.cutoff, "infeasible_stage_scatter")] += 1
                else:
                    conditions[condition].append((r, slots))
        test_items, meta = [], []
        for condition, items in conditions.items():
            for row, slots in items:
                dates = [row.dates[i] for i in slots]
                mask_id = hash_id([spec["name"], seed, row.id, condition, dates])
                masks.append(
                    {
                        "mask_id": mask_id,
                        "fold": spec["name"],
                        "seed": seed,
                        "example_id": row.id,
                        "condition": condition,
                        "deleted_dates": json.dumps(dates),
                        "deleted_count": len(slots),
                        "longest_deletion_run": longest_gap(slots),
                        "natural_missing_count": int((~np.isfinite(row.optical[:, 0])).sum()),
                        "measured_low_count": int(row.measured_low.sum()),
                    }
                )
                test_items.append((row, slots))
                meta.append((mask_id, condition))
        base = [(r, ()) for r in train]
        gate_items = [(r, ()) for r in calibration]
        for r in calibration:
            draws = draw(r, "gate") if r.clean else None
            if draws:
                gate_items.extend((r, draws[k]) for k in ("random_gap", "quality_gap"))
        augmentation = {k: [] for k in ("random_gap", "quality_gap")}
        if cfg["gru_epochs"]:
            for r in train:
                draws = draw(r, "train") if r.clean else None
                for k in augmentation:
                    augmentation[k].append((r, draws[k] if draws else ()))
            if not any(slots for _, slots in augmentation["quality_gap"]):
                checks[("all", "all", "no_gru_training_augmentations")] += 1
        for local_history in (False, True):
            regime = "history_available" if local_history else "cold_start"

            def record(name, items, entries, values, seed=seed, regime=regime):
                for (r, _), (mask_id, condition), value in zip(items, entries, values, strict=True):
                    value = float(max(value, 0))
                    predictions.append(
                        {
                            "fold": spec["name"],
                            "seed": seed,
                            "example_id": r.id,
                            "mask_id": mask_id,
                            "crop": r.crop,
                            "season": r.season,
                            "state": r.state,
                            "year": r.year,
                            "cutoff": r.cutoff,
                            "regime": regime,
                            "condition": condition,
                            "model": name,
                            "target": r.target,
                            "prediction": value,
                            "abs_error": abs(value - r.target),
                        }
                    )

            experts, expert_predictions = {}, {}
            for mode in ("weather", "quality", "fusion"):
                model = Tree(mode, local_history, seed, cfg["tree_rounds"]).fit(base)
                experts[mode] = model
                expert_predictions[mode] = model.predict(test_items)
                record(f"lgbm_shared_{mode}", test_items, meta, expert_predictions[mode])
            if gate_items:
                cal_weather = experts["weather"].predict(gate_items)
                cal_fusion = experts["fusion"].predict(gate_items)
                for name, structured in (("coverage", False), ("structured", True)):
                    gate = OpticalGate(structured).fit(gate_items, cal_weather, cal_fusion)
                    pred = gate.predict(
                        test_items, expert_predictions["weather"], expert_predictions["fusion"]
                    )
                    record(f"lgbm_gate_{name}", test_items, meta, pred)
            for crop in sorted({r.crop for r in test}):
                idx = [i for i, (r, _) in enumerate(test_items) if r.crop == crop]
                items = [test_items[i] for i in idx]
                model = Tree("fusion", local_history, seed, cfg["tree_rounds"]).fit(
                    [item for item in base if item[0].crop == crop]
                )
                record("lgbm_per_crop_fusion", items, [meta[i] for i in idx], model.predict(items))
            if local_history:
                ids = [i for i, (r, _) in enumerate(test_items) if np.isfinite(r.history[0])]
                record(
                    "history_mean",
                    [test_items[i] for i in ids],
                    [meta[i] for i in ids],
                    [test_items[i][0].history[0] for i in ids],
                )
            if cfg["gru_epochs"]:
                training_sets = {"unmasked": base}
                if any(slots for _, slots in augmentation["quality_gap"]):
                    training_sets.update(augmentation)
                for name, training in training_sets.items():
                    model = SequenceModel(local_history, seed, cfg["gru_epochs"]).fit(training)
                    record(f"gru_{name}", test_items, meta, model.predict(test_items))
    diagnostics = [
        {"fold": spec["name"], "crop": c, "cutoff": cutoff, "reason": reason, "draws": n}
        for (c, cutoff, reason), n in sorted(checks.items())
    ]
    return predictions, masks, split, diagnostics


def _two_way_ci(frame, draws, seed):
    """Independently resample state and year clusters (crossed/pigeonhole bootstrap)."""
    states, a = np.unique(frame.state, return_inverse=True)
    years, b = np.unique(frame.year, return_inverse=True)
    if min(len(states), len(years)) < 3 or not draws:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(draws):
        wa = rng.multinomial(len(states), np.repeat(1 / len(states), len(states)))
        wb = rng.multinomial(len(years), np.repeat(1 / len(years), len(years)))
        weights = wa[a] * wb[b]
        if weights.sum():
            stats.append(np.average(frame.delta, weights=weights))
    return np.quantile(stats, [0.025, 0.975]) if len(stats) >= 100 else (np.nan, np.nan)


def metrics(predictions, draws, seed):
    group = ["model", "regime", "crop", "season", "cutoff"]
    unit = [*group, "example_id", "state", "year"]
    # Seeds are repeated measurements, not new samples; average after pairing by seed/fold.
    scores = predictions.groupby([*unit, "condition"], as_index=False).abs_error.mean()
    mae = scores.groupby([*group, "condition"]).abs_error.agg(mae="mean", n="size").reset_index()
    pivot = predictions.pivot(
        index=[*unit, "fold", "seed"], columns="condition", values="abs_error"
    )
    output = []
    for control in ("random_gap", "stage_scattered"):
        if not {control, "quality_gap"}.issubset(pivot.columns):
            continue
        delta = (pivot.quality_gap - pivot[control]).dropna().rename("delta").reset_index()
        delta = delta.groupby(unit, as_index=False).delta.mean()
        for key, g in delta.groupby(group):
            low, high = _two_way_ci(g, draws, seed)
            output.append(
                dict(
                    zip(group, key, strict=True),
                    control=control,
                    n=len(g),
                    states=g.state.nunique(),
                    years=g.year.nunique(),
                    delta_mae=g.delta.mean(),
                    ci_low=low,
                    ci_high=high,
                )
            )
    return mae, pd.DataFrame(
        output,
        columns=[*group, "control", "n", "states", "years", "delta_mae", "ci_low", "ci_high"],
    )


def method_metrics(predictions, draws, seed):
    """Common-sample method comparisons; positive improvement favors the structured gate."""
    keys = ["regime", "crop", "season", "cutoff", "condition"]
    unit = [*keys, "example_id", "state", "year"]
    pivot = predictions.pivot(index=[*unit, "fold", "seed"], columns="model", values="abs_error")
    out = []
    gate = "lgbm_gate_structured"
    for control in ("lgbm_gate_coverage", "lgbm_shared_fusion", "lgbm_shared_weather"):
        if not {gate, control}.issubset(pivot.columns):
            continue
        delta = (pivot[control] - pivot[gate]).dropna().rename("delta").reset_index()
        for key, group in delta.groupby(unit, as_index=False).delta.mean().groupby(keys):
            low, high = _two_way_ci(group, draws, seed)
            out.append(
                dict(
                    zip(keys, key, strict=True),
                    control=control,
                    n=len(group),
                    states=group.state.nunique(),
                    years=group.year.nunique(),
                    improvement=group.delta.mean(),
                    ci_low=low,
                    ci_high=high,
                )
            )
    return pd.DataFrame(
        out, columns=[*keys, "control", "n", "states", "years", "improvement", "ci_low", "ci_high"]
    )
