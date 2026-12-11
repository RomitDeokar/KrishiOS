from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from krishios_ml.yield_.gap_benchmark import evaluate_fold, metrics, partition
from krishios_ml.yield_.gap_data import (
    CAL_KEYS,
    DISTRICT,
    WEATHER_COLS,
    cohort,
    make_examples,
    optical_table,
)
from krishios_ml.yield_.gap_models import SequenceModel, Tree, tabular
from krishios_ml.yield_.gaps import GapPattern, paired_masks


@pytest.fixture
def inputs():
    labels, calendar, optical, weather = [], [], [], []
    for state, years in [(1, [2017, 2018]), (2, [2020])]:
        for year in years:
            start = pd.Timestamp(year, 6, 1)
            for crop in ("paddy", "maize"):
                calendar.append(
                    dict(
                        zip(CAL_KEYS, [state, crop, "Kharif", year], strict=True),
                        cutoff="late",
                        planting_date=start,
                        harvest_date=start + pd.Timedelta(days=150),
                        issuance_date=start + pd.Timedelta(days=118),
                    )
                )
            for d in (0, 1):
                district = state * 10 + d
                for crop in ("paddy", "maize"):
                    labels.append(
                        {
                            DISTRICT: district,
                            "lgd_state_code": state,
                            "crop_year": year,
                            "crop_canonical": crop,
                            "season": "Kharif",
                            "tier": "A",
                            "seasons_combined": "Kharif",
                            "yield_unit": "t/ha",
                            "yield": 2 + 0.2 * d + (crop == "maize"),
                        }
                    )
                for i, day in enumerate(pd.date_range(start, periods=13, freq="10D")):
                    optical.append(
                        {
                            DISTRICT: district,
                            "observation_end": day,
                            "ndvi": i / 20,
                            "available_date": day + pd.Timedelta(days=8),
                            "good_share": 0.1 if d == 0 and i in (1, 2) else 0.95,
                        }
                    )
                for day in pd.date_range(start, periods=145):
                    weather.append(
                        {
                            DISTRICT: district,
                            "date": day,
                            **dict.fromkeys(WEATHER_COLS, float(d + 1)),
                        }
                    )
    return tuple(pd.DataFrame(part) for part in (labels, calendar, optical, weather))


def examples(inputs):
    labels, calendars, optical, weather = inputs
    selected, _ = cohort(labels, calendars, crops=("paddy", "maize"), tiers=("A",))
    return make_examples(
        selected, optical_table(optical, 15), weather, min_quality=0.5, weather_lag=1
    )[0]


def fold():
    return dict(name="pilot", holdout_states=[2], train_until=2018, test_from=2020, test_until=2020)


def test_cutoff_and_label_exclusion(inputs):
    rows = examples(inputs)
    labels, calendar, optical, weather = (x.copy() for x in inputs)
    labels.loc[0, "seasons_combined"] = "Kharif+Zaid"
    _, rejected = cohort(labels, calendar, crops=("paddy", "maize"), tiers=("A",))
    assert rejected.reason.tolist() == ["ambiguous_season"]
    labels.loc[0, "seasons_combined"] = "Kharif"
    optical.loc[
        optical.available_date
        >= optical.observation_end.dt.year.map(
            lambda y: pd.Timestamp(y, 6, 1) + pd.Timedelta(days=118)
        ),
        "ndvi",
    ] = 10**6
    weather.loc[
        weather.date
        >= weather.date.dt.year.map(lambda y: pd.Timestamp(y, 6, 1) + pd.Timedelta(days=117)),
        WEATHER_COLS,
    ] = 10**6
    for a, b in zip(rows, examples((labels, calendar, optical, weather)), strict=True):
        np.testing.assert_equal(a.optical, b.optical)
        np.testing.assert_equal(a.weather, b.weather)
        assert len(a.dates) == 11


def test_count_stage_matching_and_impossibility():
    rng = np.random.default_rng(17)
    stages = (0, 0, 0, 0, 1, 1)
    masks = paired_masks([GapPattern("donor", (1, 2))], stages, "recipient", rng)
    assert set(map(len, masks.values())) == {2}
    a, b = masks["stage_scattered"]
    assert stages[a] == stages[b] == 0 and b - a > 1
    assert (
        paired_masks([GapPattern("donor", (0, 1))], (0, 0), "other", rng)["stage_scattered"] is None
    )
    assert paired_masks([GapPattern("same", (0, 1))], stages, "same", rng) is None


def test_cold_start_and_mask_before_features(inputs):
    train, test = partition(examples(inputs), fold())
    row = next(r for r in test if r.clean)
    assert row.history[2] == 0  # no local history but still eligible
    edited_optical = row.optical.copy()
    edited_optical[0, :] = 9999
    edited = replace(row, optical=edited_optical, history=np.full(3, 9999))
    assert_frame_equal(
        tabular([(row, (0,))], "fusion", False), tabular([(edited, (0,))], "fusion", False)
    )
    model = Tree("fusion", False, 17, 5).fit([(r, ()) for r in train])
    np.testing.assert_equal(model.predict([(row, (0,))]), model.predict([(edited, (0,))]))
    assert all(r.state != 2 and r.year < 2020 for r in train)


def test_end_to_end_fold(inputs):
    rows = examples(inputs)
    config = dict(seeds=[7, 23], tree_rounds=5, gru_epochs=0)
    forecasts, masks, split, diagnostics = evaluate_fold(rows, fold(), config)
    preds = pd.DataFrame(forecasts)
    assert set(preds.condition) == {
        "clean",
        "natural",
        "quality_gap",
        "random_gap",
        "stage_scattered",
    }
    assert not diagnostics
    shared = preds[preds.model.str.startswith("lgbm")]
    assert shared.groupby(["regime", "model"]).mask_id.nunique().eq(len(masks)).all()
    assert len([r for r in split if r["split"] == "test"]) == 4
    masked = (
        pd.DataFrame(masks)
        .pivot(index=["seed", "example_id"], columns="condition", values="deleted_count")
        .dropna(subset=["quality_gap"])
    )
    assert masked.quality_gap.eq(masked.random_gap).all()
    mae, paired = metrics(preds, 1000, 17)
    assert set(mae.crop) == {"paddy", "maize"}
    assert paired.n.eq(1).all() and paired.ci_low.isna().all()
    assert paired.loc[paired.model.eq("lgbm_shared_weather"), "delta_mae"].eq(0).all()
    altered = [
        replace(r, measured_low=np.ones_like(r.measured_low)) if r.state == 2 else r for r in rows
    ]
    _, altered_masks, _, _ = evaluate_fold(altered, fold(), config)
    # Changing labels for quality on the test side never changes the deletion schedules.
    assert [m["mask_id"] for m in masks] == [m["mask_id"] for m in altered_masks]


def test_gru_absolute_yield_adapter(inputs):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    train, test = partition(examples(inputs), fold())
    model = SequenceModel(False, 17, 1).fit([(r, ()) for r in train])
    forecast, _, _, diagnostics = evaluate_fold(
        train + test, fold(), dict(seeds=[17], tree_rounds=3, gru_epochs=1)
    )
    assert not diagnostics
    assert {f["model"] for f in forecast if f["model"].startswith("gru")} == {
        "gru_unmasked",
        "gru_random_gap",
        "gru_quality_gap",
    }
    edited = [replace(r, history=np.ones(3) * 99) for r in test]
    np.testing.assert_equal(
        model.predict([(r, ()) for r in test]), model.predict([(r, ()) for r in edited])
    )


def test_cli_artifacts(inputs, tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    import yaml

    paths = []
    for name, frame in zip(("labels", "calendar", "optical", "weather"), inputs, strict=True):
        path = tmp_path / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths.extend([f"--{name}", str(path)])
    settings = tmp_path / "config.yaml"
    settings.write_text(
        yaml.safe_dump(
            dict(
                folds=[fold()],
                crops=["paddy", "maize"],
                tiers=["A"],
                seeds=[17],
                tree_rounds=5,
                gru_epochs=0,
                bootstrap_draws=0,
                min_good_share=0.5,
                monthly_publication_lag_days=15,
                weather_publication_lag_days=1,
            )
        )
    )
    script = Path(__file__).resolve().parents[1] / "scripts/run_yield_gap_benchmark.py"
    command = [sys.executable, str(script), "--config", str(settings), *paths]
    audit, run = tmp_path / "audit", tmp_path / "run"
    subprocess.run([*command, "--out", str(audit), "--audit-only"], check=True)
    assert set(pd.read_csv(audit / "coverage.csv").crop) == {"paddy", "maize"}
    assert not (audit / "predictions.csv").exists()
    subprocess.run([*command, "--out", str(run)], check=True)
    assert len(json.loads((run / "run.json").read_text())["inputs"]) == 4
    assert set(pd.read_csv(run / "paired_mae.csv").control) == {"random_gap", "stage_scattered"}


def test_structured_gate_separate_calibration_and_fallback(inputs):
    from krishios_ml.yield_.gap_benchmark import method_metrics
    from krishios_ml.yield_.gap_models import OpticalGate

    rows = examples(inputs)
    calibration = [
        replace(r, state=3, season_id=f"calibration|{r.season_id}") for r in rows if r.state == 1
    ]
    spec = {**fold(), "gate_calibration_states": [3]}
    config = dict(seeds=[17], tree_rounds=5, gru_epochs=0)
    predictions, _, manifest, _ = evaluate_fold(rows + calibration, spec, config)
    for split, state in [("train", 1), ("gate_calibration", 3), ("test", 2)]:
        assert {entry["state"] for entry in manifest if entry["split"] == split} == {state}
    assert set(method_metrics(pd.DataFrame(predictions), 0, 17).control) == {
        "lgbm_gate_coverage",
        "lgbm_shared_weather",
        "lgbm_shared_fusion",
    }
    with pytest.raises(ValueError, match="disjoint"):
        partition(rows, {**spec, "gate_calibration_states": [2]})
    row = next(r for r in calibration if r.clean)
    item = (row, tuple(range(len(row.dates))))
    gate = OpticalGate(True).fit([(row, ()), item], np.array([1.3, 1.3]), np.array([2.3, 2.3]))
    assert gate.predict([item], [1.3], [2.3]).tolist() == [1.3]
    assert gate.beta[1] >= 0 and (gate.beta[2:] <= 0).all()
    contiguous = gate.features([(row, (1, 2))])[0]
    scattered = gate.features([(row, (1, 3))])[0]
    assert contiguous[0] == scattered[0] and contiguous[1] > scattered[1]
