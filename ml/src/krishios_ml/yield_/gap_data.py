"""Research-only cohort and issuance-time data; production Phase 8 is unchanged."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from krishios_ml.yield_.data import HISTORY_LAG, SERIES
from krishios_ml.yield_labels.dataset import ANNUAL_SEASON, KEYS

CAL_KEYS = ["lgd_state_code", "crop_canonical", "season", "crop_year"]
CAL_DATES = ["planting_date", "harvest_date", "issuance_date"]
WEATHER_COLS = ["PRECTOTCORR", "T2M_MAX", "T2M_MIN", "RH2M", "ALLSKY_SFC_SW_DWN"]
DISTRICT = "lgd_district_code"


@dataclass(frozen=True)
class Example:
    season_id: str
    crop: str
    season: str
    state: int
    year: int
    cutoff: str
    issuance: pd.Timestamp
    target: float
    history: np.ndarray
    weather: np.ndarray
    optical: np.ndarray
    dates: tuple[str, ...]
    stages: tuple[int, ...]
    measured_low: np.ndarray
    quality: np.ndarray

    @property
    def mask_key(self):
        return self.crop, self.season, self.cutoff, self.stages

    @property
    def clean(self):
        return bool(len(self.optical) and np.isfinite(self.optical).all())

    @property
    def id(self):
        return f"{self.season_id}|{self.cutoff}"


def _unique(frame, keys):
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"Missing or duplicate keys: {keys}")


def cohort(labels, calendars, *, crops, tiers):
    """Freeze seasonal label eligibility without using history-derived outlier flags."""
    _unique(labels, KEYS)
    calendars = calendars.copy()
    _unique(calendars, [*CAL_KEYS, "cutoff"])
    calendars[CAL_DATES] = calendars[CAL_DATES].apply(pd.to_datetime)
    p, h, i = (calendars[col] for col in CAL_DATES)
    if not ((p <= i) & (i < h)).all():
        raise ValueError("Calendar dates must satisfy planting <= issuance < harvest")
    if (calendars.groupby(CAL_KEYS)[["planting_date", "harvest_date"]].nunique() > 1).any().any():
        raise ValueError("Planting and harvest must agree across cutoffs for each calendar")
    labels = labels.copy()
    labels["yield"] = pd.to_numeric(labels["yield"], errors="coerce")
    metric_units = {"t/ha", "tonnes/ha", "tonne/ha", "tonnes/hectare", "tonne/hectare"}
    valid_unit = labels.yield_unit.fillna("").str.strip().str.lower().isin(metric_units)
    reason = pd.Series("", index=labels.index)
    for rule, name in [
        (~labels.crop_canonical.isin(crops) | ~labels.tier.isin(tiers), "outside_crop_or_tier"),
        (
            labels.season.eq(ANNUAL_SEASON) | labels.season.ne(labels.seasons_combined),
            "ambiguous_season",
        ),
        (
            ~np.isfinite(labels["yield"]) | labels["yield"].lt(0) | ~valid_unit,
            "invalid_yield_or_unit",
        ),
    ]:
        reason.loc[rule & reason.eq("")] = name
    selected = labels.loc[reason.eq("")].merge(calendars, on=CAL_KEYS, how="left")
    missing = selected.issuance_date.isna()
    exclusions = pd.concat(
        [
            labels.loc[reason.ne(""), KEYS].assign(reason=reason[reason.ne("")]),
            selected.loc[missing, KEYS].assign(reason="no_calendar"),
        ],
        ignore_index=True,
    )
    return selected.loc[~missing].sort_values([*KEYS, "cutoff"]), exclusions


def optical_table(frame, monthly_lag):
    """Normalize native monthly or externally prepared dated composites."""
    out = frame.copy()
    if "month_start" in out and "observation_end" not in out:
        if monthly_lag < 0:
            raise ValueError("Monthly publication lag must be nonnegative")
        out["observation_end"] = pd.to_datetime(out.month_start) + pd.offsets.MonthEnd(0)
        out["available_date"] = out.observation_end + pd.to_timedelta(monthly_lag, unit="D")
    dates = ["observation_end", "available_date"]
    out[dates] = out[dates].apply(pd.to_datetime)
    _unique(out, [DISTRICT, "observation_end"])
    if not out.available_date.ge(out.observation_end).all():
        raise ValueError("Optical availability must be on/after composite end")
    if out.groupby("observation_end").available_date.nunique().gt(1).any():
        raise ValueError("All districts must use the same schedule for an optical product")
    known = out.good_share.dropna()
    if not known.between(0, 1).all():
        raise ValueError("good_share must be a fraction in [0, 1]")
    return out[[DISTRICT, *dates, "ndvi", "good_share"]]


def make_examples(selected, optical, daily, *, min_quality, weather_lag):
    if not 0 <= min_quality <= 1 or weather_lag < 0:
        raise ValueError("Invalid quality threshold or weather publication lag")
    optical_groups = {k: g.set_index("observation_end") for k, g in optical.groupby(DISTRICT)}
    schedule = (
        optical[["observation_end", "available_date"]]
        .drop_duplicates()
        .sort_values("observation_end")
    )
    daily = daily.assign(date=pd.to_datetime(daily.date))
    _unique(daily, [DISTRICT, "date"])
    weather = {
        k: g.set_index("date")[WEATHER_COLS].sort_index() for k, g in daily.groupby(DISTRICT)
    }
    history = {
        key: g[["crop_year", "yield", "harvest_date"]].drop_duplicates().to_numpy()
        for key, g in selected.groupby(SERIES)
    }
    examples, exclusions = [], []
    empty_optical = pd.DataFrame(columns=["ndvi", "good_share"])
    for row in selected.to_dict("records"):
        district, crop, season, year = (row[col] for col in KEYS)
        issuance, start, harvest = (
            row[c] for c in ("issuance_date", "planting_date", "harvest_date")
        )
        season_id = f"{district}|{crop}|{season}|{year}"
        source = weather.get(district)
        last_day = issuance - pd.Timedelta(days=weather_lag + 1)
        if source is None or last_day < start or source.loc[start:last_day].dropna().empty:
            exclusions.append(
                {
                    **{k: row[k] for k in KEYS},
                    "cutoff": row["cutoff"],
                    "reason": "no_pre_cutoff_weather",
                }
            )
            continue
        dates = pd.DatetimeIndex(
            schedule.loc[
                schedule.observation_end.ge(start) & schedule.available_date.lt(issuance),
                "observation_end",
            ]
        )
        optical_source = optical_groups.get(district, empty_optical)
        values = optical_source.reindex(dates)[["ndvi", "good_share"]].to_numpy(
            dtype=float, copy=True
        )
        quality = values[:, 1].copy()
        low = np.isfinite(quality) & (quality < min_quality)
        values[low | ~np.isfinite(values).all(axis=1)] = np.nan
        stages = tuple(np.minimum(2, 3 * (dates - start).days // (harvest - start).days))
        # Fill empty weather windows with NaNs; keep rainfall totals for the available days.
        windows = []
        lo = start
        for hi in [*dates, last_day]:
            # Some optical composites may end after the latest available weather day.
            block = source.loc[lo : min(hi, last_day)].dropna()
            agg = block.mean().to_numpy(copy=True)
            if len(block):
                agg[0] = block.iloc[:, 0].sum()
            windows.append(agg)
            lo = hi + pd.Timedelta(days=1)
        prior = history[(district, crop, season)]
        # APY publication proxy; never use harvests after issuance even under this year lag.
        prior = prior[(prior[:, 0] <= year - HISTORY_LAG) & (prior[:, 2] < issuance)]
        recent = prior[np.argmax(prior[:, 0]), 1] if len(prior) else np.nan
        hist = np.array([prior[:, 1].mean() if len(prior) else np.nan, recent, len(prior)], float)
        examples.append(
            Example(
                season_id,
                crop,
                season,
                int(row["lgd_state_code"]),
                int(year),
                row["cutoff"],
                issuance,
                float(row["yield"]),
                hist,
                np.array(windows),
                values,
                tuple(d.strftime("%Y-%m-%d") for d in dates),
                stages,
                low,
                quality,
            )
        )
    return examples, exclusions
