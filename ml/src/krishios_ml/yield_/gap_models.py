"""Research adapters that predict tonnes per hectare, not local-history ratios."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


def masked_optical(row, mask):
    optical = row.optical.copy()
    optical[list(mask)] = np.nan
    return optical


def _summary(values):
    finite = values[np.isfinite(values)]
    return [finite[-1], finite.mean(), finite.max()] if len(finite) else [np.nan] * 3


def tabular(items, mode, local_history):
    records = []
    for row, mask in items:
        weather = [_summary(v)[1] for v in row.weather.T]
        weather[0] = np.nansum(row.weather[:, 0])
        values = [*weather]
        if mode != "weather":
            optical = masked_optical(row, mask)
            quality = row.quality.copy()
            quality[list(mask)] = np.nan
            observed = np.isfinite(optical[:, 0])
            missing = np.flatnonzero(~observed)
            runs = np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1)
            values.extend([observed.sum(), len(observed), max(map(len, runs)), *_summary(quality)])
            stages = np.asarray(row.stages)
            values.extend((~observed[stages == stage]).sum() for stage in range(3))
            if mode == "fusion":
                values.extend(_summary(optical[:, 0]))
                for stage in range(3):
                    values.extend(_summary(optical[stages == stage, 0]))
        if local_history:
            values.extend(row.history)
        records.append(values)
    x = pd.DataFrame(records, columns=[f"x{i}" for i in range(len(records[0]))])
    for attr in ("crop", "season", "cutoff"):
        x[attr] = [getattr(row, attr) for row, _ in items]
    return x


class Tree:
    def __init__(self, mode, local_history, seed, rounds):
        self.mode, self.local_history = mode, local_history
        self.model = LGBMRegressor(
            n_estimators=rounds, random_state=seed, n_jobs=1, verbosity=-1, min_child_samples=5
        )

    def _features(self, items, fit):
        x = tabular(items, self.mode, self.local_history)
        if fit:
            self.vocab = {k: sorted(x[k].unique()) for k in ("crop", "season", "cutoff")}
        for k, vocab in self.vocab.items():
            x[k] = pd.Categorical(x[k], categories=vocab)
        return x

    def fit(self, items):
        self.model.fit(self._features(items, True), [row.target for row, _ in items])
        return self

    def predict(self, items):
        return self.model.predict(self._features(items, False))


class SequenceModel:
    """Reuse the B5 network with variable-length aligned inputs and an absolute-yield target."""

    def __init__(self, local_history, seed, epochs):
        self.local_history, self.seed, self.epochs = local_history, seed, epochs

    def _raw(self, row, mask):
        optical = np.vstack([masked_optical(row, mask), [np.nan, np.nan]])
        return np.column_stack([row.weather, optical])

    def _batch(self, items):
        import torch

        pairs = [(row, self._raw(row, mask)) for row, mask in items]
        steps = max(len(raw) for _, raw in pairs)
        seq = np.zeros((len(items), steps, 9), dtype=np.float32)
        static, ids = [], []
        for i, (row, raw) in enumerate(pairs):
            ok = np.isfinite(raw)
            seq[i, : len(raw), :7] = np.where(ok, (raw - self.mean) / self.std, 0)
            seq[i, : len(raw), 7] = ok[:, :5].all(axis=1)
            seq[i, : len(raw), 8] = ok[:, 5:].all(axis=1)
            h = row.history if self.local_history else np.zeros(1)
            mask_h = np.isfinite(h)
            static.append(np.r_[np.where(mask_h, (h - self.h_mean) / self.h_std, 0), mask_h])
            ids.append([self.vocab[k].get(getattr(row, k), 0) for k in self.vocab])
        return (
            torch.from_numpy(seq),
            torch.tensor(np.array(static), dtype=torch.float32),
            *torch.tensor(ids, dtype=torch.long).T,
        )

    def fit(self, items):
        import torch
        from torch.nn import functional as f

        from krishios_ml.yield_.model import ModelConfig, YieldModel

        def stats(values):
            frame = pd.DataFrame(values)
            return (
                frame.mean().fillna(0).to_numpy(),
                frame.std(ddof=0).fillna(1).replace(0, 1).to_numpy(),
            )

        torch.manual_seed(self.seed)
        self.mean, self.std = stats(np.concatenate([self._raw(row, mask) for row, mask in items]))
        history = [row.history for row, _ in items] if self.local_history else [[0.0]]
        self.h_mean, self.h_std = stats(history)
        self.vocab = {
            k: {v: i for i, v in enumerate(sorted({getattr(r, k) for r, _ in items}), 1)}
            for k in ("crop", "season", "state", "cutoff")
        }
        sizes = [len(vocab) + 1 for vocab in self.vocab.values()]
        self.model = YieldModel(ModelConfig(2 * len(self.h_mean), *sizes, hidden=32))
        with torch.no_grad():
            for table in (self.model.crop, self.model.season, self.model.state, self.model.lead):
                table.weight[0].zero_()  # fixed unseen-category fallback
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.003)
        rng = np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            for indices in np.array_split(rng.permutation(len(items)), (len(items) + 63) // 64):
                batch = [items[i] for i in indices]
                target = torch.tensor([row.target for row, _ in batch], dtype=torch.float32)
                loss = f.smooth_l1_loss(self.model(*self._batch(batch)), target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.model.eval()
        return self

    def predict(self, items):
        import torch

        with torch.no_grad():
            return np.concatenate(
                [
                    self.model(*self._batch(items[i : i + 256])).numpy()
                    for i in range(0, len(items), 256)
                ]
            )


class OpticalGate:
    """Blend weather and fusion experts using only forecast-time optical availability."""

    def __init__(self, structured):
        self.structured = structured

    def features(self, items):
        features = []
        for row, mask in items:
            valid = np.isfinite(masked_optical(row, mask)[:, 0])
            gaps = np.flatnonzero(~valid)
            runs = np.split(gaps, np.flatnonzero(np.diff(gaps) > 1) + 1)
            n = max(len(valid), 1)
            stages = np.asarray(row.stages)
            features.append(
                [
                    valid.sum() / n,
                    *(
                        [
                            max(map(len, runs)) / n,
                            *((~valid[stages == stage]).sum() / n for stage in range(3)),
                        ]
                        if self.structured
                        else []
                    ),
                ]
            )
        return np.asarray(features, dtype=float)

    def fit(self, items, weather, fusion):
        from scipy.optimize import minimize
        from scipy.special import expit

        features = self.features(items)
        target = np.array([r.target for r, _ in items])
        diff = np.asarray(fusion) - weather
        # Each district-crop-season gets equal total weight, not one vote per simulated mask.
        ids = pd.Series([r.season_id for r, _ in items])
        weights = 1 / ids.map(ids.value_counts()).to_numpy()

        def objective(beta):
            blend = expit(beta[0] + features @ beta[1:]) * (features[:, 0] > 0)
            residual = np.asarray(weather) + blend * diff - target
            return np.average(np.sqrt(residual**2 + 0.01**2), weights=weights) + 0.01 * np.sum(
                beta**2
            )

        # More coverage cannot lower the optical weight; more gaps cannot raise it.
        bounds = [(None, None), (0, None)] + [(None, 0)] * (features.shape[1] - 1)
        result = minimize(objective, np.zeros(features.shape[1] + 1), bounds=bounds)
        if not result.success:
            raise RuntimeError(f"Optical gate calibration failed: {result.message}")
        self.beta = result.x
        return self

    def predict(self, items, weather, fusion):
        from scipy.special import expit

        features = self.features(items)
        weights = expit(self.beta[0] + features @ self.beta[1:]) * (features[:, 0] > 0)
        return np.asarray(weather) + weights * (np.asarray(fusion) - weather)
