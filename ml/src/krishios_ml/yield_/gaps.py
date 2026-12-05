"""Count-matched deletion from folds' empirical optical quality patterns."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GapPattern:
    donor: str
    slots: tuple[int, ...]


def pattern_library(examples):
    """Group contiguous, measured low-quality patterns by crop, cutoff, and stage grid."""
    library = defaultdict(list)
    for row in examples:
        low = row.measured_low
        if np.any(low[:-1] & low[1:]):
            library[row.mask_key].append(GapPattern(row.season_id, tuple(np.flatnonzero(low))))
    return library


def paired_masks(patterns, stages: tuple[int, ...], season_id: str, rng):
    """On a fully usable row, draw a donor, uniform mask, and scattered stage control.

    The stage control has the donor's exact stage counts and no adjacent deletions.
    Dynamic programming counts feasible completions so it samples uniformly over them.
    """
    candidates = [pattern for pattern in patterns if pattern.donor != season_id]
    if not candidates:
        return None
    realistic = candidates[int(rng.integers(len(candidates)))].slots
    random = tuple(sorted(rng.choice(len(stages), size=len(realistic), replace=False)))
    counts = tuple(sum(stages[i] == stage for i in realistic) for stage in range(3))
    return {
        "quality_gap": realistic,
        "random_gap": random,
        "stage_scattered": _scatter(stages, counts, rng),
    }


def _scatter(stages, counts, rng):
    from functools import cache

    def decrement(left, stage):
        return tuple(n - (k == stage) for k, n in enumerate(left))

    @cache
    def ways(i, left, previous):
        if not any(left):
            return 1
        if i == len(stages) or sum(left) > len(stages) - i:
            return 0
        stage = stages[i]
        skip = ways(i + 1, left, False)
        take = ways(i + 1, decrement(left, stage), True) if not previous and left[stage] else 0
        return skip + take

    if not ways(0, counts, False):
        return None
    chosen = []
    previous = False
    left = counts
    for i, stage in enumerate(stages):
        if not any(left):
            break
        remaining = decrement(left, stage)
        take = ways(i + 1, remaining, True) if not previous and left[stage] else 0
        total = ways(i, left, previous)
        previous = rng.random() < take / total
        if previous:
            chosen.append(i)
            left = remaining
    return tuple(chosen)
