# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Medians with bootstrap intervals over the random cases, and the paired sign test.

The same method and seed as in github.com/zuhalsicim/mixed-precision-stencils, so the intervals
of both studies are made the same way.
"""

import math
from collections.abc import Sequence

import numpy as np

BOOTSTRAP_SEED = 12345
LEVEL = 0.95
RESAMPLES = 10_000


def median_ci(values: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Median and its 95 % percentile bootstrap interval."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    medians = np.median(x[rng.integers(0, x.size, size=(RESAMPLES, x.size))], axis=1)
    low, high = np.quantile(medians, [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
    return {"median": float(np.median(x)), "low": float(low), "high": float(high), "cases": x.size}


def sign_test(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Exact two-sided sign test of a against b on the same cases; ties are dropped."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    smaller, larger = int((a < b).sum()), int((a > b).sum())
    tosses = smaller + larger
    tail = sum(math.comb(tosses, i) for i in range(min(smaller, larger) + 1)) / 2**tosses if tosses else 0.5
    return {"smaller": smaller, "larger": larger, "p": min(1.0, 2 * tail)}
