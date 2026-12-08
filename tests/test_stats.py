# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import inspect

from mpwarp import stats
from mpwarp.stats import median_ci, sign_test


def test_median_ci_of_equal_values_is_that_value() -> None:
    assert median_ci([2.0] * 7) == {"median": 2.0, "low": 2.0, "high": 2.0, "cases": 7}


def test_median_ci_contains_the_median() -> None:
    values = [5.0, 1.0, 3.0, 4.0, 2.0]
    ci = median_ci(values)
    assert ci["low"] <= ci["median"] == sorted(values)[2] <= ci["high"]


def test_sign_test_counts_and_exact_p() -> None:
    assert sign_test([0, 0, 0], [1, 1, 1]) == {"smaller": 3, "larger": 0, "p": 0.25}
    assert sign_test([1, 2], [1, 2])["p"] == 1.0


def test_bootstrap_seed_and_resample_count_are_the_named_constants() -> None:
    assert stats.BOOTSTRAP_SEED == 12345  # noqa: PLR2004
    assert stats.RESAMPLES == 10_000  # noqa: PLR2004
    source = inspect.getsource(stats.median_ci)
    assert "default_rng(BOOTSTRAP_SEED)" in source
    assert "size=(RESAMPLES, x.size)" in source
    assert "12345" not in source
    assert "10_000" not in source
    assert "10000" not in source


def test_median_ci_locks_a_known_interval() -> None:
    assert median_ci([1.0, 2.0, 4.0, 8.0, 16.0, 32.0]) == {
        "median": 6.0,
        "low": 1.5,
        "high": 24.0,
        "cases": 6,
    }


def test_sign_test_known_pair() -> None:
    """Two cases above and eight below. The exact two-sided p-value is 0.109375."""
    assert sign_test([1.0, 1.0, *([0.0] * 8)], [0.0, 0.0, *([1.0] * 8)]) == {
        "smaller": 8,
        "larger": 2,
        "p": 0.109375,
    }
