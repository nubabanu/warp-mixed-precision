# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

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
