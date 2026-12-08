# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import numpy as np
import pytest
import warp as wp

from mpwarp import diffusion, solvers

GRID = 16
BACKGROUND = 288.0
# Errors are shares of one step's increment, about 1e-3 K on this grid. Rounding 288 K costs
# 6e-14 K in float64 and up to 1.5e-5 K in float32; the two levels sit between those.
FLOAT64_LEVEL = 1e-8
FLOAT32_LEVEL = 1e-4


def one_step(variant: solvers.Variant, start_from_answer: bool, cases: int = 2) -> float:
    """Error of one backward Euler step for 288 K + 0.01 K, as a share of the step's increment."""
    return _solve(variant, start_from_answer, cases)["error"]


def _solve(variant: solvers.Variant, start_from_answer: bool, cases: int = 2) -> dict[str, float]:
    p = diffusion.random_perturbations(np.random.default_rng(1), cases, GRID, 0.01)
    r = diffusion.time_step(GRID, 1.0, 10)
    after = diffusion.exact_discrete(p, r, 1)
    solver = solvers.make(diffusion.matrix(GRID, r, "cpu"), cases, variant)
    b = wp.array((BACKGROUND + p).reshape(cases, -1), dtype=wp.float64, device="cpu")
    start = after if start_from_answer else p
    x0 = wp.array((BACKGROUND + start).reshape(cases, -1), dtype=wp.float64, device="cpu")
    x = wp.empty_like(b)
    solver.solve(b, x, x0)
    error = diffusion.rms(x.numpy().reshape(p.shape) - BACKGROUND - after)
    return {
        "error": float((error / diffusion.rms(after - p)).max()),
        "iterations": float(solver.stats.numpy()[0]),
    }


def test_float64_returns_an_exact_warm_start_unchanged() -> None:
    assert one_step({"working_dtype": "float64"}, start_from_answer=True) < FLOAT64_LEVEL


def test_float32_working_dtype_rounds_an_exact_warm_start() -> None:
    assert one_step({"working_dtype": "float32"}, start_from_answer=True) > FLOAT32_LEVEL


def test_correction_form_keeps_an_exact_warm_start() -> None:
    assert one_step({"refinements": 1}, start_from_answer=True) < FLOAT64_LEVEL


def test_correction_form_reaches_float64_accuracy_where_float32_does_not() -> None:
    assert one_step({"working_dtype": "float32"}, start_from_answer=False) > FLOAT32_LEVEL
    assert one_step({"refinements": 2}, start_from_answer=False) < FLOAT64_LEVEL


def test_correction_form_for_one_right_hand_side() -> None:
    assert one_step({"refinements": 2}, start_from_answer=False, cases=1) < FLOAT64_LEVEL


def test_outer_tolerance_skips_an_exact_warm_start() -> None:
    """The fixed refinement count spends inner iterations on an exact start. outer_tol does not.

    This is a CPU check of that stop. It does not time a GPU and does not replace the published runs,
    which leave outer_tol unset.
    """
    stopped = _solve({"refinements": 2, "outer_tol": 1e-12}, start_from_answer=True)
    assert stopped["iterations"] == 0
    assert stopped["error"] < FLOAT64_LEVEL
    spent = _solve({"refinements": 2}, start_from_answer=True)
    assert spent["iterations"] > 0
    assert spent["error"] < FLOAT64_LEVEL
    needed = _solve({"refinements": 2, "outer_tol": 1e-12}, start_from_answer=False)
    assert needed["iterations"] > 0
    assert needed["error"] < FLOAT64_LEVEL


def test_outer_tolerance_stops_after_one_correction() -> None:
    """An inexact start that reaches outer_tol after one correction skips later refinements."""
    early = _solve({"refinements": 2, "outer_tol": 1e-10}, start_from_answer=False)
    full = _solve({"refinements": 2}, start_from_answer=False)
    one = _solve({"refinements": 1}, start_from_answer=False)
    assert 0 < early["iterations"] < full["iterations"]
    assert early["iterations"] == one["iterations"]
    assert early["error"] == pytest.approx(one["error"])


def test_correction_form_refuses_to_solve_in_place() -> None:
    solver = solvers.make(diffusion.matrix(4, 1.0, "cpu"), 1, {"refinements": 1})
    b = wp.ones((1, 16), dtype=wp.float64, device="cpu")
    with pytest.raises(ValueError, match="out must not be rhs"):
        solver.solve(b, b, b)
