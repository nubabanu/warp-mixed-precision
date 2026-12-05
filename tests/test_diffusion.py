# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import numpy as np
import pytest
import warp as wp
import warp.sparse as sp

from mpwarp import diffusion

GRID = 8
R = 0.7


def apply(A: sp.BsrMatrix, field: np.ndarray) -> np.ndarray:
    y = wp.empty(field.size, dtype=wp.float64, device="cpu")
    sp.bsr_mv(A, wp.array(field.ravel(), dtype=wp.float64, device="cpu"), y)
    values: np.ndarray = y.numpy().reshape(field.shape)
    return values


def test_fourier_modes_are_eigenvectors_of_the_matrix() -> None:
    A = diffusion.matrix(GRID, R, "cpu")
    lam = diffusion.eigenvalues(GRID)
    i, j = np.meshgrid(np.arange(GRID), np.arange(GRID), indexing="ij")
    for ki, kj in [(0, 0), (1, 0), (0, 3), (2, -1), (4, 4)]:
        mode = np.cos(2 * np.pi * (ki * i + kj * j) / GRID)
        np.testing.assert_allclose(apply(A, mode), (1 + R * lam[ki, kj]) * mode, atol=1e-12)


def test_exact_discrete_answer_satisfies_one_backward_euler_step() -> None:
    p = diffusion.random_perturbations(np.random.default_rng(0), 3, GRID, 0.01)
    A = diffusion.matrix(GRID, R, "cpu")
    after = diffusion.exact_discrete(p, R, 1)
    for case in range(3):
        np.testing.assert_allclose(apply(A, after[case]), p[case], atol=1e-15)


def test_random_perturbations_have_no_mean_and_the_requested_rms() -> None:
    p = diffusion.random_perturbations(np.random.default_rng(0), 4, 32, 0.01)
    np.testing.assert_allclose(p.mean(axis=(-2, -1)), 0.0, atol=1e-17)
    np.testing.assert_allclose(diffusion.rms(p), 0.01, rtol=1e-12)


def test_backward_euler_is_first_order_in_time() -> None:
    """Halving the step halves the error against the same grid solved exactly in time."""
    grid, t_end = 64, 0.5
    p = diffusion.random_perturbations(np.random.default_rng(0), 1, grid, 1.0)
    in_time = np.fft.ifft2(
        np.fft.fft2(p) * np.exp(-diffusion.eigenvalues(grid) * t_end / (diffusion.DOMAIN / grid) ** 2)
    ).real
    errors = [
        diffusion.rms(diffusion.exact_discrete(p, diffusion.time_step(grid, t_end, steps), steps) - in_time)[0]
        for steps in (100, 200)
    ]
    assert errors[0] / errors[1] == pytest.approx(2.0, rel=0.05)
