# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The test problem: implicit diffusion of a small perturbation on a large background.

T = 288 K + T' on a doubly periodic n x n grid of side 2 pi, with diffusivity 1. One backward
Euler step solves (I + r L) T_new = T_old, where r = dt / dx**2 and L is the five-point Laplacian
in index units (4 on the diagonal, -1 for each of the four neighbours). L maps a constant field to
zero, so the background passes through every step unchanged and only T' evolves.

Every Fourier mode of T' is an eigenvector of L with eigenvalue 4 sin^2(pi kx / n) +
4 sin^2(pi ky / n), so n steps divide its amplitude by (1 + r lambda)^n. That gives the exact
answer of the discrete scheme with one FFT in float64, and every solver error below is measured
against it.
"""

import numpy as np
import warp as wp
import warp.sparse as sp

DOMAIN = 2 * np.pi


def time_step(grid: int, t_end: float, steps: int) -> float:
    """The diffusion number r = dt / dx**2 for `steps` equal steps up to `t_end`."""
    return (t_end / steps) / (DOMAIN / grid) ** 2


def matrix(grid: int, r: float, device: wp.DeviceLike) -> sp.BsrMatrix:
    """I + r L as a float64 sparse matrix; cell (i, j) is row i * grid + j."""
    cells = np.arange(grid * grid).reshape(grid, grid)
    neighbours = [np.roll(cells, shift, axis) for axis in (0, 1) for shift in (1, -1)]
    rows = np.tile(cells.ravel(), 5)
    columns = np.concatenate([cells.ravel(), *(c.ravel() for c in neighbours)])
    values = np.concatenate([np.full(grid * grid, 1 + 4 * r), np.full(4 * grid * grid, -r)])
    A: sp.BsrMatrix = sp.bsr_from_triplets(
        grid * grid,
        grid * grid,
        wp.array(rows, dtype=wp.int32, device=device),
        wp.array(columns, dtype=wp.int32, device=device),
        wp.array(values, dtype=wp.float64, device=device),
    )
    return A


def wavenumbers(grid: int) -> np.ndarray:
    """Integer wavenumbers in FFT order."""
    return np.fft.fftfreq(grid, d=1 / grid)


def squared_wavenumbers(grid: int) -> np.ndarray:
    """|k|^2 of each Fourier mode, shape (grid, grid) in FFT order."""
    k = wavenumbers(grid)
    k2: np.ndarray = k[:, None] ** 2 + k[None, :] ** 2
    return k2


def eigenvalues(grid: int) -> np.ndarray:
    """Eigenvalue of L for each Fourier mode, shape (grid, grid) in FFT order."""
    s = 4 * np.sin(np.pi * wavenumbers(grid) / grid) ** 2
    values: np.ndarray = s[:, None] + s[None, :]
    return values


def random_perturbations(rng: np.random.Generator, cases: int, grid: int, target_rms: float) -> np.ndarray:
    """Random fields of shape (cases, grid, grid), no mean, each scaled to target_rms.

    Fourier amplitudes fall off as 1/|k|^2, an energy spectrum of k^-3: most of the variance is at
    the largest scales, but every mode is present. A field of a few modes would let CG converge in
    a few iterations, which no real field allows.
    """
    k2 = squared_wavenumbers(grid)
    weight = np.divide(1.0, k2, out=np.zeros_like(k2), where=k2 > 0)
    shape = (cases, grid, grid)
    coefficients = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * weight
    fields = np.fft.ifft2(coefficients).real
    return fields * (target_rms / rms(fields)[:, None, None])


def exact_discrete(perturbation: np.ndarray, r: float, steps: int) -> np.ndarray:
    """The perturbation after `steps` backward Euler steps in exact arithmetic."""
    # Over 1000 steps the damping of the fastest modes passes 1e308 and becomes inf; dividing by it
    # gives 0, which is their amplitude to float64 precision anyway.
    with np.errstate(over="ignore"):
        damping = (1 + r * eigenvalues(perturbation.shape[-1])) ** steps
    return np.fft.ifft2(np.fft.fft2(perturbation) / damping).real


def exact_pde(perturbation: np.ndarray, t: float) -> np.ndarray:
    """The perturbation at time t for the heat equation itself, mode by mode."""
    k2 = squared_wavenumbers(perturbation.shape[-1])
    return np.fft.ifft2(np.fft.fft2(perturbation) * np.exp(-k2 * t)).real


def rms(a: np.ndarray) -> np.ndarray:
    """RMS over the grid, one value per case."""
    return np.sqrt((a**2).mean(axis=(-2, -1)))
