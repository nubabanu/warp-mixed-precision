# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""KrylovSolve(working_dtype=wp.float32) on a float64 system whose solution has a large offset.

Backward Euler for the diffusion of a 0.01 K perturbation on 288 K, on a periodic 256 x 256 grid:
(I + r L) T_new = T_old. Prints, for three ways of solving it, the error of one solve that starts
from the exact answer, and the error after 100 steps, each warm-started from the step before.
The reference is the exact answer of the discrete scheme, one FFT in float64.

python repro.py   (needs warp-lang with KrylovSolve, i.e. main after GH-2205, and numpy)
"""

from collections.abc import Callable

import numpy as np
import warp as wp
import warp.sparse as sp
from warp.optim.linear import KrylovSolve, aslinearoperator

GRID, R, STEPS, BACKGROUND, RMS = 256, 16.0, 100, 288.0, 0.01
Field = wp.array[wp.float64]

wp.config.log_level = wp.LOG_WARNING
assert wp.config.log_level == wp.LOG_WARNING  # Warp reads this; the read keeps the assignment live
cells = np.arange(GRID * GRID).reshape(GRID, GRID)
rows = np.tile(cells.ravel(), 5)
cols = np.concatenate([cells.ravel(), *(np.roll(cells, s, a).ravel() for a in (0, 1) for s in (1, -1))])
vals = np.concatenate([np.full(GRID * GRID, 1 + 4 * R), np.full(4 * GRID * GRID, -R)])
A = sp.bsr_from_triplets(
    GRID * GRID,
    GRID * GRID,
    wp.array(rows, dtype=wp.int32),
    wp.array(cols, dtype=wp.int32),
    wp.array(vals, dtype=wp.float64),
)

k = np.fft.fftfreq(GRID, 1 / GRID)
k2 = k[:, None] ** 2 + k[None, :] ** 2
s = 4 * np.sin(np.pi * k / GRID) ** 2
eigenvalues = s[:, None] + s[None, :]
p0 = np.fft.ifft2(np.random.default_rng(1).normal(size=k2.shape) / np.where(k2 > 0, k2, np.inf)).real
p0 *= RMS / np.sqrt((p0**2).mean())


def exact(steps: int) -> np.ndarray:
    return np.fft.ifft2(np.fft.fft2(p0) / (1 + R * eigenvalues) ** steps).real.ravel()


def rms(a: np.ndarray) -> float:
    return float(np.sqrt((a**2).mean()))


def correction(inner: KrylovSolve, refinements: int) -> Callable[[Field, Field, Field], None]:
    """Solve for the correction in float32; keep the iterate and the residual in float64."""
    operator = aslinearoperator(A)
    r, d = wp.empty(GRID * GRID, dtype=wp.float64), wp.empty(GRID * GRID, dtype=wp.float64)

    def solve(b: Field, x: Field, x0: Field) -> None:
        wp.copy(x, x0)
        for _ in range(refinements):
            operator.matvec(x, b, r, -1.0, 1.0)  # r = b - A x, float64
            inner.solve(r, d)  # A d = r, float32, from zero
            wp.map(wp.add, x, d, out=x)  # x += d, float64

    return solve


def run(name: str, solve: Callable[[Field, Field, Field], object]) -> None:
    b = wp.array(BACKGROUND + p0.ravel(), dtype=wp.float64)
    x0 = wp.array(BACKGROUND + exact(1), dtype=wp.float64)
    x = wp.empty_like(b)
    solve(b, x, x0)
    warm = rms(x.numpy() - BACKGROUND - exact(1)) / rms(exact(1) - p0.ravel())
    t, t_new = wp.array(BACKGROUND + p0.ravel(), dtype=wp.float64), wp.empty_like(b)
    for _ in range(STEPS):
        solve(t, t_new, t)
        t, t_new = t_new, t
    stepped = rms(t.numpy() - BACKGROUND - exact(STEPS)) / rms(exact(STEPS))
    print(f"{name:<36} warm start: {warm:.2e} of the step   after {STEPS} steps: {stepped:.2e} of T'")


print(f"Warp {wp.__version__}, {wp.get_device().name}")
run("float64", KrylovSolve(A, method="cg").solve)
run("working_dtype=float32", KrylovSolve(A, method="cg", working_dtype=wp.float32).solve)
run("float32 correction, 2 refinements", correction(KrylovSolve(A, method="cg", working_dtype=wp.float32), 2))
