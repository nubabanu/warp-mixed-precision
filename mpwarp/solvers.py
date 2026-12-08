# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The ways of running one backward Euler step that are compared.

- float64: `KrylovSolve` on the float64 matrix.
- float32: `KrylovSolve(working_dtype=wp.float32)` on the same float64 matrix, as merged in
  NVIDIA/warp GH-2205. It casts the right-hand side and the initial guess to float32, iterates on
  the whole solution in float32 and casts the result back.
- correction: the same float32 `KrylovSolve`, used for the correction only. The residual
  r = b - A x is formed in float64 from the float64 iterate, A d = r is solved in float32 from
  zero, and d is added to x in float64, a fixed number of times. This is mixed-precision iterative
  refinement (Moler 1967; Carson and Higham 2018). The float32 solve now has to resolve d, which
  has no 288 K offset, instead of x, which does.
"""

from typing import Literal, TypedDict

import numpy as np
import warp as wp
import warp.sparse as sp
from warp.optim.linear import KrylovSolve, LinearOperator, MultiRHSOperator, aslinearoperator

Field = wp.array[wp.float64]
DTYPES = {"float64": wp.float64, "float32": wp.float32}


class CorrectionSolve:
    """Iterative refinement around a float32 `KrylovSolve`, with the same `solve` call.

    Each refinement costs one float64 product with A and one float32 solve, and that solve casts
    the values of A to float32 again, as every `KrylovSolve.solve` call does. The count is fixed and
    nothing waits on the host; capturing the solve in a graph is not tested.
    """

    def __init__(
        self,
        A: sp.BsrMatrix,
        nrhs: int,
        refinements: int,
        tol: float | None = None,
        outer_tol: float | None = None,
    ) -> None:
        self.inner = KrylovSolve(A, nrhs, method="cg", working_dtype=wp.float32, tol=tol)
        self.operator: LinearOperator = aslinearoperator(A) if nrhs == 1 else MultiRHSOperator(A, nrhs)
        self.refinements = refinements
        self.outer_tol = outer_tol
        self.stats = self.inner.stats
        self._residual = wp.empty((nrhs, self.inner.n), dtype=wp.float64, device=self.inner.device)
        self._correction = wp.empty_like(self._residual)

    def _residual_already_within(self, rhs: Field) -> bool:
        """True when ||b - A x|| is already within ``outer_tol`` of ||b||, per right-hand side.

        The default path leaves this unread. Setting ``outer_tol`` copies the residual to the host.
        """
        if self.outer_tol is None:
            return False
        residual = np.asarray(self._residual.numpy(), dtype=np.float64)
        right = np.asarray(rhs.numpy(), dtype=np.float64)
        rnorm = np.linalg.norm(residual, axis=-1)
        bnorm = np.linalg.norm(right, axis=-1)
        return bool(np.all(rnorm <= self.outer_tol * np.maximum(bnorm, 1e-300)))

    def solve(self, rhs: Field, out: Field, x0: Field) -> None:
        """Solve A out = rhs from x0, arrays of shape (nrhs, n). Unlike KrylovSolve, not in place."""
        if out.ptr == rhs.ptr:
            raise ValueError("out must not be rhs: the right-hand side is needed for every residual")
        x = out.flatten()
        wp.copy(x, x0.flatten())
        for _ in range(self.refinements):
            self.operator.matvec(x, rhs.flatten(), self._residual.flatten(), -1.0, 1.0)
            if self._residual_already_within(rhs):
                break
            self.inner.solve(self._residual, self._correction)
            wp.map(wp.add, x, self._correction.flatten(), out=x)


Solver = KrylovSolve | CorrectionSolve


class Variant(TypedDict, total=False):
    """One entry of "variants" in the config; a missing key takes KrylovSolve's default."""

    working_dtype: Literal["float64", "float32"]
    tol: float
    residual: Literal["recurrence", "fresh"]
    refinements: int
    outer_tol: float


def make(A: sp.BsrMatrix, nrhs: int, variant: Variant) -> Solver:
    """The solver of one variant. A positive `refinements` selects the correction form."""
    if variant.get("refinements"):
        return CorrectionSolve(A, nrhs, variant["refinements"], variant.get("tol"), variant.get("outer_tol"))
    dtype = DTYPES[variant.get("working_dtype", "float64")]
    residual = variant.get("residual", "recurrence")
    return KrylovSolve(A, nrhs, method="cg", working_dtype=dtype, tol=variant.get("tol"), residual=residual)
