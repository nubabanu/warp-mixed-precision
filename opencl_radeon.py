# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Time one float32 iterative-refinement diffusion solve in OpenCL.

The operator is the accuracy case in ``mpwarp/diffusion.py``: backward Euler
``(I + r L) T_new = T_old`` on a periodic 256 x 256 grid, ``r = 16``, a 0.01 K
perturbation on 288 K. One refinement forms the residual in float64 and solves
for the correction with float32 conjugate gradient from zero (tolerance 1e-6
relative to that residual). NVIDIA Warp is not used. CUDA is not used. The
OpenCL device is selected by board name ``AMD Radeon RX 6950 XT``.

The solution is checked against the NumPy float64 FFT answer of the same
discrete scheme before any timing file is written.
"""

from __future__ import annotations

import importlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple, NoReturn

import numpy as np

cl: Any
try:
    cl = importlib.import_module("pyopencl")
except ModuleNotFoundError:
    cl = None

BOARD = "AMD Radeon RX 6950 XT"
DEVICE_NAME = "gfx1030"
COMPUTE_UNITS = 40
GRID = 256
STEPS = 100
REPEATS = 5
WARMUP_S = 0.5
BACKGROUND = 288.0
AMPLITUDE = 0.01
SEED = 1
T_END = 0.9638285547938826
TOL = 1e-6
LOCAL = 256
MAX_CG_ITERATIONS = 1024
DOMAIN = 2 * np.pi

ACCURACY_R = 16.0
MATVEC_ATOL = 1e-8
STENCIL_ATOL = 1e-12
FLOAT32_MATVEC_ATOL = 1e-2
REFERENCE_ATOL = 1e-8
ONE_STEP_RMS_ATOL = 1e-5
HUNDRED_STEP_REL_ATOL = 1e-4

SOURCE = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

__kernel void matvec32(
    __global const float *x,
    __global float *y,
    int grid,
    float diag,
    float off
) {
    int gid = get_global_id(0);
    int i = gid / grid;
    int j = gid - i * grid;
    int im = i == 0 ? grid - 1 : i - 1;
    int ip = i + 1 == grid ? 0 : i + 1;
    int jm = j == 0 ? grid - 1 : j - 1;
    int jp = j + 1 == grid ? 0 : j + 1;
    float nb = x[im * grid + j] + x[ip * grid + j] + x[i * grid + jm] + x[i * grid + jp];
    y[gid] = diag * x[gid] + off * nb;
}

__kernel void matvec64(
    __global const double *x,
    __global double *y,
    int grid,
    double diag,
    double off
) {
    int gid = get_global_id(0);
    int i = gid / grid;
    int j = gid - i * grid;
    int im = i == 0 ? grid - 1 : i - 1;
    int ip = i + 1 == grid ? 0 : i + 1;
    int jm = j == 0 ? grid - 1 : j - 1;
    int jp = j + 1 == grid ? 0 : j + 1;
    double nb = x[im * grid + j] + x[ip * grid + j] + x[i * grid + jm] + x[i * grid + jp];
    y[gid] = diag * x[gid] + off * nb;
}

__kernel void dot_partial32(
    __global const float *a,
    __global const float *b,
    __global float *partial
) {
    int lid = get_local_id(0);
    int lsize = get_local_size(0);
    __local float buf[256];
    buf[lid] = a[get_global_id(0)] * b[get_global_id(0)];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsize >> 1; s > 0; s >>= 1) {
        if (lid < s)
            buf[lid] += buf[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0)
        partial[get_group_id(0)] = buf[0];
}

__kernel void sum_partial32(
    __global const float *partial,
    int npartial,
    __global float *out
) {
    int lid = get_local_id(0);
    int lsize = get_local_size(0);
    __local float buf[256];
    float v = 0.0f;
    for (int i = lid; i < npartial; i += lsize)
        v += partial[i];
    buf[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsize >> 1; s > 0; s >>= 1) {
        if (lid < s)
            buf[lid] += buf[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0)
        out[0] = buf[0];
}

__kernel void axpy32(__global float *y, __global const float *x, float a, float b) {
    int gid = get_global_id(0);
    y[gid] = a * x[gid] + b * y[gid];
}

__kernel void cast64to32(__global const double *x, __global float *y) {
    int gid = get_global_id(0);
    y[gid] = (float)x[gid];
}

__kernel void add32_into64(__global double *x, __global const float *d) {
    int gid = get_global_id(0);
    x[gid] += (double)d[gid];
}

__kernel void residual64(
    __global const double *x,
    __global const double *ax,
    __global double *r
) {
    int gid = get_global_id(0);
    r[gid] = x[gid] - ax[gid];
}
"""


def fail(message: str) -> NoReturn:
    raise SystemExit(message)


def diffusion_number(grid: int, t_end: float, steps: int) -> float:
    """``r = dt / dx**2`` for ``steps`` equal steps up to ``t_end``, as in mpwarp."""
    return float((t_end / steps) / (DOMAIN / grid) ** 2)


def eigenvalues(grid: int) -> np.ndarray:
    wavenumber = np.fft.fftfreq(grid, d=1 / grid)
    symbol = 4 * np.sin(np.pi * wavenumber / grid) ** 2
    values: np.ndarray = symbol[:, None] + symbol[None, :]
    return values


def perturbation(grid: int) -> np.ndarray:
    """One seed-1 field, every Fourier mode present, RMS ``AMPLITUDE``."""
    wavenumber = np.fft.fftfreq(grid, d=1 / grid)
    k2 = wavenumber[:, None] ** 2 + wavenumber[None, :] ** 2
    weight = np.divide(1.0, k2, out=np.zeros_like(k2), where=k2 > 0)
    generator = np.random.default_rng(SEED)
    coefficients = (generator.normal(size=k2.shape) + 1j * generator.normal(size=k2.shape)) * weight
    field = np.fft.ifft2(coefficients).real
    scale = AMPLITUDE / float(np.sqrt((field**2).mean()))
    scaled: np.ndarray = field * scale
    return scaled


def exact_discrete(field: np.ndarray, diffusion_r: float, steps: int) -> np.ndarray:
    """Perturbation after ``steps`` backward Euler steps, one float64 FFT."""
    with np.errstate(over="ignore"):
        damping = (1 + diffusion_r * eigenvalues(field.shape[-1])) ** steps
    exact: np.ndarray = np.fft.ifft2(np.fft.fft2(field) / damping).real
    return exact


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values * values)))


def matvec_numpy(x: np.ndarray, grid: int, diffusion_r: float) -> np.ndarray:
    """``(I + r L) x`` with the five-point periodic Laplacian, float64."""
    field = np.ascontiguousarray(x, dtype=np.float64).reshape(grid, grid)
    neighbours = (
        np.roll(field, 1, axis=0) + np.roll(field, -1, axis=0) + np.roll(field, 1, axis=1) + np.roll(field, -1, axis=1)
    )
    applied = (1 + 4 * diffusion_r) * field - diffusion_r * neighbours
    flat: np.ndarray = applied.ravel()
    return flat


def triplet_matvec(x: np.ndarray, grid: int, diffusion_r: float) -> np.ndarray:
    """The same product from the triplet matrix in ``mpwarp/diffusion.py``."""
    cells = np.arange(grid * grid).reshape(grid, grid)
    neighbours = [np.roll(cells, shift, axis=axis) for axis in (0, 1) for shift in (1, -1)]
    flat = np.ascontiguousarray(x, dtype=np.float64).ravel()
    product = (1 + 4 * diffusion_r) * flat
    for index in neighbours:
        product = product - diffusion_r * flat[index.ravel()]
    return product


def cg_numpy(rhs: np.ndarray, grid: int, diffusion_r: float) -> np.ndarray:
    """Float64 CG from zero, for the CPU reference on a tiny grid."""
    solution = np.zeros(grid * grid, dtype=np.float64)
    residual = np.array(rhs, dtype=np.float64, copy=True)
    direction = residual.copy()
    rsold = float(residual @ residual)
    threshold = (1e-12**2) * rsold
    for _ in range(grid * grid):
        product = matvec_numpy(direction, grid, diffusion_r)
        curvature = float(direction @ product)
        if curvature <= 0:
            fail("NumPy float64 CG lost positive definiteness")
        alpha = rsold / curvature
        solution = solution + alpha * direction
        residual = residual - alpha * product
        rsnew = float(residual @ residual)
        if rsnew <= threshold:
            return solution
        direction = residual + (rsnew / rsold) * direction
        rsold = rsnew
    fail("NumPy float64 CG did not converge")


def require_cpu_reference(diffusion_r: float) -> float:
    """Stencil equals the repo triplets, and float64 CG equals the FFT answer."""
    generator = np.random.default_rng(0)
    sample = generator.normal(size=8 * 8)
    stencil_error = float(np.max(np.abs(matvec_numpy(sample, 8, diffusion_r) - triplet_matvec(sample, 8, diffusion_r))))
    # Summation order differs; both products are the repo matrix in exact arithmetic.
    if not np.isfinite(stencil_error) or stencil_error > STENCIL_ATOL:
        fail(f"stencil matvec differs from the triplet matrix by {stencil_error}")
    small = generator.normal(size=(8, 8))
    small = small - float(small.mean())
    small = small * (AMPLITUDE / rms(small))
    rhs = (BACKGROUND + small).ravel()
    solved = cg_numpy(rhs, 8, diffusion_r)
    answer = (BACKGROUND + exact_discrete(small, diffusion_r, 1)).ravel()
    reference_error = float(np.max(np.abs(solved - answer)))
    if not np.isfinite(reference_error) or reference_error > REFERENCE_ATOL:
        fail(f"NumPy float64 CG does not match the FFT answer: {reference_error}")
    return reference_error


def _require_opencl() -> Any:
    if cl is None:
        fail("pyopencl is required; install with: pip install -r requirements-opencl.txt")
    return cl


def board_name(device: Any) -> str:
    opencl = _require_opencl()
    try:
        extensions = str(device.extensions).split()
    except opencl.LogicError:
        return ""
    if "cl_amd_device_attribute_query" not in extensions:
        return ""
    try:
        return str(device.board_name_amd).strip()
    except opencl.LogicError:
        return ""


def _opencl_devices(opencl: Any) -> list[tuple[Any, Any]]:
    try:
        platforms = opencl.get_platforms()
    except opencl.LogicError as exc:
        if "PLATFORM_NOT_FOUND_KHR" in str(exc):
            return []
        raise
    devices_out: list[tuple[Any, Any]] = []
    for platform in platforms:
        try:
            devices = platform.get_devices()
        except opencl.LogicError as exc:
            if "DEVICE_NOT_FOUND" in str(exc):
                continue
            raise
        for device in devices:
            devices_out.append((platform, device))
    return devices_out


def select_device() -> tuple[Any, Any]:
    """The RX 6950 XT only. The gfx1036 integrated GPU is a different board."""
    opencl = _require_opencl()
    matches = [(platform, device) for platform, device in _opencl_devices(opencl) if board_name(device) == BOARD]
    if len(matches) != 1:
        fail(f"expected exactly one {BOARD}, found {len(matches)}")
    platform, device = matches[0]
    if device.name != DEVICE_NAME or device.max_compute_units != COMPUTE_UNITS:
        fail(f"refusing {device.name!r} with {device.max_compute_units} compute units")
    if board_name(device) == "AMD Radeon(TM) Graphics":
        fail("refusing the integrated GPU")
    if "cl_khr_fp64" not in str(device.extensions).split():
        fail(f"{BOARD} does not expose cl_khr_fp64")
    if device.max_work_group_size < LOCAL:
        fail(f"work-group size {device.max_work_group_size} is below {LOCAL}")
    return platform, device


class OpenCLRefinement:
    """Float64 residual, one float32 CG correction, on a single OpenCL device."""

    def __init__(self, platform: Any, device: Any, grid: int, diffusion_r: float) -> None:
        opencl = _require_opencl()
        self.grid = grid
        self.count = grid * grid
        self.groups = self.count // LOCAL
        self.diffusion_r = diffusion_r
        self.diag64 = np.float64(1 + 4 * diffusion_r)
        self.off64 = np.float64(-diffusion_r)
        self.diag32 = np.float32(self.diag64)
        self.off32 = np.float32(self.off64)
        if self.count % LOCAL != 0:
            fail(f"grid {grid} does not divide into work-groups of {LOCAL}")
        self.ctx = opencl.Context([device])
        self.queue = opencl.CommandQueue(self.ctx, device)
        try:
            program = opencl.Program(self.ctx, SOURCE).build()
        except opencl.RuntimeError as exc:
            fail(f"OpenCL build failed: {exc}")
        # Retrieve each kernel once. PyOpenCL builds a new kernel object on every attribute lookup.
        self.k_matvec32 = opencl.Kernel(program, "matvec32")
        self.k_matvec64 = opencl.Kernel(program, "matvec64")
        self.k_dot_partial32 = opencl.Kernel(program, "dot_partial32")
        self.k_sum_partial32 = opencl.Kernel(program, "sum_partial32")
        self.k_axpy32 = opencl.Kernel(program, "axpy32")
        self.k_cast64to32 = opencl.Kernel(program, "cast64to32")
        self.k_add32_into64 = opencl.Kernel(program, "add32_into64")
        self.k_residual64 = opencl.Kernel(program, "residual64")
        self.x64 = opencl.Buffer(self.ctx, opencl.mem_flags.READ_WRITE, self.count * 8)
        self.ax64 = opencl.Buffer(self.ctx, opencl.mem_flags.READ_WRITE, self.count * 8)
        self.r64 = opencl.Buffer(self.ctx, opencl.mem_flags.READ_WRITE, self.count * 8)
        self.d32 = opencl.Buffer(self.ctx, opencl.mem_flags.READ_WRITE, self.count * 4)
        self.r32 = opencl.Buffer(self.ctx, opencl.mem_flags.READ_WRITE, self.count * 4)
        self.p32 = opencl.Buffer(self.ctx, opencl.mem_flags.READ_WRITE, self.count * 4)
        self.ap32 = opencl.Buffer(self.ctx, opencl.mem_flags.READ_WRITE, self.count * 4)
        self.partial32 = opencl.Buffer(self.ctx, opencl.mem_flags.READ_WRITE, self.groups * 4)
        self.scalar32 = opencl.Buffer(self.ctx, opencl.mem_flags.READ_WRITE, 4)
        self.host_scalar = np.empty(1, dtype=np.float32)
        self.zero32 = np.zeros(1, dtype=np.float32)
        self.platform = platform
        self.device = device

    def upload_state(self, values: np.ndarray) -> None:
        opencl = _require_opencl()
        host = np.ascontiguousarray(values, dtype=np.float64)
        if host.size != self.count:
            fail("state length does not match the grid")
        opencl.enqueue_copy(self.queue, self.x64, host)

    def download_state(self) -> np.ndarray:
        opencl = _require_opencl()
        host = np.empty(self.count, dtype=np.float64)
        opencl.enqueue_copy(self.queue, host, self.x64)
        return host

    def download64(self, buffer: Any) -> np.ndarray:
        opencl = _require_opencl()
        host = np.empty(self.count, dtype=np.float64)
        opencl.enqueue_copy(self.queue, host, buffer)
        return host

    def download32(self, buffer: Any) -> np.ndarray:
        opencl = _require_opencl()
        host = np.empty(self.count, dtype=np.float32)
        opencl.enqueue_copy(self.queue, host, buffer)
        return host

    def dot32(self, left: Any, right: Any) -> np.float32:
        opencl = _require_opencl()
        self.k_dot_partial32(self.queue, (self.count,), (LOCAL,), left, right, self.partial32)
        self.k_sum_partial32(
            self.queue,
            (LOCAL,),
            (LOCAL,),
            self.partial32,
            np.int32(self.groups),
            self.scalar32,
        )
        opencl.enqueue_copy(self.queue, self.host_scalar, self.scalar32)
        return np.float32(self.host_scalar[0])

    def cg32(self) -> int:
        """Solve ``A d = r`` in float32 from zero. ``r`` is already in ``r64``."""
        opencl = _require_opencl()
        opencl.enqueue_fill_buffer(self.queue, self.d32, self.zero32, 0, self.count * 4)
        self.k_cast64to32(self.queue, (self.count,), None, self.r64, self.r32)
        self.k_axpy32(
            self.queue,
            (self.count,),
            None,
            self.p32,
            self.r32,
            np.float32(1),
            np.float32(0),
        )
        rsold = self.dot32(self.r32, self.r32)
        if not np.isfinite(rsold) or rsold < 0:
            fail("float32 residual dot is not usable")
        threshold = np.float32(TOL) * np.float32(TOL) * rsold
        if rsold <= threshold:
            return 0
        for iteration in range(1, MAX_CG_ITERATIONS + 1):
            self.k_matvec32(
                self.queue,
                (self.count,),
                None,
                self.p32,
                self.ap32,
                np.int32(self.grid),
                self.diag32,
                self.off32,
            )
            curvature = self.dot32(self.p32, self.ap32)
            if not np.isfinite(curvature) or curvature <= 0:
                fail(f"float32 CG lost positive definiteness at iteration {iteration}")
            alpha = np.float32(rsold / curvature)
            self.k_axpy32(
                self.queue,
                (self.count,),
                None,
                self.d32,
                self.p32,
                alpha,
                np.float32(1),
            )
            self.k_axpy32(
                self.queue,
                (self.count,),
                None,
                self.r32,
                self.ap32,
                np.float32(-alpha),
                np.float32(1),
            )
            rsnew = self.dot32(self.r32, self.r32)
            if not np.isfinite(rsnew) or rsnew < 0:
                fail(f"float32 CG residual is not usable at iteration {iteration}")
            if rsnew <= threshold:
                return iteration
            beta = np.float32(rsnew / rsold)
            self.k_axpy32(
                self.queue,
                (self.count,),
                None,
                self.p32,
                self.r32,
                np.float32(1),
                beta,
            )
            rsold = rsnew
        fail(f"float32 CG did not reach {TOL} in {MAX_CG_ITERATIONS} iterations")

    def refine_once(self) -> int:
        """One backward Euler step: float64 residual, one float32 correction."""
        self.k_matvec64(
            self.queue,
            (self.count,),
            None,
            self.x64,
            self.ax64,
            np.int32(self.grid),
            self.diag64,
            self.off64,
        )
        self.k_residual64(self.queue, (self.count,), None, self.x64, self.ax64, self.r64)
        iterations = self.cg32()
        self.k_add32_into64(self.queue, (self.count,), None, self.x64, self.d32)
        return iterations

    def run_steps(self, initial: np.ndarray, steps: int) -> tuple[np.ndarray, int]:
        self.upload_state(initial)
        total = 0
        for _ in range(steps):
            total += self.refine_once()
        self.queue.finish()
        return self.download_state(), total

    def matvec_error(self) -> float:
        generator = np.random.default_rng(2)
        sample = generator.normal(size=self.count) + BACKGROUND
        reference = matvec_numpy(sample, self.grid, self.diffusion_r)
        self.upload_state(sample)
        self.k_matvec64(
            self.queue,
            (self.count,),
            None,
            self.x64,
            self.ax64,
            np.int32(self.grid),
            self.diag64,
            self.off64,
        )
        error = float(np.max(np.abs(self.download64(self.ax64) - reference)))
        opencl = _require_opencl()
        cast = np.ascontiguousarray(sample, dtype=np.float32)
        opencl.enqueue_copy(self.queue, self.p32, cast)
        self.k_matvec32(
            self.queue,
            (self.count,),
            None,
            self.p32,
            self.ap32,
            np.int32(self.grid),
            self.diag32,
            self.off32,
        )
        float32_error = float(np.max(np.abs(self.download32(self.ap32).astype(np.float64) - reference)))
        # A wrong neighbour is O(r * 288). Float32 rounding of this field is far smaller.
        if not np.isfinite(float32_error) or float32_error > FLOAT32_MATVEC_ATOL:
            fail(f"OpenCL float32 matvec does not match NumPy float64: {float32_error}")
        return error


def relative_error(solved: np.ndarray, field: np.ndarray, diffusion_r: float, steps: int) -> float:
    answer = (BACKGROUND + exact_discrete(field, diffusion_r, steps)).ravel()
    perturbation_rms = rms(answer - BACKGROUND)
    if perturbation_rms == 0:
        fail("exact perturbation vanished")
    return rms(solved - answer) / perturbation_rms


def require_below(name: str, value: float, limit: float) -> None:
    if not np.isfinite(value) or value > limit:
        fail(f"{name} failed: {value} > {limit}")


def time_repeats(solver: OpenCLRefinement, initial: np.ndarray) -> tuple[list[float], list[float], np.ndarray]:
    samples: list[float] = []
    iterations: list[float] = []
    final = initial
    for _ in range(REPEATS):
        solver.upload_state(initial)
        solver.queue.finish()
        started = time.perf_counter()
        total = 0
        for _step in range(STEPS):
            total += solver.refine_once()
        solver.queue.finish()
        samples.append(time.perf_counter() - started)
        iterations.append(total / STEPS)
        final = solver.download_state()
    return samples, iterations, final


def warmup(solver: OpenCLRefinement, initial: np.ndarray) -> None:
    solver.upload_state(initial)
    solver.queue.finish()
    started = time.perf_counter()
    while time.perf_counter() - started < WARMUP_S:
        solver.refine_once()
    solver.queue.finish()


class SolvedRun(NamedTuple):
    """One checked timing: the samples, the iteration counts, and the reference errors."""

    diffusion_r: float
    samples: list[float]
    iterations: list[float]
    checks: dict[str, float]


def write_timing(path: Path, solver: OpenCLRefinement, run: SolvedRun) -> dict[str, object]:
    opencl = _require_opencl()
    samples = run.samples
    per_step_ms = [sample / STEPS * 1000 for sample in samples]
    ordered = sorted(per_step_ms)
    median_ms = ordered[len(ordered) // 2]
    payload: dict[str, object] = {
        "device_name": BOARD,
        "grid_size": GRID,
        "grid": f"{GRID} x {GRID}",
        "milliseconds_per_step": median_ms,
        "milliseconds_per_step_min": ordered[0],
        "milliseconds_per_step_max": ordered[-1],
        "milliseconds_per_step_repeats": per_step_ms,
        "milliseconds_per_step_display": f"{median_ms:.4g}",
        "seconds_per_repeat": samples,
        "steps": STEPS,
        "repeats": REPEATS,
        "warmup_s": WARMUP_S,
        "iterations_per_step": run.iterations,
        "r": run.diffusion_r,
        "background_k": BACKGROUND,
        "amplitude_k": AMPLITUDE,
        "t_end": T_END,
        "seed": SEED,
        "refinements": 1,
        "inner_tolerance": TOL,
        "inner_dtype": "float32",
        "residual_dtype": "float64",
        "solution_dtype": "float64",
        "variant": "correction-1",
        "api": "OpenCL",
        "opencl_device_name": solver.device.name,
        "board_name_amd": board_name(solver.device),
        "compute_units": solver.device.max_compute_units,
        "driver_version": solver.device.driver_version,
        "platform_name": solver.platform.name,
        "opencl_device_version": solver.device.version,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pyopencl": opencl.VERSION_TEXT,
        "verification": run.checks,
        "wall_time": (
            "time.perf_counter around 100 OpenCL refinement steps, with clFinish before and after; "
            "host CG control and the inner-product reads are inside the interval"
        ),
        "cuda": False,
        "nvidia_warp": False,
        "measured_at_utc": datetime.now(UTC).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/rx6950xt/timing.json")
    diffusion_r = diffusion_number(GRID, T_END, STEPS)
    if diffusion_r != ACCURACY_R:
        fail(f"accuracy-case diffusion number is {diffusion_r}, expected {ACCURACY_R}")
    reference_error = require_cpu_reference(diffusion_r)
    platform, device = select_device()
    print(f"device {board_name(device)} ({device.name}, {device.max_compute_units} CUs)", flush=True)
    solver = OpenCLRefinement(platform, device, GRID, diffusion_r)
    matvec_error = solver.matvec_error()
    require_below("OpenCL float64 matvec", matvec_error, MATVEC_ATOL)
    field = perturbation(GRID)
    initial = (BACKGROUND + field).ravel()
    one_step, one_iterations = solver.run_steps(initial, 1)
    one_rms = rms(one_step - (BACKGROUND + exact_discrete(field, diffusion_r, 1)).ravel())
    require_below("one OpenCL refinement step", one_rms, ONE_STEP_RMS_ATOL)
    print(f"one step rms {one_rms:.3e} K in {one_iterations} iterations", flush=True)
    hundred, hundred_iterations = solver.run_steps(initial, STEPS)
    hundred_relative = relative_error(hundred, field, diffusion_r, STEPS)
    require_below("100 OpenCL refinement steps", hundred_relative, HUNDRED_STEP_REL_ATOL)
    print(
        f"100 steps relative rms {hundred_relative:.3e}, {hundred_iterations / STEPS:.3g} iterations/step",
        flush=True,
    )
    warmup(solver, initial)
    samples, iterations, timed = time_repeats(solver, initial)
    timed_relative = relative_error(timed, field, diffusion_r, STEPS)
    require_below("timed OpenCL run", timed_relative, HUNDRED_STEP_REL_ATOL)
    checks = {
        "numpy_cg_vs_fft_max_abs_grid8": reference_error,
        "matvec_float64_max_abs_vs_numpy": matvec_error,
        "one_step_rms_kelvin_vs_numpy_fft": one_rms,
        "one_step_iterations": one_iterations,
        "hundred_step_relative_rms_vs_numpy_fft": hundred_relative,
        "hundred_step_iterations_per_step": hundred_iterations / STEPS,
        "timed_run_relative_rms_vs_numpy_fft": timed_relative,
    }
    payload = write_timing(out, solver, SolvedRun(diffusion_r, samples, iterations, checks))
    print(
        f"wrote {out}: {payload['milliseconds_per_step_display']} ms/step "
        f"on {payload['grid']} {payload['device_name']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
