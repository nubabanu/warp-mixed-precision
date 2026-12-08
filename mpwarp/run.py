# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Run the experiments on one device and write one result file per experiment.

python -m mpwarp.run --config configs/full.json --out results/rtx3050-laptop

warm_start     one solve from the exact answer: does it come back unchanged?
time_stepping  many steps, each warm-started from the previous one, as a time loop runs them
timing         wall time per step for one case, the variants interleaved
"""

import argparse
import contextlib
import json
import platform
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp
from warp.optim.linear import KrylovSolve

from mpwarp import diffusion, solvers
from mpwarp.kernels import count_unchanged
from mpwarp.stats import median_ci, sign_test

ROOT = Path(__file__).resolve().parent.parent
SMI_FIELDS = (
    "name,driver_version,pstate,temperature.gpu,clocks.sm,clocks.mem,clocks.max.sm,power.draw,"
    "clocks_event_reasons.active"
)


def smi_query(device: wp.Device, fields: str) -> list[str] | None:
    """The nvidia-smi command that queries `fields` of the device's GPU; None for the CPU.

    The GPU is selected by its UUID: nvidia-smi numbers GPUs by PCI bus, CUDA by speed or by
    CUDA_VISIBLE_DEVICES, so on a machine with several GPUs the two numbers can differ.
    """
    return ["nvidia-smi", f"--id={device.uuid}", f"--query-gpu={fields}"] if device.is_cuda else None


def nvidia_smi(device: wp.Device) -> dict[str, str] | None:
    """Clock, temperature and throttle state of the device's GPU now, as nvidia-smi reports it."""
    query = smi_query(device, SMI_FIELDS)
    if query is None:
        return None
    try:
        line = subprocess.run(
            [*query, "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        ).stdout.splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        return None
    return dict(zip(SMI_FIELDS.split(","), (v.strip() for v in line.split(",")), strict=True))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()


def source_commit() -> dict[str, Any] | None:
    """The commit of this repository the run was made from, and whether files had changed since.

    results/ is left out: the experiments of a run write there before the next one starts.
    """
    try:
        head = git("rev-parse", "HEAD")
        status = git("status", "--porcelain", "--", ".", ":(exclude)results")
    except (OSError, subprocess.SubprocessError):
        return None
    return {"commit": head, "uncommitted_changes": bool(status)}


def environment(device: wp.Device) -> dict[str, Any]:
    return {
        "source": source_commit(),
        "warp": wp.config.version,
        "warp_git_commit": wp.config._git_commit_hash,
        "cuda_toolkit_of_warp": wp.get_cuda_toolkit_version(),
        "cuda_driver": wp.get_cuda_driver_version(),
        "device": device.name,
        "arch": device.arch,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "utc_offset_s": time.localtime().tm_gmtoff,
        "nvidia_smi": nvidia_smi(device),
    }


class GpuLog:
    """nvidia-smi writing the device's GPU state to a CSV file once a second while an experiment runs.

    The file stays empty for the CPU and on a machine without nvidia-smi.
    """

    def __init__(self, path: Path, device: wp.Device) -> None:
        self.path = path
        self.device = device
        self.process: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> "GpuLog":
        query = smi_query(self.device, f"timestamp,{SMI_FIELDS}")
        with self.path.open("wb") as log:
            if query is not None:
                with contextlib.suppress(OSError):  # no nvidia-smi on this machine
                    self.process = subprocess.Popen([*query, "--format=csv", "-lms", "1000"], stdout=log)
        return self

    def __exit__(self, *_: object) -> None:
        if self.process is not None:
            self.process.terminate()
            self.process.wait()


def wait_until_cool(device: wp.Device, limit_c: float, timeout_s: float) -> dict[str, Any]:
    """Wait until the GPU is at or below limit_c, so that runs start from a similar thermal state."""
    started = time.perf_counter()
    while True:
        smi = nvidia_smi(device)
        waited = time.perf_counter() - started
        if smi is None or float(smi["temperature.gpu"]) <= limit_c or waited > timeout_s:
            return {"waited_s": round(waited, 1), "nvidia_smi": smi}
        time.sleep(5)


class Problem:
    """Grid, matrix and initial perturbations for `steps` equal steps up to t_end."""

    def __init__(self, cfg: dict[str, Any], perturbation: np.ndarray, steps: int, device: wp.Device) -> None:
        self.cases, self.grid = perturbation.shape[0], perturbation.shape[-1]
        self.steps, self.t_end = steps, cfg["t_end"]
        self.r = diffusion.time_step(self.grid, self.t_end, steps)
        self.matrix = diffusion.matrix(self.grid, self.r, device)
        self.perturbation = perturbation
        self.device = device

    def field(self, values: np.ndarray) -> solvers.Field:
        a: solvers.Field = wp.array(values.reshape(self.cases, -1), dtype=wp.float64, device=self.device)
        return a

    def grid_values(self, a: solvers.Field) -> np.ndarray:
        values: np.ndarray = a.numpy().reshape(self.cases, self.grid, self.grid)
        return values


def perturbations(cfg: dict[str, Any], grid: int, cases: int) -> np.ndarray:
    """The random initial perturbations; the same seed gives the same cases for every step count."""
    rng = np.random.default_rng(cfg["seed"])
    return diffusion.random_perturbations(rng, cases, grid, cfg["amplitude_k"])


def build(cfg: dict[str, Any], problem: Problem, variant: str) -> solvers.Solver:
    return solvers.make(problem.matrix, problem.cases, cfg["variants"][variant])


def iterations_so_far(solver: solvers.Solver) -> int:
    """Iterations summed over right-hand sides since the solver was made (one host sync)."""
    return int(solver.stats.numpy()[0])


def warm_start(cfg: dict[str, Any], device: wp.Device) -> dict[str, Any]:
    """Solve one step with the exact answer as the initial guess."""
    spec = cfg["warm_start"]
    p = Problem(cfg, perturbations(cfg, cfg["grid"], cfg["cases"]), spec["steps"], device)
    bg = cfg["background_k"]
    exact = diffusion.exact_discrete(p.perturbation, p.r, 1)
    increment = diffusion.rms(exact - p.perturbation)
    b, x0 = p.field(bg + p.perturbation), p.field(bg + exact)
    out: dict[str, Any] = {"steps": spec["steps"], "r": p.r, "increment_rms_k": increment.tolist(), "variants": {}}
    for name in spec["variants"]:
        solver = build(cfg, p, name)
        x = wp.empty_like(x0)
        solver.solve(b, x, x0)
        error = diffusion.rms(p.grid_values(x) - (bg + exact))
        record = {
            "error_k": error.tolist(),
            "error_share_of_increment": (error / increment).tolist(),
            "iterations": iterations_so_far(solver) / p.cases,
        }
        if isinstance(solver, KrylovSolve) and solver.residual == "fresh":
            record["reported_converged"] = solver.converged.numpy().tolist()
        out["variants"][name] = record
    return out


def first_step_increments(p: Problem, background: float) -> dict[str, Any]:
    """How the first exact increments compare with the float32 spacing at T (as in the stencil study)."""
    t = background + p.perturbation
    increment = np.abs(diffusion.exact_discrete(p.perturbation, p.r, 1) - p.perturbation)
    half_spacing = np.spacing(t.astype(np.float32)).astype(np.float64) / 2
    return {
        "float32_spacing_at_background": float(np.spacing(np.float32(background))),
        "share_below_half_spacing": (increment < half_spacing).mean(axis=(-2, -1)).tolist(),
        "median_increment_k": np.median(increment, axis=(-2, -1)).tolist(),
    }


def solve_and_swap(
    solver: solvers.Solver, state: solvers.Field, updated: solvers.Field
) -> tuple[solvers.Field, solvers.Field]:
    """One solve from ``state`` into ``updated``, then hand the two buffers back swapped."""
    solver.solve(state, updated, state)
    return updated, state


def march(p: Problem, solver: solvers.Solver, background: float) -> dict[str, Any]:
    """All steps for all cases; per-case errors at the end against the exact discrete answer."""
    t = p.field(background + p.perturbation)
    t_new = wp.empty_like(t)
    unchanged = wp.zeros(p.cases, dtype=wp.int32, device=p.device)
    per_step, before = [], iterations_so_far(solver)
    for _ in range(p.steps):
        t, t_new = solve_and_swap(solver, t, t_new)
        wp.launch(count_unchanged, t.shape, [t_new, t, unchanged], device=p.device)
        now = iterations_so_far(solver)
        per_step.append((now - before) / p.cases)
        before = now
    exact = diffusion.exact_discrete(p.perturbation, p.r, p.steps)
    pde = diffusion.exact_pde(p.perturbation, p.t_end)
    final = p.grid_values(t) - background
    size = diffusion.rms(exact)
    rounding = diffusion.rms(final - exact)
    discretisation = diffusion.rms(exact - pde)
    return {
        "relative_error": (rounding / size).tolist(),
        "perturbation_ratio": (diffusion.rms(final) / size).tolist(),
        "rounding_over_discretisation": (rounding / discretisation).tolist(),
        "discretisation_relative": (discretisation / size).tolist(),
        "unchanged_share": (unchanged.numpy() / (p.steps * p.grid**2)).tolist(),
        "iterations_per_step": per_step,
    }


def summarize(run: dict[str, Any], baseline: dict[str, Any], threshold: float) -> dict[str, Any]:
    ratio = median_ci(run["rounding_over_discretisation"])
    steps = np.asarray(run["iterations_per_step"])
    return {
        "relative_error": median_ci(run["relative_error"]),
        "perturbation_ratio": float(np.median(run["perturbation_ratio"])),
        "rounding_over_discretisation": ratio,
        "restores_float64": ratio["high"] < threshold,
        "unchanged_share": float(np.median(run["unchanged_share"])),
        "iterations_per_step": float(steps.mean()),
        "steps_without_iterations": int((steps == 0).sum()),
        "against_float32": sign_test(run["relative_error"], baseline["relative_error"]),
    }


def time_stepping(cfg: dict[str, Any], device: wp.Device) -> dict[str, Any]:
    spec = cfg["time_stepping"]
    bg = cfg["background_k"]
    out: dict[str, Any] = {"background_k": bg, "runs": {}}
    initial = perturbations(cfg, cfg["grid"], cfg["cases"])
    for steps in spec["steps"]:
        p = Problem(cfg, initial, steps, device)
        runs = {name: march(p, build(cfg, p, name), bg) for name in spec["variants"]}
        runs |= {f"{name}, no background": march(p, build(cfg, p, name), 0.0) for name in spec["without_background"]}
        summary = {name: summarize(run, runs[spec["baseline"]], cfg["restore_threshold"]) for name, run in runs.items()}
        out["runs"][str(steps)] = {
            "r": p.r,
            "first_step": first_step_increments(p, bg),
            "discretisation_relative": median_ci(runs[spec["baseline"]]["discretisation_relative"]),
            "summary": summary,
            "cases": runs,
        }
    out["batch_check"] = batch_check(cfg, initial, device)
    return out


def batch_check(cfg: dict[str, Any], initial: np.ndarray, device: wp.Device) -> dict[str, Any]:
    """The same cases solved one at a time instead of as one batch of right-hand sides.

    Warp's batched CG stops updating a case once it has converged, so the two can differ only by
    the rounding of the batched products and sums. This measures how much.
    """
    spec = cfg["time_stepping"]["batch_check"]
    bg = cfg["background_k"]
    out: dict[str, Any] = {"steps": spec["steps"], "cases": spec["cases"], "variants": {}}
    chosen = initial[: spec["cases"]]
    batch = Problem(cfg, chosen, spec["steps"], device)
    alone = [Problem(cfg, chosen[case : case + 1], spec["steps"], device) for case in range(spec["cases"])]
    for name in spec["variants"]:
        batched = march(batch, build(cfg, batch, name), bg)["relative_error"]
        single = [march(q, build(cfg, q, name), bg)["relative_error"][0] for q in alone]
        out["variants"][name] = {"batched": batched, "one_at_a_time": single}
    return out


def warm_up(p: Problem, solver: solvers.Solver, background: float, seconds: float) -> None:
    """Untimed solves for `seconds`, so that a timed run does not start while the GPU leaves idle."""
    t = p.field(background + p.perturbation)
    t_new = wp.empty_like(t)
    started = time.perf_counter()
    while time.perf_counter() - started < seconds:
        solver.solve(t, t_new, t)
        wp.synchronize_device(p.device)


def timed_run(p: Problem, solver: solvers.Solver, background: float) -> dict[str, Any]:
    """Seconds for all steps of one case, iterations per step, and the final relative error.

    `started` and `ended` are Unix times, to find the run in the GPU log of the experiment.
    """
    t = p.field(background + p.perturbation)
    t_new = wp.empty_like(t)
    before = iterations_so_far(solver)
    wp.synchronize_device(p.device)
    started, clock = time.time(), time.perf_counter()
    for _ in range(p.steps):
        t, t_new = solve_and_swap(solver, t, t_new)
    wp.synchronize_device(p.device)
    seconds, ended = time.perf_counter() - clock, time.time()
    exact = diffusion.exact_discrete(p.perturbation, p.r, p.steps)
    error = diffusion.rms(p.grid_values(t) - background - exact) / diffusion.rms(exact)
    return {
        "seconds": seconds,
        "iterations_per_step": (iterations_so_far(solver) - before) / p.steps,
        "relative_error": float(error[0]),
        "started": started,
        "ended": ended,
    }


def timing(cfg: dict[str, Any], device: wp.Device) -> dict[str, Any]:
    spec = cfg["timing"]
    bg = cfg["background_k"]
    names = spec["variants"]
    out: dict[str, Any] = {"steps": spec["steps"], "repeats": spec["repeats"], "grids": {}}
    for grid in spec["grids"]:
        p = Problem(cfg, perturbations(cfg, grid, 1), spec["steps"], device)
        made = {name: build(cfg, p, name) for name in names}
        for solver in made.values():
            timed_run(p, solver, bg)  # compiles the kernels and captures the graphs
        runs: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
        for rep in range(spec["repeats"]):
            shift = rep % len(names)
            order = names[shift:] + names[:shift]
            for name in order:
                state = wait_until_cool(device, spec["cool_below_c"], spec["cool_timeout_s"])
                warm_up(p, made[name], bg, spec["warm_up_s"])
                runs[name].append(timed_run(p, made[name], bg) | {"before": state, "after": nvidia_smi(device)})
        out["grids"][str(grid)] = {
            "r": p.r,
            "unknowns": grid * grid,
            "runs": runs,
            "ms_per_step": {name: per_step_ms([r["seconds"] for r in rs], spec["steps"]) for name, rs in runs.items()},
        }
    return out


def per_step_ms(seconds: list[float], steps: int) -> dict[str, float]:
    ms = np.asarray(seconds) * 1e3 / steps
    return {"median": float(np.median(ms)), "min": float(ms.min()), "max": float(ms.max())}


EXPERIMENTS: dict[str, Callable[[dict[str, Any], wp.Device], dict[str, Any]]] = {
    "warm_start": warm_start,
    "time_stepping": time_stepping,
    "timing": timing,
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", choices=EXPERIMENTS, action="append", help="run only these experiments")
    args = ap.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    wp.config.log_level = wp.LOG_WARNING
    assert wp.config.log_level == wp.LOG_WARNING  # Warp reads this; the read keeps the assignment live
    wp.init()
    device = wp.get_device(cfg["device"])
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.only or EXPERIMENTS:
        started = time.perf_counter()
        before = environment(device)
        with GpuLog(args.out / f"{name}-gpu.csv", device):
            results = EXPERIMENTS[name](cfg, device)
        record = {"config": cfg, "environment": before, "after": nvidia_smi(device), **results}
        record["wall_time_s"] = round(time.perf_counter() - started, 1)
        path = args.out / f"{name}.json"
        path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        print(f"{path}: {record['wall_time_s']} s", flush=True)


if __name__ == "__main__":
    main()
