# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The README tables, written from the result files.

python -m mpwarp.tables results/rtx3050-laptop --readme README.md          rewrite the tables
python -m mpwarp.tables results/rtx3050-laptop --readme README.md --check  fail if they are out of date,
                                                                          or if the answer at the top
                                                                          quotes a number they lack
"""

import argparse
import csv
import datetime as dt
import json
import re
import sys
from pathlib import Path
from statistics import median
from typing import Any, NamedTuple

LABELS = {
    "float64": "`float64` KrylovSolve, float64 matrix",
    "float32": "`float32` KrylovSolve, `working_dtype=float32`",
    "float32-fresh": '`float32-fresh` same, `residual="fresh"`',
    "float32-tol-1e-12": "`float32-tol-1e-12` same, `tol=1e-12`",
    "correction-1": "`correction-1` float32 correction, 1 refinement",
    "correction-2": "`correction-2` float32 correction, 2 refinements",
    "float32, no background": "`float32` on T' alone, no 288 K",
}
RESULTS_BEGIN, RESULTS_END = "<!-- results:begin -->", "<!-- results:end -->"
ANSWER_BEGIN, ANSWER_END = "<!-- answer:begin -->", "<!-- answer:end -->"
NUMBER = re.compile(r"\d+(?:\.\d+)?(?:e[-+]?\d+)?")
# nvidia-smi's clocks_event_reasons: software (0x20) and hardware (0x40) thermal slowdown.
THERMAL_SLOWDOWN = 0x20 | 0x40


def g(x: float) -> str:
    return f"{x:.3g}"


def pct(x: float) -> str:
    return f"{100 * x:.3g} %"


def ci(c: dict[str, float]) -> str:
    return f"{g(c['median'])} [{g(c['low'])}, {g(c['high'])}]"


def grid_text(grid: int) -> str:
    return f"{grid} x {grid} grid"


def sources_line(records: dict[str, dict[str, Any]]) -> str:
    """Which commit of this repository made each result file; refuses files made from changed code."""
    parts = []
    for name, record in records.items():
        source = record["environment"]["source"]
        if source is None or source["uncommitted_changes"]:
            raise SystemExit(f"{name}.json was not made from a committed state of this repository")
        parts.append(f"`{name}.json` at commit {source['commit'][:7]}")
    return "Result files: " + ", ".join(parts) + "."


def environment_line(record: dict[str, Any]) -> str:
    env = record["environment"]
    smi = env["nvidia_smi"] or {}
    toolkit = ".".join(map(str, env["cuda_toolkit_of_warp"] or ["none"]))
    return (
        f"{env['device']} (sm_{env['arch']}), driver {smi.get('driver_version', '?')}, "
        f"Warp {env['warp']} (commit {env['warp_git_commit'][:7]}, CUDA {toolkit}), "
        f"Python {env['python']}, NumPy {env['numpy']}, {env['platform']}."
    )


def warm_start_table(record: dict[str, Any]) -> str:
    rows = [
        f"{record['config']['cases']} cases, {grid_text(record['config']['grid'])}, r = {g(record['r'])} "
        f"({record['steps']} steps up to t_end). Median RMS increment of the step: "
        f"{g(median(record['increment_rms_k']))} K.",
        "",
        "| variant | error, share of the step's increment | error | iterations | reported as converged |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, v in record["variants"].items():
        converged = v.get("reported_converged")
        flag = f"{sum(converged)} of {len(converged)}" if converged is not None else "-"
        rows.append(
            f"| {LABELS[name]} | {g(median(v['error_share_of_increment']))} | {g(median(v['error_k']))} K "
            f"| {g(v['iterations'])} | {flag} |"
        )
    return "\n".join(rows)


def stepping_table(steps: str, run: dict[str, Any], cases: int, baseline: str) -> str:
    first = run["first_step"]
    rows = [
        f"**{steps} steps, r = {g(run['r'])}.** At the first step a median "
        f"{pct(median(first['share_below_half_spacing']))} of the grid points have an increment below half the "
        f"float32 spacing at T ({g(first['float32_spacing_at_background'] / 2)} K); median increment "
        f"{g(median(first['median_increment_k']))} K. Discretisation error of the scheme against the heat equation: "
        f"{ci(run['discretisation_relative'])} of the perturbation.",
        "",
        "| variant | error, share of the perturbation | perturbation left, ratio to exact | values left unchanged "
        "| iterations per step | steps without an iteration | rounding / discretisation error | restores float64 "
        f"| against `{baseline}` |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for name, s in run["summary"].items():
        test = s["against_float32"]
        counts = f"smaller in {test['smaller']}, larger in {test['larger']} of {cases}, p = {g(test['p'])}"
        against = "baseline" if name == baseline else counts
        rows.append(
            f"| {LABELS[name]} | {ci(s['relative_error'])} | {g(s['perturbation_ratio'])} "
            f"| {pct(s['unchanged_share'])} | {g(s['iterations_per_step'])} | {s['steps_without_iterations']} "
            f"| {g(s['rounding_over_discretisation']['median'])} | {'**yes**' if s['restores_float64'] else 'no'} "
            f"| {against} |"
        )
    return "\n".join(rows)


def batch_check_lines(check: dict[str, Any]) -> str:
    rows = [
        f"The same {check['cases']} cases ({check['steps']} steps) solved one at a time instead of in one batch "
        "(error as a share of the perturbation):",
        "",
        "| variant | in the batch | one at a time |",
        "|---|---|---|",
    ]
    for name, v in check["variants"].items():
        rows.append(f"| {LABELS[name]} | {', '.join(map(g, v['batched']))} | {', '.join(map(g, v['one_at_a_time']))} |")
    return "\n".join(rows)


class Sample(NamedTuple):
    """One line of a GPU log."""

    unix_time: float
    temperature_c: float
    sm_clock_mhz: float
    event_reasons: int
    pstate: str


def gpu_samples(path: Path, utc_offset_s: int) -> list[Sample]:
    zone = dt.timezone(dt.timedelta(seconds=utc_offset_s))
    with path.open(encoding="utf-8") as log:
        return [
            Sample(
                dt.datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=zone).timestamp(),
                float(row["temperature.gpu"]),
                float(row["clocks.current.sm [MHz]"].split()[0]),
                int(row["clocks_event_reasons.active"], 16),
                row["pstate"],
            )
            for row in csv.DictReader(log, skipinitialspace=True)
        ]


def still_hot(run: dict[str, Any], limit_c: float) -> bool:
    """Whether the wait before a timed run ran out: the GPU was above limit_c when it ended.

    The opposite of the test that ends the wait in `mpwarp.run.wait_until_cool`.
    """
    smi = run["before"]["nvidia_smi"]
    return smi is not None and float(smi["temperature.gpu"]) > limit_c


def timing_table(record: dict[str, Any], samples: list[Sample]) -> str:
    spec = record["config"]["timing"]
    rows = [
        f"One case, {record['steps']} steps, {record['repeats']} repeats per variant, the variants interleaved; "
        f"before each run the runner waits up to {spec['cool_timeout_s']} s for {spec['cool_below_c']} C, then "
        f"solves untimed for {spec['warm_up_s']} s. Wall time per step, median (min to max over the repeats). "
        "Iterations per step are summed over the refinements of the correction form. SM clock: median of the "
        "once-a-second samples of nvidia-smi during that variant's timed runs.",
        "",
        "| grid | r | variant | ms per step | iterations per step | error at the end, share of the perturbation "
        "| SM clock |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    during, timeouts, total = [], 0, 0
    for grid, entry in record["grids"].items():
        for name, runs in entry["runs"].items():
            ms = entry["ms_per_step"][name]
            mine = [s for s in samples if any(r["started"] <= s.unix_time <= r["ended"] for r in runs)]
            during += mine
            timeouts += sum(still_hot(r, spec["cool_below_c"]) for r in runs)
            total += len(runs)
            clock = f"{median([s.sm_clock_mhz for s in mine]):.0f} MHz ({len(mine)} samples)" if mine else "no sample"
            rows.append(
                f"| {grid_text(int(grid))} | {g(entry['r'])} | {LABELS[name]} | {g(ms['median'])} ({g(ms['min'])} to "
                f"{g(ms['max'])}) | {g(median([r['iterations_per_step'] for r in runs]))} "
                f"| {g(median([r['relative_error'] for r in runs]))} | {clock} |"
            )
    if during:
        temperatures = [s.temperature_c for s in during]
        clocks = [s.sm_clock_mhz for s in during]
        throttled = sum(1 for s in during if s.event_reasons & THERMAL_SLOWDOWN)
        busy = sum(1 for s in during if s.pstate == "P0")
        rows += [
            "",
            f"During the timed runs the GPU was at {g(min(temperatures))} to {g(max(temperatures))} C "
            f"and its SM clock between {min(clocks):.0f} and {max(clocks):.0f} MHz; "
            f"{busy} of the {len(during)} samples were in the P0 state, and thermal slowdown was active in "
            f"{throttled}. The wait for {spec['cool_below_c']} C ran out before {timeouts} of the {total} runs.",
        ]
    return "\n".join(rows)


def read_json(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return record


def render(folder: Path) -> str:
    warm = read_json(folder / "warm_start.json")
    stepping = read_json(folder / "time_stepping.json")
    timing = read_json(folder / "timing.json")
    samples = gpu_samples(folder / "timing-gpu.csv", timing["environment"]["utc_offset_s"])
    cases = stepping["config"]["cases"]
    baseline = stepping["config"]["time_stepping"]["baseline"]
    parts = [
        f"Measured on {environment_line(stepping)} "
        + sources_line({"warm_start": warm, "time_stepping": stepping, "timing": timing}),
        "### One solve from the exact answer",
        warm_start_table(warm),
        f"### Time stepping, {cases} cases, {grid_text(stepping['config']['grid'])}, each step warm-started "
        "from the one before",
        f"The {cases} cases are solved as one batch of right-hand sides. Iterations are those of the batch, "
        "which runs until its slowest case has converged (Warp stops updating a converged case), summed over the "
        "refinements of the correction form; the same holds for the solve from the exact answer above.",
        *(stepping_table(steps, run, cases, baseline) for steps, run in stepping["runs"].items()),
        batch_check_lines(stepping["batch_check"]),
        "### Time per step on the laptop GPU",
        timing_table(timing, samples),
    ]
    return "\n\n".join(parts)


def replace_block(text: str, block: str) -> str:
    start, end = text.index(RESULTS_BEGIN) + len(RESULTS_BEGIN), text.index(RESULTS_END)
    return f"{text[:start]}\n{block}\n{text[end:]}"


def unbacked_numbers(readme: str, block: str, config: dict[str, Any]) -> list[str]:
    """Numbers in the hand-written answer at the top of the README that neither the tables nor the config contain.

    The answer quotes the tables, so after a rerun this finds the numbers it still quotes from the old run.
    """
    start, end = readme.index(ANSWER_BEGIN) + len(ANSWER_BEGIN), readme.index(ANSWER_END)
    known = set(NUMBER.findall(block + json.dumps(config)))
    return [number for number in NUMBER.findall(readme[start:end]) if number not in known]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--readme", type=Path, required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    old = args.readme.read_text(encoding="utf-8")
    block = render(args.results)
    new = replace_block(old, block)
    if not args.check:
        args.readme.write_text(new, encoding="utf-8")
        return 0
    stale = new != old
    if stale:
        print(f"{args.readme} does not match {args.results}", file=sys.stderr)
    unbacked = unbacked_numbers(old, block, read_json(args.results / "time_stepping.json")["config"])
    if unbacked:
        print(f"The answer in {args.readme} quotes numbers the tables lack: {', '.join(unbacked)}", file=sys.stderr)
    return 1 if stale or unbacked else 0


if __name__ == "__main__":
    sys.exit(main())
