# Decisions

Each entry: what was chosen, why, and what was rejected.

## The question

### Measure the merged code, not a reading of it

`KrylovSolve(working_dtype=wp.float32)` was merged into NVIDIA Warp on 19 Nov 2026 (GH-2205) and is not in a release yet. Its `solve()` casts the right-hand side and the initial guess to float32, runs the Krylov method on the whole solution in float32 and casts the result back (`warp/_src/optim/_solve_action.py`, lines 551 to 572 at commit bc3a773). Reading that suggests a float64 warm start comes back with float32 rounding, and that a solution of 288 K plus a small signal loses the signal. This repository measures whether that happens and how much it matters. Rejected: filing an issue from the reading alone, which a maintainer could not check.

### The test problem: implicit diffusion of 0.01 K on 288 K

The same physics as case 2 of [mixed-precision-stencils](https://github.com/zuhalsicim/mixed-precision-stencils) (a 0.01 K perturbation on 288 K, doubly periodic square of side 2 pi, diffusivity 1), with the explicit step replaced by backward Euler, because an implicit step is where a model calls a Krylov solver every time step. The five-point Laplacian maps a constant to zero, so 288 K passes through every step exactly and only the perturbation evolves. Rejected: Dirichlet boundaries, which have no exact FFT answer, and a random sparse matrix, which has no meaning for "a large offset plus a small signal".

### The reference: the exact answer of the discrete scheme

Each Fourier mode of the perturbation is an eigenvector of the matrix, so n steps divide its amplitude by (1 + r lambda)^n, and one FFT in float64 gives the answer the scheme would give in exact arithmetic (`mpwarp/diffusion.py`; `tests/test_diffusion.py` checks that one step of it satisfies the matrix to 1e-15). The float64 KrylovSolve is reported next to the other variants rather than used as the reference, because its own answer is limited by its tolerance. Rejected: a float64 solve as the reference.

### The random perturbations: every Fourier mode present

Fourier amplitudes fall off as 1/|k|^2 (an energy spectrum of k^-3, most variance at the largest scales), scaled to an RMS of 0.01 K, 50 cases from seed 1. A field made of a few Fourier modes lets CG converge in as many iterations as there are distinct eigenvalues; in a first test a single cosine converged in one float64 iteration, which would make every iteration count and timing meaningless. Rejected: the six-mode field of the stencil study, for that reason.

### Grid 256 x 256, three step sizes over the same run length

65,536 unknowns: small enough that 50 cases fit together in the 4 GB of the laptop GPU, large enough that a solve is more than a few kernel launches. The run length is the one of the stencil study (1000 steps of r = 0.1 on a 64 grid, t = 0.9638), cut into 10, 100 or 1000 backward Euler steps, so r = dt / dx^2 is 160, 16 or 1.6. The three step counts describe the same physical problem and differ only in the size of each step's increment, which is what float32 storage is sensitive to. Rejected: the 64 grid of the stencil study (too small to say anything on a GPU) and the 1024 grid for every experiment (runs too long on a GPU that throttles; it is used for timing only).

## The variants

### Five ways to run a step, and one control

- `float64`: KrylovSolve on the float64 matrix, default tolerance (1e-12).
- `float32`: `working_dtype=wp.float32`, default tolerance (1e-6). This is the merged code as a user would call it.
- `float32-fresh`: the same with `residual="fresh"`, which recomputes the residual in float64 after the solve and reports whether it meets the tolerance. Shows whether the solver notices.
- `float32-tol-1e-12`: the same with the float64 tolerance. Separates the effect of the looser default tolerance from the effect of float32 storage.
- `correction-1`, `correction-2`: the correction form with one and two refinements.
- `float32` on the perturbation alone, without 288 K: the control. If the offset causes the loss, float32 is fine here.

Rejected: GMRES, BiCGSTAB and CR, which the matrix (symmetric positive definite) does not need; the effect is in the staging around the method, which is the same for all four.

### The correction form: fixed number of refinements, inner solve from zero

r = b - A x in float64 with the float64 matrix, A d = r with the float32 KrylovSolve from zero at its default tolerance (1e-6 relative to ||r||), x = x + d in float64 (`mpwarp/solvers.py`). The count is fixed and nothing waits on the host, as in KrylovSolve, so nothing in the form stands in the way of graph capture; capture itself is not tested here. Each refinement gains several digits: the inner solve reduces the residual by up to its tolerance, 1e-6, and the float32 arithmetic limits that to roughly the condition number times the float32 unit roundoff, about 1e-4 at r = 160. Two refinements are therefore expected to end far below the float64 solve's error, and one is measured as the cheaper option. The two tolerances are not comparable one to one: the float64 solve's is relative to ||b||, which includes 288 K, the inner one to ||r||. So the timing compares solves that end at different accuracy, which the tables show next to each time. This is classic mixed-precision iterative refinement (C. B. Moler, "Iterative refinement in floating point", J. ACM 14(2), 1967; E. Carson and N. J. Higham, "Accelerating the solution of linear systems by iterative refinement in three precisions", SIAM J. Sci. Comput. 40(2), 2018). Rejected: a loop until the float64 residual meets the tolerance (a host sync per refinement, not capturable); giving the inner solve an absolute tolerance from the outer ||b|| (fewer iterations, but it needs ||b|| before the solve; left to the design discussion with the maintainers).

### No preconditioner

The diagonal of the matrix is constant, so a Jacobi preconditioner is a scalar and changes nothing; the question is about precision, not about the best preconditioner. Rejected: FSAI or multigrid, which would add a second precision question (the preconditioner's own dtype).

### All cases of an accuracy run in one batch of right-hand sides

The accuracy runs give KrylovSolve all 50 cases as `nrhs = 50`, the feature the class was written for. A batch iterates until its slowest case has converged, but Warp's CG stops updating a case once it has converged (`alpha` is set to 0 for it), so a batched case can differ from the same case alone only by the rounding of the batched products and sums. `batch_check` in `results/.../time_stepping.json` solves three cases one at a time and compares. The iteration counts in the tables are those of the batch. Rejected: one solve per case and step, 50 times as many solver calls, each with a fixed cost of a few milliseconds on this GPU (see the timing table), on a GPU that throttled to 307 MHz during the batched run already. Timing uses one case and one right-hand side, as a single field in a model would.

## What is measured

### Errors as shares of what the step is supposed to compute

Time stepping: RMS error against the exact discrete answer at the end, divided by the RMS of the exact perturbation then, as in the stencil study. One solve from the exact answer: RMS error divided by the RMS of that step's increment, because the solve is supposed to compute the increment. Also reported: the perturbation left (ratio to exact), the share of grid values a step left exactly unchanged (the exact answer changes every value at every step), and iterations per step.

### A variant restores float64 when its rounding error is below 1 % of the scheme's discretisation error

The upper end of the 95 % interval of the median of rounding error / discretisation error must be below 0.01, with the discretisation error measured against the heat equation itself. The same rule and threshold as the stencil study, set in `configs/full.json` before the run. Rejected: a fixed absolute tolerance, which would not say whether the rounding matters next to the scheme's own error.

### Statistics

Medians with 95 % percentile bootstrap intervals (10,000 resamples, seed 12345) and the exact two-sided sign test against `float32` on the same cases, the same code as the stencil study (`mpwarp/stats.py`). The tables give the number of cases with a smaller and with a larger error; the rest are ties, which the test leaves out. Rejected: means and standard deviations, which the few cases with large errors would dominate.

### Timing: wall clock around the whole loop, variants interleaved, GPU cooled first

`time.perf_counter()` around all steps of one case, with a device synchronize before and after, because that is the time a model's time loop sees. Five repeats per variant, the order rotated each repeat, so that a GPU heating up during the run slows every variant alike. Before each timed run the runner waits until the GPU is at or below 80 C (at most 60 s), then solves untimed for 0.5 s so that the timer does not start while the GPU leaves its idle state (P8, 210 MHz in the logs), and records nvidia-smi's state before and after the run; the tables count the runs whose wait ran out, those where the GPU was still above 80 C when it ended. 80 C is below the 83 to 99 C the GPU reached under load in `time_stepping-gpu.csv`, and before each of the 40 timed runs in `timing.json` it was reached within 36 s. Rejected: CUDA events around single kernels, which leave out the host work of a solve, and locked clocks, which need administrator rights on this laptop.

### A GPU log for every experiment

The laptop GPU shares its cooling with the CPU. In `time_stepping-gpu.csv`, during the 1542 s of that experiment the GPU was at 83 to 99 C, thermal slowdown was active in 1523 of the 1526 samples under load, and the SM clock was 307 MHz in 1496 of them. So nvidia-smi logs temperature, clocks, power and throttle reasons once a second while each experiment runs (`results/<gpu>/<experiment>-gpu.csv`), and the timing table reports the SM clock during each variant's runs from that log. nvidia-smi is pointed at the GPU by its UUID, because it numbers GPUs by PCI bus and CUDA by speed (or by `CUDA_VISIBLE_DEVICES`), so on a machine with several GPUs the same number can mean two cards; the published logs were made before this, on a laptop with one NVIDIA GPU. The log's timestamps are local time; the run records the UTC offset, so the tables come out the same on any machine. Rejected: a reading before and after only, which cannot show throttling during a run.

## Environment and tools

### Two exact pins are the whole environment

`warp-lang==1.21.0.dev20261129` is the nightly built from main at commit bc3a773 (28 Nov 2026); its `_solve_action.py` is identical to main on 30 Nov 2026. NumPy is Warp's only dependency, so `requirements.txt` with two exact pins fixes every package. Rejected: a uv lockfile, which adds a tool for two packages, one of them from NVIDIA's own index.

### Checks

ruff (pyflakes, pycodestyle, import order, pyupgrade, bugbear, simplify, comprehensions, return, unused arguments, commented-out code, print, pylint subset, complexity, pathlib, datetime), `mypy --strict` (`mpwarp/py.typed` marks the package as typed), vulture at 80 % confidence, `import-linter` (enforcing `run | tables -> diffusion | solvers | kernels | stats` and mutual independence of the five leaf modules), and pytest, all on the CPU, where Warp runs the same kernels. Two exceptions for mypy, both because of Warp: calls into Warp functions that its stubs leave unannotated (`init`, `numpy`, `flatten`) are allowed, and `mpwarp/kernels.py` is not checked, because Warp compiles kernel bodies and mypy would read them as Python. Rejected: leaving mypy or module-boundary checks out.

### CI

`.github/workflows/ci.yml` runs the checks and the tests on the CPU, and checks that the README tables match the result files. The GPU runs cannot happen in CI; their result files are committed with the environment they were made in. The same check fails when the answer at the top of the README quotes a number that neither the tables nor the config contain, so a rerun that changes a quoted number fails CI until the answer is rewritten. It only looks for each number somewhere in the tables, not in the right row. Rejected: writing the answer from a template like the tables, because its sentences are judgements ("the offset is the cause") that a rerun could make false while the numbers in them update.

### Apache-2.0, the licence of Warp

The repository proposes a change to NVIDIA Warp, so it uses Warp's own licence: code and tests can be
taken over without a second licence check, and contributors grant the patent licence Apache-2.0 asks
for. Rejected: MIT, which is shorter but would leave that check to Warp's maintainers.

### Result provenance

Result files are written by the code, never by hand. Each JSON file records the commit of this repository it was made from and whether any file outside `results/` differed from it (`results/` is left out because a run writes there between its experiments), and `mpwarp/tables.py` refuses files made with uncommitted changes. A file from an older commit is accepted, and the README names the commit of each. `repro-output.txt` is what `repro.py` printed, redirected to the file; the script prints the Warp version and the device, and the commit that holds the file holds the script that wrote it.
