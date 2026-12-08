# warp-mixed-precision

<!-- answer:begin -->
Does NVIDIA Warp's new `KrylovSolve(working_dtype=wp.float32)` keep a small signal on a large offset,
and does solving for the correction in float32 win it back? On implicit diffusion of 0.01 K on 288 K
(backward Euler, periodic 256 x 256 grid, 50 random fields, an RTX 3050 Laptop GPU), the float32
working dtype loses the signal: after 100 steps its error is 1.69 times the perturbation, after 1000
steps 2.48 times, and 99.8 % of the grid values were left unchanged by a step. Started from the
exact answer of a step, it returns that answer with an error of 0.0135 of the step's increment, where
float64 returns it unchanged. A float32 tolerance as tight as float64's (1e-12) still leaves 1.02 and
1.75; the same float32 solve without the 288 K background has an error of 8.78e-06 after 100 steps
(0.000162 after 1000, a quarter of the scheme's own discretisation error), so the offset is the
cause. Solving for the correction in float32, with the residual and the solution kept in float64,
restores the float64 answer at all three step sizes with one refinement (1.51e-07 after 100 steps,
from 39 float32 iterations per step against 33.3 float64 iterations for the float64 solve), and
reaches 3.63e-11 with two. On this laptop GPU one refinement was also faster
than the float64 solve, at a similar final error: 5.12 against 6.51 ms per step on the 256 grid, and
333 against 709 ms on a 1024 grid (error 1.94e-07 against 1.65e-07), where the GPU was throttled to
307 MHz for every variant. That is a result for a GPU whose float64 rate is a small fraction of its
float32 rate, not for a data-centre GPU.

To reproduce: `python repro.py` (a few seconds) for the short version, `python -m mpwarp.run --config
configs/full.json --out results/<gpu>` for everything.
<!-- answer:end -->

## The question

NVIDIA Warp's `KrylovSolve` gained a `working_dtype` on 19 Nov 2026 (GH-2205, not yet released): a
float64 system can be solved with float32 arithmetic inside the Krylov method. `solve()` casts the
right-hand side and the initial guess to float32, iterates on the whole solution and casts the result
back. When the solution is a large offset plus a small signal, as a temperature of 288 K with 0.01 K
perturbations is, what does that cost, and does solving for the correction instead (mixed-precision
iterative refinement) win the float64 answer back?

## How it works

**Problem** (`mpwarp/diffusion.py`). Backward Euler for the diffusion of a perturbation T' on a
background of 288 K, on a doubly periodic 256 x 256 grid of side 2 pi: (I + r L) T_new = T_old, with
L the five-point Laplacian and r = dt / dx^2. L maps a constant to zero, so the background passes
through unchanged and only T' evolves. This is case 2 of
[mixed-precision-stencils](https://github.com/zuhalsicim/mixed-precision-stencils) with an implicit
step, because an implicit step is where a model calls a Krylov solver. 50 random perturbations of
0.01 K RMS, with every Fourier mode present (amplitudes falling off as 1/|k|^2).

**Reference.** Every Fourier mode of T' is an eigenvector of the matrix, so the exact answer of the
discrete scheme after n steps is one FFT in float64. Every error below is measured against it.

**Variants** (`mpwarp/solvers.py`), all CG on the same float64 matrix:

| variant | what it does |
|---|---|
| `float64` | `KrylovSolve(A)`, float64 throughout, default tolerance 1e-12 |
| `float32` | `KrylovSolve(A, working_dtype=wp.float32)`, the merged code as a user calls it, default tolerance 1e-6 |
| `float32-fresh` | the same with `residual="fresh"`: the residual is recomputed in float64 after the solve |
| `float32-tol-1e-12` | the same with the float64 tolerance, to separate tolerance from rounding |
| `correction-1`, `correction-2` | r = b - A x in float64, A d = r with the float32 KrylovSolve from zero, x += d in float64; one or two times |
| `float32` without 288 K | the control: the same float32 solve on T' alone |

**Experiments** (`mpwarp/run.py`):

1. *One solve from the exact answer.* The initial guess is the exact answer of the step. A solver
   should return it unchanged.
2. *Time stepping.* The run length of the stencil study cut into 10, 100 or 1000 steps (r = 160, 16,
   1.6), each solve warm-started from the step before, as a time loop runs them. The 50 cases go to
   KrylovSolve as one batch of right-hand sides; three cases are also run one at a time, to measure
   what the batch changes.
3. *Timing.* One case, one right-hand side, on the 256 and the 1024 grid, the variants interleaved.
   Before each run the runner waits up to 60 s for the GPU to reach 80 C and solves untimed for half
   a second; nvidia-smi logs the GPU once a second.

**Verdict.** A variant restores the float64 answer when the upper end of the 95 % bootstrap interval
of its median rounding error is below 1 % of the scheme's own discretisation error, the rule of the
stencil study. Every decision and the alternatives rejected: [DECISIONS.md](DECISIONS.md).

## Results

Written by `python -m mpwarp.tables results/rtx3050-laptop --readme README.md` from the result files.
A laptop GPU result: an RTX 3050 Laptop GPU (4 GB, sm_86) whose float64 rate is a small fraction of
its float32 rate, which shares its cooling with the CPU and throttled during the runs.

<!-- results:begin -->
Measured on NVIDIA GeForce RTX 3050 Laptop GPU (sm_86), driver 621.40, Warp 1.21.0.dev20261129 (commit bc3a773, CUDA 13.4), Python 3.12.16, NumPy 2.5.5, Windows-11-10.0.26200-SP0. Result files: `warm_start.json` at commit d5b1d07, `time_stepping.json` at commit d5b1d07, `timing.json` at commit 8a5827f.

### One solve from the exact answer

50 cases, 256 x 256 grid, r = 16 (100 steps up to t_end). Median RMS increment of the step: 0.000776 K.

| variant | error, share of the step's increment | error | iterations | reported as converged |
|---|---:|---:|---:|---:|
| `float64` KrylovSolve, float64 matrix | 0 | 0 K | 0 | - |
| `float32` KrylovSolve, `working_dtype=float32` | 0.0135 | 1.05e-05 K | 2 | - |
| `float32-fresh` same, `residual="fresh"` | 0.0135 | 1.05e-05 K | 2 | 0 of 50 |
| `correction-1` float32 correction, 1 refinement | 8.24e-11 | 6.37e-14 K | 73 | - |
| `correction-2` float32 correction, 2 refinements | 8.16e-11 | 6.34e-14 K | 147 | - |

### Time stepping, 50 cases, 256 x 256 grid, each step warm-started from the one before

The 50 cases are solved as one batch of right-hand sides. Iterations are those of the batch, which runs until its slowest case has converged (Warp stops updating a converged case), summed over the refinements of the correction form; the same holds for the solve from the exact answer above.

**10 steps, r = 160.** At the first step a median 0.5 % of the grid points have an increment below half the float32 spacing at T (1.53e-05 K); median increment 0.00163 K. Discretisation error of the scheme against the heat equation: 0.0541 [0.0525, 0.0611] of the perturbation.

| variant | error, share of the perturbation | perturbation left, ratio to exact | values left unchanged | iterations per step | steps without an iteration | rounding / discretisation error | restores float64 | against `float32` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `float64` KrylovSolve, float64 matrix | 1.56e-08 [1.5e-08, 1.6e-08] | 1 | 0 % | 226 | 0 | 2.64e-07 | **yes** | smaller in 50, larger in 0 of 50, p = 1.78e-15 |
| `float32` KrylovSolve, `working_dtype=float32` | 0.376 [0.358, 0.452] | 1.35 | 2.84 % | 63.4 | 0 | 6.77 | no | baseline |
| `float32-tol-1e-12` same, `tol=1e-12` | 0.376 [0.358, 0.452] | 1.35 | 2.84 % | 307 | 0 | 6.77 | no | smaller in 0, larger in 1 of 50, p = 1 |
| `correction-1` float32 correction, 1 refinement | 3.59e-07 [2.96e-07, 4.71e-07] | 1 | 0 % | 210 | 0 | 6.54e-06 | **yes** | smaller in 50, larger in 0 of 50, p = 1.78e-15 |
| `correction-2` float32 correction, 2 refinements | 7.81e-11 [7.22e-11, 8.46e-11] | 1 | 0 % | 394 | 0 | 1.35e-09 | **yes** | smaller in 50, larger in 0 of 50, p = 1.78e-15 |
| `float32` on T' alone, no 288 K | 1.29e-06 [1.26e-06, 1.36e-06] | 1 | 0 % | 196 | 0 | 2.34e-05 | **yes** | smaller in 50, larger in 0 of 50, p = 1.78e-15 |

**100 steps, r = 16.** At the first step a median 1.55 % of the grid points have an increment below half the float32 spacing at T (1.53e-05 K); median increment 0.000526 K. Discretisation error of the scheme against the heat equation: 0.00585 [0.00565, 0.00659] of the perturbation.

| variant | error, share of the perturbation | perturbation left, ratio to exact | values left unchanged | iterations per step | steps without an iteration | rounding / discretisation error | restores float64 | against `float32` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `float64` KrylovSolve, float64 matrix | 2.91e-07 [2.7e-07, 3.2e-07] | 1 | 0 % | 33.3 | 0 | 4.54e-05 | **yes** | smaller in 50, larger in 0 of 50, p = 1.78e-15 |
| `float32` KrylovSolve, `working_dtype=float32` | 1.69 [1.62, 1.75] | 2.61 | 79 % | 3.77 | 0 | 278 | no | baseline |
| `float32-tol-1e-12` same, `tol=1e-12` | 1.02 [0.986, 1.04] | 1.96 | 49.4 % | 84.5 | 0 | 161 | no | smaller in 50, larger in 0 of 50, p = 1.78e-15 |
| `correction-1` float32 correction, 1 refinement | 1.51e-07 [1.36e-07, 1.69e-07] | 1 | 0 % | 39 | 0 | 2.31e-05 | **yes** | smaller in 50, larger in 0 of 50, p = 1.78e-15 |
| `correction-2` float32 correction, 2 refinements | 3.63e-11 [3.26e-11, 3.86e-11] | 1 | 0 % | 101 | 0 | 5.75e-09 | **yes** | smaller in 50, larger in 0 of 50, p = 1.78e-15 |
| `float32` on T' alone, no 288 K | 8.78e-06 [8.45e-06, 9.06e-06] | 1 | 7.63e-05 % | 29.9 | 0 | 0.00148 | **yes** | smaller in 50, larger in 0 of 50, p = 1.78e-15 |

**1000 steps, r = 1.6.** At the first step a median 5.14 % of the grid points have an increment below half the float32 spacing at T (1.53e-05 K); median increment 0.000159 K. Discretisation error of the scheme against the heat equation: 0.000635 [0.000614, 0.000711] of the perturbation.

| variant | error, share of the perturbation | perturbation left, ratio to exact | values left unchanged | iterations per step | steps without an iteration | rounding / discretisation error | restores float64 | against `float32` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `float64` KrylovSolve, float64 matrix | 1.87e-06 [1.73e-06, 2.05e-06] | 1 | 0 % | 6.54 | 0 | 0.00282 | **yes** | smaller in 50, larger in 0 of 50, p = 1.78e-15 |
| `float32` KrylovSolve, `working_dtype=float32` | 2.48 [2.33, 2.7] | 3.27 | 99.8 % | 0.009 | 995 | 3.73e+03 | no | baseline |
| `float32-tol-1e-12` same, `tol=1e-12` | 1.75 [1.64, 1.82] | 2.62 | 92.8 % | 23.1 | 0 | 2.61e+03 | no | smaller in 50, larger in 0 of 50, p = 1.78e-15 |
| `correction-1` float32 correction, 1 refinement | 1.55e-07 [1.41e-07, 1.63e-07] | 1 | 0 % | 7.92 | 0 | 0.000223 | **yes** | smaller in 50, larger in 0 of 50, p = 1.78e-15 |
| `correction-2` float32 correction, 2 refinements | 2.38e-09 [2.28e-09, 2.48e-09] | 1 | 0 % | 30.1 | 0 | 3.62e-06 | **yes** | smaller in 50, larger in 0 of 50, p = 1.78e-15 |
| `float32` on T' alone, no 288 K | 0.000162 [0.000149, 0.000177] | 1 | 0.000742 % | 5.56 | 0 | 0.244 | no | smaller in 50, larger in 0 of 50, p = 1.78e-15 |

The same 3 cases (100 steps) solved one at a time instead of in one batch (error as a share of the perturbation):

| variant | in the batch | one at a time |
|---|---|---|
| `float64` KrylovSolve, float64 matrix | 3.26e-07, 2.73e-07, 2.43e-07 | 3.26e-07, 2.73e-07, 2.43e-07 |
| `float32` KrylovSolve, `working_dtype=float32` | 1.78, 1.61, 1.56 | 1.78, 1.61, 1.56 |
| `correction-2` float32 correction, 2 refinements | 4.18e-11, 3.17e-11, 3.01e-11 | 4.18e-11, 3.17e-11, 3.01e-11 |

### Time per step on the laptop GPU

One case, 100 steps, 5 repeats per variant, the variants interleaved; before each run the runner waits up to 60 s for 80 C, then solves untimed for 0.5 s. Wall time per step, median (min to max over the repeats). Iterations per step are summed over the refinements of the correction form. SM clock: median of the once-a-second samples of nvidia-smi during that variant's timed runs.

| grid | r | variant | ms per step | iterations per step | error at the end, share of the perturbation | SM clock |
|---|---:|---|---:|---:|---:|---:|
| 256 x 256 grid | 16 | `float64` KrylovSolve, float64 matrix | 6.51 (5.61 to 6.63) | 31.6 | 3.17e-07 | 1758 MHz (4 samples) |
| 256 x 256 grid | 16 | `float32` KrylovSolve, `working_dtype=float32` | 2.46 (2.19 to 3.57) | 2.92 | 1.68 | 1057 MHz (3 samples) |
| 256 x 256 grid | 16 | `correction-1` float32 correction, 1 refinement | 5.12 (4.74 to 5.65) | 37.5 | 1.69e-07 | 1687 MHz (3 samples) |
| 256 x 256 grid | 16 | `correction-2` float32 correction, 2 refinements | 10.7 (10.2 to 13.7) | 98.7 | 4.19e-11 | 1740 MHz (6 samples) |
| 1024 x 1024 grid | 256 | `float64` KrylovSolve, float64 matrix | 709 (691 to 718) | 129 | 1.65e-07 | 307 MHz (350 samples) |
| 1024 x 1024 grid | 256 | `float32` KrylovSolve, `working_dtype=float32` | 208 (206 to 211) | 111 | 1.43 | 307 MHz (103 samples) |
| 1024 x 1024 grid | 256 | `correction-1` float32 correction, 1 refinement | 333 (327 to 338) | 170 | 1.94e-07 | 307 MHz (165 samples) |
| 1024 x 1024 grid | 256 | `correction-2` float32 correction, 2 refinements | 764 (758 to 777) | 380 | 1.5e-10 | 307 MHz (380 samples) |

During the timed runs the GPU was at 76.8 to 99.4 C and its SM clock between 307 and 1845 MHz; 1014 of the 1014 samples were in the P0 state, and thermal slowdown was active in 986. The wait for 80 C ran out before 0 of the 40 runs.
<!-- results:end -->

## Limits

- **One problem.** A symmetric positive definite, well-conditioned matrix with a constant diagonal
  (condition number at most 1 + 8r: 1281 in the accuracy runs, 2049 on the 1024 timing grid). The correction form converges because the float32 solve
  reduces the error by a fixed factor per refinement; for a matrix whose condition number nears
  1 / float32 epsilon (about 1e7) that factor approaches 1 and the form needs a better inner solver,
  as in GMRES-based refinement (Carson and Higham 2018). Not tested here.
- **No preconditioner.** The diagonal is constant, so Jacobi changes nothing; a preconditioner with a
  precision of its own is a second question.
- **The inner tolerance is relative to the residual.** The correction form reduces every residual to
  1e-6 of its norm, also when the warm start is already exact, which costs iterations the float64
  solve does not spend. Passing `outer_tol` stops further refinements once the float64 residual
  is already within that fraction of the right-hand side. A CPU test covers an exact warm start
  (`tests/test_solvers.py`); the published GPU runs leave it unset, and no new timing is reported.
- **Timing is from one laptop GPU** with a slow float64 unit and throttling clocks. It says nothing
  about a data-centre GPU, where float64 is fast and the gain of float32 is mainly in bytes moved.
  `opencl_radeon.py` times the same accuracy-case matvec in OpenCL (periodic five-point operator,
  r = 16, 0.01 K on 288 K, float32 CG, one float64 residual refinement) on an AMD Radeon RX 6950 XT
  (gfx1030, 40 OpenCL-reported `max_compute_units`, corresponding to RDNA 2 workgroup processors
  rather than the 80 hardware compute units). On the 256 x 256 grid the median was 14.62 ms per step
  over 100 steps and 5 repeats, and the 100-step field differed from the NumPy float64 FFT answer by
  1.82e-07 of the perturbation (`results/rx6950xt/timing.json`). That run is not NVIDIA Warp and not
  CUDA, and it does not replace the RTX 3050 Laptop GPU timings above.
- **Warp nightly.** `KrylovSolve` may change before its release; the pinned nightly is commit
  bc3a773 of 28 Nov 2026.

## Run it

Python 3.12, an NVIDIA GPU with a recent driver (R580 or newer for the Warp nightly), or the CPU.

```sh
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt --extra-index-url https://pypi.nvidia.com/   # Windows: .venv\Scripts\pip
.venv/bin/python repro.py                                                   # the short version, a few seconds
.venv/bin/python -m mpwarp.run --config configs/full.json --out results/<gpu>
.venv/bin/python -m mpwarp.tables results/<gpu> --readme README.md
.venv/bin/python -m pytest -q                                               # on the CPU
```

`repro.py` is a self-contained script of the core result for a bug tracker: one solve from the exact
answer and 100 time steps, for `float64`, `working_dtype=float32` and the correction form.

### Optional OpenCL Radeon timing

To re-run the separate OpenCL timing on an AMD Radeon RX 6950 XT (requires an AMD OpenCL runtime/ICD
installed on the system, independent of the Warp environment above):

```sh
.venv/bin/pip install -r requirements-opencl.txt                            # Windows: .venv\Scripts\pip
.venv/bin/python opencl_radeon.py                                           # writes results/rx6950xt/timing.json
```

## Files

- `mpwarp/diffusion.py`: the matrix, the random perturbations, the exact discrete answer
- `mpwarp/solvers.py`: the variants, including `CorrectionSolve`
- `mpwarp/run.py`: the experiments; `mpwarp/tables.py`: the README tables
- `mpwarp/stats.py`: bootstrap intervals and the sign test; `mpwarp/kernels.py`: one Warp kernel
- `configs/full.json`: the published run; `configs/smoke.json`: a CPU run in seconds
- `results/rtx3050-laptop/`: one JSON file and one nvidia-smi log (`*-gpu.csv`) per experiment, and
  `repro-output.txt`, the printed output of `repro.py`

## Formal verification (Lean 4)

The half-ULP `float32` stagnation deadzone on a `288 K` background and iterative defect-correction residual contraction are machine-checked constructively in [`Finitum/Precision.lean`](https://github.com/Scientia-finita/proofs/blob/main/Finitum/Precision.lean) (0 `sorry`, 0 `Classical.choice`).

Apache-2.0 licence, the same as NVIDIA Warp, so code from here can move into Warp without a licence change.

**Author:** [Zuhal Karadavut (Zuhal Sicim · @zuhalsicim)](https://zuhalsicimkaradavut.com)
