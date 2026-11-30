# warp-mixed-precision

<!-- answer:begin -->
ANSWER PENDING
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
  solve does not spend. A version inside KrylovSolve could stop the inner solve at the outer
  tolerance; that is not measured.
- **Timing is from one laptop GPU** with a slow float64 unit and throttling clocks. It says nothing
  about a data-centre GPU, where float64 is fast and the gain of float32 is mainly in bytes moved.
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

## Files

- `mpwarp/diffusion.py`: the matrix, the random perturbations, the exact discrete answer
- `mpwarp/solvers.py`: the variants, including `CorrectionSolve`
- `mpwarp/run.py`: the experiments; `mpwarp/tables.py`: the README tables
- `mpwarp/stats.py`: bootstrap intervals and the sign test; `mpwarp/kernels.py`: one Warp kernel
- `configs/full.json`: the published run; `configs/smoke.json`: a CPU run in seconds
- `results/rtx3050-laptop/`: one JSON file and one nvidia-smi log (`*-gpu.csv`) per experiment, and
  `repro-output.txt`, the printed output of `repro.py`

MIT licence.
