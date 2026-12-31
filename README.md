# Correcting value principal component features for temporal-difference prediction

Code, parameters and results for the letter by Balakrishna Reddy D and Ajin George Joseph. The code was written with Claude Opus 5.6 (Anthropic), except `randomchains.py` and, in `sampled/`, `benchmark.py`, `pendulum.py` and `check_preconditioner.py`, which were written with ChatGPT (OpenAI).

## Running
Python 3.13 with the packages in `requirements.txt` (used: numpy 2.5.3, scipy 1.18.1, mpmath 1.3.0, matplotlib 3.11.2). Run every script from this folder. Scripts read from and write to `results/`. Each script for the letter takes under a minute on four cores. Set `OPENBLAS_NUM_THREADS=1`.

## What produces what
The numbering in this first table is that of an earlier version of the letter, "Correcting truncated singular subspaces for nonsymmetric Galerkin projection". The table for the current letter is further below.

| Item in the earlier letter | Script | Stored output |
|---|---|---|
| Figure 1 | `fignoise.py`, then `figures.py` | `fignoise.json` |
| Rates on random 6 x 6 problems | `rates.py` (Markov), `rates_general.py` (large skew part) | `rates.out`, `rates_general.out` |
| 400 convection-diffusion problems | `cd.py` | `cd.json`, `cd.out` |
| Table 1, left | `jitter.py main` | `jitter_main.json`, `jitter_main.out` |
| Iteration without a line search | `iterate.py` | `iterate.out` |
| Fine line search, X1 against Gauss-Newton | `finesearch.py` | `finesearch.out` |
| Mesh refinement | `gngrid.py` (needs `jitter.py refine`) | `gngrid.out`, `jitter_refine.out` |
| Several corrections on finer meshes | `meshsteps.py` | `meshsteps.out` |
| 180 Markov chain problems | `envs2.py` (chains in `problems.py`) | `envs2.json`, `envs2.out` |
| Table 1, right; repeated steps | `predict.py`, then `predstats.py` | `predict.json`, `predict.out` |
| Estimate tau, full-step acceptance, Proposition 1 | `estim.py` | `estim.out` |
| Proposition 5 | `lower.py` (ratio tends to 1) | `lower.out` |
| Gradient formula, step without N, rank of the derivatives of G_X | `formula_checks.py` | `formula_checks.out` |

In `jitter_main.out` the columns J0, right, GN, ones, one are X = 0, -M/Lambda, Gauss-Newton, X1 with a line search, and the full X1. `core.py` holds the loss, gradient, directions and Gauss-Newton solver.

## Reference value J*
- 60-digit runs: the limit of the iteration, 60 steps in Figure 1(a), 20 in Figure 1(b), 40 for the random 6 x 6 problems.
- `cd.py`: lowest value from L-BFGS started at U and at 4 random perturbations of U, and from our own steps.
- `jitter.py`: the same with 2 perturbed starts.
- Markov chains: lowest value from L-BFGS started at U in five scalings, and from our own steps.

These are local searches. At small s the reference may be a local minimum.

## Random 6 x 6 problems (k = 2)
- Markov: rows drawn from Dirichlet(0.3) plus 0.001 and normalized, discount 0.8, whitened by the stationary distribution. Seeds 0 to 5.
- General: A = 0.3 I + BB'/6 + (K - K') with Gaussian B and K. Seeds 0 to 5.
- V = O diag(sqrt(lambda)) R' with random orthogonal O (6 x 6) and orthonormal R (8 x 6), lambda = (s r, s, 1, 0.6, 0.3, 0.1), s in {1e2, 1e3, 1e4, 1e6}, r in {1, 1e3, 1e6}.
- Perturbations: Gaussian matrices normalized to spectral norm 1 (A) and Frobenius norm 1 (V), times the stated size. Figure 1(b) uses seed 0, s = 1e4, r = 1e3 and 20 directions.

### 400 convection-diffusion-reaction problems (cd.py)
Every combination of the lists below. Homogeneous Dirichlet conditions, central differences, V = A^{-1} F, k in {1, 2, 3, 4, 6}.
- 1D (240 problems): -eps u'' + w u' + w'u/2 + c u = f on (0,1), 100 interior points, eps in {.1, .03, .01}, c in {0, 1}, w = 1 or w = sin(2 pi x).
- 2D (160 problems): -eps (u_xx + u_yy) + b.grad u + (div b) u/2 + c u = f on the unit square, 12 x 12 interior points, eps in {.1, .05}, c in {0, 1}, b = (1, .5) or b = (sin(pi x) cos(pi y), -cos(pi x) sin(pi y)).
- The convection part is discretized in skew-symmetric form, so the symmetric part of A is the diffusion and reaction part.
- Right-hand sides, 40 each, seed 0. "bumps": Gaussians of width .1, centres uniform on the domain. "local": width .1, centres uniform on [.3,.4] in each coordinate. "wide": width .25, centres uniform. "sines": random combinations of products of sin(i pi x), i = 1..8, coefficients normal with standard deviation 1/i^2.

### 180 Markov chain problems (envs2.py, transition matrices in problems.py)
15 chains x gamma in {.9, .99} x k in {2, 4, 8} x 2 task types ("id": one indicator reward per state; "bumps": 30 Gaussian rewards of width .12 centred at random states, seed 0). Tabular, whitened by the stationary distribution. For s = 10, 100, 1000 the retained eigenvalues of VV' are multiplied by one common factor.
- cycle: 100 states, advance .9, else stay. cycle_reset: advance .95, reset to state 0 with probability .01.
- grid_wind, grid_bias, grid_drift: 10 x 10 grids, probabilities (right, left, down, up, stay) = (.6,.1,.15,.1,.05), (.35,.15,.3,.1,.1), (.7,.05,.15,.05,.05), reset to the corner .1, 0, .02.
- torus: 10 x 10 torus with position-dependent drift, base probabilities (.5,.1,.2,.1,.1).
- rooms.1, rooms.5: four rooms on an 11 x 11 grid, shortest-path policy with random-action probability .1 or .5, uniform reset .02.
- mcar.1, mcar.5: mountain car on a 12 x 12 grid, energy-pumping policy with random-action probability .1 or .5, uniform reset .01.
- pend, pend_hi: damped driven pendulum on a 12 x 12 grid, torque .6 or 1.5.
- river: RiverSwim-type chain with 100 states. queue: tandem queue, 10 x 10. web: random web graph, 100 states, seed 3, damping .85.

## When the bound l says little
Proposition 1 gives bounded iterates if l < s - 1. This fails in 93 of the 400 convection-diffusion problems, but in only 1 of the 189 with s >= 10. It fails in 109 of the 180 Markov problems at their original spectra and in none at s = 100.

## Temporal-difference letter: what produces what
| Item | Script | Stored output |
|---|---|---|
| Figure 1 | `fignoise.py`, then `figures.py` | `fignoise.json` |
| Figure 2 | `figures.py` | none |
| Table 1, true prediction error, one more feature | `ranks.py` | `ranks.json` |
| Share of the loss from the split pair | `pairstats.py` | `pairstats.out` |
| Screen of 1080 problems | `screen.py`, print with `show.py` | `screen.pkl` |
| 400 random eight-state chains | `randomchains.py` | `randomchains.out` |
| Table 2, large gaps | `envs2.py` | `envs2.json`, `envs2.out` |
| Table 3 | `predict.py`, then `predstats.py` | `predict.json`, `predict.out` |
| Timings at 5000 states | `cost2.py` | `cost2.json` |
| Finer grids | `gngrid.py` | `gngrid.out` |
| Convection-diffusion problems with s >= 10 | `cd.py`, then `cdstats.py` | `cd.json`, `cdstats.out` |
| Table 4, one trajectory of the renewal chain | `renewaldata.py` | `renewaldata.json`, `renewaldata.out` |
| Fitted loss against true error for dictionary features | `dictionary.py` | `dictionary.json`, `dictionary.out` |
| Reference losses from more starts, 400 three-state chains | `multistart.py`, then `multistats.py` | `multistart.json`, `multistats.out` |
| First-order loss for valid transition matrices, Theorem 5 with a line search | `markovcheck.py` | `markovcheck.out` |
| Spread behind Table 4, fixed scalings behind Table 2, screen without the GN condition | `spread.py` | `spread.out` |
| The 50 screened problems with s >= 10 at their original spectrum | `naturalgaps.py` | `naturalgaps.json`, `naturalgaps.out` |
| New tasks (Table A.2), readout from a second trajectory (Table A.7) | `transfer.py`, then `transferstats.py` | `transfer.json`, `transfer.out`, `transferstats.out` |
| Gauss-Newton stopped after a few conjugate gradient steps | `stopgn.py` (needs `cost2.json`) | `stopgn.json`, `stopgn.out` |
| Estimate tau by conditioning, improvable problems in Table 3, quartiles for the 21 distinct problems, small uniform cycles | `diagnose.py` | `diagnose.out` |
| Proposition B.1 of the supplement, Proposition 6(b) | `weightcheck.py` | `weightcheck.out` |
| Several corrections on finer grids | `meshsteps.py` | `meshsteps.out` |
| Sampled data, Table A.8 of the supplement | `sampled/extend.py`, then `sampled/table.py` | `sampled/results/` |
| Bound on the distance to Gauss-Newton | `sampled/check_preconditioner.py` | `sampled/results/check_preconditioner.out` |

### Sampled data (`sampled/`)
Run these scripts from the `sampled/` folder. `benchmark.py` holds the grids, the estimated model and the solvers. `pendulum.py` holds the pendulum and its features. `extend.py` runs both studies with all baselines on the same paths and seeds, in under a minute on four cores. All seeds are fixed in the code.
In the CSV files `pca`, `right`, `corr`, `gn1`, `gn`, `plus` (PCA with one more feature) and `full` (no reduction) are squared errors of the fitted prediction. Columns ending in `_est` are losses on the estimated model, which the step search uses. `s` is the eigenvalue ratio of the estimated values. The `test` mode of `benchmark.py` needs an earlier script that is not included.

## Further experiments on temporal-difference features
`screen.py` (1080 problems), `confirm.py`, `stress.py`, `ranks.py`, `pairstats.py`, `cost2.py` (timings, uses `cost.py`) study renewal chains and other Markov chains at moderate s. Print the stored results with `python summarize.py results/confirm.pkl` or `python show.py results/screen.pkl`. The `.pkl` files are Python pickles: open them only from a source you trust.

## License
MIT, see `LICENSE`.
