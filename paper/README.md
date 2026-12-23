# Manuscript analysis

Reproducible scripts for the manuscript *Separable Cross-Section Structure for
Compact Multi-Frequency Three-Dimensional Parabolic-Equation Fields*. Every
reported figure and the numerical checks behind every claim are generated here
from real solver output; no result is synthesized or fitted to a target.

## Setup

The scripts depend only on the packages in `requirements.txt` at the repository
root. Run every command from the repository root with the project interpreter.

The working fields under `data/` are regenerated artifacts and are not tracked
by git. Build them once with

```
python reproduce.py
```

or build the two inputs used here directly:

```
python scripts/qtt_dataset.py     # data/qtt/fields_3d.npz
python scripts/run_scenarios.py   # data/scenarios/*.npz
```

The shipped result snapshots in `data/results/paper/` are tracked and let the
figure and verification scripts run without rebuilding the expensive grids.

## Figures

Run from the repository root; outputs are written to `figures/paper/`.

| Script | Output | Manuscript content |
|---|---|---|
| `fig_scripts/make_figures.py` | `fig1` ... `fig7` | singular spectra, field comparison, Pareto front, rank convergence, interpolation, break-even, grid convergence |
| `fig_scripts/make_prediction.py` | `fig8` | analytic moment, leading-order prediction and measured coupling |
| `fig_scripts/make_boxplot.py` | `fig9` | Tukey distribution of the held-out path-loss error |

## Verification

Each script independently recomputes one reported quantity and calls the
underlying solver rather than the production storage code.

| Script | What it checks |
|---|---|
| `verification/verify_operators.py` | narrow-angle factorizes; wide-angle operators carry the coupling |
| `verification/verify_factor2.py` | the SVD factor of two across the parameter sweeps |
| `verification/verify_spectral_moment.py` | analytic and discrete FFT moments against the measured ratio |
| `verification/verify_gronwall.py` | the Gronwall bound, with the measured constants |
| `verification/verify_rank2.py` | measured rank-1 and rank-2 relative errors |
| `verification/verify_floor_count.py` | valid-mask and above-floor pixel counts |
| `verification/verify_rank_growth.py` | correction rank and direct-SVD versus hybrid accuracy |
| `verification/verify_loocv.py` | leave-one-out interpolation calibration |
| `verification/verify_terrain_rank.py` | spatial rank over the y-invariant terrain |
| `verification/verify_gridconv_denom.py` | common-point convergence denominator |
| `verification/verify_scenario_calibers.py` | separable and phase-aware held-out calibers |

## Theory and tests

* `theory/` holds the symbolic derivations. The three `sympy_*.py` scripts use
  SymPy to derive the orthogonal coupling profile, the singular-value ratio and
  its Schur complement; `theory_coupling.py` expands the diffraction operators;
  `theory_scaling.py` confirms the scaling laws; `ycoupling_full.py` runs the
  finite cross-range experiment.
* `tests/test_gates.py` is the end-to-end test of the routing gates and archive;
  `tests/measure_build_time.py` regenerates the offline build timing.
