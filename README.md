# Separable Cross-Section Structure for Compact Multi-Frequency Three-Dimensional Parabolic-Equation Fields — Reproducibility Code

This repository reproduces the analysis in the manuscript of the same name. A
deterministic three-dimensional split-step Fourier (SSFT) parabolic-equation
(PE) solver produces the reference terminal cross-section fields. The study
establishes that these fields carry a rank-one separable structure over flat
ground and horizontally stratified refractivity, including surface and
elevated ducts, and it quantifies the wide-angle coupling residual that bounds
the representation. A compact separable archive answers a query in fraction of
a millisecond, and executable routing gates hand every out-of-scope query back
to the solver. No result is hard-coded, and no fitted surrogate stands in for a
computed field.

> **Repository.** The public source is hosted on GitHub at
> [https://github.com/wrd3306/qtt-3d-pe](https://github.com/wrd3306/qtt-3d-pe).
> The manuscript version is the tag
> [v2.2.0](https://github.com/wrd3306/qtt-3d-pe/tree/v2.2.0), archived on
> Zenodo under the version DOI
> [10.5281/zenodo.25549880](https://zenodo.org/records/25549880). The concept
> DOI [10.5281/zenodo.24140021](https://doi.org/10.5281/zenodo.24140021)
> always resolves to the latest release.

## 1. Repository layout

| Path | Contents |
|---|---|
| `solver/` | 3-D SSFT PE library: medium, strict Padé and square-root operators, propagator, terrain, antenna, field I/O |
| `qtt/` | Complex TT-SVD, the `QTTModel` interface, field error metrics, phase-aware interpolation |
| `coverage/` | Routing gates, the separable archive, calibration, and solver fallback |
| `baselines/` | Direct interpolation, POD/ROM, truncated SVD, and the Kuttler–Dockery narrow-angle PE |
| `scenarios/` | Refractivity profiles and the six-scenario head-to-head builder |
| `scripts/` | Benchmark, dataset, decomposition, baseline, scenario, and coverage drivers |
| `paper/` | Figure, verification, theory and test scripts that reproduce every manuscript figure and table |
| `data/results/paper/` | Recorded scalar and field snapshots behind the manuscript numbers |

## 2. Environment

Verified on Windows with Python 3.10.11. Pinned dependencies:

```
numpy==2.2.6
scipy==1.15.3
sympy==1.13.1
matplotlib==3.10.9
Pillow==12.2.0
```

Install with:

```
python -m pip install -r requirements.txt
```

## 3. Reproducing the manuscript

The `paper/` package is self-contained. Run any script from the repository root
with the project interpreter:

```
python paper/fig_scripts/make_figures.py
python paper/fig_scripts/make_prediction.py
python paper/fig_scripts/make_boxplot.py
python paper/tests/test_gates.py
```

The verification scripts under `paper/verification/` recompute the operator
contrast, the grid-convergence denominators, the Gronwall ceiling, the
spectral-moment identity and the scenario calibers; the scripts under
`paper/theory/` derive the leading-order coefficient symbolically and check the
step, range and frequency scaling. Figure outputs are written to
`figures/paper/`, and the recorded snapshots under `data/results/paper/` give a
reference for cross-checking. The mapping of every script to its output is
listed in `paper/README.md`.

The lower-level dataset and benchmark drivers still run end-to-end through
`python reproduce.py`, which regenerates the working fields, TT ranks, storage
counts and error metrics from scratch and writes a transcript to
`data/reproduce_run.log`.

## 4. Key results

All figures are reproducible from this code on the 0.5–3 GHz, 64 × 128 grid at
a 4000 m range.

**Separable structure.** The rank-one archive holds 3,072 complex scalars
(49,152 bytes) against 131,072 dense values (2,097,152 bytes), a 42.7-fold
storage reduction, with a pooled path-loss RMS of 0.0025 dB (95th percentile
0.0053 dB, maximum 0.0249 dB). Two ranks lower the relative error below
10⁻⁸. The narrow-angle operator keeps the tensor product exactly, with a
singular ratio of 1.82×10⁻¹²; the wide-angle Padé operator adds a quantified
leading-order residual of 2.47×10⁻⁶ at 1.3 GHz. The residual is independent of
the range step, linear in range, and scales as the inverse cube of frequency.

**A priori prediction.** For the Gaussian aperture the leading residual is
predictable from the angular-spectrum moments with no PE solve and no fitted
constant:

\[
\frac{\sigma_2}{\sigma_1} \approx \frac{X}{8\,\sigma_y^2\sigma_z^2 k_0^3}.
\]

The prediction closes to within a few percent of the measured coupling across
the band.

**Held-out accuracy and routing.** On the stratified scenario test set the
separable archive reaches a 0.567 dB mean path-loss error (95th percentile
1.44 dB), ahead of the 0.664 dB phase-aware dense baseline; terrain and
out-of-range-frequency queries are rejected by the interpolation, spatial and
range gates and routed to the solver rather than extrapolated.

**Cost.** The offline build takes 15.495 s and one query 0.031 ms against
803 ms for a single solver run. The cumulative cost breaks even at 19.3
queries, i.e. the twentieth query.

## 5. License

This release is provided under the MIT License (see `LICENSE`).

## 6. Citing

Cite the associated manuscript, R. Wang, M. Wang, Y. Ma, and R. Zhang,
"Separable Cross-Section Structure for Compact Multi-Frequency Three-Dimensional
Parabolic-Equation Fields," and the archived software under the version DOI
[10.5281/zenodo.25549880](https://zenodo.org/records/25549880) or the concept
DOI [10.5281/zenodo.24140021](https://doi.org/10.5281/zenodo.24140021).
