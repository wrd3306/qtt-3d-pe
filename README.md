# A Compact, Trust-Certified Database for Multi-Frequency Three-Dimensional Parabolic-Equation Coverage — Reproducibility Code

This repository builds a compact database of multi-frequency three-dimensional
(3-D) parabolic-equation (PE) coverage fields and the query-time machinery that
keeps every answer inside a certified error bound. A deterministic 3-D
split-step Fourier (SSFT) PE solver produces the reference fields; a quantics
tensor-train (TT-SVD) decomposition stores the complex terminal-slice fields;
and a trust layer classifies each query from physical features known at query
time and either returns a compressed answer with a certified bound or routes
the query to the solver. No result is hard-coded, and no fitted or interpolated
surrogate stands in for a computed field.

> **Repository.** The public source is hosted on GitHub at
> [https://github.com/wrd3306/qtt-3d-pe](https://github.com/wrd3306/qtt-3d-pe)
> and archived on Zenodo. The concept DOI
> [10.5281/zenodo.24140021](https://doi.org/10.5281/zenodo.24140021) always
> resolves to the latest archived release; individual version DOIs are listed
> on the Zenodo record.

## 1. Repository layout

| Path | Contents |
|---|---|
| `solver/` | 3-D SSFT PE library: medium, operators, propagator, terrain, antenna, field I/O |
| `qtt/` | Binary quantization and complex TT-SVD, `QTTModel` interface, field error metrics, phase-aware interpolation |
| `coverage/` | Trust-tier classification, compressed coverage database, calibration, and solver fallback |
| `baselines/` | Direct interpolation, POD/ROM, truncated SVD, and Kuttler–Dockery narrow-angle PE |
| `scenarios/` | Refractivity profiles and the six-scenario head-to-head builder |
| `scripts/` | Benchmark, dataset, decomposition, baseline, scenario, and coverage drivers; smoke test |
| `data/results/` | Recorded scalar result snapshot (`.json`) used in the manuscript; large field archives are regenerated, not shipped |
| `figures/` | Generated vector PDFs and 600 dpi PNGs (created on demand; not shipped) |

## 2. Environment

Verified on a single workstation: Intel Core i5-14600KF (14 cores, 20 logical
processors), 64 GB RAM, 64-bit Windows 10 Enterprise LTSC (build 19044),
Python 3.10.11. Pinned dependencies:

```
numpy==2.2.6
scipy==1.15.3
sympy==1.13.1
matplotlib==3.10.9
Pillow==12.2.0
```

Install:

```
python -m pip install -r requirements.txt
```

`sympy` is used by the operator verification path; `Pillow` is only needed
when inspecting figure DPI.

## 3. Quick self-check (no dataset required)

The smoke test exercises the Padé wide-angle operators and a tiny free-space
propagation run without generating any dataset:

```
python scripts/smoke_test.py
```

It prints the operator relative errors and the beam-center index and ends with
`SMOKE OK`.

## 4. One-click reproduction

From the repository root:

```
python reproduce.py
```

This runs, in order, and aborts on the first failure:

1. solver benchmarks (`scripts/run_all_benchmarks.py`, bench1 … bench9);
2. QTT dataset generation (`scripts/qtt_dataset.py`);
3. QTT decomposition and accounting (`scripts/qtt_run.py`);
4. phase-aware versus complex-linear held-out comparison
   (`scripts/phase_aware_run.py`);
5. external baselines (`scripts/run_baselines.py`);
6. six-scenario head-to-head (`scripts/run_scenarios.py`);
7. coverage guarantee check (`scripts/coverage_guarantees.py`);
8. coverage workload storage and timing (`scripts/coverage_workloads.py`);
9. terrain storage scan and leave-one-out prediction
   (`scripts/coverage_terrain.py`).

A transcript is written to `data/reproduce_run.log`. Individual stages can
also be run directly from `scripts/`.

### Regenerated data and figures

No `.npz` field archive is stored in this release. The drivers create their
own `data/<stage>/` and `figures/<stage>/` directories and recompute every
field, TT rank, storage count, and error metric from scratch. The recorded
scalar results shipped under `data/results/` are a reference snapshot for
cross-checking the manuscript numbers; a fresh run overwrites the working
`data/` directory, not this snapshot.

All fields, TT ranks, storage counts, and error metrics are deterministic and
reproduce bit-for-bit. Only wall-clock timings vary with hardware and system
load; the reported timings are therefore approximate cost estimates, while the
ranks, storage counts, compression ratios, and errors are machine-invariant.

## 5. Key results (reproducible from this code)

### Solver validation

- Free-space spreading: rel. $L_2 = 7.75\times10^{-4}$, far-field exponent
  $-0.489$ (theory $-0.5$).
- PEC mirror (H / V): $2.84\times10^{-3}$ / $2.96\times10^{-3}$.
- Knife edge: max. landmark error $0.197$ dB.
- Grid convergence: log-log slopes $1.54$ ($dx$), $2.88$ ($dz$), $8.70$ ($dy$).
- Sponge reflection: $-21.2$ dB design, best measured $-91.4$ dB.
- Wide angle (fine grid, $\Delta z=\lambda$): Padé[2/2] phase error
  $0.392^\circ$ and amplitude $-1.7\times10^{-5}$ at $30^\circ$.
- True 3-D free-space Gaussian: rel. $L_2 = 6.44\times10^{-6}$ against the
  closed-form product of two one-dimensional beam kernels.
- Terrain: flat-ground regression $4.38\times10^{-5}$, effective-refractivity
  factor probe $4.97\times10^{-16}$, Ehrenfest centroid agreement
  $6.70\times10^{-11}$.
- Airy surface duct: rel. $L_2 = 2.86\times10^{-2}$, amplitude
  $2.09\times10^{-2}$, phase residual $0.022$ rad.

### Compressed storage of the 16-frequency (16, 64, 128) complex field

At the operating truncation $\varepsilon=10^{-3}$:

- peak rank 49;
- 14,762 complex scalars against 131,072 dense complex values;
- storage ratio **8.88**;
- in-grid rel. $L_2 = 5.62\times10^{-4}$, path-loss RMS $0.128$ dB
  (95th percentile $0.243$ dB, maximum $1.81$ dB).

The sweep spans storage ratio $0.43$ at $\varepsilon=0$ (full rank, TT rank
overhead) to $26.43$ at $\varepsilon=3\times10^{-2}$.

The four-dimensional extension adding source height
$(16,4,64,128)=524{,}288$ reaches peak rank 99, 71,900 scalars, ratio
**7.29**, rel. $L_2 = 6.19\times10^{-4}$, and $0.135$ dB RMS at the same
$\varepsilon$.

### Cost break-even

The 16 training PE solves take $14.77$ s and the TT-SVD decomposition $0.11$ s
($14.87$ s offline). One online compressed answer takes $0.00292$ s; one
direct PE solve takes $0.739$ s. Equating cumulative costs gives the break-even
at $Q\approx20.2$ queries. In storage, the 14,762 core scalars equal $1.80$
single-frequency field slices. Wall-clock values change with hardware; the
ranks, storage counts, and error bounds do not.

### Query-level trust certification and guarantees

The trust layer assigns one of three tiers from query-time physical features:
in-grid, off-grid path-loss, and off-grid coherent. Calibration on the held-out
frequencies certifies an in-grid path-loss bound of $0.210$ dB and an
off-grid path-loss bound of $0.582$ dB; off-grid coherent queries are routed
to the solver rather than extrapolated. The guarantee check reports
**zero violations**: every certified answer stays within its advertised bound,
and every routed answer is the exact solver field (complex rel. error $0$).

### Workload storage and timing

Across three query profiles at 40 and 80 queries, the fixed database occupies
$2{,}333{,}344$ bytes ($2.33$ MB) against $33.5$–$44.0$ MB for dense storage,
a saving of $14.38$–$18.87\times$. The solver-fallback fraction ranges from
$0\%$ to $37.5\%$ with the profile; mean path-loss error stays between
$0.157$ and $0.216$ dB, with a single-query maximum of $0.582$ dB.

### Terrain storage and parameter-free prediction

For Gaussian hill heights $H=(0,15,30,45,60,75,90)$ m, storage is
$(14762,24766,25600,25512,26048,26132,26226)$ and the peak rank rises from 49
to 64 and then saturates. A parameter-free leave-one-out interpolation
predicts storage with mean error $12.9\%$ ($4.5\%$ over interior points,
$67.8\%$ at the flat endpoint where a one-sided neighbour cannot reproduce the
flat-to-rough step) and recovers the three-band deployment decision in $5$ of
$7$ cases.

### External baselines and scenarios

Four reference methods (direct interpolation, POD/ROM, truncated SVD,
Kuttler–Dockery narrow-angle PE) run on the same fields under a uniform
`fit/predict/storage` interface, and the comparison repeats over six
propagation scenarios (free space, evaporation duct, Gaussian hill, two
ridges, surface duct, elevated duct).

## 6. Module overview

- `solver/constants.py` — speed of light, Earth radius.
- `solver/medium.py` — M-profile to refractive index; standard atmosphere, layered duct.
- `solver/operators.py` — strict Padé[2/2], Padé[2/1], exact $\sqrt{1-q}$ spectral operators.
- `solver/propagator.py` — `PE3D` class (Strang-split SSFT, image-method ground, sponge layers).
- `solver/terrain.py` — terrain-following mapping and effective-refractivity correction.
- `solver/antenna.py` — physical Gaussian aperture (vertical beamwidth conversion).
- `solver/fieldio.py` — complex-field `.npz` and result `.json` I/O.
- `qtt/tt.py` — quantization, dequantization, complex TT-SVD, reconstruction, storage accounting.
- `qtt/model.py` — uniform `QTTModel` interface over the TT cores.
- `qtt/metrics.py` — validity mask, field error metrics, direct PE reference field.
- `qtt/phase_interp.py` — phase-aware held-out interpolation.
- `coverage/trust.py` — query-time trust tiers and certified bounds.
- `coverage/database.py` — compressed coverage database, calibration, routing, and solver fallback.
- `baselines/` — direct field interpolation, POD-ROM, truncated SVD, Kuttler–Dockery PE.
- `scenarios/` — refractivity profiles and the six-scenario builder.

## 7. License

This release is provided under the MIT License (see `LICENSE`).

## 8. Citing

If you use this code, cite the associated manuscript:

> R. Wang, M. Wang, Y. Ma, and R. Zhang, "A Compact, Trust-Certified Database
> for Multi-Frequency Three-Dimensional Parabolic-Equation Coverage."

The full bibliographic entry, including journal and DOI, is added after
publication. For the archived software, use the concept DOI
[10.5281/zenodo.24140021](https://doi.org/10.5281/zenodo.24140021) or the
specific version DOI shown on the Zenodo record.
