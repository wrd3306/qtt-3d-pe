"""Measured offline build time for the separable archive.

The full deterministic pipeline is run under the manuscript configuration and
each stage is timed: the sixteen PE solves, the separable factor fit with phase
unwrapping, and the leave-one-out interpolation gate. The cheap stages are
repeated and medians are reported. The result is written to build_time.json.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common
from paper.solver_helpers import build_problem, gaussian_start
from qtt.separable import SeparableModel
from coverage.gates import InterpolationGate

FREQUENCIES = np.geomspace(0.5, 3.0, 16)


def solve_one(f):
    prob = build_problem(f)
    prob.initialize(gaussian_start(prob))
    prob.run(common.X_END_M)
    return prob.field().copy()


# Stage 1: the sixteen solves, timed individually.
import time
t0 = time.perf_counter()
fields, solve_times = [], []
for f in FREQUENCIES:
    ts = time.perf_counter()
    fields.append(solve_one(f))
    solve_times.append(time.perf_counter() - ts)
t_solves = time.perf_counter() - t0
fields = np.array(fields)

# Stage 2: separable fit, repeated for a stable median.
fit_times = []
for _ in range(5):
    ts = time.perf_counter()
    model = SeparableModel().fit(fields, FREQUENCIES)
    fit_times.append(time.perf_counter() - ts)
t_fit = float(np.median(fit_times))

# Stage 3: interpolation gate, repeated.
full_mask = np.ones((common.NY, common.NZ), bool)
gate_times = []
for _ in range(3):
    ts = time.perf_counter()
    gate = InterpolationGate().check(fields, FREQUENCIES, full_mask)
    gate_times.append(time.perf_counter() - ts)
t_gate = float(np.median(gate_times))

# Query cost over the in-band held-out frequencies.
query_times = []
for f in (0.75, 1.25, 1.75, 2.25, 2.75):
    ts = time.perf_counter()
    model.predict(f)
    query_times.append(time.perf_counter() - ts)
t_query = float(np.median(query_times))

t_total = t_solves + t_fit + t_gate
result = dict(
    n_freq=16,
    solves_total_s=t_solves,
    solve_single_median_s=float(np.median(solve_times)),
    separable_fit_s=t_fit,
    interpolation_gate_s=t_gate,
    offline_build_total_s=t_total,
    query_median_s=t_query,
    gate_measured_db=gate.measured,
    note=("total measured end-to-end; fit and gate medians over repeats, "
          "solves measured once over the 16 frequencies"))
common.ensure_dirs()
with open(os.path.join(common.RESULTS, "build_time.json"), "w") as handle:
    json.dump(result, handle, indent=2)

print("16 solves (measured)   = %.3f s  (single median %.4f s)"
      % (t_solves, np.median(solve_times)))
print("separable fit (median) = %.4f s" % t_fit)
print("LOOCV gate (median)    = %.4f s  (measured %.3f dB)"
      % (t_gate, gate.measured))
print("OFFLINE BUILD TOTAL    = %.3f s" % t_total)
print("in-band query (median) = %.6f s" % t_query)
