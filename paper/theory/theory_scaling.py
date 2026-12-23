"""Numerical verification of the wide-angle coupling scaling laws.

The first-order theory predicts coupling independent of the range step, linear
in the propagation distance in the weak regime, and proportional to 1/k0^3 at
fixed physical wavenumbers. The physical solver is run with the Padé[2/2]
operator to confirm each law.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common
from paper.solver_helpers import build_problem, gaussian_start


def run(f_ghz, dx, x_end):
    prob = build_problem(f_ghz, dx_m=dx)
    prob.initialize(gaussian_start(prob))
    prob.run(x_end)
    singular = np.linalg.svd(prob.field(), compute_uv=False)
    return float(singular[1] / singular[0])


print("=== dx sweep (f=1.3 GHz, X=4000 m): expect constant ===")
dx_values = [run(common.F_GHZ_REF, dx, common.X_END_M)
             for dx in (4.0, 2.0, 1.0, 0.5)]
for dx, value in zip((4.0, 2.0, 1.0, 0.5), dx_values):
    print("  dx=%4.1f m  s2/s1=%.6e" % (dx, value))
print("  spread/max = %.3f" % (
    (max(dx_values) - min(dx_values)) / max(dx_values)))

print("\n=== X sweep (f=1.3 GHz, dx=2 m): expect linear in X ===")
x_sweep = [500.0, 1000.0, 2000.0, 4000.0]
x_values = np.array([run(common.F_GHZ_REF, common.DX_M, x) for x in x_sweep])
for x, value in zip(x_sweep, x_values):
    print("  X=%5.0f m  s2/s1=%.6e  ratio/X=%.3e" % (x, value, value / x))
slope = np.polyfit(x_sweep, x_values, 1)
print("  linear fit s2/s1 = %.3e X + %.3e" % (slope[0], slope[1]))

print("\n=== frequency check: expect 1/k0^3 ===")
f_values = np.array([run(f, common.DX_M, common.X_END_M)
                     for f in common.FREQS_3])
scaled = f_values * np.array(common.FREQS_3) ** 3
for f, value in zip(common.FREQS_3, f_values):
    print("  f=%4.2f GHz  s2/s1=%.6e  v*f^3=%.3e" % (f, value, value * f ** 3))
print("  normalized (should be ~constant):", scaled / scaled.mean())
