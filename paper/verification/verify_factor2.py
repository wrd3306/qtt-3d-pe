"""Universality of the factor of two across the physical parameter sweeps.

For each combination of range, aperture width and frequency the terminal
singular-value ratio is measured from a real Padé[2/2] solve and compared with
the 1/16 spectral-moment prediction. The measured ratio is consistently twice
the moment formula, which is the SVD factor of two derived in the theory
scripts.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common
from paper.solver_helpers import build_problem, gaussian_start


def run(x_end, sigma_y, sigma_z, f_ghz):
    prob = build_problem(f_ghz)
    prob.initialize(gaussian_start(prob, sigma_y=sigma_y, sigma_z=sigma_z))
    prob.run(x_end)
    singular = np.linalg.svd(prob.field(), compute_uv=False)
    measured = singular[1] / singular[0]
    k0 = common.wavenumber(f_ghz)
    predicted = x_end / (16.0 * sigma_y ** 2 * sigma_z ** 2 * k0 ** 3)
    return measured, predicted, measured / predicted


def main():
    print("%6s %4s %4s %5s %11s %11s %6s"
          % ("X", "sy", "sz", "fGHz", "measured", "predicted", "ratio"))
    for x_end in (1000, 2000, 4000):
        for sigma_y in (15, 20, 30):
            measured, predicted, ratio = run(
                float(x_end), float(sigma_y), common.SIGMA_Z_M, common.F_GHZ_REF)
            print("%6d %4d %4d %5.1f %11.3e %11.3e %6.3f"
                  % (x_end, sigma_y, common.SIGMA_Z_M, common.F_GHZ_REF,
                     measured, predicted, ratio))
    for sigma_z in (3, 5, 8):
        measured, predicted, ratio = run(
            common.X_END_M, common.SIGMA_Y_M, float(sigma_z), common.F_GHZ_REF)
        print("%6d %4d %4d %5.1f %11.3e %11.3e %6.3f"
              % (common.X_END_M, common.SIGMA_Y_M, sigma_z, common.F_GHZ_REF,
                 measured, predicted, ratio))
    for f_ghz in (0.5, 1.3, 3.0):
        measured, predicted, ratio = run(
            common.X_END_M, common.SIGMA_Y_M, common.SIGMA_Z_M, f_ghz)
        print("%6d %4d %4d %5.1f %11.3e %11.3e %6.3f"
              % (common.X_END_M, common.SIGMA_Y_M, common.SIGMA_Z_M, f_ghz,
                 measured, predicted, ratio))


if __name__ == "__main__":
    main()
