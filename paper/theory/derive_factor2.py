"""Continuous first-order Duhamel model and the SVD factor of two.

On a fine physical grid the narrow Gaussian field is combined with the
first-order correction, whose spectral multiplier is q_y q_z and whose physical
form is h_y h_z with h = (1/sigma^2 - y^2/sigma^4) g. The model singular-value
ratio is compared with the 1/16 moment formula and with the measured ratio from
a real Padé[2/2] solve.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common
from paper.solver_helpers import build_problem, gaussian_start


def measured_ratio(f_ghz):
    prob = build_problem(f_ghz)
    prob.initialize(gaussian_start(prob))
    prob.run(common.X_END_M)
    singular = np.linalg.svd(prob.field(), compute_uv=False)
    return float(singular[1] / singular[0])


def first_order_model(f_ghz):
    k0 = common.wavenumber(f_ghz)
    alpha = common.X_END_M / (4.0 * k0 ** 3)
    y = np.linspace(-8 * common.SIGMA_Y_M, 8 * common.SIGMA_Y_M, 4001)
    z = np.linspace(-8 * common.SIGMA_Z_M, 8 * common.SIGMA_Z_M, 4001)
    gy = np.exp(-y ** 2 / (2 * common.SIGMA_Y_M ** 2))
    gz = np.exp(-z ** 2 / (2 * common.SIGMA_Z_M ** 2))
    hy = (1 / common.SIGMA_Y_M ** 2
          - y ** 2 / common.SIGMA_Y_M ** 4) * gy
    hz = (1 / common.SIGMA_Z_M ** 2
          - z ** 2 / common.SIGMA_Z_M ** 4) * gz
    field = np.outer(gy, gz) + alpha * np.outer(hy, hz)
    singular = np.linalg.svd(field, compute_uv=False)
    return float(singular[1] / singular[0]), k0


def main():
    for f_ghz in common.FREQS_3:
        model_ratio, k0 = first_order_model(f_ghz)
        moment = common.X_END_M / (
            16.0 * common.SIGMA_Y_M ** 2 * common.SIGMA_Z_M ** 2 * k0 ** 3)
        measured = measured_ratio(f_ghz)
        print("f=%g GHz  k0=%.3f" % (f_ghz, k0))
        print("  first-order model s2/s1  = %.4e" % model_ratio)
        print("  moment prediction (1/16) = %.4e" % moment)
        print("  model / moment           = %.3f" % (model_ratio / moment))
        print("  measured (full Pade)     = %.4e" % measured)
        print("  measured / model         = %.3f" % (measured / model_ratio))


if __name__ == "__main__":
    main()
