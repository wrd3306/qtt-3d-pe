"""Quantitative prediction of the wide-angle coupling from aperture moments.

The angular-spectrum-weighted prediction replaces the loose worst-case bound.
Both the analytic Gaussian moment and a discrete FFT of the actual aperture are
evaluated, with no PE solve and no fitted constant entering the prediction, and
both are compared against the measured terminal ratio obtained by rerunning the
solver at the same three frequencies.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common
from paper.solver_helpers import build_problem, gaussian_start


def analytic_prediction(k0):
    # <ky^2> = 1/(2 sy^2), <kz^2> = 1/(2 sz^2) for Gaussian angular power.
    # <qy qz> = 1/(4 sy^2 sz^2 k0^4); coupling = k0 X/4 times that.
    return common.X_END_M / (
        16.0 * common.SIGMA_Y_M ** 2 * common.SIGMA_Z_M ** 2 * k0 ** 3)


def discrete_prediction(f_ghz):
    prob = build_problem(f_ghz)
    start = gaussian_start(prob)
    extended = prob._extend(start)
    angular = np.fft.fft2(extended)
    power = np.abs(angular) ** 2
    weight = power / power.sum()
    ky = prob.y
    kz = np.fft.fftfreq(prob.N_ext, d=prob.dz) * 2.0 * np.pi
    qy = (ky ** 2 / prob.k0 ** 2)[:, None]
    qz = (kz ** 2 / prob.k0 ** 2)[None, :]
    moment = float(np.sum(weight * qy * qz))
    return prob.k0 * common.X_END_M / 4.0 * moment


def measured_ratio(f_ghz):
    prob = build_problem(f_ghz)
    prob.initialize(gaussian_start(prob))
    prob.run(common.X_END_M)
    singular = np.linalg.svd(prob.field(), compute_uv=False)
    return float(singular[1] / singular[0])


def main():
    print("f(GHz)  analytic     discrete     measured     analytic/meas")
    for f_ghz in common.FREQS_3:
        k0 = common.wavenumber(f_ghz)
        pa = analytic_prediction(k0)
        pd = discrete_prediction(f_ghz)
        measured = measured_ratio(f_ghz)
        print("%5.1f  %.3e  %.3e  %.3e  %.2f"
              % (f_ghz, pa, pd, measured, pa / measured))


if __name__ == "__main__":
    main()
