"""Numerical evaluation of the discrete Gronwall bound on the coupling.

The manuscript states a Gronwall upper bound. This builds the physical spectral
grid (no propagation needed for the bound), evaluates the mixed-term cutoff
qmax, the generator Lipschitz constant L and the resulting bound, then checks
it against the measured terminal singular-value ratio obtained by rerunning the
solver. The full FFT grid and the propagating q < 1 sub-range are both reported.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common
from paper.solver_helpers import build_problem, gaussian_start


def measured_ratio():
    prob = build_problem(common.F_GHZ_REF)
    prob.initialize(gaussian_start(prob))
    prob.run(common.X_END_M)
    singular = np.linalg.svd(prob.field(), compute_uv=False)
    return float(singular[1] / singular[0])


def main():
    prob = build_problem(common.F_GHZ_REF)
    k0 = prob.k0

    ky = prob.y
    kz = np.fft.fftfreq(prob.N_ext, d=prob.dz) * 2.0 * np.pi
    qy = ky ** 2 / k0 ** 2
    qz = kz ** 2 / k0 ** 2
    q_grid = qy[:, None] + qz[None, :]
    assert np.allclose(q_grid, prob._q)

    mixed = np.abs(qy[:, None] * qz[None, :])
    measured = measured_ratio()

    print("k0 = %.5f /m at 1.3 GHz" % k0)
    print("spectral q range: %.3e to %.4f" % (q_grid.min(), q_grid.max()))
    print()

    selections = [
        ("full FFT grid (incl. evanescent)", np.ones_like(q_grid, bool)),
        ("propagating q<1 only", q_grid < 1.0)]
    for label, selector in selections:
        qmax = float(mixed[selector].max())
        lip = k0 * qmax / 4.0
        leading = (k0 / 4.0) * qmax * common.X_END_M
        bound = np.exp(lip * common.X_END_M) * leading
        print("--- %s ---" % label)
        print("  qmax = max|qy qz| = %.6e" % qmax)
        print("  L    = k0 qmax/4  = %.6e /m ;  LX = %.6f"
              % (lip, lip * common.X_END_M))
        print("  leading-order (k0/4) qmax X = %.6e" % leading)
        print("  Gronwall exp(LX)*leading    = %.6e" % bound)
        print("  measured s2/s1              = %.6e" % measured)
        print("  bound valid (>= measured): %s ;  looseness factor = %.1f"
              % (bound >= measured, bound / measured))
        print()


if __name__ == "__main__":
    main()
