"""Separability versus the wide-angle diffraction operator.

Runs the physical solver under the manuscript configuration with each operator
(narrow, pade21, pade22, exact) and reports the terminal singular-value ratios.
The narrow-angle multiplier is linear in q = q_y + q_z and factorizes; every
wide-angle operator is a nonlinear rational or square-root function of q and
carries a 2 q_y q_z cross term, so it does not factorize. This script calls only
the underlying solver, not the production storage or prediction code.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common
from paper.solver_helpers import build_problem, gaussian_start

OPERATORS = ["narrow", "pade21", "pade22", "exact"]


def run(f_ghz, operator):
    prob = build_problem(f_ghz, operator=operator)
    prob.initialize(gaussian_start(prob))
    prob.run(common.X_END_M)
    singular = np.linalg.svd(prob.field(), compute_uv=False)
    return singular


def main():
    for f_ghz in common.FREQS_3:
        print("=== f = %.2f GHz ===" % f_ghz)
        for operator in OPERATORS:
            singular = run(f_ghz, operator)
            print("  %-7s s2/s1 = %.4e   s3/s1 = %.4e"
                  % (operator, singular[1] / singular[0],
                     singular[2] / singular[0]))


if __name__ == "__main__":
    main()
