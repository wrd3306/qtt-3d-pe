"""Rank structure of the wide-angle correction over the narrow solution.

The same aperture is solved with the narrow and wide-angle operators and the
correction dU = U_wide - U_narrow is examined. Its singular-value decay and
effective rank are measured, and the error of U_narrow plus a rank-m truncation
of dU is compared with a direct SVD of the wide field at the same total storage.
Free space keeps the operator mechanism transparent.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common
from paper.solver_helpers import build_problem, gaussian_start


def solve(operator):
    prob = build_problem(common.F_GHZ_REF, operator=operator,
                         atmosphere=False)
    prob.initialize(gaussian_start(prob))
    prob.run(common.X_END_M)
    return prob.field()


y = np.arange(common.NY) * common.DY_M - common.Y_MAX_M
z = np.arange(common.NZ) * common.DZ_M
mask = (np.abs(y) < 144.0)[:, None] & (z[None, :] > 5.0) & (z[None, :] < 216.0)

U_narrow = solve("narrow")
U_wide = solve("pade22")
dU = U_wide - U_narrow


def masked_svd(field):
    return np.linalg.svd(field * mask, full_matrices=False)


_, s_correction, _ = masked_svd(dU)
print("correction dU singular values (first 8):",
      np.array2string(s_correction[:8], precision=3, separator=", "))
effective = int(np.searchsorted(-s_correction,
                                -s_correction[0] * 1e-10)) + 1
print("dU effective rank at 1e-10 relative: up to", effective)
print()
print("m(extra terms)  hybrid rel-error   direct-SVD total rank/error")
for m in range(6):
    u, s, vh = masked_svd(dU)
    if m == 0:
        approximation = U_narrow * mask
    else:
        approximation = (U_narrow * mask
                         + (u[:, :m] * s[:m]) @ vh[:m, :])
    hybrid_error = np.linalg.norm(
        (approximation - U_wide)[mask]) / np.linalg.norm(U_wide[mask])
    uw, sw, vw = masked_svd(U_wide)
    direct = (uw[:, :m + 1] * sw[:m + 1]) @ vw[:m + 1, :]
    direct_error = np.linalg.norm(
        (direct - U_wide)[mask]) / np.linalg.norm(U_wide[mask])
    print("      %d        %.3e          rank %d  %.3e"
          % (m, hybrid_error, m + 1, direct_error))
