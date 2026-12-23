"""Grid-convergence error denominator check.

The earlier study put the numerator on coarse-grid common points but divided by
the norm over all finest-grid masked points, diluting the reported error. The
correct relative error uses the same common-point set in the denominator:
    err = ||(u_coarse - u_fine_sub)[common]|| / ||u_fine_sub[common]||.
This reads the shipped convergence archive and does not import the original
study logic.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common

archive = np.load(os.path.join(common.RESULTS, "grid_convergence_fields.npz"))
n_levels = int(archive["n_levels"])

fine_u = archive["u_%d" % (n_levels - 1)]
fine_y = archive["y_%d" % (n_levels - 1)]
fine_z = archive["z_%d" % (n_levels - 1)]
fine_dy = archive["dy_%d" % (n_levels - 1)]
fine_dz = archive["dz_%d" % (n_levels - 1)]

fine_mask = (np.abs(fine_y) < 144.0)[:, None] & (
    fine_z[None, :] > 5.0) & (fine_z[None, :] < 216.0)
wrong_denominator = np.linalg.norm(fine_u[fine_mask])

print("level        wrong(whole-mask)  correct(common pts)   ratio")
for i in range(n_levels):
    u = archive["u_%d" % i]
    y = archive["y_%d" % i]
    z = archive["z_%d" % i]
    dy = archive["dy_%d" % i]
    dz = archive["dz_%d" % i]
    step_y = int(round(dy / fine_dy))
    step_z = int(round(dz / fine_dz))
    iy0 = int(round((y[0] - fine_y[0]) / fine_dy))
    iz0 = int(round((z[0] - fine_z[0]) / fine_dz))
    sub = fine_u[iy0::step_y, iz0::step_z][:u.shape[0], :u.shape[1]]
    common_mask = fine_mask[iy0::step_y, iz0::step_z][:u.shape[0], :u.shape[1]]
    numerator = np.linalg.norm((u - sub)[common_mask])
    wrong = numerator / wrong_denominator
    correct = numerator / np.linalg.norm(sub[common_mask])
    print("dy=%5.3f dz=%4.2f  %.4e      %.4e          %.2f"
          % (dy, dz, wrong, correct, correct / wrong))
