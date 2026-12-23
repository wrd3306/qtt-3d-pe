"""Measured relative error of rank-1 and rank-2 SVD reconstructions.

Rather than describe rank two as machine precision, this measures the actual
relative L2 error over the valid mask at every training frequency so the claim
is stated with a measured number.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common
from qtt.metrics import valid_mask

archive = np.load(os.path.join(common.QTT_DATA, "fields_3d.npz"))
U, freqs, y, z = archive["U"], archive["freqs_ghz"], archive["y"], archive["z"]
mask = valid_mask(y, z)

rank1_errors, rank2_errors = [], []
for i in range(len(freqs)):
    u, s, vh = np.linalg.svd(U[i], full_matrices=False)
    for retained, bucket in ((1, rank1_errors), (2, rank2_errors)):
        reconstruction = (u[:, :retained] * s[:retained]) @ vh[:retained]
        relative = np.linalg.norm(
            (reconstruction - U[i])[mask]) / np.linalg.norm(U[i][mask])
        bucket.append(relative)

rank1_errors = np.array(rank1_errors)
rank2_errors = np.array(rank2_errors)
print("rank-1 relative error: min %.3e  mean %.3e  max %.3e"
      % (rank1_errors.min(), rank1_errors.mean(), rank1_errors.max()))
print("rank-2 relative error: min %.3e  mean %.3e  max %.3e"
      % (rank2_errors.min(), rank2_errors.mean(), rank2_errors.max()))
print("rank-2 across frequencies:",
      np.array2string(rank2_errors, precision=2, separator=", "))
