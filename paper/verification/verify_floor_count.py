"""Valid-mask and above-floor pixel counts for the path-loss caliber."""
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
n_valid = int(mask.sum())

kept_counts = []
for i in range(len(freqs)):
    u, s, vh = np.linalg.svd(U[i], full_matrices=False)
    reconstruction = np.outer(np.sqrt(s[0]) * u[:, 0],
                              np.sqrt(s[0]) * vh[0])
    floor = common.FLOOR_FRAC * np.abs(U[i]).max()
    keep = mask & (np.abs(U[i]) > floor) & (np.abs(reconstruction) > floor)
    kept_counts.append(int(keep.sum()))
kept_counts = np.array(kept_counts)

print("valid-mask pixels per field:", n_valid)
print("above-floor kept pixels: min %d  max %d  (%.1f%% to %.1f%% of valid)"
      % (kept_counts.min(), kept_counts.max(),
         100.0 * kept_counts.min() / n_valid,
         100.0 * kept_counts.max() / n_valid))
print("excluded floor pixels per field: min %d  max %d"
      % (n_valid - kept_counts.max(), n_valid - kept_counts.min()))
