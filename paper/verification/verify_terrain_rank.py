"""Spatial rank over the y-invariant terrain scenarios.

The two terrain scenarios are y-invariant, so the terrain height depends only
on the range and introduces no y-z coupling; the spatial field stays
near-separable. The singular-value ratio and rank-1 relative Frobenius error are
computed on the held-out terrain fields and compared with the flat scenes. The
frequency-axis interpolation failure is tested separately.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common

SCENES = ["free_space", "surface_duct", "elevated_duct",
          "gaussian_terrain", "multi_peak"]


def rank1_stats(field, scene_mask):
    singular = np.linalg.svd(field, compute_uv=False)
    u, s, vh = np.linalg.svd(field, full_matrices=False)
    rank1 = (s[0] * u[:, 0])[:, None] * vh[0, :][None, :]
    rel_full = np.linalg.norm(field - rank1) / np.linalg.norm(field)
    rel_mask = np.linalg.norm(
        (field - rank1)[scene_mask]) / np.linalg.norm(field[scene_mask])
    return singular[1] / singular[0], rel_full, rel_mask


def main():
    for name in SCENES:
        data = np.load(os.path.join(common.SCEN_DATA, "test_%s.npz" % name))
        frequencies = data["f_GHz"]
        scene_mask = data["mask"]
        print("=== %s ===" % name)
        for j in range(len(frequencies)):
            ratio, rel_full, rel_mask = rank1_stats(
                data["fields"][j], scene_mask)
            print("  f=%5.2f GHz  s2/s1=%9.3e  rank1 rel(full)=%9.3e  "
                  "rank1 rel(mask)=%9.3e"
                  % (frequencies[j], ratio, rel_full, rel_mask))


if __name__ == "__main__":
    main()
