"""Extended cross-range coupling experiment under the manuscript configuration.

A propagator subclass evaluates the terrain height and slope at every
cross-range row. A regression check confirms the y-invariant case matches the
standard solver, then a scan over finite sigma_y at three frequencies measures
the rank collapse. Outputs the field archive and summary in the paper results
directory.
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common
from paper.solver_helpers import (
    build_problem, gaussian_start, standard_atmosphere)
from solver.propagator import PE3D
from solver.terrain import GaussianHill
from qtt.metrics import valid_mask

FREQUENCIES = [0.5, 1.3, 3.0]
SIGMA_Y = [np.inf, 1600.0, 800.0, 400.0, 200.0, 100.0, 50.0]
REGION_MASK = valid_mask(np.arange(common.NY), np.arange(common.NZ))


class CrossRangePE(PE3D):
    def _refraction_factor(self):
        if self.n_profile is None:
            return 1.0
        yy = self.y_phys
        height = np.array([self.terrain.height(self.x, yi) for yi in yy])
        slope = np.array([self.terrain.slope_x(self.x, yi) for yi in yy])
        zeta = np.clip(self.z_phys[None, :] - height[:, None], 0.0, None)
        index = np.asarray(
            self.n_profile(self.x, self.y_phys, self.z_phys), dtype=float)
        n2_eff = index ** 2 - 2.0 * zeta * slope[:, None]
        return np.exp(0.25j * self.k0 * (n2_eff - 1.0) * self.dx)


def run(f_ghz, terrain):
    prob = CrossRangePE(
        f_GHz=f_ghz, dx_m=common.DX_M, dy_m=common.DY_M, dz_m=common.DZ_M,
        Ny=common.NY, Nz=common.NZ, y_max_m=common.Y_MAX_M,
        z_max_m=common.Z_MAX_M, ground="horizontal", operator="pade22",
        n_profile=standard_atmosphere(), terrain=terrain,
        sponge_top_m=common.SPONGE_TOP_M, sponge_y_m=common.SPONGE_Y_M,
        sponge_strength=common.SPONGE_STRENGTH)
    prob.initialize(gaussian_start(prob))
    prob.run(common.X_END_M)
    return prob.field().copy()


def stats(field):
    u, s, vh = np.linalg.svd(field, full_matrices=False)
    rank1 = (u[:, :1] * s[0]) @ vh[:1]
    relative = np.linalg.norm(field - rank1) / np.linalg.norm(field)
    numeric_rank = int(np.sum(s > 1e-10 * s[0]))
    floor = common.FLOOR_FRAC * np.abs(field).max()
    keep = REGION_MASK & (np.abs(field) > floor) & (np.abs(rank1) > floor)
    db = 20.0 * np.log10(
        np.abs(rank1[keep]) / np.abs(field[keep]))
    return numeric_rank, float(relative), float(np.sqrt(np.mean(db ** 2)))


# Regression: the standard solver and the cross-range subclass on a y-invariant hill.
hill = GaussianHill(H=60.0, x0=1000.0, sigma_x=400.0)
standard = build_problem(common.F_GHZ_REF, terrain=hill)
standard.initialize(gaussian_start(standard))
standard.run(common.X_END_M)
regression_field = run(common.F_GHZ_REF, hill)
regression = float(np.linalg.norm(
    regression_field - standard.field()) / np.linalg.norm(standard.field()))
print("REGRESSION standard vs cross-range y-invariant rel = %.2e\n"
      % regression)

t0 = time.time()
records = []
field_store = np.zeros(
    (len(FREQUENCIES), len(SIGMA_Y), common.NY, common.NZ), complex)
for i, f in enumerate(FREQUENCIES):
    print("=== %.2f GHz ===" % f)
    for j, sigma_y in enumerate(SIGMA_Y):
        field = run(f, GaussianHill(
            H=60.0, x0=1000.0, sigma_x=400.0, sigma_y=sigma_y))
        field_store[i, j] = field
        numeric_rank, relative, db = stats(field)
        records.append(dict(
            freq=f, sigma_y=None if np.isinf(sigma_y) else sigma_y,
            numeric_rank=numeric_rank, rank1_rel=relative, rank1_db=db))
        print("  sy=%6s rank=%3d rel=%.3e db=%.3f"
              % (str(sigma_y), numeric_rank, relative, db))

summary = dict(
    regression=regression, freqs=FREQUENCIES,
    sigma_y=[None if np.isinf(s) else float(s) for s in SIGMA_Y],
    scan=records, elapsed_s=time.time() - t0)
np.savez_compressed(
    os.path.join(common.RESULTS, "ycoupling_fields.npz"),
    fields=field_store, freqs=np.array(FREQUENCIES),
    sigma_y=np.array([1e9 if np.isinf(s) else s for s in SIGMA_Y]))
with open(os.path.join(common.RESULTS, "ycoupling.json"), "w") as handle:
    json.dump(summary, handle, indent=2)
print("\nDONE %.1fs" % (time.time() - t0))
