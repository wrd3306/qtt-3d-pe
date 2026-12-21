"""Reproduce the terrain height-to-storage scan and the leave-one-out prediction.

For each Gaussian hill height the 16 frequencies are solved on the canonical 4 km
grid, compressed at eps=1e-3, and the storage recorded. The leave-one-out
prediction (no fitted parameters) and the three-band deployment decision are
then computed. Outputs data/coverage/terrain_scan.npz and prints the LOOCV
summary.

Run from the repository root:
    python scripts/coverage_terrain.py
"""
import os, sys, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from qtt import QTTModel
from solver.terrain import GaussianHill

DATA = os.path.join(ROOT, "data", "coverage")
SNAP = os.path.join(ROOT, "data", "results", "coverage")
os.makedirs(DATA, exist_ok=True)
os.makedirs(SNAP, exist_ok=True)

d = np.load(os.path.join(ROOT, "data", "qtt", "fields_3d.npz"))
freqs = d["freqs_ghz"]


def terrain_field(f_GHz, terrain):
    from solver import PE3D, gaussian_aperture
    from solver.medium import StandardAtmosphere
    prob = PE3D(f_GHz=f_GHz, dx_m=2.0, dy_m=5.0, dz_m=2.0, Ny=64, Nz=128,
                y_max_m=160.0, z_max_m=256.0, ground="horizontal",
                operator="pade22",
                n_profile=StandardAtmosphere(M0=301.0, slope_M_per_m=0.118),
                terrain=terrain, sponge_top_m=40.0, sponge_y_m=16.0,
                sponge_strength=8.0)
    u0 = gaussian_aperture(prob.y_phys, prob.z_phys, y0=0.0, z0=30.0,
                           sigma_y=20.0, sigma_z=5.0, k0=prob.k0, tilt_deg=0.0)
    prob.initialize(u0)
    prob.run(4000.0)
    return prob.field().copy()


H_grid = (0, 15, 30, 45, 60, 75, 90)
storage = []
for H in H_grid:
    terrain = GaussianHill(H=float(H), x0=1000.0, sigma_x=400.0)
    U = np.empty((freqs.size, d["U"].shape[1], d["U"].shape[2]), dtype=np.complex128)
    for i, f in enumerate(freqs):
        U[i] = terrain_field(float(f), terrain)
    q = QTTModel(eps=1e-3).fit(U, {"frequency_hz": freqs * 1e9})
    storage.append(q.storage_complex())
    print(f"H={H:3d} m  storage={q.storage_complex():6d}  peak rank={max(q.ranks)}")

H = np.asarray(H_grid, dtype=float)
S = np.asarray(storage)
np.savez(os.path.join(DATA, "terrain_scan.npz"), H=H, storage=S)


def loo(i):
    if i == 0:
        return S[1]
    if i == len(H) - 1:
        return S[-2]
    w = (H[i] - H[i - 1]) / (H[i + 1] - H[i - 1])
    return (1 - w) * S[i - 1] + w * S[i + 1]


errs = np.array([abs(loo(i) - S[i]) / S[i] for i in range(len(H))])
print(f"\nLOOCV mean {np.mean(errs):.1%}, interior {np.mean(errs[1:-1]):.1%}, "
      f"max {errs.max():.1%}")
lo, hi = 20000, 26000
band = lambda s: 0 if s < lo else (1 if s < hi else 2)
hits = sum(band(loo(i)) == band(S[i]) for i in range(len(H)))
print(f"deployment decision {hits}/{len(H)}")

summary = {
    "height_m": [float(x) for x in H],
    "storage_complex": [int(x) for x in S],
    "loocv_mean_error": float(np.mean(errs)),
    "loocv_interior_error": float(np.mean(errs[1:-1])),
    "loocv_max_error": float(errs.max()),
    "deployment_decisions_correct": int(hits),
    "deployment_decisions_total": int(len(H)),
}
with open(os.path.join(SNAP, "terrain_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2)
