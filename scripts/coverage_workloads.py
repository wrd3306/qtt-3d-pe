"""Reproduce the coverage-database workload storage, timing and error results.

Three query profiles (grid-heavy, balanced, coherent-heavy) are run at 40 and 80
queries against the same database built from data/qtt/fields_3d.npz (run
qtt_dataset.py first). Every held-out reference is a fresh deterministic PE
field. Results are written to data/coverage/workload_results.json.

Run from the repository root:
    python scripts/coverage_workloads.py
"""
import os, sys, json, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from qtt.metrics import valid_mask, direct_pe_field
from coverage import CoverageDatabase

DATA = os.path.join(ROOT, "data", "coverage")
SNAP = os.path.join(ROOT, "data", "results", "coverage")
os.makedirs(DATA, exist_ok=True)
os.makedirs(SNAP, exist_ok=True)

d = np.load(os.path.join(ROOT, "data", "qtt", "fields_3d.npz"))
U, freqs, y, z = d["U"], d["freqs_ghz"], d["y"], d["z"]
mask = valid_mask(y, z)


def db_rms(pred, ref):
    peak = np.abs(ref).max()
    floor = 1e-3 * peak
    m = mask & (np.abs(ref) > floor) & (np.abs(pred) > floor)
    return float(np.sqrt(np.mean((20 * np.log10(
        (np.abs(pred[m]) + 1e-30) / (np.abs(ref[m]) + 1e-30))) ** 2)))


def rel(pred, ref):
    return float(np.linalg.norm((pred - ref)[mask]) / np.linalg.norm(ref[mask]))


HELD = [0.75, 1.25, 1.75, 2.5, 2.85]
U_held = np.stack([direct_pe_field(f) for f in HELD])

def runner(f_GHz):
    return direct_pe_field(float(f_GHz)), None

t0 = time.time()
db = CoverageDatabase(eps=1e-3).build(U, {"frequency_hz": freqs * 1e9})
db.attach_solver(runner)
db.calibrate(U_held, np.asarray(HELD) * 1e9, mask)
build_s = time.time() - t0

ref = {float(f) * 1e9: U[i] for i, f in enumerate(freqs)}
ref.update({float(f) * 1e9: U_held[k] for k, f in enumerate(HELD)})

in_grid = [(float(f) * 1e9, "pathloss") for f in freqs]
off_path = [(float(f) * 1e9, "pathloss") for f in HELD]
off_field = [(float(f) * 1e9, "complex") for f in HELD]

def make(profile, size):
    if profile == "grid_heavy":
        pool = in_grid * 3 + off_path + off_field
    elif profile == "balanced":
        pool = in_grid + off_path + off_field
    else:
        pool = in_grid + off_path + off_field * 3
    return [pool[i % len(pool)] for i in range(size)]

t = time.time(); runner(1.5); t_solver = time.time() - t
results = {}
for profile in ("grid_heavy", "balanced", "coherent_heavy"):
    for size in (40, 80):
        wl = make(profile, size)
        distinct = len(set(f for f, _ in wl))
        t_on, fb = 0.0, 0
        pl, cx = [], []
        for fq, qoi in wl:
            r = db.query(fq, qoi)
            t_on += r.elapsed_s
            fb += int(r.tier.use_solver)
            if qoi == "pathloss":
                pl.append(db_rms(r.field, ref[fq]))
            else:
                cx.append(rel(r.field, ref[fq]))
        dense_bytes = 16 * distinct * 131072
        sm = lambda a: float(np.mean(a)) if a else None
        key = f"{profile}_{size}"
        results[key] = dict(
            size=size, distinct=distinct,
            ours_bytes=db.storage_bytes(), dense_bytes=dense_bytes,
            storage_saving=float(dense_bytes / db.storage_bytes()),
            ours_time=build_s + t_on, dense_time=distinct * t_solver,
            solve_all_time=size * t_solver,
            fallback_fraction=fb / size,
            pathloss_db_mean=sm(pl), pathloss_db_max=max(pl) if pl else None,
            complex_rel_mean=sm(cx))
        print(f"{key:22s} saving {results[key]['storage_saving']:4.1f}x  "
              f"fallback {results[key]['fallback_fraction']:.0%}")

with open(os.path.join(DATA, "workload_results.json"), "w") as fh:
    json.dump(results, fh, indent=2)
with open(os.path.join(SNAP, "workload_results.json"), "w") as fh:
    json.dump(results, fh, indent=2)
print("workload_results.json written")
