"""Reproduce the guarantee check: no certified answer violates its tier bound.

The database is built and calibrated on the canonical fields, and every in-grid
and off-grid path-loss answer is compared with its advertised bound; off-grid
coherent answers are routed to the deterministic solver. Prints the bound table
and the count of guarantee violations.

Run from the repository root:
    python scripts/coverage_guarantees.py
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from qtt.metrics import valid_mask, direct_pe_field
from coverage import CoverageDatabase

d = np.load(os.path.join(ROOT, "data", "qtt", "fields_3d.npz"))
U, freqs, y, z = d["U"], d["freqs_ghz"], d["y"], d["z"]
mask = valid_mask(y, z)
HELD = [0.75, 1.25, 1.75, 2.5, 2.85]
U_held = np.stack([direct_pe_field(f) for f in HELD])


def runner(f_GHz):
    return direct_pe_field(float(f_GHz)), None


db = CoverageDatabase(eps=1e-3).build(U, {"frequency_hz": freqs * 1e9})
db.attach_solver(runner)
db.calibrate(U_held, np.asarray(HELD) * 1e9, mask)

ref = {float(f) * 1e9: U[i] for i, f in enumerate(freqs)}
ref.update({float(f) * 1e9: U_held[k] for k, f in enumerate(HELD)})


def db_rms(pred, r):
    peak = np.abs(r).max()
    floor = 1e-3 * peak
    m = mask & (np.abs(r) > floor) & (np.abs(pred) > floor)
    return float(np.sqrt(np.mean((20 * np.log10(
        (np.abs(pred[m]) + 1e-30) / (np.abs(r[m]) + 1e-30))) ** 2)))


def rel(pred, r):
    return float(np.linalg.norm((pred - r)[mask]) / np.linalg.norm(r[mask]))


violations = 0
for i, f in enumerate(freqs):
    r = db.query(float(f) * 1e9, "pathloss")
    e = db_rms(r.field, ref[float(f) * 1e9])
    if e > r.tier.certified_db_bound + 1e-12:
        violations += 1
for f in HELD:
    r = db.query(float(f) * 1e9, "pathloss")
    e = db_rms(r.field, ref[float(f) * 1e9])
    if e > r.tier.certified_db_bound + 1e-12:
        violations += 1
for f in HELD:
    r = db.query(float(f) * 1e9, "complex")
    assert r.tier.use_solver
    assert abs(rel(r.field, ref[float(f) * 1e9])) < 1e-9

print("in-grid bound %.3f dB, off-grid bound %.3f dB"
      % (db.trust._in.certified_db_bound, db.trust._off_path.certified_db_bound))
print(f"GUARANTEE VIOLATIONS: {violations}")
