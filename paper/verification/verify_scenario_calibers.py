"""Scenario held-out calibers for the separable and phase-aware routes.

Self-contained implementations of rank-1 separable frequency interpolation and
phase-aware dense interpolation, evaluated on the scenario held-out fields. The
error statistics use the same valid mask and per-field floor rule as the
production metrics but are recomputed here.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common

FLAT = ["free_space", "surface_duct", "elevated_duct", "evaporation_duct"]
TERRAIN = ["gaussian_terrain", "multi_peak"]


def separable_predict(train_fields, train_f, target_f):
    """Rank-1 factors with magnitude and unwrapped phase linear in frequency."""
    A, B = [], []
    for field in train_fields:
        u, s, vh = np.linalg.svd(field, full_matrices=False)
        a = np.sqrt(s[0]) * u[:, 0]
        b = np.sqrt(s[0]) * vh[0]
        if a[np.argmax(np.abs(a))] < 0:
            a, b = -a, -b
        A.append(a)
        B.append(b)
    A = np.array(A)
    B = np.array(B)
    a = _interp(np.abs(A), np.unwrap(np.angle(A), axis=0), train_f, target_f)
    b = _interp(np.abs(B), np.unwrap(np.angle(B), axis=0), train_f, target_f)
    return np.outer(a, b)


def phase_aware_predict(train_fields, train_f, target_f):
    """Per-point dense interpolation: magnitude linear, unwrapped phase linear."""
    stack = np.array(train_fields)
    amplitude = np.abs(stack)
    phase = np.unwrap(np.angle(stack), axis=0)
    a = _interp_nd(amplitude, train_f, target_f)
    p = _interp_nd(phase, train_f, target_f)
    return a * np.exp(1j * p)


def _interp(amplitude, phase, grid, target_f):
    i1 = int(np.searchsorted(grid, target_f))
    i0 = max(i1 - 1, 0)
    i1 = min(i1, len(grid) - 1)
    w = 0.0 if i0 == i1 else (target_f - grid[i0]) / (grid[i1] - grid[i0])
    return ((1 - w) * amplitude[i0] + w * amplitude[i1]) * np.exp(
        1j * ((1 - w) * phase[i0] + w * phase[i1]))


def _interp_nd(array, grid, target_f):
    i1 = int(np.searchsorted(grid, target_f))
    i0 = max(i1 - 1, 0)
    i1 = min(i1, len(grid) - 1)
    w = 0.0 if i0 == i1 else (target_f - grid[i0]) / (grid[i1] - grid[i0])
    return (1 - w) * array[i0] + w * array[i1]


def db_rms(reference, reconstructed, mask):
    floor = common.FLOOR_FRAC * np.abs(reference).max()
    keep = (np.abs(reference) > floor) & (np.abs(reconstructed) > floor) & mask
    db = 20.0 * np.log10(
        np.abs(reconstructed[keep]) / np.abs(reference[keep]))
    return float(np.sqrt(np.mean(db ** 2)))


def run_group(group):
    for name in group:
        train = np.load(os.path.join(common.SCEN_DATA, "train_%s.npz" % name))
        test = np.load(os.path.join(common.SCEN_DATA, "test_%s.npz" % name))
        separable_errors, phase_errors = [], []
        for f, field in zip(test["f_GHz"], test["fields"]):
            separable_errors.append(db_rms(
                field, separable_predict(train["fields"], train["f_GHz"], f),
                test["mask"]))
            phase_errors.append(db_rms(
                field, phase_aware_predict(train["fields"], train["f_GHz"], f),
                test["mask"]))
        print("  %-18s separable=%.4f  phase-aware dense=%.4f"
              % (name, np.mean(separable_errors), np.mean(phase_errors)))


print("stratified scenes:")
run_group(FLAT)
print("terrain scenes:")
run_group(TERRAIN)
