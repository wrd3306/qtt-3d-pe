"""Executable routing gates for the separable field archive.

Three independent gates replace the old frequency-grid-only trust label:

  * RangeGate          the requested frequency must lie inside the calibrated
                       band; out-of-band queries go to the solver, never clamped;
  * SpatialGate        cross-range separability, decided by a zero-cost
                       environment (y-invariance) check or by a probe-field
                       effective-rank measurement sigma2/sigma1;
  * InterpolationGate  frequency-axis interpolation validity, decided by
                       leave-one-out cross-validation over the interior training
                       frequencies. The predicted frequency never participates in
                       the fit, so this is a genuine out-of-sample test.

The spatial threshold sits inside the wide measured gap: y-invariant fields give
sigma2/sigma1 <= 2.5e-6 (the wide-angle coupling, theory document 11), while any
y-dependent environment gives >= 5e-2. The interpolation threshold sits between
the stratified worst-case LOOCV (2.87 dB) and the terrain LOOCV (>= 6.9 dB).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from qtt.separable import SeparableModel

SPATIAL_RATIO_THRESHOLD = 1e-3
INTERPOLATION_DB_THRESHOLD = 4.0
FLOOR_FRAC = 1e-3


@dataclass(frozen=True)
class GateDecision:
    passed: bool
    gate: str
    measured: float
    threshold: float
    reason: str


def db_rms(pred, ref, mask):
    """Path-loss dB RMS with the same floor and mask as the paper metric."""
    floor = FLOOR_FRAC * np.abs(ref).max()
    m = mask & (np.abs(ref) > floor) & (np.abs(pred) > floor)
    e = 20 * np.log10(np.abs(pred[m]) / np.abs(ref[m]))
    return float(np.sqrt(np.mean(e ** 2)))


class RangeGate:
    """Frequency band membership, no endpoint clamping."""

    def __init__(self, f_lo, f_hi):
        self.f_lo = float(f_lo)
        self.f_hi = float(f_hi)

    def check(self, f):
        f = float(f)
        inside = self.f_lo <= f <= self.f_hi
        return GateDecision(
            inside, "range", f, self.f_hi,
            "frequency inside calibrated band"
            if inside else "frequency outside band, routed to solver")


class SpatialGate:
    """Cross-range separability from environment structure or a probe SVD."""

    @staticmethod
    def singular_ratio(field):
        s = np.linalg.svd(field, compute_uv=False)
        return float(s[1] / s[0])

    def check_environment(self, is_y_invariant):
        """Prior structural check, zero solver cost."""
        is_y_invariant = bool(is_y_invariant)
        return GateDecision(
            is_y_invariant, "spatial",
            0.0 if is_y_invariant else 1.0, SPATIAL_RATIO_THRESHOLD,
            "cross-range-uniform environment"
            if is_y_invariant else "y-dependent environment, full rank expected")

    def check_probe(self, field):
        """Posterior check on a solved probe field."""
        ratio = self.singular_ratio(field)
        passed = ratio < SPATIAL_RATIO_THRESHOLD
        return GateDecision(
            passed, "spatial", ratio, SPATIAL_RATIO_THRESHOLD,
            "effective rank one" if passed else "effective rank above one")


class InterpolationGate:
    """Frequency-axis interpolation validity via leave-one-out validation."""

    def __init__(self, db_threshold=INTERPOLATION_DB_THRESHOLD):
        self.threshold = float(db_threshold)

    def check(self, fields, freqs, mask):
        fields = np.asarray(fields)
        freqs = np.asarray(freqs, float)
        errs = []
        # interior frequencies: endpoints are stored directly and cannot be
        # reached by interpolation, so they are excluded from this test
        for k in range(1, len(freqs) - 1):
            keep = np.ones(len(freqs), bool)
            keep[k] = False
            model = SeparableModel().fit(fields[keep], freqs[keep])
            errs.append(db_rms(model.predict(float(freqs[k])), fields[k], mask))
        measured = float(np.max(errs))  # worst-case, deliberately conservative
        passed = measured < self.threshold
        return GateDecision(
            passed, "interpolation", measured, self.threshold,
            "frequency interpolation validated"
            if passed else "interpolation cross-validation failed, use solver")
