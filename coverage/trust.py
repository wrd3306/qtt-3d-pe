"""Query-level trust classification.

A query is assigned one of three trust tiers from information available *before*
any solver runs: whether it lands on the calibration grid, and which quantity the
engineer actually needs. Each tier carries a conservative error bound that is
measured once on calibration data and then reused as a guarantee; no number here
is guessed at query time.

Tiers
-----
in_grid        the query matches a calibration frequency; the QTT cores reproduce
               it directly, so the bound is the in-grid truncation error.
off_grid_path  off-grid, but only path loss is needed; the magnitude/unwrapped
               phase route keeps the dB error below a measured bound, at the cost
               of dense storage.
off_grid_field off-grid coherent field: not certified from the stored data, so the
               database routes the query to the deterministic solver rather than
               returning an answer it cannot certify.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TrustTier:
    name: str
    certified_db_bound: float
    certified_rel_bound: float
    use_solver: bool

    def describe(self):
        if self.use_solver:
            return self.name
        return (f"{self.name} (certified dB error <= {self.certified_db_bound:.2f}, "
                f"complex rel. <= {self.certified_rel_bound:.2e})")


def on_grid(freq_hz, grid_hz, rel_tol=1e-6):
    """True when freq_hz matches a calibration node within a relative tolerance."""
    grid_hz = np.asarray(grid_hz, dtype=float)
    i = int(np.searchsorted(grid_hz, float(freq_hz)))
    for j in (i - 1, i):
        if 0 <= j < grid_hz.size:
            scale = max(abs(grid_hz[j]), 1.0)
            if abs(float(freq_hz) - grid_hz[j]) <= rel_tol * scale:
                return True
    return False


class TrustModel:
    """Builds the three tiers from measured calibration bounds.

    Parameters
    ----------
    in_grid_db, in_grid_rel : conservative in-grid QTT error bounds.
    off_grid_db, off_grid_rel : conservative off-grid path-loss bounds measured
        on the phase-aware route.
    """

    def __init__(self, in_grid_db, in_grid_rel, off_grid_db, off_grid_rel):
        self._in = TrustTier("in_grid", float(in_grid_db), float(in_grid_rel), False)
        self._off_path = TrustTier("off_grid_path", float(off_grid_db),
                                   float(off_grid_rel), False)
        self._off_field = TrustTier("off_grid_field", np.inf, np.inf, True)

    def classify(self, freq_hz, grid_hz, qoi):
        if on_grid(freq_hz, grid_hz):
            return self._in
        if qoi == "pathloss":
            return self._off_path
        return self._off_field
