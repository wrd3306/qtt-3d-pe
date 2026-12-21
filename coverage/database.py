"""A compact coverage database with query-level trust labels.

The database stores the multi-frequency 3-D PE terminal fields in two compressed
forms -- the QTT cores for in-grid queries and a magnitude/phase route for
off-grid path loss -- and keeps a deterministic solver for the queries it cannot
certify. Every answer is returned together with the trust tier it belongs to and
the error bound that tier guarantees, so a caller is never given an unlabelled
field.

Storage is reported in complex scalars (one complex128 = 16 bytes). The QTT and
the phase-aware route are alternatives rather than additions: the database keeps
the QTT cores by default and adds the dense phase-aware layer only when off-grid
path-loss queries are expected, which is reflected explicitly in the accounting.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np

from qtt.model import QTTModel
from qtt.phase_interp import PhaseAwareInterp
from .trust import TrustModel, TrustTier

FREQ_KEY = "frequency_hz"


@dataclass
class QueryResult:
    field: np.ndarray
    qoi: str
    tier: TrustTier
    answered_by: str
    elapsed_s: float


class FallbackSolver:
    """Deterministic PE solve used outside the certified region.

    ``runner`` is a callable ``runner(f_GHz) -> (complex field, problem)`` so the
    database stays independent of any particular scenario configuration.
    """

    def __init__(self, runner):
        self._runner = runner

    def solve(self, freq_hz):
        field, _ = self._runner(float(freq_hz) / 1e9)
        return np.asarray(field, dtype=np.complex128)


def _db_rms(pred, ref, mask, floor_frac=1e-3):
    # Same floor and point-selection rule as qtt.metrics.field_errors, so the
    # calibrated bound is measured with exactly the statistic used to verify it.
    peak = np.abs(ref).max()
    floor = floor_frac * peak
    m = mask & (np.abs(ref) > floor) & (np.abs(pred) > floor)
    return float(np.sqrt(np.mean((20 * np.log10(
        (np.abs(pred[m]) + 1e-30) / (np.abs(ref[m]) + 1e-30))) ** 2)))


def _rel_l2(pred, ref, mask):
    return float(np.linalg.norm((pred - ref)[mask]) / np.linalg.norm(ref[mask]))


class CoverageDatabase:
    def __init__(self, eps=1e-3, enable_phase_route=True):
        self.qtt = QTTModel(eps=eps)
        self.phase = PhaseAwareInterp() if enable_phase_route else None
        self.fallback = None
        self.trust = None
        self._grid = None
        self._mask = None

    # ------------------------------------------------------------- construction
    def build(self, train_fields, params):
        self._train = np.asarray(train_fields, dtype=np.complex128)
        self.qtt.fit(self._train, params)
        if self.phase is not None:
            self.phase.fit(self._train, params)
        self._grid = np.asarray(params[FREQ_KEY], dtype=float)
        return self

    def attach_solver(self, runner):
        self.fallback = FallbackSolver(runner)
        return self

    def calibrate(self, off_grid_fields, off_grid_freqs, mask, bound_quantile=1.0):
        """Measure tier bounds on the correct data and take a conservative bound.

        The in-grid bound is measured by reconstructing the training frequencies
        from the QTT cores (they must be high fidelity); the off-grid bound is
        measured by the phase-aware route on the held-out frequencies.
        """
        self._mask = mask
        in_db, in_rel = [], []
        for i, fq in enumerate(self._grid):
            u = self.qtt.predict({FREQ_KEY: float(fq)})
            in_db.append(_db_rms(u, self._train[i], mask))
            in_rel.append(_rel_l2(u, self._train[i], mask))
        off_db, off_rel = [], []
        if self.phase is not None:
            for k, fq in enumerate(off_grid_freqs):
                u = self.phase.predict({FREQ_KEY: float(fq)})
                off_db.append(_db_rms(u, off_grid_fields[k], mask))
                off_rel.append(_rel_l2(u, off_grid_fields[k], mask))
        b = lambda a: float(np.quantile(a, bound_quantile))
        self.trust = TrustModel(b(in_db), b(in_rel), b(off_db), b(off_rel))
        return self

    # ----------------------------------------------------------------- queries
    def query(self, freq_hz, qoi="pathloss"):
        if self.trust is None:
            raise RuntimeError("call calibrate() before querying")
        t0 = time.time()
        tier = self.trust.classify(freq_hz, self._grid, qoi)
        if tier.use_solver:
            field = self.fallback.solve(freq_hz)
            source = "deterministic solver"
        elif tier.name == "in_grid":
            field = self.qtt.predict({FREQ_KEY: float(freq_hz)})
            source = "QTT cores"
        else:
            field = self.phase.predict({FREQ_KEY: float(freq_hz)})
            source = "phase-aware route"
        return QueryResult(field, qoi, tier, source, time.time() - t0)

    # --------------------------------------------------------------- accounting
    def storage_complex(self):
        total = self.qtt.storage_complex()
        if self.phase is not None:
            total += self.phase.storage_complex()
        return int(total)

    def storage_bytes(self):
        return 16 * self.storage_complex()
