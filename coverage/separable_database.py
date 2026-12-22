"""Separable field archive with gate-based routing and solver fallback.

The archive stores one rank-one separable model for a scenario. At build time
two scenario-level gates decide whether the compressed representation is
admissible: the spatial gate (cross-range y-invariance, with an optional probe
SVD) and the interpolation gate (leave-one-out validation over the interior
training frequencies). At query time the range gate decides whether the
requested frequency lies inside the calibrated band. A field is served from the
separable model only when every gate passes; otherwise the deterministic solver
is run. Every decision is retained on the result so the routing is auditable.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np

from qtt.separable import SeparableModel
from .gates import RangeGate, SpatialGate, InterpolationGate


@dataclass
class QueryResult:
    field: np.ndarray
    answered_by: str
    elapsed_s: float
    decisions: list


class FallbackSolver:
    """Deterministic PE solve; runner(f_GHz) -> complex field."""

    def __init__(self, runner):
        self._runner = runner

    def solve(self, f):
        return np.asarray(self._runner(float(f)), dtype=np.complex128)


class SeparableDatabase:
    def __init__(self, interpolation_db_threshold=None):
        self.model = SeparableModel()
        self.spatial = SpatialGate()
        self.interp = (InterpolationGate() if interpolation_db_threshold is None
                       else InterpolationGate(interpolation_db_threshold))
        self.fallback = None
        self._spatial_decision = None
        self._interp_decision = None
        self._range = None

    # ------------------------------------------------------------- construction
    def build(self, train_fields, freqs, mask, is_y_invariant, probe_field=None):
        train_fields = np.asarray(train_fields)
        freqs = np.asarray(freqs, float)
        self.model.fit(train_fields, freqs)
        self._range = RangeGate(float(freqs.min()), float(freqs.max()))
        if is_y_invariant is None and probe_field is not None:
            self._spatial_decision = self.spatial.check_probe(probe_field)
        else:
            self._spatial_decision = self.spatial.check_environment(is_y_invariant)
        self._interp_decision = self.interp.check(train_fields, freqs, mask)
        return self

    def attach_solver(self, runner):
        self.fallback = FallbackSolver(runner)
        return self

    @property
    def compressed_admissible(self):
        return self._spatial_decision.passed and self._interp_decision.passed

    # ----------------------------------------------------------------- queries
    def query(self, f):
        if self._range is None:
            raise RuntimeError("call build() before querying")
        t0 = time.time()
        decisions = [self._range.check(f),
                     self._spatial_decision, self._interp_decision]
        if all(d.passed for d in decisions):
            out = self.model.predict(f)
            source = "separable model"
        else:
            if self.fallback is None:
                raise RuntimeError("gate failed and no solver attached")
            out = self.fallback.solve(f)
            source = "deterministic solver"
        return QueryResult(out, source, time.time() - t0, decisions)

    # --------------------------------------------------------------- accounting
    def storage_complex(self):
        return self.model.storage_complex()

    def storage_bytes(self):
        return 16 * self.storage_complex()
