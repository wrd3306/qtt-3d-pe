"""Rank-one separable field model with frequency-axis phase unwrapping.

fit() on a set of solved frequencies stores the two SVD factors at every
training frequency as magnitude and unwrapped phase. predict() reconstructs a
complex field at an arbitrary in-band frequency by linear interpolation of the
factor magnitudes and unwrapped phases. Out-of-band frequencies raise rather
than being clamped: the RangeGate routes them to the solver before this model
is ever called.
"""
from __future__ import annotations
import numpy as np


class SeparableModel:
    def __init__(self):
        self.freqs = None

    # ------------------------------------------------------------- factor math
    @staticmethod
    def _factors(F):
        u, s, vh = np.linalg.svd(F, full_matrices=False)
        a = np.sqrt(s[0]) * u[:, 0]
        b = np.sqrt(s[0]) * vh[0]
        if a[np.argmax(np.abs(a))] < 0:
            a, b = -a, -b
        return a, b

    def fit(self, fields, freqs):
        freqs = np.asarray(freqs, float)
        order = np.argsort(freqs)
        self.freqs = freqs[order]
        A = np.array([self._factors(fields[i])[0] for i in order])
        B = np.array([self._factors(fields[i])[1] for i in order])
        self.ampA, self.phA = np.abs(A), np.unwrap(np.angle(A), axis=0)
        self.ampB, self.phB = np.abs(B), np.unwrap(np.angle(B), axis=0)
        self.ny, self.nz = A.shape[1], B.shape[1]
        return self

    # --------------------------------------------------------------- inference
    @staticmethod
    def _interp(amp, ph, f, grid):
        if f < grid[0] or f > grid[-1]:
            raise ValueError("frequency %.4g outside the calibrated band" % f)
        i1 = int(np.searchsorted(grid, f))
        i0 = i1 - 1
        if i0 == i1:
            w = 0.0
        else:
            w = (f - grid[i0]) / (grid[i1] - grid[i0])
        a = (1 - w) * amp[i0] + w * amp[i1]
        p = (1 - w) * ph[i0] + w * ph[i1]
        return a * np.exp(1j * p)

    def predict(self, f):
        f = float(f)
        a = self._interp(self.ampA, self.phA, f, self.freqs)
        b = self._interp(self.ampB, self.phB, f, self.freqs)
        return np.outer(a, b)

    # ------------------------------------------------------------- diagnostics
    def unwrapped_factor_phases(self):
        """Both factor unwrapped phases, consumed by PhaseLinearityGate."""
        return self.phA, self.phB

    def storage_complex(self):
        """Equivalent complex scalars for the field factors.

        Each factor is kept as magnitude and unwrapped phase: two real arrays
        count as one complex scalar, giving nf*ny for the y-factor and nf*nz for
        the z-factor. The frequency grid is a coordinate, not field payload, and
        is excluded exactly as the dense baseline excludes the y/z coordinates.
        """
        nf = len(self.freqs)
        return int(nf * self.ny + nf * self.nz)
