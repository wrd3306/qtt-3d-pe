"""Coverage archives with gate-based routing and deterministic solver fallback."""
from .trust import TrustModel, TrustTier, on_grid
from .database import CoverageDatabase, QueryResult, FallbackSolver
from .gates import (RangeGate, SpatialGate, InterpolationGate, GateDecision,
                    SPATIAL_RATIO_THRESHOLD, INTERPOLATION_DB_THRESHOLD)
from .separable_database import SeparableDatabase

__all__ = ["CoverageDatabase", "SeparableDatabase", "QueryResult",
           "FallbackSolver", "TrustModel", "TrustTier", "on_grid",
           "RangeGate", "SpatialGate", "InterpolationGate", "GateDecision",
           "SPATIAL_RATIO_THRESHOLD", "INTERPOLATION_DB_THRESHOLD"]
