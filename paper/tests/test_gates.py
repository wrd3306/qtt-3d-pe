"""End-to-end tests for the three routing gates and the separable archive."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common
from coverage.separable_database import SeparableDatabase
from coverage.gates import SpatialGate
from qtt.separable import SeparableModel


def load(name):
    data = np.load(os.path.join(common.SCEN_DATA, name))
    return data["fields"], data["f_GHz"], data["mask"]


def db_rms(predicted, reference, scene_mask):
    floor = common.FLOOR_FRAC * np.abs(reference).max()
    keep = scene_mask & (np.abs(reference) > floor) & (np.abs(predicted) > floor)
    error = 20.0 * np.log10(
        np.abs(predicted[keep]) / np.abs(reference[keep]))
    return float(np.sqrt(np.mean(error ** 2)))


def make_runner(fields, frequencies):
    table = {round(float(f), 6): fields[i] for i, f in enumerate(frequencies)}

    def runner(f):
        return table[round(float(f), 6)]
    return runner


print("=" * 68)
print("1. Stratified scenes: spatial and interpolation gates must pass")
for name in ["train_surface_duct.npz", "train_free_space.npz"]:
    fields, frequencies, scene_mask = load(name)
    database = SeparableDatabase().build(
        fields, frequencies, scene_mask, is_y_invariant=True)
    print("  %-24s interp LOOCV=%.3f dB admissible=%s"
          % (name, database._interp_decision.measured,
             database.compressed_admissible))
    assert database.compressed_admissible, name

fields, frequencies, scene_mask = load("train_surface_duct.npz")
test_fields, test_frequencies, test_mask = load("test_surface_duct.npz")
database = SeparableDatabase().build(
    fields, frequencies, scene_mask, True).attach_solver(
    make_runner(test_fields, test_frequencies))
errors = []
for i, f in enumerate(test_frequencies):
    result = database.query(float(f))
    assert result.answered_by == "separable model", f
    errors.append(db_rms(result.field, test_fields[i], test_mask))
print("  surface-duct held-out dB RMS per frequency:", np.round(errors, 3))
print("  mean held-out dB RMS = %.3f" % np.mean(errors))

print("=" * 68)
print("2. Gaussian terrain: interpolation gate must fail and route to solver")
fields, frequencies, scene_mask = load("train_gaussian_terrain.npz")
test_fields, test_frequencies, test_mask = load("test_gaussian_terrain.npz")
database = SeparableDatabase().build(
    fields, frequencies, scene_mask, True).attach_solver(
    make_runner(test_fields, test_frequencies))
print("  spatial passed=%s  interp LOOCV=%.3f dB passed=%s"
      % (database._spatial_decision.passed,
         database._interp_decision.measured,
         database._interp_decision.passed))
assert database._spatial_decision.passed
assert not database._interp_decision.passed
assert not database.compressed_admissible
result = database.query(float(test_frequencies[0]))
print("  held-out query answered by:", result.answered_by)
assert result.answered_by == "deterministic solver"

print("=" * 68)
print("3. Finite sigma_y: spatial probe gate must fail")
coupling = np.load(os.path.join(common.RESULTS, "ycoupling_fields.npz"))
gate = SpatialGate()
decision_invariant = gate.check_probe(coupling["fields"][1, 0])
decision_coupled = gate.check_probe(coupling["fields"][1, 3])
print("  y-invariant sigma2/s1=%.3e pass=%s"
      % (decision_invariant.measured, decision_invariant.passed))
print("  finite sy   sigma2/s1=%.3e pass=%s"
      % (decision_coupled.measured, decision_coupled.passed))
assert decision_invariant.passed
assert not decision_coupled.passed

print("=" * 68)
print("4. Out-of-band frequency: range gate must fail with no clamping")
fields, frequencies, scene_mask = load("train_surface_duct.npz")
database = SeparableDatabase().build(
    fields, frequencies, scene_mask, True).attach_solver(
    lambda f: np.zeros_like(fields[0]))
for bad in (0.1, 4.0):
    result = database.query(bad)
    range_decision = result.decisions[0]
    print("  f=%.1f -> range pass=%s answered=%s"
          % (bad, range_decision.passed, result.answered_by))
    assert not range_decision.passed
    assert result.answered_by == "deterministic solver"

print("=" * 68)
print("5. SeparableModel refuses out-of-band prediction")
model = SeparableModel().fit(fields, frequencies)
for bad in (0.1, 4.0):
    try:
        model.predict(bad)
        raise AssertionError("should have raised")
    except ValueError as error:
        print("  f=%.1f raised ValueError: %s" % (bad, error))

print("=" * 68)
print("6. Storage accounting")
database = SeparableDatabase().build(
    fields, frequencies, scene_mask, True)
print("  separable storage = %d complex scalars = %d bytes"
      % (database.storage_complex(), database.storage_bytes()))
dense = common.NY * common.NZ
print("  dense per-frequency = %d ; 16-frequency = %d complex scalars"
      % (dense, 16 * dense))
print("  storage ratio dense/separable = %.1fx"
      % (16 * dense / database.storage_complex()))

print("\nALL GATE TESTS PASSED")
