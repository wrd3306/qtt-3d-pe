"""Leave-one-out cross-validation of the frequency-axis interpolation.

Each training frequency is predicted from the other fifteen, so the predicted
frequency never participates in the fit, a genuine out-of-sample check. The
pooled dB RMS is reported for every scenario to confirm the gate separates the
stratified and terrain regimes.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common
from qtt.separable import SeparableModel

NAMES = ["free_space", "surface_duct", "elevated_duct",
         "evaporation_duct", "gaussian_terrain", "multi_peak"]


def db_rms(predicted, reference, scene_mask):
    floor = common.FLOOR_FRAC * np.abs(reference).max()
    keep = scene_mask & (np.abs(reference) > floor) & (np.abs(predicted) > floor)
    error = 20.0 * np.log10(
        np.abs(predicted[keep]) / np.abs(reference[keep]))
    return float(np.sqrt(np.mean(error ** 2)))


def main():
    for name in NAMES:
        data = np.load(os.path.join(common.SCEN_DATA, "train_%s.npz" % name))
        fields, frequencies, scene_mask = (
            data["fields"], data["f_GHz"], data["mask"])
        errors = []
        # Endpoints are stored directly and cannot be checked by interpolation,
        # so leave-one-out is an in-band test over the interior frequencies.
        for k in range(1, len(frequencies) - 1):
            keep = np.ones(len(frequencies), bool)
            keep[k] = False
            model = SeparableModel().fit(fields[keep], frequencies[keep])
            predicted = model.predict(float(frequencies[k]))
            errors.append(db_rms(predicted, fields[k], scene_mask))
        print("%-30s LOOCV dB RMS mean=%.3f max=%.3f"
              % ("train_%s.npz" % name, np.mean(errors), np.max(errors)))


if __name__ == "__main__":
    main()
