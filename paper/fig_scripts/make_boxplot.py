"""Tukey box plot of point-wise path-loss error over the held-out scenarios.

For every scenario a SeparableModel is fit on the training frequencies only,
then evaluated on the five untouched test frequencies. Point-wise dB errors use
the same valid mask and amplitude floor as the production metrics. All values
are computed here; nothing is hard-coded. Outputs vector PDF and PNG.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common
from paper.solver_helpers import save_figure
from qtt.separable import SeparableModel

plt = __import__("matplotlib.pyplot", fromlist=["pyplot"])

SCENARIOS = [
    ("free_space", "free"), ("surface_duct", "surface"),
    ("elevated_duct", "elevated"), ("evaporation_duct", "evap."),
    ("gaussian_terrain", "gauss. terrain"), ("multi_peak", "multi-peak")]


def point_errors(name):
    train = np.load(os.path.join(common.SCEN_DATA, "train_%s.npz" % name))
    test = np.load(os.path.join(common.SCEN_DATA, "test_%s.npz" % name))
    model = SeparableModel().fit(train["fields"], train["f_GHz"])
    scene_mask = test["mask"]
    errors = []
    for i, f in enumerate(test["f_GHz"]):
        reference = test["fields"][i]
        reconstructed = model.predict(float(f))
        amplitude = np.abs(reference)
        floor = amplitude.max() * common.FLOOR_FRAC
        keep = (amplitude > floor) & (np.abs(reconstructed) > floor) & scene_mask
        db = 20.0 * np.log10(
            np.abs(reconstructed[keep]) / np.abs(reference[keep]))
        errors.append(np.abs(db))
    return np.concatenate(errors)


distributions, labels, summary = [], [], []
for name, label in SCENARIOS:
    errors = point_errors(name)
    distributions.append(errors)
    labels.append(label)
    q1, median, q3 = [np.percentile(errors, p) for p in (25, 50, 75)]
    summary.append((label, len(errors), q1, median, q3))

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.dpi": 300})
fig, ax = plt.subplots(figsize=(3.5, 2.9))
bp = ax.boxplot(distributions, tick_labels=labels, showfliers=True,
                widths=0.55, patch_artist=True,
                medianprops=dict(color="black", linewidth=1.3),
                flierprops=dict(marker=".", markersize=3, alpha=0.5),
                boxprops=dict(linewidth=1.0),
                whiskerprops=dict(linewidth=1.0),
                capprops=dict(linewidth=1.0))
for i in (4, 5):
    bp["boxes"][i].set_facecolor("#f4cccc")
for i in range(4):
    bp["boxes"][i].set_facecolor("#cfe2f3")
ax.set_ylabel("point-wise |path-loss error| (dB)")
ax.set_xticklabels(labels, rotation=28, fontsize=7.5)
ax.set_title("Held-out error distribution", fontsize=9)

save_figure(fig, "fig9_boxplot")
for label, n, q1, median, q3 in summary:
    print("%15s n=%5d  Q1=%.4f median=%.4f Q3=%.4f"
          % (label, n, q1, median, q3))
