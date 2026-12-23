"""Prediction-versus-measurement figure for the wide-angle coupling.

Every value is recomputed here: the analytic Gaussian spectral moment, the
discrete FFT angular-spectrum moment, and the measured terminal ratio from a
real Padé[2/2] PE solve. No value is hard-coded. The leading-order SVD
prediction applies the derived factor of two. Outputs vector PDF and PNG.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common
from paper.solver_helpers import build_problem, gaussian_start, save_figure

plt = __import__("matplotlib.pyplot", fromlist=["pyplot"])
common.ensure_dirs()


def measured_ratio(f_ghz):
    prob = build_problem(f_ghz)
    prob.initialize(gaussian_start(prob))
    prob.run(common.X_END_M)
    singular = np.linalg.svd(prob.field(), compute_uv=False)
    return float(singular[1] / singular[0])


def analytic_moment(f_ghz):
    k0 = common.wavenumber(f_ghz)
    return common.X_END_M / (
        16.0 * common.SIGMA_Y_M ** 2 * common.SIGMA_Z_M ** 2 * k0 ** 3)


def discrete_moment(f_ghz):
    prob = build_problem(f_ghz)
    start = gaussian_start(prob)
    extended = prob._extend(start)
    angular = np.fft.fft2(extended)
    power = np.abs(angular) ** 2
    weight = power / power.sum()
    ky = prob.y
    kz = np.fft.fftfreq(prob.N_ext, d=prob.dz) * 2.0 * np.pi
    qy = (ky ** 2 / prob.k0 ** 2)[:, None]
    qz = (kz ** 2 / prob.k0 ** 2)[None, :]
    return prob.k0 * common.X_END_M / 4.0 * float(
        np.sum(weight * qy * qz))


frequencies = common.FREQS_3
analytic = np.array([analytic_moment(f) for f in frequencies])
discrete = np.array([discrete_moment(f) for f in frequencies])
measured = np.array([measured_ratio(f) for f in frequencies])
prediction = 2.0 * analytic

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.dpi": 300, "lines.linewidth": 1.4,
                     "lines.markersize": 5})
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.9))

x = np.arange(3)
bar_w = 0.26
ax_a.bar(x - bar_w, analytic, bar_w, label="moment (14)", color="#1f77b4")
ax_a.bar(x, prediction, bar_w, label="leading-order (18)", color="#2ca02c")
ax_a.bar(x + bar_w, measured, bar_w, label="measured", color="#d62728")
ax_a.set_yscale("log")
ax_a.set_xticks(x)
ax_a.set_xticklabels(["0.5", "1.3", "3.0"])
ax_a.set_xlabel("frequency (GHz)")
ax_a.set_ylabel(r"$\sigma_2/\sigma_1$")
ax_a.set_title("(a) moment, prediction and measured", fontsize=9)
ax_a.legend(fontsize=7)

ax_b.loglog(prediction, measured, "o", color="#d62728",
            label="three frequencies")
limits = [5e-8, 5e-5]
ax_b.loglog(limits, limits, "-", color="k", label="leading-order prediction")
ax_b.set_xlabel("predicted " + r"$\sigma_2/\sigma_1$")
ax_b.set_ylabel("measured " + r"$\sigma_2/\sigma_1$")
ax_b.set_title("(b) measured against prediction", fontsize=9)
ax_b.legend(fontsize=7.5)

save_figure(fig, "fig8_prediction")
print("moment/discrete:", np.round(analytic / discrete, 3))
print("predicted/measured:", np.round(prediction / measured, 4))
print("relative error (%):",
      np.round(100 * np.abs(prediction - measured) / measured, 2))
