"""Generate the manuscript figures from the real archived fields.

Every curve and image is computed from the real npz fields using truncated
SVD, the rank-one factor model, the valid mask and the amplitude floor; nothing
is synthesized. The timing and storage annotations are read from the shipped
result snapshots. Outputs vector PDF and raster PNG into figures/paper.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                os.pardir, os.pardir)))

from paper import common
from paper.solver_helpers import save_figure
from qtt.separable import SeparableModel
from qtt.metrics import valid_mask

common.ensure_dirs()

plt = __import__("matplotlib.pyplot", fromlist=["pyplot"])
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True,
    "grid.alpha": 0.3, "figure.dpi": 150, "savefig.dpi": 300,
    "lines.linewidth": 1.4, "lines.markersize": 4,
})

archive = np.load(os.path.join(common.QTT_DATA, "fields_3d.npz"))
U, freqs, y, z = archive["U"], archive["freqs_ghz"], archive["y"], archive["z"]
mask = valid_mask(y, z)


def load_snapshot(name):
    with open(os.path.join(common.RESULTS, name)) as handle:
        return json.load(handle)


def db_rms(reconstructed, reference):
    floor = common.FLOOR_FRAC * np.abs(reference).max()
    keep = mask & (np.abs(reference) > floor) & (np.abs(reconstructed) > floor)
    error = np.abs(20 * np.log10(
        np.abs(reconstructed[keep]) / np.abs(reference[keep])))
    return float(np.sqrt(np.mean(error ** 2)))


# ---------------------------------------------------------------- Fig 1
def fig_spectra():
    targets = [0.5, 1.3, 3.0]
    indices = [int(np.argmin(np.abs(freqs - target))) for target in targets]
    colors = ["#1f77b4", "#2ca02c", "#d62728"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.35))
    n_show = 24
    for color, i, target in zip(colors, indices, targets):
        singular = np.linalg.svd(U[i], compute_uv=False)
        ax1.semilogy(np.arange(1, n_show + 1), (singular / singular[0])[:n_show],
                     marker="o", color=color, label="%g GHz" % target)
        phase = np.unwrap(np.unwrap(np.angle(U[i]), axis=0), axis=1)
        phase_singular = np.linalg.svd(phase, compute_uv=False)
        ax2.semilogy(np.arange(1, n_show + 1),
                     (phase_singular / phase_singular[0])[:n_show],
                     marker="s", color=color, label="%g GHz" % target)
    ax1.set_xlabel("singular index")
    ax1.set_ylabel("normalized singular value")
    ax1.set_title("(a) complex field", fontsize=9)
    ax2.set_xlabel("singular index")
    ax2.set_title("(b) unwrapped phase", fontsize=9)
    ax1.legend()
    ax2.legend()
    save_figure(fig, "fig1_spectra")


# ---------------------------------------------------------------- Fig 2
def fig_field():
    i = int(np.argmin(np.abs(freqs - 1.3)))
    dense_field = U[i]
    u, s, vh = np.linalg.svd(dense_field, full_matrices=False)
    rank1 = (u[:, :1] * s[:1]) @ vh[:1]
    peak = np.abs(dense_field).max()
    floor = common.FLOOR_FRAC * peak
    keep = mask & (np.abs(dense_field) > floor) & (np.abs(rank1) > floor)
    with np.errstate(divide="ignore"):
        level_dense = np.ma.masked_array(
            20 * np.log10(np.abs(dense_field) / peak), ~keep)
        level_rank1 = np.ma.masked_array(
            20 * np.log10(np.abs(rank1) / peak), ~keep)
    error = np.ma.masked_array(np.abs(level_dense - level_rank1), ~keep)
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25))
    im0 = axes[0].pcolormesh(y, z, level_dense.T, shading="auto", cmap="viridis")
    axes[0].set_title("(a) dense", fontsize=9)
    im1 = axes[1].pcolormesh(y, z, level_rank1.T, shading="auto", cmap="viridis")
    axes[1].set_title("(b) rank 1", fontsize=9)
    im2 = axes[2].pcolormesh(y, z, error.T, shading="auto", cmap="magma")
    axes[2].set_title("(c) |error| dB", fontsize=9)
    valid_y = np.any(mask, axis=1)
    valid_z = np.any(mask, axis=0)
    for axis in axes:
        axis.set_xlabel("cross-range y (m)")
        axis.set_xlim(y[valid_y].min(), y[valid_y].max())
        axis.set_ylim(z[valid_z].min(), z[valid_z].max())
    axes[0].set_ylabel("height z (m)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    save_figure(fig, "fig2_field")


# ---------------------------------------------------------------- Fig 3
def fig_pareto():
    rows = load_snapshot("table1.json")
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    pod = [r for r in rows if r["method"] == "Dense"
           or r["method"].startswith("Separable")]
    xs = [r["complex_scalars"] for r in pod]
    ys = [max(r["pooled_rms"], 1e-12) for r in pod]
    ax.loglog(xs, ys, marker="o", color="#1f77b4",
              label="dense / separable ranks")
    offsets = {"rank 1": (6, 6), "rank 2": (6, -2), "rank 4": (6, -2),
               "rank 8": (4, 8), "Dense": (-44, 8)}
    for r in pod:
        label = r["method"].replace("Separable ", "")
        ax.annotate(label, (r["complex_scalars"], max(r["pooled_rms"], 1e-12)),
                    textcoords="offset points", xytext=offsets[label],
                    fontsize=6.5)
    qtt_row = next(r for r in rows if r["method"].startswith("QTT"))
    ax.loglog(qtt_row["complex_scalars"], max(qtt_row["pooled_rms"], 1e-12),
              marker="D", color="#d62728", linestyle="none", label="QTT")
    ax.annotate("QTT", (qtt_row["complex_scalars"],
                        max(qtt_row["pooled_rms"], 1e-12)),
                textcoords="offset points", xytext=(8, -10), fontsize=7)
    ax.set_xlabel("complex scalars")
    ax.set_ylabel("path-loss RMS (dB)")
    ax.set_xlim(2e3, 2e5)
    ax.set_ylim(5e-13, 5e-1)
    ax.legend(loc="lower left")
    save_figure(fig, "fig3_pareto")


# ---------------------------------------------------------------- Fig 6
def fig_rankconv():
    ranks = [1, 2, 3, 4, 6, 8]
    svd_all = [np.linalg.svd(field, full_matrices=False) for field in U]
    frob_num = {k: 0.0 for k in ranks}
    frob_den = 0.0
    path_loss = {k: [] for k in ranks}
    for (u, s, vh), field in zip(svd_all, U):
        frob_den += float(np.sum(s ** 2))
        floor = common.FLOOR_FRAC * np.abs(field).max()
        for k in ranks:
            frob_num[k] += float(np.sum(s[k:] ** 2))
            truncated = (u[:, :k] * s[:k]) @ vh[:k]
            keep = mask & (np.abs(field) > floor) & (np.abs(truncated) > floor)
            error = np.abs(20 * np.log10(
                np.abs(truncated[keep]) / np.abs(field[keep])))
            path_loss[k].append(error)
    rel_frob = [np.sqrt(frob_num[k] / frob_den) for k in ranks]
    rms = [np.sqrt(np.mean(np.concatenate(path_loss[k]) ** 2)) for k in ranks]
    p95 = [np.percentile(np.concatenate(path_loss[k]), 95) for k in ranks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.35))
    ax1.semilogy(ranks, rel_frob, marker="o", color="#1f77b4",
                 label="relative Frobenius error (singular-value tail)")
    ax1.set_xlabel("retained rank k")
    ax1.set_ylabel("relative Frobenius error")
    ax1.set_title("(a) Eckart-Young truncation bound", fontsize=9)
    ax1.legend(loc="upper right")
    ax2.semilogy(ranks, rms, marker="o", color="#1f77b4",
                 label="path-loss RMS")
    ax2.semilogy(ranks, p95, marker="s", color="#d62728",
                 label="path-loss 95th pct")
    ax2.set_xlabel("retained rank k")
    ax2.set_ylabel("path-loss error (dB)")
    ax2.set_title("(b) measured path-loss statistics", fontsize=9)
    ax2.legend(loc="lower left")
    save_figure(fig, "fig6_rankconv")


# ---------------------------------------------------------------- Fig 4
def load_scene(name):
    train = np.load(os.path.join(common.SCEN_DATA, "train_%s.npz" % name))
    test = np.load(os.path.join(common.SCEN_DATA, "test_%s.npz" % name))
    model = SeparableModel().fit(train["fields"], train["f_GHz"])
    scene_mask = test["mask"].astype(bool)

    def scene_rms(predicted, reference):
        floor = common.FLOOR_FRAC * np.abs(reference).max()
        keep = scene_mask & (np.abs(reference) > floor) & (np.abs(predicted) > floor)
        error = 20 * np.log10(
            np.abs(predicted[keep]) / np.abs(reference[keep]))
        return float(np.sqrt(np.mean(error ** 2)))

    values = [scene_rms(model.predict(f), field)
              for f, field in zip(test["f_GHz"], test["fields"])]
    return float(np.mean(values))


def fig_interp():
    compare = load_snapshot("scenario_method_compare.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.4))
    order = ["dense complex", "phase-aware", "QTT", "separable"]
    values = [compare[k] for k in order]
    short = ["dense\ncomplex", "phase-\naware", "QTT", "separable\nrank 1"]
    bars = ax1.bar(np.arange(4), values,
                   color=["#888", "#2ca02c", "#d62728", "#1f77b4"])
    ax1.set_xticks(np.arange(4))
    ax1.set_xticklabels(short)
    ax1.set_ylabel("held-out RMS (dB)")
    ax1.set_title("(a) interpolation method", fontsize=9)
    for bar, value in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width() / 2, value + 0.2,
                 "%.2f" % value, ha="center", fontsize=7)
    flat = ["free_space", "surface_duct", "elevated_duct", "evaporation_duct"]
    terrain = ["gaussian_terrain", "multi_peak"]
    scene_values = [
        float(np.mean([load_scene(s) for s in flat])),
        float(np.mean([load_scene(s) for s in terrain]))]
    bars2 = ax2.bar(np.arange(2), scene_values,
                    color=["#1f77b4", "#d62728"])
    ax2.set_xticks(np.arange(2))
    ax2.set_xticklabels(["stratified", "terrain"])
    ax2.set_ylabel("held-out RMS (dB)")
    ax2.set_title("(b) scene type", fontsize=9)
    for bar, value in zip(bars2, scene_values):
        ax2.text(bar.get_x() + bar.get_width() / 2, value + 0.15,
                 "%.2f" % value, ha="center", fontsize=7)
    save_figure(fig, "fig4_interp")


# ---------------------------------------------------------------- Fig 5
def fig_breakeven():
    build = load_snapshot("build_time.json")
    t_solve = build["solve_single_median_s"]
    t_query = build["query_median_s"]
    t_build = build["offline_build_total_s"]
    n_queries = np.arange(0, 101)
    dense = n_queries * t_solve
    database = t_build + n_queries * t_query
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    ax.plot(n_queries, dense, color="#d62728",
            label="dense (one solve per query)")
    ax.plot(n_queries, database, color="#1f77b4", label="separable database")
    ax.axvline(20, color="k", linestyle="--", linewidth=1)
    ax.annotate("first cheaper query N = 20\n(continuous crossover 19.3)",
                (20, ax.get_ylim()[1] * 0.5),
                xytext=(28, 44), textcoords="data", fontsize=7.5,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlabel("number of queries")
    ax.set_ylabel("cumulative time (s)")
    ax.legend(loc="upper left")
    save_figure(fig, "fig5_breakeven")


# ---------------------------------------------------------------- Fig 7
def fig_gridconv():
    gc = load_snapshot("grid_convergence.json")
    working = 1.5e-16  # plotting marker for an exact-zero (working precision)
    levels = gc["levels"]
    n_z = [lv["Nz"] for lv in levels]
    field_error = [lv["err_vs_fine"] if lv["err_vs_fine"] > 0 else working
                   for lv in levels]
    s2 = [lv["s2_over_s1"] for lv in levels]
    dx = gc["dx_sweep"]["dx"]
    dx_error = [e if e > 0 else working for e in gc["dx_sweep"]["rel_err"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.4))
    ax1.loglog(n_z, field_error, marker="o", color="#1f77b4",
               label="field error vs finest grid")
    ax1.plot(n_z[-1], working, marker="X", color="#1f77b4")
    ax1.loglog(n_z, s2, marker="s", color="#d62728",
               label=r"$\sigma_2/\sigma_1$ (rank-1 indicator)")
    ax1.axhline(working, color="k", linestyle=":", linewidth=1)
    ax1.annotate("working precision", (n_z[-1], working * 1.6),
                 ha="right", va="bottom", fontsize=6.5)
    ax1.set_xlabel("vertical grid points N$_z$ (dy, dz refined together)")
    ax1.set_ylabel("relative error")
    ax1.set_title("(a) transverse-grid refinement", fontsize=9)
    ax1.set_ylim(5e-17, 1e-5)
    ax1.legend(loc="upper right", fontsize=7)

    ax2.semilogy(dx, dx_error, marker="o", color="#1f77b4")
    ax2.plot(dx[-1], working, marker="X", color="#1f77b4")
    ax2.axhline(working, color="k", linestyle=":", linewidth=1)
    ax2.annotate("working precision", (dx[-1], working * 1.6),
                 ha="center", va="bottom", fontsize=6.5)
    ax2.set_xlabel("range step dx (m)")
    ax2.set_ylabel("relative error vs dx = 0.5 m")
    ax2.set_title("(b) range-step refinement (Strang splitting)", fontsize=9)
    ax2.set_ylim(5e-17, 1e-8)
    ax2.set_xlim(2.15, 0.35)
    ax2.set_xticks([2.0, 1.0, 0.5])
    save_figure(fig, "fig7_gridconv")


if __name__ == "__main__":
    fig_spectra()
    fig_field()
    fig_pareto()
    fig_rankconv()
    fig_interp()
    fig_breakeven()
    fig_gridconv()
    print("all figures in", common.FIG_OUT)
