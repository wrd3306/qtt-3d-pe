"""Constructors and metric helpers shared by the paper scripts.

These thin wrappers keep the physical configuration in one place and return
fully built solver objects, so the figure and verification scripts read as a
sequence of scientific operations rather than boilerplate.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper import common
from solver.propagator import PE3D
from solver.medium import StandardAtmosphere
from solver.antenna import gaussian_aperture


def standard_atmosphere():
    """The manuscript's standard modified-refractivity atmosphere."""
    return StandardAtmosphere(M0=common.M0, slope_M_per_m=common.SLOPE_M_PER_M)


def build_problem(f_ghz, operator="pade22", atmosphere=True, terrain=None,
                  dx_m=None, dy_m=None, dz_m=None, ny=None, nz=None):
    """Construct a PE3D solver under the manuscript grid and sponge settings."""
    return PE3D(
        f_GHz=f_ghz,
        dx_m=common.DX_M if dx_m is None else dx_m,
        dy_m=common.DY_M if dy_m is None else dy_m,
        dz_m=common.DZ_M if dz_m is None else dz_m,
        Ny=common.NY if ny is None else ny,
        Nz=common.NZ if nz is None else nz,
        y_max_m=common.Y_MAX_M, z_max_m=common.Z_MAX_M,
        ground="horizontal", operator=operator,
        n_profile=standard_atmosphere() if atmosphere else None,
        terrain=terrain,
        sponge_top_m=common.SPONGE_TOP_M, sponge_y_m=common.SPONGE_Y_M,
        sponge_strength=common.SPONGE_STRENGTH)


def gaussian_start(prob, sigma_y=None, sigma_z=None, z0=None):
    """Build the Gaussian aperture field on the solver's physical grid."""
    return gaussian_aperture(
        prob.y_phys, prob.z_phys,
        y0=0.0, z0=common.Z0_M if z0 is None else z0,
        sigma_y=common.SIGMA_Y_M if sigma_y is None else sigma_y,
        sigma_z=common.SIGMA_Z_M if sigma_z is None else sigma_z,
        tilt_deg=0.0, k0=prob.k0)


def solve_to_range(f_ghz, operator="pade22", x_end_m=None, atmosphere=True,
                   terrain=None, **kwargs):
    """Run one end-to-end problem and return the terminal complex field."""
    prob = build_problem(f_ghz, operator=operator, atmosphere=atmosphere,
                         terrain=terrain, **kwargs)
    prob.initialize(gaussian_start(prob))
    prob.run(common.X_END_M if x_end_m is None else x_end_m)
    return prob.field()


def singular_ratio(field):
    """Return the second-to-first singular-value ratio of a cross-section field."""
    s = np.linalg.svd(field, compute_uv=False)
    return float(s[1] / s[0])


def path_loss_rms(reconstructed, reference, mask, floor_frac=None):
    """RMS path-loss error in dB under the valid mask and amplitude floor."""
    floor_frac = common.FLOOR_FRAC if floor_frac is None else floor_frac
    floor = floor_frac * np.abs(reference).max()
    keep = mask & (np.abs(reference) > floor) & (np.abs(reconstructed) > floor)
    error = np.abs(20.0 * np.log10(
        np.abs(reconstructed[keep]) / np.abs(reference[keep])))
    return float(np.sqrt(np.mean(error ** 2)))


def save_figure(fig, name):
    """Save a figure as vector PDF and 300 dpi PNG in the paper figure folder."""
    common.ensure_dirs()
    fig.tight_layout()
    fig.savefig(os.path.join(common.FIG_OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(common.FIG_OUT, name + ".png"), bbox_inches="tight",
                dpi=300)
    plt.close(fig)
    print("saved", name)
