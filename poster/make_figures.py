#!/usr/bin/env python3
"""Generate publication-grade, high-clarity figures for the CosmoGold Paris
academic poster (poster/figs/) and 2-slide flash talk (slides/figs/).

All figures are regenerated directly from the verified source data products
used in Xu et al. (2026) with unified, colorblind-friendly styling and
presentation-sized typography.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from getdist import loadMCSamples
from getdist.plots import get_single_plotter

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from flamingo_mock.powerspectra import sigma_dl_auto_binned, sigma_dl_cross_binned
from hilc_prescriptions import ILC

POSTER_FIGS = ROOT / "poster" / "figs"
SLIDE_FIGS = ROOT / "slides" / "figs"
POSTER_FIGS.mkdir(parents=True, exist_ok=True)
SLIDE_FIGS.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Data paths (verified)
# ---------------------------------------------------------------------------
PAPER_FIGS = ROOT / "paper" / "figs"
KERNELS_NPZ = Path("/home/lxu/scratch/tsz_cnc_paper_plots/kernel_analysis/kernels2d_data.npz")
NOISE_JSON = Path("/home/lxu/scratch/tsz_cnc_paper_plots/kernel_analysis/noise_curve.json")
PS_MC_DIR = Path("/rds/rds-lxu/JXPaint_validation/ps_from_painted_maps")
CNC_MC_NPZ = Path("/scratch/scratch-lxu/flamingo_repo/data/nb43_painted_cnc_z.npz")
CHAIN_ROOT = Path("/scratch/scratch-lxu/neuralsz/artifacts/posteriors/paper_wide_sz_prior_20261023")
SZIFI_ROOT = Path("/rds/rds-lxu/flamingo/integrated_maps_synthetic/szifi_homog")
PS_HILC = ILC / "ps_namaster"
COV_FULLSKY = Path(
    "/scratch/scratch-lxu/flamingo_repo/chains/l1_m9_qfrommap_asz_covariance"
    "/final/covariance/cov_trispectrum_L1_m9_customgnfw_qfrommap_fullsky_Dl_yy_binned_18.npy"
)
COV_Q5 = ROOT / "data" / "cov_trispectrum_L1_m9_ilc_q5_Dl_yy_binned_18.npy"

ELL_MIN = np.array([9, 12, 16, 21, 27, 35, 46, 60, 78, 102, 133, 173, 224, 292, 380, 494, 642, 835])
ELL_MAX_EXCL = np.array([13, 17, 22, 28, 36, 47, 61, 79, 103, 134, 174, 225, 293, 381, 495, 643, 836, 1086])

# Unified Color Palette (colorblind-friendly, crisp on white & slate)
C_NAVY = "#12263A"
C_BLUE = "#0055A4"
C_BLUE_LIGHT = "#9ECAE1"
C_CYAN = "#0088B8"
C_ORANGE = "#D95F02"
C_ORANGE_LIGHT = "#FDBF6F"
C_GREEN = "#238B45"
C_TEAL = "#009E73"
C_CORAL = "#D9536F"
C_PURPLE = "#7B3294"
C_GOLD = "#E69F00"
C_GREY_DARK = "#222222"
C_GREY_BAND = "#CFCFCF"


def set_style(base_size: float = 13.0) -> None:
    mpl.rcdefaults()
    mpl.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "Times"],
        "text.latex.preamble": (
            r"\usepackage[T1]{fontenc}"
            r"\usepackage{amsmath,amssymb}"
        ),
        "font.size": base_size,
        "axes.labelsize": base_size + 2,
        "axes.titlesize": base_size + 2,
        "xtick.labelsize": base_size - 0.5,
        "ytick.labelsize": base_size - 0.5,
        "legend.fontsize": base_size - 1,
        "axes.linewidth": 1.1,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.minor.width": 0.7,
        "ytick.minor.width": 0.7,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def save_both(fig: plt.Figure, out_pdf: Path, png_preview: bool = True) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05)
    if png_preview:
        fig.savefig(out_pdf.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Wrote {out_pdf}")


# ---------------------------------------------------------------------------
# 1. Schematic copy
# ---------------------------------------------------------------------------
def copy_schematic() -> None:
    shutil.copy2(PAPER_FIGS / "fig1_joint_analysis_schematic_vertical.pdf", POSTER_FIGS / "fig1_schematic.pdf")
    shutil.copy2(PAPER_FIGS / "fig1_joint_analysis_schematic.pdf", SLIDE_FIGS / "slide1_schematic.pdf")
    print("Copied schematic PDFs.")


# ---------------------------------------------------------------------------
# 2. Kernels + Trispectrum Variance Suppression
# ---------------------------------------------------------------------------
def _hpd_levels(K: np.ndarray, fracs=(0.95, 0.68)):
    vals = np.sort(K.ravel())[::-1]
    csum = np.cumsum(vals) / vals.sum()
    return [float(vals[np.searchsorted(csum, f)]) for f in fracs] + [float(vals[0])]


def _draw_kernel_panel(ax: plt.Axes, fontsize_annot: float = 12.0) -> None:
    d = np.load(KERNELS_NPZ)
    i_ell = int(np.argmin(np.abs(d["ells"] - 500.0)))
    z, logm, snr = d["z"], np.log10(d["m_msun"]), d["snr"]

    probes = [
        (d["K_fullsky"][i_ell], C_ORANGE, r"Unmasked tSZ $C_\ell$"),
        (d["K_cnc"], C_GREEN, r"CNC ($q > 5$)"),
        (d["K_masked"][i_ell], C_BLUE, r"Masked tSZ $C_\ell$ ($q < 5$)"),
    ]
    for K, c, _ in probes:
        l95, l68, kmax = _hpd_levels(K)
        ax.contourf(z, logm, K.T, levels=[l68, kmax], colors=[c], alpha=0.40)
        ax.contour(z, logm, K.T, levels=[l95], colors=[c], linewidths=1.4)
        ax.contour(z, logm, K.T, levels=[l68], colors=[c], linewidths=1.8)

    ax.contour(z, logm, snr, levels=[5.0], colors=C_NAVY, linestyles="--", linewidths=1.6)
    ax.text(1.42, 15.05, r"$\bar{q}_m = 5$", color=C_NAVY, fontsize=fontsize_annot,
            fontweight="bold", ha="center", va="bottom")

    ax.set_xscale("log")
    ax.set(xlim=(0.014, 2.3), ylim=(13.82, 16.14))
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2])
    ax.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2"])
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel(r"Redshift $z$")
    ax.set_ylabel(r"$\log_{10}[M_{500\mathrm{c}} / M_\odot]$")

    # Direct clean legend inside top
    ax.text(0.03, 0.965, r"$\blacksquare$ Unmasked tSZ $C_\ell$ ($\ell=500$)", transform=ax.transAxes,
            ha="left", va="top", color=C_ORANGE, fontsize=fontsize_annot, fontweight="bold")
    ax.text(0.03, 0.88, r"$\blacksquare$ CNC ($q > 5$)", transform=ax.transAxes,
            ha="left", va="top", color=C_GREEN, fontsize=fontsize_annot, fontweight="bold")
    ax.text(0.03, 0.795, r"$\blacksquare$ Masked tSZ $C_\ell$ ($q < 5$)", transform=ax.transAxes,
            ha="left", va="top", color=C_BLUE, fontsize=fontsize_annot, fontweight="bold")


def make_kernels_and_variance() -> None:
    # Poster 2-panel version
    set_style(12.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.05, wspace=0.08)

    _draw_kernel_panel(ax1, fontsize_annot=11.5)
    ax1.set_title(r"(a) Halo Populations Probed ($\ell = 500$)", fontweight="bold", pad=8)

    # Panel (b): Trispectrum-to-Gaussian ratio from noise_curve.json
    nd = json.load(open(NOISE_JSON))
    ells = np.asarray(nd["ell_centers"], dtype=float)
    d_ell = np.asarray(nd["delta_ell"], dtype=float)

    def _ratio(cl_key: str, t_key: str, fsky: float):
        cl = np.asarray(nd[cl_key], dtype=float)
        Tbb = np.asarray(nd[t_key], dtype=float)
        sig_g = np.sqrt(2.0 * cl**2 / ((2.0 * ells + 1.0) * d_ell * fsky))
        sig_t = np.sqrt(Tbb / (4.0 * np.pi * fsky))
        return sig_t / sig_g

    r_tot = _ratio("cl_total", "T_bb_total", 1.0)
    r_q20 = _ratio("cl_masked_q20", "T_bb_masked_q20", float(nd["fsky"]["20"]))
    r_q10 = _ratio("cl_masked_q10", "T_bb_masked_q10", float(nd["fsky"]["10"]))
    r_q5 = _ratio("cl_masked_q5", "T_bb_masked_q5", float(nd["fsky"]["5"]))

    ax2.axhspan(1.0, 220.0, color="#FDEBD0", alpha=0.35, zorder=0)
    ax2.axhspan(0.01, 1.0, color="#D6EAF8", alpha=0.35, zorder=0)
    ax2.axhline(1.0, color="0.35", lw=1.2, ls="--", zorder=1)

    ax2.loglog(ells, r_tot, color=C_GREY_DARK, lw=2.8, label=r"Unmasked (total)")
    ax2.loglog(ells, r_q20, color=C_CORAL, lw=2.2, label=r"$q_{\mathrm{cat}} = 20$")
    ax2.loglog(ells, r_q10, color=C_GREEN, lw=2.2, label=r"$q_{\mathrm{cat}} = 10$")
    ax2.loglog(ells, r_q5, color=C_BLUE, lw=2.8, label=r"$q_{\mathrm{cat}} = 5$ (baseline)")

    ax2.text(3.2, 132.0, r"Trispectrum-dominated ($\sigma^{\mathrm{T}} > \sigma^{\mathrm{G}}$)",
             color="#9C4A1A", fontsize=10.5, ha="left", va="top")
    ax2.text(14.0, 0.022, r"Gaussian-like ($\sigma^{\mathrm{T}} < \sigma^{\mathrm{G}}$)",
             color=C_BLUE, fontsize=10.5, ha="left", va="bottom")

    # Suppression arrow at ell ~ 40
    idx40 = int(np.argmin(np.abs(ells - 40.0)))
    ax2.annotate(
        "", xy=(ells[idx40], r_q5[idx40] * 1.18), xytext=(ells[idx40], r_tot[idx40] * 0.85),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=2.0),
    )
    ax2.text(ells[idx40] * 1.18, np.sqrt(r_tot[idx40] * r_q5[idx40]) * 1.25,
             r"$\sim\!100\times$ lower" + "\n" + r"$\sigma^{\mathrm{T}}/\sigma^{\mathrm{G}}$",
             color=C_BLUE, fontsize=10.5, fontweight="bold", ha="left", va="center")

    ax2.set_xlim(ells.min(), ells.max())
    ax2.set_ylim(0.014, 175)
    ax2.set_xlabel(r"Multipole $\ell$")
    ax2.set_ylabel(r"Trispectrum / Gaussian error, $\sigma_\ell^{\mathrm{T}} / \sigma_\ell^{\mathrm{G}}$")
    ax2.set_title(r"(b) Non-Gaussian Covariance Suppression", fontweight="bold", pad=8)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="0.8", fontsize=10.5)

    save_both(fig, POSTER_FIGS / "fig2_kernels_and_variance.pdf")

    # Slide 1 standalone big-font kernel plot
    set_style(14.5)
    fig, ax = plt.subplots(figsize=(5.5, 4.1), layout="constrained")
    _draw_kernel_panel(ax, fontsize_annot=13.5)
    ax.set_title(r"Masking Splits the Halo Population ($\ell = 500$)", fontweight="bold", pad=8)
    save_both(fig, SLIDE_FIGS / "slide1_kernels.pdf")


# ---------------------------------------------------------------------------
# 3. Correlation Matrix (Full sky vs Masked q>5)
# ---------------------------------------------------------------------------
def make_corrmat() -> None:
    set_style(12.5)
    ell_mc = np.load(PS_MC_DIR / "ell_eff.npy")
    sel = ell_mc > 100.0
    dl_full = np.load(PS_MC_DIR / "Dl_binned_fullsky_signal_only_all1000.npy")[:, sel]
    dl_mask = np.load(PS_MC_DIR / "Dl_binned_masked_signal_only_all1000.npy")[:, sel]
    cnc = np.load(CNC_MC_NPZ)
    N_z = cnc["N_z"]
    z_c = cnc["z_centres"]
    ells = ell_mc[sel]
    nz, ne = N_z.shape[1], ells.size

    def _corr(a, b):
        d = np.hstack([a, b])
        c = np.cov(d, rowvar=False, ddof=1)
        s = np.sqrt(np.diag(c))
        return c / np.outer(s, s)

    c_full = _corr(N_z, dl_full)
    c_mask = _corr(N_z, dl_mask)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), layout="constrained")
    z_idx = [0, 3, 6]
    l_idx = [0, 3, 6, 8]
    ticks = z_idx + [nz + k for k in l_idx]
    labels = [rf"$z={z_c[i]:.2f}$" for i in z_idx] + [rf"$\ell={ells[k]:.0f}$" for k in l_idx]

    for ax, corr, title, badge in [
        (axes[0], c_full, r"(a) Unmasked tSZ PS + CNC", r"Strong off-diag.\ \& cross-corr.\ ($\sim\!0.25$)"),
        (axes[1], c_mask, r"(b) Masked ($q > 5$) tSZ PS + CNC", r"Nearly diagonal \& independent!"),
    ]:
        im = ax.imshow(corr, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal", interpolation="nearest")
        b = nz - 0.5
        ax.axhline(b, color="k", lw=1.4)
        ax.axvline(b, color="k", lw=1.4)
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=10.5)
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels, fontsize=10.5)
        ax.set_title(title, fontweight="bold", pad=8)
        # Subtle block tags
        ax.text(0.24, 0.04, r"CNC $N(z)$", transform=ax.transAxes, ha="center", va="bottom",
                fontsize=10.5, fontweight="bold", color=C_NAVY,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.82))
        ax.text(0.76, 0.04, r"Cross-block", transform=ax.transAxes, ha="center", va="bottom",
                fontsize=10.5, fontweight="bold", color=C_NAVY,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.82))
        ax.text(0.5, -0.24, badge, transform=ax.transAxes, ha="center", va="top",
                fontsize=11, color=C_BLUE if "Masked" in title else C_ORANGE, fontweight="bold")

    cbar = fig.colorbar(im, ax=axes, shrink=0.88, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1])
    cbar.set_label("Correlation coefficient", fontsize=12)
    save_both(fig, POSTER_FIGS / "fig3_corrmat.pdf")


# ---------------------------------------------------------------------------
# 4. MCMC Parameters of Interest ONLY: (Om, s8) Signal-only, (Om, s8) FG, (A_CIB, A_IR) FG
# ---------------------------------------------------------------------------
def _load_chain(subdir: str):
    s = loadMCSamples(str(CHAIN_ROOT / subdir / "chain"), settings={"ignore_rows": 0.3})
    p = s.getParams()
    s.addDerived(p.sigma_8 * np.sqrt(p.Omega_m / 0.3), name="S8", label=r"S_8")
    return s


def _plot_2d_contours(ax: plt.Axes, samples_list, param_x: str, param_y: str,
                      colors, alphas, zorders) -> None:
    """Draw smooth 68% and 95% GetDist 2D contours directly onto a matplotlib Axes."""
    for s, col, alpha, zo in zip(samples_list, colors, alphas, zorders):
        dens = s.get2DDensityGridData(param_x, param_y, meanlikes=False)
        levels = sorted(dens.getContourLevels(contours=[0.68, 0.95]))
        # 95% filled + outline
        ax.contourf(dens.x, dens.y, dens.P, levels=[levels[0], dens.P.max() * 1.1],
                    colors=[col], alpha=alpha * 0.38, zorder=zo)
        # 68% filled
        ax.contourf(dens.x, dens.y, dens.P, levels=[levels[1], dens.P.max() * 1.1],
                    colors=[col], alpha=alpha * 0.72, zorder=zo + 0.1)
        # Crisp contour lines
        ax.contour(dens.x, dens.y, dens.P, levels=levels, colors=[col, col],
                   linewidths=[1.5, 2.0], zorder=zo + 0.2)


def make_mcmc_figures() -> None:
    s_cnc = _load_chain("case03_cnc_only_real1")
    s_jfs_sig = _load_chain("case06_combine_fullsky_signal_cnc_real1")
    s_jmk_sig = _load_chain("case07_combine_masked_signal_cnc_real1")
    s_jfs_fg = _load_chain("case08_combine_fullsky_fg_cnc_real1")
    s_jmk_fg = _load_chain("case09_combine_masked_fg_cnc_real1")

    for mode, out_path, figsize, fsize in [
        ("poster", POSTER_FIGS / "fig4_mcmc_params_of_interest.pdf", (11.6, 4.05), 12.5),
        ("slide", SLIDE_FIGS / "slide1_contours_3panel.pdf", (11.2, 4.15), 14.0),
    ]:
        set_style(fsize)
        fig, axes = plt.subplots(1, 3, figsize=figsize, layout="constrained")
        fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.05, wspace=0.06)

        # Panel (a): Signal-only (Omega_m, sigma_8)
        ax = axes[0]
        _plot_2d_contours(
            ax,
            [s_cnc, s_jfs_sig, s_jmk_sig],
            "Omega_m", "sigma_8",
            [C_GREEN, C_CORAL, C_PURPLE],
            [0.85, 0.75, 0.92],
            [2, 3, 5],
        )
        ax.axvline(0.310, color="#C0392B", ls="--", lw=1.1, zorder=8)
        ax.axhline(0.780, color="#C0392B", ls="--", lw=1.1, zorder=8)
        ax.plot(0.310, 0.780, "*", color="#C0392B", ms=11, zorder=9)
        ax.set_xlim(0.255, 0.362)
        ax.set_ylim(0.722, 0.892)
        ax.set_yticks([0.74, 0.78, 0.82, 0.86])
        ax.set_xlabel(r"$\Omega_{\mathrm{m}}$")
        ax.set_ylabel(r"$\sigma_8$")
        ax.set_title(r"(a) Signal only: Cosmology", fontweight="bold", pad=7)
        ax.text(
            0.04, 0.96,
            r"\textbf{3.2$\times$ tighter $S_8$}" + "\n" + r"($2.4\times\,\Omega_{\mathrm{m}}$, $1.7\times\,\sigma_8$)",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=fsize - 1.5, color=C_PURPLE, zorder=20,
            bbox=dict(boxstyle="round,pad=0.3", fc="#F5EEF8", ec=C_PURPLE, lw=1.1, alpha=1.0),
        )

        # Panel (b): Signal + FG (Omega_m, sigma_8)
        ax = axes[1]
        _plot_2d_contours(
            ax,
            [s_cnc, s_jfs_fg, s_jmk_fg],
            "Omega_m", "sigma_8",
            [C_GREEN, C_CORAL, C_PURPLE],
            [0.85, 0.72, 0.85],
            [2, 3, 5],
        )
        ax.axvline(0.310, color="#C0392B", ls="--", lw=1.1, zorder=8)
        ax.axhline(0.780, color="#C0392B", ls="--", lw=1.1, zorder=8)
        ax.plot(0.310, 0.780, "*", color="#C0392B", ms=11, zorder=9)
        ax.set_xlim(0.255, 0.362)
        ax.set_ylim(0.722, 0.892)
        ax.set_yticks([0.74, 0.78, 0.82, 0.86])
        ax.set_xlabel(r"$\Omega_{\mathrm{m}}$")
        ax.set_ylabel(r"$\sigma_8$")
        ax.set_title(r"(b) With FG residuals: Cosmology", fontweight="bold", pad=7)
        ax.text(
            0.04, 0.96,
            r"\textbf{CNC anchors cosmology}" + "\n" + r"($S_8$ gain $\to \sim\!10\%$)",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=fsize - 1.5, color=C_NAVY, zorder=20,
            bbox=dict(boxstyle="round,pad=0.3", fc="#F4F6F7", ec="0.55", lw=1.0, alpha=1.0),
        )

        # Panel (c): Signal + FG (A_CIB, A_IR)
        ax = axes[2]
        _plot_2d_contours(
            ax,
            [s_jfs_fg, s_jmk_fg],
            "A_cib", "A_ir",
            [C_CORAL, C_PURPLE],
            [0.80, 0.95],
            [3, 5],
        )
        ax.axvline(1.0, color="#C0392B", ls="--", lw=1.1, zorder=8)
        ax.axhline(1.0, color="#C0392B", ls="--", lw=1.1, zorder=8)
        ax.plot(1.0, 1.0, "*", color="#C0392B", ms=11, zorder=9)
        ax.set_xlim(0.72, 1.28)
        ax.set_ylim(0.76, 1.28)
        ax.set_yticks([0.8, 0.9, 1.0, 1.1, 1.2])
        ax.set_xlabel(r"$A_{\mathrm{CIB}}$")
        ax.set_ylabel(r"$A_{\mathrm{IR}}$")
        ax.set_title(r"(c) With FG residuals: Foregrounds", fontweight="bold", pad=7)
        ax.text(
            0.04, 0.96,
            r"\textbf{4.9$\times$ tighter $A_{\mathrm{CIB}}$}" + "\n" + r"($2.2\times\,A_{\mathrm{IR}}$, $3.4\times\,A_{\mathrm{RS}}$)",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=fsize - 1.5, color=C_PURPLE, zorder=20,
            bbox=dict(boxstyle="round,pad=0.3", fc="#F5EEF8", ec=C_PURPLE, lw=1.1, alpha=1.0),
        )

        handles = [
            Patch(facecolor=C_GREEN, edgecolor=C_GREEN, alpha=0.75, lw=1.5),
            Patch(facecolor=C_CORAL, edgecolor=C_CORAL, alpha=0.75, lw=1.5),
            Patch(facecolor=C_PURPLE, edgecolor=C_PURPLE, alpha=0.80, lw=1.5),
            Line2D([0], [0], color="#C0392B", marker="*", ls="--", ms=10, lw=1.1),
        ]
        labels = [
            r"CNC alone",
            r"CNC + unmasked tSZ PS",
            r"CNC + masked tSZ PS ($q>5$)",
            r"Input truth",
        ]
        fig.legend(
            handles, labels, loc="outside upper center", ncol=4,
            frameon=False, fontsize=fsize - 0.5, columnspacing=1.3, handletextpad=0.5,
        )
        save_both(fig, out_path)


# ---------------------------------------------------------------------------
# 5. FLAMINGO CNC: (a) iMMF vs sciMMF CIB randomization, (b) Feedback counts
# ---------------------------------------------------------------------------
def _binned_nq(path: Path) -> np.ndarray:
    q = np.load(path)["q_opt"].astype(np.float64)
    edges = np.geomspace(5.0, 40.0, 6)
    counts, _ = np.histogram(q, bins=edges)
    return counts


def _draw_grouped_bars(ax, series, colors, labels, show_err=True):
    edges = np.geomspace(5.0, 40.0, 6)
    n_s = len(series)
    log_e = np.log(edges)
    bw = np.diff(log_e)
    w_log = 0.88 * bw / n_s
    for i, (cnt, col, lab) in enumerate(zip(series, colors, labels)):
        left = log_e[:-1] + 0.06 * bw + i * w_log
        right = left + w_log
        x0 = np.exp(left)
        width = np.exp(right) - x0
        xc = np.exp(0.5 * (left + right))
        ax.bar(x0, cnt, width=width, align="edge", color=col, alpha=0.88,
               edgecolor="white", linewidth=0.7, label=lab)
        if show_err:
            ax.errorbar(xc, cnt, yerr=np.sqrt(np.maximum(cnt, 1)), fmt="none",
                        ecolor="0.2", elinewidth=1.0, capsize=2.0, zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xticks([5, 10, 20, 40])
    ax.set_xticklabels(["5", "10", "20", "40"])
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel(r"Detection significance $q_{\mathrm{opt}}$")
    ax.set_ylabel(r"Cluster counts $N$")


def make_flamingo_cnc() -> None:
    p_immf_corr = SZIFI_ROOT / "L1_m9/catalogues/szifi_jax_splitA_immf_q5.npz"
    p_immf_rand = SZIFI_ROOT / "L1_m9_cibshuffle/catalogues/szifi_jax_splitA_immf_q5.npz"
    p_sci_corr = SZIFI_ROOT / "L1_m9/catalogues/szifi_jax_scimmf_splitA_immf_q5.npz"
    p_sci_rand = SZIFI_ROOT / "L1_m9_cibshuffle/catalogues/szifi_jax_scimmf_splitA_immf_q5.npz"
    p_fgas = SZIFI_ROOT / "fgas-8sigma/catalogues/szifi_jax_scimmf_splitA_immf_q5.npz"
    p_mstar = SZIFI_ROOT / "Mstar-1sigma/catalogues/szifi_jax_scimmf_splitA_immf_q5.npz"

    c_ic = _binned_nq(p_immf_corr)
    c_ir = _binned_nq(p_immf_rand)
    c_sc = _binned_nq(p_sci_corr)
    c_sr = _binned_nq(p_sci_rand)
    c_fg = _binned_nq(p_fgas)
    c_ms = _binned_nq(p_mstar)

    # Poster 2-panel
    set_style(12.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.25), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.05, wspace=0.08)

    _draw_grouped_bars(
        ax1,
        [c_ic, c_ir, c_sc, c_sr],
        [C_NAVY, C_CORAL, C_GREEN, C_CYAN],
        [
            rf"iMMF correlated ($N={c_ic.sum():,}$)",
            rf"iMMF rand.\ CIB ($N={c_ir.sum():,}$, $+20\%$)",
            rf"sciMMF correlated ($N={c_sc.sum():,}$)",
            rf"sciMMF rand.\ CIB ($N={c_sr.sum():,}$, $+4\%$)",
        ],
    )
    ax1.set_title(r"(a) Correlated-CIB Test: iMMF vs.\ sciMMF", fontweight="bold", pad=8)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="0.82", fontsize=9.8)
    ax1.set_ylim(0, 2250)

    _draw_grouped_bars(
        ax2,
        [c_sc, c_fg, c_ms],
        [C_NAVY, C_ORANGE, C_BLUE],
        [
            rf"Fiducial L1\_m9 ($N={c_sc.sum():,}$)",
            rf"$f_{{\mathrm{{gas}}}}-8\sigma$ ($N={c_fg.sum():,}$, $-14\%$)",
            rf"$M_\star-1\sigma$ ($N={c_ms.sum():,}$, $+5\%$)",
        ],
    )
    ax2.set_title(r"(b) sciMMF Counts Under Baryonic Feedback", fontweight="bold", pad=8)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="0.82", fontsize=10.5)
    ax2.set_ylim(0, 2250)
    save_both(fig, POSTER_FIGS / "fig5_flamingo_cnc.pdf")

    # Slide 2 compact CNC feedback bar chart
    set_style(14.0)
    fig, ax = plt.subplots(figsize=(5.1, 3.3), layout="constrained")
    _draw_grouped_bars(
        ax,
        [c_sc, c_fg, c_ms],
        [C_NAVY, C_ORANGE, C_BLUE],
        [
            rf"Fiducial ($N={c_sc.sum():,}$)",
            rf"$f_{{\mathrm{{gas}}}}-8\sigma$ ($-14\%$)",
            rf"$M_\star-1\sigma$ ($+5\%$)",
        ],
    )
    ax.set_title(r"sciMMF Cluster Counts ($q_{\mathrm{opt}} > 5$)", fontweight="bold", pad=6)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="0.82", fontsize=11.5)
    ax.set_ylim(0, 2220)
    save_both(fig, SLIDE_FIGS / "slide2_cnc_feedback.pdf")


# ---------------------------------------------------------------------------
# 6. FLAMINGO HILC Recovery & CIB Residual Stability
# ---------------------------------------------------------------------------
def _hilc_p18(run: str, deproj: str, kind: str):
    z = np.load(PS_HILC / f"{run}_{deproj}_{kind}_p18.npz", allow_pickle=True)
    return np.asarray(z["ell"], dtype=float), np.asarray(z["dl"], dtype=float)


def _hilc_truth(run: str, kind: str):
    z = np.load(PS_HILC / f"{run}_truth_{kind}.npz")
    return (
        np.asarray(z["ell"], dtype=float),
        np.asarray(z["dl"], dtype=float),
        np.asarray(z["cl_ell"], dtype=float),
        float(z["fsky_eff"]),
    )


def _hilc_resid(run: str, deproj: str, kind: str):
    z = np.load(PS_HILC / f"{run}_{deproj}_{kind}_residuals.npz")
    return np.asarray(z["dl_cib"], dtype=float), np.asarray(z["dl_cmb"], dtype=float)


def _sigma_t(kind: str) -> np.ndarray:
    p = COV_FULLSKY if kind == "total" else COV_Q5
    return np.sqrt(np.clip(np.diag(np.load(p)), 0.0, None))


def _sigma_g_cross(run: str, deproj: str, kind: str) -> np.ndarray:
    z = np.load(PS_HILC / f"{run}_{deproj}_{kind}_splitcross.npz")
    return sigma_dl_cross_binned(
        np.asarray(z["cl_11"], dtype=float),
        np.asarray(z["cl_22"], dtype=float),
        np.asarray(z["cl_12"], dtype=float),
        ELL_MIN, ELL_MAX_EXCL, float(z["fsky_eff"]),
    )


def make_flamingo_hilc_cib() -> None:
    set_style(12.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.45), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.05, wspace=0.08)

    ell, dl_truth = _hilc_truth("L1_m9", "masked")[:2]
    sel = ell >= 60.0
    es = ell[sel]
    scale = 1e12

    schemes = [
        ("nodeproj", "No deprojection", C_BLUE, "o", 0.96),
        ("deproj_cib", "CIB deproj.", C_ORANGE, "s", 0.99),
        ("deproj_cib_dbeta", r"CIB + $\delta\beta$", C_TEAL, "^", 1.01),
        ("deproj_moments", r"CIB + $\delta\beta$ + $\delta T$", C_GOLD, "D", 1.04),
    ]

    # Panel (a): q>5 masked HILC recovery + CIB residual
    ax1.loglog(es, scale * dl_truth[sel], color="k", lw=2.6, label=r"Input truth $y$ ($q>5$)", zorder=10)
    for key, lab, col, mk, xshift in schemes:
        _, dl_rec = _hilc_p18("L1_m9", key, "masked")
        sig = np.sqrt(_sigma_g_cross("L1_m9", key, "masked") ** 2 + _sigma_t("masked") ** 2)
        cib, _ = _hilc_resid("L1_m9", key, "masked")
        ell_plot = es.copy()
        ell_plot[1:-1] = es[1:-1] * xshift
        ax1.errorbar(ell_plot, scale * dl_rec[sel], yerr=scale * sig[sel], fmt=mk, color=col,
                     ms=4.8, lw=1.2, capsize=2.0, label=lab, zorder=6)
        ax1.loglog(es, scale * np.abs(cib[sel]), color=col, lw=1.7, ls="--", alpha=0.88, zorder=4)

    ax1.set_xlim(es.min(), es.max())
    ax1.set_ylim(8e-5, 25)
    ax1.set_xlabel(r"Multipole $\ell$")
    ax1.set_ylabel(r"$10^{12}\,D_\ell$")
    ax1.set_title(r"(a) Masked ($q>5$) HILC Recovery \& CIB Leakage", fontweight="bold", pad=8)

    h1, l1 = ax1.get_legend_handles_labels()
    h1.append(Line2D([0], [0], color="0.35", lw=1.7, ls="--"))
    l1.append(r"Isolated CIB residual")
    ax1.legend(h1, l1, loc="upper left", frameon=True, facecolor="white", edgecolor="0.82", fontsize=9.6)

    # Panel (b): CIB residual full-sky (solid) vs q>5 masked (dashed)
    for key, lab, col, _, _ in schemes:
        cib_tot, _ = _hilc_resid("L1_m9", key, "total")
        cib_msk, _ = _hilc_resid("L1_m9", key, "masked")
        ax2.loglog(es, scale * np.abs(cib_tot[sel]), color=col, lw=2.3, ls="-", label=lab)
        ax2.loglog(es, scale * np.abs(cib_msk[sel]), color=col, lw=2.3, ls="--")

    # Callout highlighting 59% drop for no-deproj vs invariance for CIB deproj
    idx90 = int(np.argmin(np.abs(es - 90.0)))
    c_msk_nd = scale * abs(_hilc_resid("L1_m9", "nodeproj", "masked")[0][sel][idx90])
    ax2.annotate(
        r"No deproj.: drops to $59\%$" + "\n" + r"(removes cluster-corr.\ CIB)",
        xy=(es[idx90], c_msk_nd), xytext=(220, 0.50),
        color=C_BLUE, fontsize=9.8, fontweight="bold", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.5),
    )
    idx250 = int(np.argmin(np.abs(es - 250.0)))
    c_msk_cib = scale * abs(_hilc_resid("L1_m9", "deproj_cib", "masked")[0][sel][idx250])
    ax2.annotate(
        r"CIB deproj.: masked $\approx$ full sky",
        xy=(es[idx250], c_msk_cib), xytext=(220, 1.5e-3),
        color=C_ORANGE, fontsize=10.0, fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5EB", ec=C_ORANGE, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.4),
    )

    ax2.set_xlim(es.min(), es.max())
    ax2.set_ylim(1e-4, 1.8)
    ax2.set_xlabel(r"Multipole $\ell$")
    ax2.set_ylabel(r"$10^{12}\,|D_\ell^{\mathrm{res,CIB}}|$")
    ax2.set_title(r"(b) CIB Residual: Full Sky vs.\ Masked ($q>5$)", fontweight="bold", pad=8)

    h2 = [
        Line2D([0], [0], color="0.2", lw=2.2, ls="-"),
        Line2D([0], [0], color="0.2", lw=2.2, ls="--"),
    ]
    l2 = [r"Full sky (unmasked)", r"$q > 5$ masked"]
    ax2.legend(h2, l2, loc="upper left", frameon=True, facecolor="white", edgecolor="0.82", fontsize=10.2)

    save_both(fig, POSTER_FIGS / "fig6_flamingo_hilc_cib.pdf")


# ---------------------------------------------------------------------------
# 7. FLAMINGO Baryonic Feedback HERO Figures (Poster + Slide 2)
# ---------------------------------------------------------------------------
def make_flamingo_feedback() -> None:
    ell, dl_fid_tot, cl_fid_tot, fsky_tot = _hilc_truth("L1_m9", "total")
    _, dl_fid_q5, cl_fid_q5, fsky_q5 = _hilc_truth("L1_m9", "masked")

    rel_tot = np.sqrt(sigma_dl_auto_binned(cl_fid_tot, ELL_MIN, ELL_MAX_EXCL, fsky_tot) ** 2 + _sigma_t("total") ** 2) / dl_fid_tot
    rel_q5 = np.sqrt(sigma_dl_auto_binned(cl_fid_q5, ELL_MIN, ELL_MAX_EXCL, fsky_q5) ** 2 + _sigma_t("masked") ** 2) / dl_fid_q5

    # HILC q>5 bands normalized by fiducial noiseless truth
    def _hilc_rel(deproj: str) -> np.ndarray:
        return np.sqrt(_sigma_g_cross("L1_m9", deproj, "masked") ** 2 + _sigma_t("masked") ** 2) / dl_fid_q5

    rel_hilc_nd = _hilc_rel("nodeproj")
    rel_hilc_cib = _hilc_rel("deproj_cib")
    rel_hilc_mom = _hilc_rel("deproj_moments")

    variants = [
        ("fgas-8sigma", r"$f_{\mathrm{gas}} - 8\sigma$ (Stronger AGN Feedback)"),
        ("Mstar-1sigma", r"$M_\star - 1\sigma$ (Lower Stellar Mass Calibration)"),
    ]

    # --- POSTER 2x2 HERO FIGURE: Top = Noiseless Truth, Bottom = HILC Foregrounds (ell >= 60) ---
    sel = ell >= 60.0
    es = ell[sel]

    set_style(12.5)
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.05), sharex=True, sharey=True, layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.06, wspace=0.05, hspace=0.09)

    for col_i, (run, title) in enumerate(variants):
        _, r_tot, _, _ = _hilc_truth(run, "total")
        _, r_q5, _, _ = _hilc_truth(run, "masked")
        d_tot = r_tot / dl_fid_tot - 1.0
        d_q5 = r_q5 / dl_fid_q5 - 1.0

        # Top row: Noiseless truth y (ell >= 60)
        ax = axes[0, col_i]
        ax.fill_between(es, -rel_tot[sel], rel_tot[sel], color=C_GREY_BAND, alpha=0.45, edgecolor="0.45", lw=1.0, zorder=1)
        ax.fill_between(es, -rel_q5[sel], rel_q5[sel], color=C_BLUE_LIGHT, alpha=0.58, edgecolor=C_BLUE, lw=1.1, zorder=2)
        ax.axhline(0.0, color="k", lw=1.0, zorder=3)
        ax.semilogx(es, d_tot[sel], color=C_GREY_DARK, marker="o", ms=4.8, lw=2.3, zorder=4)
        ax.semilogx(es, d_q5[sel], color=C_BLUE, marker="o", ms=5.0, lw=2.5, zorder=5)
        ax.set_xlim(es.min(), es.max())
        ax.set_ylim(-0.31, 0.31)
        ax.set_yticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
        ax.set_title(title, fontweight="bold", pad=8)
        if col_i == 0:
            ax.set_ylabel(r"Noiseless $\Delta D_\ell^{yy} / D_\ell^{yy,\mathrm{fid}}$")
            ax.text(74, -0.27, r"Unmasked $\pm 1\sigma$" + "\n" + r"(trispectrum-dominated)",
                    color="0.35", fontsize=10.2, ha="left", va="bottom")
            ax.text(280, 0.15, r"$q>5$ masked signal" + "\n" + r"exceeds $\pm 1\sigma$ band!",
                    color=C_BLUE, fontsize=10.2, fontweight="bold", ha="left", va="bottom")

        # Bottom row: HILC q>5 foreground residuals + HILC error bands (ell >= 60)
        ax = axes[1, col_i]
        ax.fill_between(es, -rel_hilc_mom[sel], rel_hilc_mom[sel], color=C_GOLD, alpha=0.35, edgecolor=C_GOLD, lw=1.0, zorder=1)
        ax.fill_between(es, -rel_hilc_cib[sel], rel_hilc_cib[sel], color=C_ORANGE, alpha=0.32, edgecolor=C_ORANGE, lw=1.0, zorder=2)
        ax.fill_between(es, -rel_hilc_nd[sel], rel_hilc_nd[sel], color=C_BLUE_LIGHT, alpha=0.45, edgecolor=C_BLUE, lw=1.0, zorder=3)
        ax.axhline(0.0, color="k", lw=1.0, zorder=4)
        ax.semilogx(es, d_tot[sel], color=C_GREY_DARK, marker="o", ms=4.5, lw=2.1, zorder=9)
        ax.semilogx(es, d_q5[sel], color=C_BLUE, marker="o", ms=4.8, lw=2.4, zorder=10)

        for deproj, col, mk, ls in [
            ("nodeproj", C_BLUE, "o", "--"),
            ("deproj_cib", C_ORANGE, "s", "--"),
            ("deproj_moments", C_GOLD, "D", ":"),
        ]:
            _, dl_rec = _hilc_p18(run, deproj, "masked")
            frac = (dl_rec - r_q5) / dl_fid_q5
            ax.semilogx(es, frac[sel], color=col, marker=mk, ms=4.2, lw=1.7, ls=ls, zorder=7)

        ax.set_xlim(es.min(), es.max())
        ax.set_ylim(-0.31, 0.31)
        ax.set_yticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
        ax.set_xlabel(r"Multipole $\ell$")
        if col_i == 0:
            ax.set_ylabel(r"Truth \& HILC Bias $/ D_\ell^{yy,\mathrm{fid}}$")
            ax.text(85, 0.22, r"$\mathrm{CIB}+\delta\beta+\delta T$: $5$--$6\times$ wider error",
                    color="#A36A00", fontsize=9.8, fontweight="bold", ha="left", va="bottom")
        else:
            ax.text(210, -0.285, r"FG residuals $\gtrsim$ statistical error" + "\n" + r"$\Rightarrow$ accurate FG modeling required",
                    color=C_ORANGE, fontsize=9.8, fontweight="bold", ha="left", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_ORANGE, lw=0.9, alpha=0.95))

    # Clean unified top legend
    def _h(col, band, mk, ls="-"):
        return (
            Line2D([0], [0], color=col, marker=mk, lw=2.2, ms=5.5, ls=ls),
            Patch(facecolor=band, edgecolor=col, lw=1.0, alpha=0.55),
        )

    handles = [
        _h(C_GREY_DARK, C_GREY_BAND, "o", "-"),
        _h(C_BLUE, C_BLUE_LIGHT, "o", "-"),
        _h(C_BLUE, C_BLUE_LIGHT, "o", "--"),
        _h(C_ORANGE, C_ORANGE, "s", "--"),
        _h(C_GOLD, C_GOLD, "D", ":"),
    ]
    labels = [
        r"Noiseless $y$: Unmasked ($\pm 1\sigma$)",
        r"Noiseless $y$: Masked $q>5$ ($\pm 1\sigma$)",
        r"HILC $q>5$ FG bias: No deproj.",
        r"HILC $q>5$ FG bias: CIB deproj.",
        r"HILC $q>5$ FG bias: CIB+$\delta\beta$+$\delta T$",
    ]
    fig.legend(
        handles, labels, loc="outside upper center", ncol=3, frameon=False,
        fontsize=10.8, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.14)},
        columnspacing=1.1, handletextpad=0.45, handlelength=2.5,
    )
    save_both(fig, POSTER_FIGS / "fig7_flamingo_feedback_hero.pdf")

    # --- SLIDE 2 HERO FIGURE: Big, crystal-clear 2-panel noiseless feedback (ell >= 60) ---
    set_style(14.5)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.15), sharex=True, sharey=True, layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.05, h_pad=0.04, wspace=0.05)

    for col_i, (run, title) in enumerate([
        ("fgas-8sigma", r"$f_{\mathrm{gas}} - 8\sigma$ (Stronger AGN)"),
        ("Mstar-1sigma", r"$M_\star - 1\sigma$ (Lower $M_\star$)"),
    ]):
        _, r_tot, _, _ = _hilc_truth(run, "total")
        _, r_q5, _, _ = _hilc_truth(run, "masked")
        d_tot = r_tot / dl_fid_tot - 1.0
        d_q5 = r_q5 / dl_fid_q5 - 1.0

        ax = axes[col_i]
        ax.fill_between(es, -rel_tot[sel], rel_tot[sel], color=C_GREY_BAND, alpha=0.48, edgecolor="0.45", lw=1.1, zorder=1)
        ax.fill_between(es, -rel_q5[sel], rel_q5[sel], color=C_BLUE_LIGHT, alpha=0.62, edgecolor=C_BLUE, lw=1.2, zorder=2)
        ax.axhline(0.0, color="k", lw=1.1, zorder=3)
        ax.semilogx(es, d_tot[sel], color=C_GREY_DARK, marker="o", ms=5.5, lw=2.6, zorder=4)
        ax.semilogx(es, d_q5[sel], color=C_BLUE, marker="o", ms=5.8, lw=2.8, zorder=5)
        ax.set_xlim(es.min(), es.max())
        ax.set_ylim(-0.31, 0.31)
        ax.set_yticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel(r"Multipole $\ell$")
        if col_i == 0:
            ax.set_ylabel(r"$\Delta D_\ell^{yy} / D_\ell^{yy,\mathrm{fid}}$")
            ax.text(74, -0.275, r"Unmasked $\pm 1\sigma$" + "\n" + r"(trispectrum variance)",
                    color="0.32", fontsize=12.0, ha="left", va="bottom")
            ax.text(260, 0.155, r"Masked $q>5$" + "\n" + r"separates feedback!",
                    color=C_BLUE, fontsize=12.2, fontweight="bold", ha="left", va="bottom")
        else:
            ax.text(74, -0.275, r"More gas in ICM $\Rightarrow$" + "\n" + r"flat $+4\%$ boost ($>1\sigma$)",
                    color=C_BLUE, fontsize=12.0, fontweight="bold", ha="left", va="bottom")

    fig.legend(
        [_h(C_GREY_DARK, C_GREY_BAND, "o", "-"), _h(C_BLUE, C_BLUE_LIGHT, "o", "-")],
        [r"Total / unmasked (noiseless $y$, $\pm 1\sigma$)", r"Cluster-masked $q>5$ (noiseless $y$, $\pm 1\sigma$)"],
        loc="outside upper center", ncol=2, frameon=False, fontsize=13.0,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.14)},
        columnspacing=1.5, handletextpad=0.5, handlelength=2.6,
    )
    save_both(fig, SLIDE_FIGS / "slide2_feedback_truth.pdf")

    # --- SLIDE 2 COMPACT HILC CAVEAT (single panel: fgas-8sigma ell>=60, clean 1-sigma vs FG bias) ---
    set_style(13.5)
    fig, ax = plt.subplots(figsize=(5.3, 3.6), layout="constrained")
    _, r_q5, _, _ = _hilc_truth("fgas-8sigma", "masked")
    d_q5 = r_q5 / dl_fid_q5 - 1.0
    sel = ell >= 60.0
    es = ell[sel]
    ax.fill_between(
        es, -rel_hilc_cib[sel], rel_hilc_cib[sel],
        color="#CFD8E3", alpha=0.75, edgecolor="#5A6B7C", lw=1.0,
        label=r"ILC $\pm 1\sigma$ error", zorder=2,
    )
    ax.axhline(0.0, color="k", lw=1.0, zorder=3)
    ax.semilogx(es, d_q5[sel], color=C_BLUE, marker="o", ms=5.0, lw=2.5, label=r"Truth feedback ($q>5$)", zorder=10)
    _, dl_rec = _hilc_p18("fgas-8sigma", "deproj_cib", "masked")
    frac = (dl_rec - r_q5) / dl_fid_q5
    ax.semilogx(es, frac[sel], color="#8C2D19", marker="s", ms=4.8, lw=2.1, ls="--", label=r"ILC foreground residuals", zorder=7)
    ax.set_xlim(float(es[0]), float(es[-1]))
    ax.set_ylim(-0.32, 0.32)
    ax.set_yticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
    ax.annotate(
        r"\textbf{True feedback signal}",
        xy=(152.5, 0.075), xytext=(215.0, 0.215),
        color=C_BLUE, fontsize=11.0, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.6, shrinkA=2, shrinkB=4),
        zorder=12,
    )
    ax.annotate(
        r"\textbf{Foreground residuals}",
        xy=(257.5, -0.125), xytext=(175.0, -0.245),
        color="#8C2D19", fontsize=11.0, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color="#8C2D19", lw=1.6, shrinkA=2, shrinkB=4),
        zorder=12,
    )
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$\Delta D_\ell^{yy} / D_\ell^{yy,\mathrm{fid}}$")
    ax.set_title(r"Foreground Residuals vs.\ Statistical Error", fontweight="bold", pad=6)
    fig.legend(
        loc="outside lower center", ncol=2, frameon=False, fontsize=10.5,
        columnspacing=1.0, handletextpad=0.45,
    )
    save_both(fig, SLIDE_FIGS / "slide2_hilc_caveat.pdf")

    # --- POSTER WIDE 2-PANEL HILC SUMMARY (CIB stability + FG caveat) ---
    set_style(12.5)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.4, 3.55), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.05, wspace=0.09)
    scale = 1e12
    cib_schemes = [
        ("nodeproj", "No deproj.", C_BLUE),
        ("deproj_cib", "CIB deproj.", C_ORANGE),
        ("deproj_cib_dbeta", r"CIB+$\delta\beta$", C_TEAL),
        ("deproj_moments", r"CIB+$\delta\beta$+$\delta T$", C_GOLD),
    ]
    for key, lab, col in cib_schemes:
        cib_tot, _ = _hilc_resid("L1_m9", key, "total")
        cib_msk, _ = _hilc_resid("L1_m9", key, "masked")
        axL.loglog(es, scale * np.abs(cib_tot[sel]), color=col, lw=2.2, ls="-", label=lab)
        axL.loglog(es, scale * np.abs(cib_msk[sel]), color=col, lw=2.2, ls="--")
    idx90 = int(np.argmin(np.abs(es - 90.0)))
    c_msk_nd = scale * abs(_hilc_resid("L1_m9", "nodeproj", "masked")[0][sel][idx90])
    axL.annotate(
        r"No deproj.: $59\%$ at $\ell\!\simeq\!90$" + "\n" + r"(cluster-corr.\ CIB)",
        xy=(es[idx90], c_msk_nd), xytext=(235, 0.56),
        color=C_BLUE, fontsize=9.4, fontweight="bold", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.4),
    )
    idx250 = int(np.argmin(np.abs(es - 250.0)))
    c_msk_cib = scale * abs(_hilc_resid("L1_m9", "deproj_cib", "masked")[0][sel][idx250])
    axL.annotate(
        r"CIB deproj.: masked $\approx$ full sky",
        xy=(es[idx250], c_msk_cib), xytext=(175, 1.3e-3),
        color=C_ORANGE, fontsize=9.4, fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5EB", ec=C_ORANGE, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.3),
    )
    axL.set_xlim(es.min(), es.max())
    axL.set_ylim(1e-4, 2.2)
    axL.set_xlabel(r"Multipole $\ell$")
    axL.set_ylabel(r"$10^{12}\,|D_\ell^{\mathrm{res,CIB}}|$")
    axL.set_title(r"(a) CIB Residual: Full Sky (solid) vs.\ Masked (dashed)", fontweight="bold", pad=7)
    axL.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="0.82", fontsize=8.6, ncol=1)

    axR.fill_between(es, -rel_hilc_mom[sel], rel_hilc_mom[sel], color=C_GOLD, alpha=0.35, edgecolor=C_GOLD, lw=1.0, zorder=1)
    axR.fill_between(es, -rel_hilc_cib[sel], rel_hilc_cib[sel], color=C_ORANGE, alpha=0.35, edgecolor=C_ORANGE, lw=1.0, zorder=2)
    axR.fill_between(es, -rel_hilc_nd[sel], rel_hilc_nd[sel], color=C_BLUE_LIGHT, alpha=0.45, edgecolor=C_BLUE, lw=1.0, zorder=3)
    axR.axhline(0.0, color="k", lw=1.0, zorder=4)
    axR.semilogx(es, d_q5[sel], color=C_BLUE, marker="o", ms=4.8, lw=2.4, label=r"Truth $\Delta D_\ell^{yy}$ ($q>5$)", zorder=10)
    for deproj, col, mk, ls, lab in [
        ("deproj_cib", C_ORANGE, "s", "--", r"CIB-deproj.\ FG bias"),
        ("deproj_moments", C_GOLD, "D", ":", r"CIB+$\delta\beta$+$\delta T$ ($5$--$6\times\sigma$)"),
    ]:
        _, dl_rec = _hilc_p18("fgas-8sigma", deproj, "masked")
        frac = (dl_rec - r_q5) / dl_fid_q5
        axR.semilogx(es, frac[sel], color=col, marker=mk, ms=4.3, lw=1.8, ls=ls, label=lab, zorder=7)
    axR.set_xlim(es.min(), es.max())
    axR.set_ylim(-0.31, 0.31)
    axR.set_yticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
    axR.set_xlabel(r"Multipole $\ell$")
    axR.set_ylabel(r"Frac.\ diff.\ / FG bias")
    axR.set_title(r"(b) HILC ($q>5$, $f_{\mathrm{gas}}-8\sigma$): FG Residual Caveat", fontweight="bold", pad=7)
    axR.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="0.82", fontsize=8.4)
    save_both(fig, POSTER_FIGS / "fig8_hilc_summary_wide.pdf")


def make_slide2_planck_vs_flamingo() -> None:
    """Compact Slide 2 comparison: FLAMINGO (total & q>6) vs Planck data (Bolliet+18, Rotti+21)."""
    ps_dir = SZIFI_ROOT / "L1_m9" / "ps_masked_scimmf"
    full_18 = Path("/scratch/scratch-lxu/flamingo_repo/data_paper/binned_bandpowers/Dl_yy_L1_m9_fullsky_binned_18.txt")
    full_log = Path(
        "/scratch/scratch-lxu/flamingo_repo/data_paper/binned_bandpowers"
        "/Dl_yy_L1_m9_fiducial_fullsky_logbins_dln0p4_lmax10000_pixwin_deconvolved.txt"
    )
    toposz = Path("/scratch/scratch-lxu/flamingo_repo/ref_package/TopoSZ/fig12 data")
    planck_b18 = toposz / "planck_sz_1712_00788v1.txt"
    planck_r21 = toposz / (
        "szpowespectrum_measurement_urc_snr6_p18cmb_bf_fg_from_TSZ+P18_"
        "l_clyy_sigclyy_cib_ir_rs_cn.txt"
    )

    def _load(path: Path) -> tuple[np.ndarray, np.ndarray]:
        arr = np.loadtxt(path)
        return arr[:, 0], arr[:, 1]

    def _hybrid(p18: Path, plog: Path) -> tuple[np.ndarray, np.ndarray]:
        e18, d18 = _load(p18)
        elog, dlog = _load(plog)
        high = elog > 959.5
        return np.concatenate([e18, elog[high]]), np.concatenate([d18, dlog[high]])

    ell_full, dl_full = _hybrid(full_18, full_log)
    ell_q6, dl_q6 = _hybrid(
        ps_dir / "Dl_yy_L1_m9_masked_qgt6_scimmf_binned_18.txt",
        ps_dir / "Dl_yy_L1_m9_masked_qgt6_scimmf_logbins_dln0p4_lmax10000.txt",
    )
    arr_b = np.loadtxt(planck_b18)[:18]
    arr_r = np.loadtxt(planck_r21)[:18]

    set_style(13.5)
    fig, ax = plt.subplots(figsize=(4.9, 4.15), layout="constrained")
    ax.loglog(ell_full, dl_full, color=C_BLUE, lw=2.5, label=r"FLAMINGO (total)", zorder=3)
    ax.loglog(ell_q6, dl_q6, color=C_ORANGE, ls="--", lw=2.4, label=r"FLAMINGO ($q>6$)", zorder=3)
    ax.errorbar(
        arr_b[:, 0], arr_b[:, 1], yerr=arr_b[:, 2],
        fmt="o", mfc="white", mec=C_BLUE, ecolor=C_BLUE,
        capsize=2.5, elinewidth=1.2, ms=4.8, label=r"\textit{Planck} total (Bolliet+18)", zorder=5,
    )
    ax.errorbar(
        arr_r[:, 0], arr_r[:, 1], yerr=arr_r[:, 2],
        fmt="s", mfc="white", mec=C_ORANGE, ecolor=C_ORANGE,
        capsize=2.5, elinewidth=1.2, ms=4.6, label=r"\textit{Planck} $q>6$ (Rotti+21)", zorder=5,
    )
    x_lo = min(float(ell_full[0]), float(arr_b[0, 0]), float(arr_r[0, 0]))
    x_hi = max(float(ell_full[-1]), float(ell_q6[-1]))
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(5.0e-3, 3.0)
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$10^{12}\,D_\ell^{yy}$")
    ax.set_title(r"FLAMINGO vs.\ \textit{Planck} Data", fontweight="bold", pad=6)
    ax.legend(frameon=False, loc="lower right", fontsize=10.2, handlelength=1.8, labelspacing=0.35)
    save_both(fig, SLIDE_FIGS / "slide2_planck_vs_flamingo.pdf")


def main() -> None:
    copy_schematic()
    make_kernels_and_variance()
    make_corrmat()
    make_mcmc_figures()
    make_flamingo_cnc()
    make_flamingo_hilc_cib()
    make_flamingo_feedback()
    make_slide2_planck_vs_flamingo()
    print("All poster and slide figures generated successfully!")


if __name__ == "__main__":
    main()
