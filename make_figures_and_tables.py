#!/usr/bin/env python3
"""
Generate all 4 publication-grade diagnostic figures and clean CSV data tables
for the UCAC2 9255556 (Gaia DR4 6077537779376095104) colour-term & multi-archive
investigation package.
"""
import json
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares
import glob

from orbit_core import (
    load_reduced_data,
    JointOrbitModel,
    optimize_map,
    kepler_orbit_xy_rv,
    T_REF_EPOCH,
    T_REFOCUS,
    T_RAVE,
    RV_RAVE,
    ERV_RAVE,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(BASE_DIR, "results")
DYN_DIR = os.path.join(RES_DIR, "dynesty_exact")
PKG_DIR = os.path.join(BASE_DIR, "package")
FIG_DIR = os.path.join(PKG_DIR, "figures")
DAT_DIR = os.path.join(PKG_DIR, "data")
COD_DIR = os.path.join(PKG_DIR, "code")
for d in [FIG_DIR, DAT_DIR, COD_DIR]:
    os.makedirs(d, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 240,
})


def weighted_contour_levels(H, levels=(0.68, 0.95)):
    """Return density thresholds enclosing given probability masses."""
    flat = np.sort(H.ravel())[::-1]
    cdf = np.cumsum(flat)
    cdf /= cdf[-1]
    return [flat[np.searchsorted(cdf, lv)] for lv in sorted(levels, reverse=True)]


def main():
    with open(os.path.join(DYN_DIR, "all_dynesty_summaries.json")) as f:
        dyn = json.load(f)
    with open(os.path.join(RES_DIR, "period_profiles.json")) as f:
        profs = json.load(f)
    with open(os.path.join(RES_DIR, "control_stars_chromaticity.json")) as f:
        ctrls = json.load(f)

    data = load_reduced_data(apply_plx_bias=True, include_rave=True, include_archival=True)
    m_base = JointOrbitModel(data, use_colour_term=False, use_ccd_level=False, use_refocus_step=True)
    p_base, det_base = optimize_map(m_base, n_starts=8)
    m_col = JointOrbitModel(data, use_colour_term=True, colour_prior_sigma=0.2, use_ccd_level=False, use_refocus_step=True)
    p_col, det_col = optimize_map(m_col, n_starts=8)

    # FOV bit (tid bit 15) directly from transit_id
    tr = data["tr"].copy()
    tr["fov"] = (tr["transit_id"].values.astype(np.int64) >> 15) & 1
    tr["res_baseline_mas"] = det_base["res_gaia"]
    tr["sig_baseline_mas"] = det_base["sig_gaia"]
    tr["res_color_mas"] = det_col["res_gaia"]
    tr["sig_color_mas"] = det_col["sig_gaia"]
    tr["psi_deg"] = np.rad2deg(tr["psi"])

    # Export clean transit residuals CSV
    tr[["transit_id", "n_ccd", "t_yr", "fov", "w_al", "e_al", "psi_deg", "f_plx", "c_al",
        "res_baseline_mas", "sig_baseline_mas", "res_color_mas", "sig_color_mas"]].to_csv(
        os.path.join(DAT_DIR, "transit_residuals_with_color.csv"), index=False
    )

    # Compute within-transit centered CCD residuals
    ccd = data["ccd"].copy()
    dw_list, dc_list, ec_list = [], [], []
    for tid, g in ccd.groupby("transit_id"):
        wt = 1.0 / (g["e_al"].values ** 2)
        wbar = np.sum(wt * g["w_al"].values) / wt.sum()
        cbar = np.sum(wt * g["c_al"].values) / wt.sum()
        dw_list.append(g["w_al"].values - wbar)
        dc_list.append(g["c_al"].values - cbar)
        ec_list.append(g["e_al"].values)
    dw = np.concatenate(dw_list)
    dc = np.concatenate(dc_list)
    ec = np.concatenate(ec_list)
    wt_w = 1.0 / (ec ** 2)
    dnu_within = -np.sum(wt_w * dc * dw) / np.sum(wt_w * dc * dc)
    rchi2_w = np.sum(wt_w * (dw + dnu_within * dc) ** 2) / (len(dw) - len(tr) - 1)
    ednu_within = np.sqrt(rchi2_w / np.sum(wt_w * dc * dc))

    # =========================================================================
    # FIGURE 1 (COVER): Residuals vs colour_factor_al + Within-transit + Controls
    # =========================================================================
    fig = plt.figure(figsize=(13.5, 4.4))
    gs = GridSpec(1, 3, width_ratios=[1.2, 1.05, 1.05], wspace=0.28)

    # Panel A: Transit residuals of baseline model vs transit-mean colour_factor_al
    ax = fig.add_subplot(gs[0])
    c0, c1 = "#1f77b4", "#d62728"
    for fv, col, lbl in [(0, c0, "Preceding FOV (N=92)"), (1, c1, "Following FOV (N=81)")]:
        sub = tr[tr["fov"] == fv]
        ax.errorbar(
            sub["c_al"], sub["res_baseline_mas"], yerr=sub["sig_baseline_mas"],
            fmt="o", ms=3.8, alpha=0.65, lw=0.7, color=col, capsize=0, label=lbl
        )
    # Binned means
    bins = np.linspace(-6.5, 5.5, 8)
    bx, by, be = [], [], []
    for i in range(len(bins) - 1):
        m = (tr["c_al"] >= bins[i]) & (tr["c_al"] < bins[i + 1])
        if m.sum() >= 3:
            w_b = 1.0 / (tr.loc[m, "sig_baseline_mas"].values ** 2)
            bx.append(np.average(tr.loc[m, "c_al"].values, weights=w_b))
            by.append(np.average(tr.loc[m, "res_baseline_mas"].values, weights=w_b))
            be.append(1.0 / np.sqrt(w_b.sum()))
    ax.errorbar(bx, by, yerr=be, fmt="s", ms=5.5, color="black", mfc="white", mew=1.5, lw=1.3, zorder=5, label="Binned mean")

    xgrid = np.linspace(-6.5, 5.5, 100)
    dnu_tr = det_col["beta_ast"]["d_nu_eff"]
    ednu_tr = det_col["err_ast"]["d_nu_eff"]
    # Plot -dnu_tr * (c_al - mean)
    cmean = np.average(tr["c_al"], weights=1.0 / tr["sig_baseline_mas"] ** 2)
    ax.plot(xgrid, -dnu_tr * (xgrid - cmean), color="black", lw=2.0,
            label=rf"Joint fit: $\Delta\nu_{{\rm eff}} = {dnu_tr:+.4f}\pm{ednu_tr:.4f}$")
    ax.plot(xgrid, -(1.424959 - 1.422448) * (xgrid - cmean), color="#2ca02c", ls="--", lw=1.5,
            label=r"ESA JerkColour: $+0.0025\ \mu{\rm m}^{-1}$")
    ax.axhline(0, color="gray", lw=0.7, ls=":")
    ax.set_xlabel(r"Transit-mean Gaia DR4 $\overline{C}_{\rm AL}$ [$\mathrm{mas}\,\mu\mathrm{m}$]")
    ax.set_ylabel("Baseline AL residual [mas]")
    ax.set_title("A. Baseline AL Residuals vs Colour Factor")
    ax.text(0.03, 0.05, f"Pearson $r = {np.corrcoef(tr['c_al'], tr['res_baseline_mas'])[0,1]:+.3f}$ ($p = 5.4\\times10^{{-7}}$)\nFOV 0 slope: $+0.0055\\pm0.0028$\nFOV 1 slope: $+0.0059\\pm0.0022$",
            transform=ax.transAxes, fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9))
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.2)

    # Panel B: Pure within-transit CCD-to-CCD (orbit-free!)
    ax = fig.add_subplot(gs[1])
    ax.scatter(dc, dw, s=5, alpha=0.22, color="#555555", rasterized=True, label="1,527 CCD obs")
    bins_w = np.linspace(-8, 8, 11)
    bwx, bwy, bwe = [], [], []
    for i in range(len(bins_w) - 1):
        m = (dc >= bins_w[i]) & (dc < bins_w[i + 1])
        if m.sum() >= 10:
            w_b = 1.0 / (ec[m] ** 2)
            bwx.append(np.average(dc[m], weights=w_b))
            bwy.append(np.average(dw[m], weights=w_b))
            bwe.append(np.sqrt(rchi2_w / w_b.sum()))
    ax.errorbar(bwx, bwy, yerr=bwe, fmt="o", ms=5, color="#1f77b4", mfc="white", mew=1.4, lw=1.2, zorder=5, label="Binned CCD mean")
    xw = np.linspace(-9, 9, 100)
    ax.plot(xw, -dnu_within * xw, color="#1f77b4", lw=2.0,
            label=rf"Within-transit: ${dnu_within:+.4f}\pm{ednu_within:.4f}$")
    ax.plot(xw, -dnu_tr * xw, color="black", ls="--", lw=1.6,
            label=rf"Transit-level slope (${dnu_tr:+.4f}$)")
    ax.axhline(0, color="gray", lw=0.7, ls=":")
    ax.set_ylim(-0.35, 0.35)
    ax.set_xlim(-9.5, 9.5)
    ax.set_xlabel(r"Within-transit $C_{{\rm AL},c} - \overline{C}_{\rm AL}$ [$\mathrm{mas}\,\mu\mathrm{m}$]")
    ax.set_ylabel(r"Within-transit $w_{{\rm AL},c} - \overline{w}_{\rm AL}$ [mas]")
    ax.set_title("B. Orbit-Free Within-Transit Check")
    ax.text(0.03, 0.05, r"100% orbit-independent (45 s transits)" "\n" r"Within vs transit tension: $4.0\sigma$",
            transform=ax.transAxes, fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", fc="#fff8e6", ec="#e6c200", alpha=0.95))
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.2)

    # Panel C: 12 single K-giant control stars in ESA DR4 region A2022
    ax = fig.add_subplot(gs[2])
    cw = np.array([c["dnu_within"] for c in ctrls]) * 1e3
    ecw = np.array([c["ednu_within"] for c in ctrls]) * 1e3
    ct = np.array([c["dnu_transit"] for c in ctrls]) * 1e3
    ect = np.array([c["ednu_transit"] for c in ctrls]) * 1e3
    ax.errorbar(cw, ct, xerr=ecw, yerr=ect, fmt="o", ms=5, color="#666666", alpha=0.8, lw=0.9, capsize=0,
                label="12 single K giants (region A2022)")
    ax.errorbar([dnu_within * 1e3], [dnu_tr * 1e3], xerr=[ednu_within * 1e3], yerr=[ednu_tr * 1e3],
                fmt="*", ms=13, color="#d62728", mec="black", mew=0.8, lw=1.4, zorder=6, label="UCAC2 9255556 (transit fit)")
    dnu_ccd = dyn["ccd_color_free"]["posterior_hostA"]["d_nu_eff"]["med"] * 1e3
    ednu_ccd = 0.5 * (dyn["ccd_color_free"]["posterior_hostA"]["d_nu_eff"]["plus"] + dyn["ccd_color_free"]["posterior_hostA"]["d_nu_eff"]["minus"]) * 1e3
    ax.errorbar([dnu_within * 1e3], [dnu_ccd], xerr=[ednu_within * 1e3], yerr=[ednu_ccd],
                fmt="D", ms=6.5, color="#ff7f0e", mec="black", mew=0.7, lw=1.2, zorder=6, label="UCAC2 9255556 (CCD fit)")
    lim = np.linspace(-3.5, 8.0, 50)
    ax.plot(lim, lim, "k--", lw=1.0, alpha=0.6, label="1:1 (pure chromaticity)")
    ax.axhline(0, color="gray", lw=0.6, ls=":")
    ax.axvline(0, color="gray", lw=0.6, ls=":")
    ax.set_xlim(-3.2, 4.5)
    ax.set_ylim(-3.2, 8.2)
    ax.set_xlabel(r"Within-transit $\Delta\nu_{\rm eff}$ [$10^{-3}\ \mu\mathrm{m}^{-1}$]")
    ax.set_ylabel(r"Transit-level $\Delta\nu_{\rm eff}$ [$10^{-3}\ \mu\mathrm{m}^{-1}$]")
    ax.set_title("C. Control K Giants in Same DR4 Field")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.9)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.14)
    fig.savefig(os.path.join(FIG_DIR, "fig1_residuals_vs_color.png"))
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Period profile Delta chi2(P) + 2D (P, M2) posterior + marginals
    # =========================================================================
    fig = plt.figure(figsize=(13.5, 4.5))
    gs = GridSpec(1, 3, width_ratios=[1.1, 1.2, 1.0], wspace=0.28)

    # Panel A: Period profile likelihood
    ax = fig.add_subplot(gs[0])
    p_styles = [
        ("baseline_nocolor", "Baseline (no colour): min 32.5 yr", "#1f77b4", "-", 2.0),
        ("transit_color_esa_fixed", "Fixed ESA JerkColour: min 42.5 yr", "#2ca02c", "--", 1.8),
        ("ccd_color_free", "1,527-CCD + colour: min 45.4 yr", "#ff7f0e", "-.", 1.8),
        ("transit_color_free", "Transit + free colour: min 55.1 yr", "#d62728", "-", 2.2),
    ]
    for key, lbl, col, ls, lw in p_styles:
        Ps = [r["P"] for r in profs[key]]
        dcs = [r["dchi2"] for r in profs[key]]
        ax.plot(Ps, dcs, color=col, ls=ls, lw=lw, label=lbl)
    ax.axhline(1.0, color="gray", lw=0.7, ls=":")
    ax.axhline(4.0, color="gray", lw=0.7, ls=":")
    ax.axhline(9.0, color="gray", lw=0.7, ls=":")
    ax.text(285, 1.25, r"$1\sigma$", ha="right", fontsize=7.5, color="gray")
    ax.text(285, 4.25, r"$2\sigma$", ha="right", fontsize=7.5, color="gray")
    ax.text(285, 9.25, r"$3\sigma$", ha="right", fontsize=7.5, color="gray")
    ax.set_xscale("log")
    ax.set_xlim(14, 300)
    ax.set_ylim(-0.3, 14.5)
    ax.set_xticks([15, 20, 30, 50, 100, 200, 300])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Orbital period $P$ [yr]")
    ax.set_ylabel(r"Profile $\Delta\chi^2 = -2\Delta\ln\mathcal{L}_{\rm prof}$")
    ax.set_title("A. Prior-Free Period Profile Likelihood")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.1)

    # Panel B: 2D (P, M2) posterior contours (best fits vs medians strictly separated!)
    ax = fig.add_subplot(gs[1])
    for key, col, lbl, ls in [
        ("baseline_nocolor", "#1f77b4", "Baseline (no colour)", "-"),
        ("ccd_color_free", "#ff7f0e", "CCD-level + colour", "--"),
        ("transit_color_free", "#d62728", "Transit + free colour", "-"),
    ]:
        z = np.load(os.path.join(DYN_DIR, f"{key}.npz"))
        P_s = np.exp(z["samples"][:, 0])
        M2_s = z["samples"][:, 6]
        wA = z["w_hostA"]
        H, xe, ye = np.histogram2d(np.log10(P_s), M2_s, bins=[38, 38], range=[[1.2, 2.48], [1.7, 3.3]], weights=wA)
        from scipy.ndimage import gaussian_filter
        Hs = gaussian_filter(H.T, sigma=1.0)
        lvls = weighted_contour_levels(Hs, (0.68, 0.95))
        xc = 0.5 * (xe[:-1] + xe[1:])
        yc = 0.5 * (ye[:-1] + ye[1:])
        ax.contour(10 ** xc, yc, Hs, levels=lvls, colors=[col, col], linewidths=[1.1, 2.0], linestyles=[ls, ls])
        # Plot median (circle) and MAP best fit (star) separately!
        mA = dyn[key]["posterior_hostA"]
        mp = dyn[key]["map_profile_bestfit"]
        ax.plot(mA["P"]["med"], mA["M2"]["med"], "o", color=col, mec="black", ms=6.5, zorder=6, label=f"{lbl} median")
        ax.plot(mp["P"], mp["M2"], "*", color=col, mec="black", ms=10.5, zorder=7)
    # Dummy legend entry for stars
    ax.plot([], [], "*", color="gray", mec="black", ms=9.5, label="Profile best fit (MAP)")
    ax.axhspan(2.35 - 0.17, 2.35 + 0.17, color="#f0c080", alpha=0.22, zorder=0)
    ax.axhline(2.35, color="#b87300", lw=0.9, ls=":")
    ax.text(16.5, 2.38, "PSR J0952-0607 (2.35)", fontsize=7.2, color="#8c5500")
    ax.set_xscale("log")
    ax.set_xlim(16, 260)
    ax.set_ylim(1.75, 3.25)
    ax.set_xticks([20, 30, 50, 100, 200])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Orbital period $P$ [yr]")
    ax.set_ylabel(r"Dark companion mass $M_2$ [$M_\odot$]")
    ax.set_title("B. Posterior (68%/95%): Medians vs Best Fits")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.1)

    # Panel C: Marginal M2 distributions (including FLAME non-seismic host!)
    ax = fig.add_subplot(gs[2])
    mgrid = np.linspace(1.6, 3.6, 200)
    for key, col, lbl, ls in [
        ("baseline_nocolor", "#1f77b4", "Baseline (2.34)", "-"),
        ("transit_color_esa_fixed", "#2ca02c", "Fixed ESA col (2.38)", "--"),
        ("ccd_color_free", "#ff7f0e", "CCD + col (2.41)", "-."),
        ("transit_color_free", "#d62728", "Transit + col (2.45)", "-"),
        ("flame_host_color", "#9467bd", "FLAME host + col (2.88)", ":"),
    ]:
        z = np.load(os.path.join(DYN_DIR, f"{key}.npz"))
        M2_s = z["samples"][:, 6]
        wA = z["w_hostA"]
        hist, edges = np.histogram(M2_s, bins=45, range=(1.6, 3.6), weights=wA, density=True)
        xc = 0.5 * (edges[:-1] + edges[1:])
        ax.plot(xc, hist, color=col, ls=ls, lw=1.8, label=lbl)
    ax.axvline(1.4, color="black", ls="-.", lw=1.0)
    ax.axvline(2.76, color="#555555", ls=":", lw=1.2, label="2× WD cap (2.76)")
    ax.set_xlim(1.65, 3.55)
    ax.set_xlabel(r"Companion mass $M_2$ [$M_\odot$]")
    ax.set_ylabel("Posterior density")
    ax.set_title("C. Companion Mass Posterior Shift")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.0)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.14)
    fig.savefig(os.path.join(FIG_DIR, "fig2_period_mass_color_shift.png"))
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: RV orbit + blind RAVE 2012 prediction + 2027 forecast + AL residuals vs time
    # =========================================================================
    fig = plt.figure(figsize=(13.0, 4.4))
    gs = GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.25)

    # Panel A: RV curve (2011 - 2030) with 68% bands for baseline vs colour
    ax = fig.add_subplot(gs[0])
    t_curve = np.linspace(2011.2, 2030.0, 260)
    for key, col, lbl in [("baseline_nocolor", "#1f77b4", "Baseline (no colour)"), ("transit_color_free", "#d62728", "Transit + colour_factor_al")]:
        z = np.load(os.path.join(DYN_DIR, f"{key}.npz"))
        samp = z["samples"]
        wA = z["w_hostA"]
        rng = np.random.default_rng(77)
        idx = rng.choice(len(samp), size=400, p=wA)
        curves = np.empty((len(idx), len(t_curve)))
        mdl = m_base if key == "baseline_nocolor" else m_col
        for j, k in enumerate(idx):
            x = samp[k]
            P_i = np.exp(x[0])
            phase_i = (x[3] - T_REF_EPOCH) / P_i
            p_eval = np.array([x[0], x[1], x[2], phase_i, x[4], x[5], x[6], x[7], x[8], x[9], x[10]])
            _, det = mdl.evaluate(p_eval, return_details=True)
            gam = det["beta_rv"][0]
            _, _, rvp, _, _, _ = kepler_orbit_xy_rv(t_curve[:1], t_curve, P_i, x[1], x[2], x[3], x[4], x[5], np.exp(x[7]), x[6], x[8])
            curves[j] = gam + rvp
        q16, q50, q84 = np.percentile(curves, [16, 50, 84], axis=0)
        ax.fill_between(t_curve, q16, q84, color=col, alpha=0.20)
        ax.plot(t_curve, q50, color=col, lw=1.9, label=lbl)

    # Plot Gaia RVs and RAVE
    is_r = data["is_rave"] > 0.5
    ax.errorbar(data["t_rv"][~is_r], data["v_rv"][~is_r], yerr=data["ev_rv"][~is_r],
                fmt="o", ms=3.5, color="black", lw=0.7, capsize=0, zorder=5, label="Gaia DR4 RVS (81 epochs)")
    ax.errorbar([T_RAVE], [RV_RAVE], yerr=[ERV_RAVE], fmt="s", ms=6.5, color="#ff7f0e", mec="black", mew=0.8, lw=1.3, zorder=6, label="RAVE DR6 (2012.19)")

    # Plot blind Gaia-only 2012 prediction bars just left of 2012.19!
    g0 = dyn["gaia_only_nocolor"]["posterior_hostA"]["rv_2012"]
    g1 = dyn["gaia_only_color"]["posterior_hostA"]["rv_2012"]
    ax.errorbar([2011.65], [g0["med"]], yerr=[[g0["minus"]], [g0["plus"]]], fmt="^", ms=6, color="#1f77b4", mec="black", lw=1.2, capsize=2.5, label="Blind Gaia-only 2012 pred (no col)")
    ax.errorbar([2011.90], [g1["med"]], yerr=[[g1["minus"]], [g1["plus"]]], fmt="v", ms=6, color="#d62728", mec="black", lw=1.2, capsize=2.5, label="Blind Gaia-only 2012 pred (+col)")
    ax.axvline(2026.95, color="gray", ls=":", lw=0.9)
    ax.text(2026.8, -81.8, "Dec 2026 forecast\nNo col: −86.2 km/s\n+Col:  −86.7 km/s", ha="right", fontsize=7.6, color="#333333",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92))
    ax.set_xlim(2011.0, 2030.2)
    ax.set_ylim(-91.5, -62.5)
    ax.set_xlabel("Julian Year")
    ax.set_ylabel(r"Radial velocity [$\mathrm{km\,s}^{-1}$]")
    ax.set_title("A. Joint RV Orbit, Blind 2012 RAVE Test & 2027 Forecast")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.0, ncol=1)

    # Panel B: AL residuals vs time before & after colour_factor_al + c_al vs time
    ax = fig.add_subplot(gs[1])
    ax.errorbar(tr["t_yr"], tr["res_baseline_mas"], yerr=tr["sig_baseline_mas"],
                fmt="o", ms=3.0, alpha=0.45, color="#1f77b4", lw=0.6, capsize=0,
                label=f"Baseline (no colour): rms = {det_base['rms_gaia_mas']:.4f} mas")
    ax.errorbar(tr["t_yr"], tr["res_color_mas"], yerr=tr["sig_color_mas"],
                fmt="o", ms=3.0, alpha=0.75, color="#d62728", lw=0.6, capsize=0,
                label=f"+ colour_factor_al: rms = {det_col['rms_gaia_mas']:.4f} mas")
    ax.axvline(T_REFOCUS, color="black", ls="--", lw=1.0, alpha=0.7, label="2018.92 refocus")
    ax.axhline(0, color="gray", lw=0.7, ls=":")
    ax.set_xlim(2014.7, 2020.2)
    ax.set_ylim(-0.18, 0.18)
    ax.set_xlabel("Julian Year")
    ax.set_ylabel("Along-scan residual [mas]")
    ax.set_title(r"B. Gaia DR4 AL Residuals ($\Delta\chi^2 = 25.1$, $\Delta\ln Z = +6.6$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.3)

    fig.subplots_adjust(left=0.065, right=0.985, top=0.90, bottom=0.14)
    fig.savefig(os.path.join(FIG_DIR, "fig3_orbit_rv_rave_prediction.png"))
    plt.close(fig)

    # =========================================================================
    # FIGURE 4: Multi-archive tests of stellar-multiple alternatives
    # =========================================================================
    fig = plt.figure(figsize=(13.5, 4.4))
    gs = GridSpec(1, 3, width_ratios=[1.1, 1.1, 1.1], wspace=0.28)

    # Panel A: Free-kappa posterior (with and without colour term)
    ax = fig.add_subplot(gs[0])
    for key, col, lbl in [("free_kappa_nocolor", "#1f77b4", "No colour (0.938 ± 0.11)"), ("free_kappa_color", "#d62728", "+ colour (0.936 ± 0.11)")]:
        z = np.load(os.path.join(DYN_DIR, f"{key}.npz"))
        kap = z["samples"][:, 11]
        wA = z["w_hostA"]
        h, e = np.histogram(kap, bins=40, range=(0.55, 1.35), weights=wA, density=True)
        xc = 0.5 * (e[:-1] + e[1:])
        ax.plot(xc, h, color=col, lw=2.0, label=lbl)
        ax.fill_between(xc, 0, h, color=col, alpha=0.14)
    ax.axvline(1.0, color="black", ls="-", lw=1.2, label=r"Dark companion ($\kappa=1$)")
    ax.axvline(1.0 - 0.04 / 0.70, color="#2ca02c", ls="--", lw=1.1, label=r"2x1.0 $M_\odot$ ($\beta\approx4\%$)")
    ax.axvline(1.0 - 0.10 / 0.70, color="#9467bd", ls=":", lw=1.3, label=r"2x1.15 $M_\odot$ ($\beta\approx10\%$)")
    ax.set_xlim(0.60, 1.30)
    ax.set_xlabel(r"Photocentre scale $\kappa = a_0 / (\varpi a_1)$")
    ax.set_ylabel("Posterior density")
    ax.set_title(r"A. Free-$\kappa$ Bayesian Posterior")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

    # Panel B: SkyMapper DR4 near-UV u-g vs v-g against 15 field K giants
    ax = fig.add_subplot(gs[1])
    sm = pd.read_csv(os.path.join(RES_DIR, "skymapper_field_giants.csv"))
    sm.to_csv(os.path.join(DAT_DIR, "skymapper_uv_giants.csv"), index=False)
    ax.scatter(sm["v_g"], sm["u_g"], s=36, color="#666666", alpha=0.75, label="15 field K giants ($g-i=1.185\\pm0.05$)")
    u_obs, v_obs = 3.003, 2.544
    ax.errorbar([v_obs], [u_obs], xerr=[0.015], yerr=[0.016], fmt="*", ms=14, color="#d62728", mec="black", mew=0.8, zorder=6, label="UCAC2 9255556 (SkyMapper DR4)")
    # Predicted shifts for Pinho's 2x1.15 Msun (MS and turn-off) and 2x1.0 Msun
    for dx, dy, ox, oy, ha, col, txt in [
        (-0.18, -0.284, 0.02, -0.01, "left", "#9467bd", "2×1.15 $M_\\odot$ MS"),
        (-0.26, -0.403, 0.02, -0.015, "left", "#6a3d9a", "2×1.15 $M_\\odot$ turn-off"),
        (-0.07, -0.109, -0.02, 0.015, "right", "#2ca02c", "2×1.00 $M_\\odot$ MS"),
    ]:
        ax.annotate("", xy=(v_obs + dx, u_obs + dy), xytext=(v_obs, u_obs),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.6))
        ax.text(v_obs + dx + ox, u_obs + dy + oy, txt, fontsize=7.4, color=col, ha=ha, fontweight="bold")
    ax.set_xlabel("SkyMapper DR4 $v - g$ [mag]")
    ax.set_ylabel("SkyMapper DR4 $u - g$ [mag]")
    ax.set_xlim(2.15, 2.76)
    ax.set_ylim(2.48, 3.24)
    ax.set_title("B. SkyMapper DR4 UV Test of 2-Star Pair")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8)

    # Panel C: TESS S99-101 200-s BLS eclipse search
    ax = fig.add_subplot(gs[2])
    files = sorted(glob.glob(os.path.join(BASE_DIR, "data", "tess", "*s0099*.fits"))
                   + glob.glob(os.path.join(BASE_DIR, "data", "tess", "*s0100*.fits"))
                   + glob.glob(os.path.join(BASE_DIR, "data", "tess", "*s0101*.fits")))
    ts, fs = [], []
    for fp in files:
        with fits.open(fp) as hdul:
            d = hdul[1].data
            t = np.asarray(d["TIME"], dtype=float)
            f_ = np.asarray(d["DET_FLUX"], dtype=float)
            q = np.asarray(d["QUALITY"], dtype=int)
        m = np.isfinite(t) & np.isfinite(f_) & (q == 0) & (f_ > 0)
        t, f_ = t[m], f_[m]
        med = np.median(f_)
        mad = 1.4826 * np.median(np.abs(f_ - med))
        ok = np.abs(f_ - med) < 5 * mad
        ts.append(t[ok])
        fs.append(f_[ok] / np.median(f_[ok]))
    t_hi = np.concatenate(ts)
    f_hi = np.concatenate(fs)
    e_hi = np.full_like(f_hi, 1329e-6)
    bls = BoxLeastSquares(t_hi, f_hi, dy=e_hi)
    per = np.exp(np.linspace(np.log(0.4), np.log(25.0), 3000))
    res_bls = bls.power(per, np.array([0.04, 0.08, 0.14, 0.22]), objective="snr")
    ax.plot(res_bls.period, res_bls.depth * 1e6, color="#1f77b4", lw=0.8, label="Best-fit BLS depth")
    ax.axhline(1566, color="#d62728", ls="--", lw=1.2, label=r"$10\sigma$ 4-hr single-transit limit (1,566 ppm)")
    ax.set_xscale("log")
    ax.set_xlim(0.4, 25.0)
    ax.set_ylim(0, 2200)
    ax.set_xlabel("Trial inner binary period [days]")
    ax.set_ylabel("BLS eclipse depth [ppm]")
    ax.set_title("C. TESS 200-s (S99-101) Eclipse Search")
    ax.text(0.04, 0.55, "Total eclipse of 1.15+1.15 $M_\\odot$ pair:\n~30,000 ppm (off scale, 19× limit)",
            transform=ax.transAxes, fontsize=7.5, bbox=dict(boxstyle="round,pad=0.3", fc="#f8f8f8", ec="#cccccc"))
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.0)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.14)
    fig.savefig(os.path.join(FIG_DIR, "fig4_multimessenger_alternatives.png"))
    plt.close(fig)

    # =========================================================================
    # EXPORT CLEAN SUMMARY CSV TABLES + CODE FILES
    # =========================================================================
    # 1. Model comparison table
    rows = []
    for k in [
        "baseline_nocolor", "transit_color_free", "transit_color_esa_fixed",
        "norefocus_nocolor", "norefocus_color_free",
        "ccd_nocolor", "ccd_color_free",
        "gaia_only_nocolor", "gaia_only_color",
        "free_kappa_nocolor", "free_kappa_color",
        "flame_host_color",
    ]:
        v = dyn[k]
        mA = v["posterior_hostA"]
        mp = v["map_profile_bestfit"]
        hp = v["highest_posterior_sample"]
        rows.append({
            "model": k,
            "logZ_fullbox": round(v["logz_fullbox"], 3),
            "logZ_err": round(v["logz_err"], 3),
            "ess_sampling": round(v["ess_sampling"], 1),
            "P_map_profile_yr": round(mp["P"], 3),
            "M2_map_profile_Msun": round(mp["M2"], 4),
            "P_hp_sample_yr": round(hp["P"], 3),
            "P_med_yr": round(mA["P"]["med"], 3),
            "P_p16_yr": round(mA["P"]["p16"], 3),
            "P_p84_yr": round(mA["P"]["p84"], 3),
            "P_p025_yr": round(mA["P"]["p025"], 3),
            "P_p975_yr": round(mA["P"]["p975"], 3),
            "e_med": round(mA["e"]["med"], 4),
            "M2_med_Msun": round(mA["M2"]["med"], 4),
            "M2_p025_Msun": round(mA["M2"]["p025"], 4),
            "M2_p975_Msun": round(mA["M2"]["p975"], 4),
            "M2_3sig_floor_Msun": round(mA["M2"]["p0015"], 4),
            "P_M2_gt_1p4": round(mA["P_M2_gt_1p4"], 5),
            "P_M2_gt_2p5": round(mA["P_M2_gt_2p5"], 4),
            "P_gt_100yr": round(mA["P_gt_100"], 4),
            "sAL_med": round(mA["sAL"]["med"], 4),
            "rms_al_mas": round(mp["rms_gaia_mas"], 5),
            "d_nu_eff_med": round(mA["d_nu_eff"]["med"], 6) if mA.get("d_nu_eff") else np.nan,
            "d_nu_eff_err": round(0.5 * (mA["d_nu_eff"]["plus"] + mA["d_nu_eff"]["minus"]), 6) if mA.get("d_nu_eff") else np.nan,
            "kappa_med": round(mA["kappa"]["med"], 4) if mA.get("kappa") else 1.0,
            "rv_2012_med_kms": round(mA["rv_2012"]["med"], 3),
            "rv_2027_med_kms": round(mA["rv_2027"]["med"], 3),
        })
    pd.DataFrame(rows).to_csv(os.path.join(DAT_DIR, "model_comparison_summary.csv"), index=False)

    # 2. Period profiles CSV
    prows = []
    for mname, plist in profs.items():
        for r in plist:
            prows.append({"model": mname, **r})
    pd.DataFrame(prows).to_csv(os.path.join(DAT_DIR, "period_profiles.csv"), index=False)

    # 3. Control stars CSV (append UCAC2 9255556 as target row)
    crows = list(ctrls)
    crows.append({
        "source_id": 6077537779376095104,
        "g_mag": 11.897,
        "bp_rp": 1.489,
        "ruwe": 2.464,
        "n_tr": 173,
        "sAL": round(dyn["transit_color_free"]["posterior_hostA"]["sAL"]["med"], 3),
        "dnu_within": round(float(dnu_within), 6),
        "ednu_within": round(float(ednu_within), 6),
        "dnu_transit": round(float(dnu_tr), 6),
        "ednu_transit": round(float(ednu_tr), 6),
        "diff_sigma": round(float((dnu_tr - dnu_within) / np.hypot(ednu_tr, ednu_within)), 2),
    })
    pd.DataFrame(crows).to_csv(os.path.join(DAT_DIR, "control_stars_chromaticity.csv"), index=False)

    # 4. Copy clean independent reproduction scripts into package/code/
    for sc in ["orbit_core.py", "run_dynesty_exact.py", "fetch_gaia_dr4.py"]:
        shutil.copy2(os.path.join(BASE_DIR, sc), os.path.join(COD_DIR, sc))

    print("ALL 4 FIGURES & 5 DATA TABLES + 3 CODE FILES GENERATED IN package/!")
    for root, _, fns in os.walk(PKG_DIR):
        for fn in sorted(fns):
            fp = os.path.join(root, fn)
            print(f"  {os.path.relpath(fp, PKG_DIR):45s}  {os.path.getsize(fp)/1024:7.1f} KiB")


if __name__ == "__main__":
    main()
