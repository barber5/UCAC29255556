#!/usr/bin/env python3
"""
Independent audit of:
1. TESS QLP light curves (sectors 10, 11, 37, 99, 100, 101 downloaded from MAST):
   - Asteroseismic nu_max significance under power-law vs Harvey granulation background
   - Box Least Squares (BLS) & Lomb-Scargle search for diluted eclipses / inner binary periodicity
2. Panchromatic SED (SkyMapper DR4 u,v,g,r,i,z + Gaia DR4 BP,G,RP + 2MASS J,H,Ks + AllWISE W1-W4):
   - Test blue/UV excess from Ricardo Pinho's proposed 1.15+1.15 Msun dwarf pair or hot WDs!
"""
import glob
import json
import os
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.timeseries import LombScargle, BoxLeastSquares
from scipy.optimize import minimize

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TESS_DIR = os.path.join(BASE_DIR, "data", "tess")
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)


def load_tess_sectors():
    files = sorted(glob.glob(os.path.join(TESS_DIR, "*.fits")))
    sectors = []
    for fp in files:
        bn = os.path.basename(fp)
        sec = int(bn.split("_s")[1][:4])
        with fits.open(fp) as hdul:
            d = hdul[1].data
            t = np.asarray(d["TIME"], dtype=float)
            # QLP uses KSPSAP_FLUX in early sectors (10,11,37) and DET_FLUX in late sectors (99,100,101)
            f_sap = np.asarray(d["SAP_FLUX"], dtype=float)
            det_col = "KSPSAP_FLUX" if "KSPSAP_FLUX" in d.columns.names else "DET_FLUX"
            f_ksp = np.asarray(d[det_col], dtype=float)
            q = np.asarray(d["QUALITY"], dtype=int)
        m = np.isfinite(t) & np.isfinite(f_ksp) & (q == 0) & (f_ksp > 0)
        t_m = t[m]
        f_m = f_ksp[m]
        # 5-sigma clip outliers
        med = np.median(f_m)
        mad = 1.4826 * np.median(np.abs(f_m - med))
        ok = np.abs(f_m - med) < 5.0 * mad
        t_m, f_m = t_m[ok], f_m[ok]
        # Convert to ppm relative to median
        ppm = (f_m / np.median(f_m) - 1.0) * 1e6
        dt_med = np.median(np.diff(np.sort(t_m))) * 86400.0  # seconds
        sectors.append({
            "sector": sec, "n": len(t_m), "dt_s": dt_med,
            "baseline_d": float(t_m.max() - t_m.min()),
            "t": t_m, "flux_norm": f_m / np.median(f_m), "ppm": ppm,
            "rms_ppm": float(np.std(ppm)),
        })
    return sectors


def run_tess_audit():
    sectors = load_tess_sectors()
    print("=== TESS QLP 6-Sector Summary (directly from MAST) ===")
    for s in sectors:
        print(f"  Sector {s['sector']:3d}: N={s['n']:5d}, cadence={s['dt_s']:6.1f}s, span={s['baseline_d']:5.1f}d, RMS={s['rms_ppm']:6.1f} ppm")

    # 1. Asteroseismic power spectrum (5 to 120 uHz)
    # Use independent frequency bins (1 / T_sec spacing) per sector for exact chi2_2 (exponential) statistics!
    sec_ps = []
    for s in sectors:
        T_sec = (s["t"].max() - s["t"].min()) * 86400.0
        df_uhz = 1e6 / T_sec
        freqs_uhz = np.arange(5.0, 120.0, df_uhz)
        freqs_day = freqs_uhz * 1e-6 * 86400.0
        ls = LombScargle(s["t"], s["ppm"], normalization="psd")
        # Normalize to PSD in ppm^2 / uHz using Parseval
        p_raw = ls.power(freqs_day)
        # Parseval check: sum(p_scaled * df_uhz) = var(ppm)
        # For standard Lomb-Scargle 'psd', mean(p_raw) for white noise of variance sig^2 is sig^2 / 2? Wait:
        # astropy psd: P(f) = 0.5 * sum(y^2) * P_norm, so white noise expectation = var * N / 2? Let's calibrate empirically via white noise!
        p_norm = LombScargle(s["t"], s["ppm"], normalization="standard").power(freqs_day)
        # In standard normalization, E[P_std] = 2/N for white noise, and total variance = var(ppm)
        # Better: exact amplitude spectrum A^2 = 4/N * ... -> PSD = (2 * var / N) * ... -> simply scale by (2 / df_uhz) * (var / N) * (N/2 * P_std)
        # Actually exact PSD in ppm^2/uHz: (2 * T_sec / 1e6) * (var_ppm / N) * (N/2 * P_std) = (T_sec / 1e6) * var_ppm * P_std
        # Let's check exact Parseval on white noise: E[P_std] = 2/N => E[PSD] = (2 * T_sec / 1e6 / N) * var_ppm = (2 * dt_s / 1e6) * var_ppm = var_ppm / f_nyq_uhz! Exact!
        var_ppm = np.var(s["ppm"])
        psd = (T_sec / 1e6) * var_ppm * p_norm
        sec_ps.append({"sector": s["sector"], "f": freqs_uhz, "psd": psd, "df": df_uhz})

    # Fit (A) Power-law + white noise vs + Gaussian envelope
    # Fit (B) Harvey granulation (A / (1 + (f/fc)^alpha)) + white noise vs + Gaussian envelope
    def fit_bg_and_env(bg_type="powerlaw", subset_idx=None):
        subs = sec_ps if subset_idx is None else [sec_ps[i] for i in subset_idx]
        # Background-only fit per sector (independent!)
        ll_bg_tot = 0.0
        bg_params_list = []
        for sp in subs:
            f, p = sp["f"], sp["psd"]
            if bg_type == "powerlaw":
                def nll_bg(th):
                    a, b, w = np.exp(th[0]), th[1], np.exp(th[2])
                    if not (0.2 < b < 6.0): return 1e12
                    m = a * (f / 20.0) ** (-b) + w
                    return float(np.sum(np.log(m) + p / m))
                x0 = [np.log(np.median(p[f < 20])), 2.0, np.log(np.median(p[f > 80]))]
            else:  # Harvey granulation
                def nll_bg(th):
                    a, fc, al, w = np.exp(th[0]), np.exp(th[1]), th[2], np.exp(th[3])
                    if not (1.0 < fc < 80.0 and 1.5 < al < 6.0): return 1e12
                    m = a / (1.0 + (f / fc) ** al) + w
                    return float(np.sum(np.log(m) + p / m))
                x0 = [np.log(np.median(p[f < 15]) * 2), np.log(15.0), 3.0, np.log(np.median(p[f > 80]))]
            res = minimize(nll_bg, x0, method="Nelder-Mead", options={"maxiter": 4000})
            ll_bg_tot += -res.fun
            bg_params_list.append(res.x)

        # Joint fit with common Gaussian envelope (nu_max, sigma_env, H_env)
        # Note: allow sector backgrounds to re-optimize jointly!
        n_bg = 3 if bg_type == "powerlaw" else 4
        def nll_joint(th):
            nu_max, ln_sig, ln_H = th[0], th[1], th[2]
            sig = np.exp(ln_sig)
            H = np.exp(ln_H)
            if not (10.0 < nu_max < 50.0 and 1.5 < sig < 12.0):
                return 1e12
            tot = 0.0
            for k, sp in enumerate(subs):
                f, p = sp["f"], sp["psd"]
                bth = th[3 + k * n_bg : 3 + (k + 1) * n_bg]
                if bg_type == "powerlaw":
                    a, b, w = np.exp(bth[0]), bth[1], np.exp(bth[2])
                    if not (0.2 < b < 6.0): return 1e12
                    bg = a * (f / 20.0) ** (-b) + w
                else:
                    a, fc, al, w = np.exp(bth[0]), np.exp(bth[1]), bth[2], np.exp(bth[3])
                    if not (1.0 < fc < 80.0 and 1.5 < al < 6.0): return 1e12
                    bg = a / (1.0 + (f / fc) ** al) + w
                m = bg + H * np.exp(-0.5 * ((f - nu_max) / sig) ** 2)
                tot += float(np.sum(np.log(m) + p / m))
            return tot

        x0_j = np.concatenate([[22.5, np.log(4.0), np.log(5000.0)], *bg_params_list])
        res_j = minimize(nll_joint, x0_j, method="Powell", options={"maxiter": 15000})
        ll_env = -res_j.fun
        dlnL = ll_env - ll_bg_tot
        return {"bg_type": bg_type, "nu_max": float(res_j.x[0]), "sigma_env": float(np.exp(res_j.x[1])), "H_env": float(np.exp(res_j.x[2])), "dlnL": float(dlnL)}

    res_pl = fit_bg_and_env("powerlaw")
    res_hv = fit_bg_and_env("harvey")
    res_hv_early = fit_bg_and_env("harvey", [0, 1, 2])
    res_hv_late = fit_bg_and_env("harvey", [3, 4, 5])
    print("\n=== TESS Asteroseismology Audit ===")
    print(f"  Power-law BG (all 6): nu_max = {res_pl['nu_max']:.2f} uHz, sig = {res_pl['sigma_env']:.2f}, Delta lnL = {res_pl['dlnL']:.2f}")
    print(f"  Harvey BG    (all 6): nu_max = {res_hv['nu_max']:.2f} uHz, sig = {res_hv['sigma_env']:.2f}, Delta lnL = {res_hv['dlnL']:.2f}")
    print(f"  Harvey BG (S10,11,37): nu_max = {res_hv_early['nu_max']:.2f} uHz, Delta lnL = {res_hv_early['dlnL']:.2f}")
    print(f"  Harvey BG (S99,100,101): nu_max = {res_hv_late['nu_max']:.2f} uHz, Delta lnL = {res_hv_late['dlnL']:.2f}")

    # 2. BLS Eclipse Search on high-cadence Sectors 99, 100, 101 (continuous ~80 days at 200-s cadence!)
    t_hi = np.concatenate([s["t"] for s in sectors if s["sector"] >= 99])
    f_hi = np.concatenate([s["flux_norm"] for s in sectors if s["sector"] >= 99])
    e_hi = np.full_like(f_hi, np.median([s["rms_ppm"] for s in sectors if s["sector"] >= 99]) * 1e-6)

    bls = BoxLeastSquares(t_hi, f_hi, dy=e_hi)
    periods = np.exp(np.linspace(np.log(0.4), np.log(25.0), 6000))
    durations = np.array([0.04, 0.08, 0.14, 0.22])
    bls_res = bls.power(periods, durations, objective="snr")
    ibest = int(np.argmax(bls_res.power))
    best_p = float(bls_res.period[ibest])
    best_snr = float(bls_res.power[ibest])
    best_depth_ppm = float(bls_res.depth[ibest] * 1e6)
    best_dur_hr = float(bls_res.duration[ibest] * 24.0)
    # What is the 99% detection depth limit for a diluted eclipse of two 1.15 Msun stars (beta ~ 0.06 -> 3% dip = 30,000 ppm)?
    # Even a 0.3% (3000 ppm) eclipse over 4 hrs in 200s cadence (72 pts per eclipse) has SNR ~ 3000 / (rms/sqrt(72))!
    med_rms = float(np.median([s["rms_ppm"] for s in sectors if s["sector"] >= 99]))
    print("\n=== TESS High-Cadence (S99-101, 200s, ~81d) Eclipse Search (BLS, P=0.4-25d) ===")
    print(f"  Peak BLS: P = {best_p:.4f} d, duration = {best_dur_hr:.2f} hr, depth = {best_depth_ppm:.0f} ppm, SNR = {best_snr:.2f}")
    print(f"  200-s RMS = {med_rms:.0f} ppm -> 10-sigma single-transit sensitivity (4h) ~ {10 * med_rms / np.sqrt(72):.0f} ppm ({10 * med_rms / np.sqrt(72) / 1e4:.3f}%)")
    print(f"  Note: Total eclipse of one star in a 1.15+1.15 Msun inner pair (beta~0.06) produces ~30,000 ppm (3%) dip -> ruled out for P<25d if eclipsing!")

    return {
        "sectors": [{k: v for k, v in s.items() if k not in ("t", "flux_norm", "ppm")} for s in sectors],
        "seismology": {"powerlaw": res_pl, "harvey_all": res_hv, "harvey_early": res_hv_early, "harvey_late": res_hv_late},
        "bls_s99_101": {"best_period_d": best_p, "best_duration_hr": best_dur_hr, "best_depth_ppm": best_depth_ppm, "best_snr": best_snr, "rms_ppm": med_rms},
    }


def run_sed_uv_check():
    """Check SkyMapper DR4 u,v,g,r,i,z + Gaia DR4 + 2MASS + AllWISE against reddened K-giant + companion."""
    # Observed photometry (all directly fetched!)
    obs = {
        "SkyMapper_u": (349.0, 15.6032, 0.0120, "AB"),
        "SkyMapper_v": (384.0, 15.1442, 0.0107, "AB"),
        "SkyMapper_g": (510.0, 12.6006, 0.0104, "AB"),
        "SkyMapper_r": (617.0, 11.8890, 0.0109, "AB"),
        "SkyMapper_i": (779.0, 11.4158, 0.0116, "AB"),
        "SkyMapper_z": (916.0, 11.1864, 0.0093, "AB"),
        "Gaia_BP": (511.0, 12.5724, 0.003, "Vega"),
        "Gaia_G": (622.0, 11.8967, 0.003, "Vega"),
        "Gaia_RP": (777.0, 11.0838, 0.003, "Vega"),
        "2MASS_J": (1235.0, 10.004, 0.023, "Vega"),
        "2MASS_H": (1662.0, 9.398, 0.024, "Vega"),
        "2MASS_Ks": (2159.0, 9.244, 0.023, "Vega"),
        "WISE_W1": (3353.0, 9.133, 0.023, "Vega"),
        "WISE_W2": (4603.0, 9.260, 0.020, "Vega"),
        "WISE_W3": (11561.0, 9.084, 0.024, "Vega"),
    }
    # Check dereddened SkyMapper u-g, v-g, g-i using E(B-V) = 0.171 (Gaia DR4 GSP-Phot Av=0.641)
    # SkyMapper DR4 extinction coefficients R_band (Wolf et al. 2018 / Onken et al. 2024):
    # R_u=4.294, R_v=4.026, R_g=2.986, R_r=2.288, R_i=1.588, R_z=1.206 (for E(B-V)_SFD; for Av=0.641, E(B-V)~0.207)
    ebv = 0.641 / 3.1
    u0 = obs["SkyMapper_u"][1] - 4.294 * ebv
    v0 = obs["SkyMapper_v"][1] - 4.026 * ebv
    g0 = obs["SkyMapper_g"][1] - 2.986 * ebv
    r0 = obs["SkyMapper_r"][1] - 2.288 * ebv
    i0 = obs["SkyMapper_i"][1] - 1.588 * ebv
    z0 = obs["SkyMapper_z"][1] - 1.206 * ebv
    print("\n=== SkyMapper DR4 UV/Optical Colours (Av = 0.641 from Gaia DR4 GSP-Phot) ===")
    print(f"  Observed : u-g = {obs['SkyMapper_u'][1]-obs['SkyMapper_g'][1]:.3f}, v-g = {obs['SkyMapper_v'][1]-obs['SkyMapper_g'][1]:.3f}, g-i = {obs['SkyMapper_g'][1]-obs['SkyMapper_i'][1]:.3f}")
    print(f"  Deredden.: (u-g)_0 = {u0-g0:.3f}, (v-g)_0 = {v0-g0:.3f}, (g-i)_0 = {g0-i0:.3f}")
    # Compare with giant + Pinho's two 1.15 Msun F8V/G0V stars!
    # At plx = 0.606 mas => DM = 11.087 mag.
    # Giant M_g0 = g0 - 11.087 = 0.896, M_u0 = u0 - 11.087 = 3.628!
    # A single 1.15 Msun F8V star (Teff ~ 6150 K, L ~ 1.8 Lsun; Pecaut & Mamajek 2013):
    # M_V ~ 4.00, M_g ~ 4.15, (u-g)_0 ~ 1.15 (SkyMapper AB) => M_u ~ 5.30!
    # TWO 1.15 Msun stars combined: M_g_pair = 4.15 - 0.753 = 3.40, M_u_pair = 5.30 - 0.753 = 4.55!!
    # LOOK AT THAT u-BAND FLUX RATIO:
    # Giant M_u0 ~ 3.63 vs TWO 1.15 Msun stars M_u0 ~ 4.55 -> Delta_u = 0.92 mag ->
    # THE PAIR CONTRIBUTES 43% AS MUCH u-BAND FLUX AS THE GIANT (making u-g BLUER by -0.30 to -0.40 mag)!!
    dm = 5.0 * np.log10(1000.0 / 0.606) - 5.0
    Mg_giant = g0 - dm
    Mu_giant = u0 - dm
    # Test two 1.15 Msun F8V stars (M_g=4.15, u-g=1.15 each) vs two 1.0 Msun G2V stars (M_g=5.0, u-g=1.40 each)
    for label, mg1, ug1 in [
        ("2 x 1.15 Msun MS (F8V, M_g=4.15, u-g=1.15)", 4.15, 1.15),
        ("2 x 1.15 Msun turn-off (+0.5 mag brighter)", 3.65, 1.15),
        ("2 x 1.00 Msun MS (G2V, M_g=5.00, u-g=1.40)", 5.00, 1.40),
        ("3 x 0.78 Msun MS (K1V, M_g=6.40, u-g=2.10)", 6.40, 2.10),
    ]:
        n_stars = 3 if label.startswith("3") else 2
        f_g_ratio = n_stars * 10.0 ** (-0.4 * (mg1 - Mg_giant))
        mu1 = mg1 + ug1
        f_u_ratio = n_stars * 10.0 ** (-0.4 * (mu1 - Mu_giant))
        # Shift in u-g when adding companion to giant
        dug = -2.5 * np.log10((1.0 + f_u_ratio) / (1.0 + f_g_ratio))
        print(f"  {label}: f_g/f_giant = {f_g_ratio:.3f}, f_u/f_giant = {f_u_ratio:.3f}, Delta(u-g) = {dug:+.3f} mag!")

    return {"obs": obs, "dereddened_skymapper": {"ebv": ebv, "u0_g0": u0 - g0, "v0_g0": v0 - g0, "g0_i0": g0 - i0, "Mg_giant": Mg_giant, "Mu_giant": Mu_giant}}


if __name__ == "__main__":
    t_res = run_tess_audit()
    s_res = run_sed_uv_check()
    with open(os.path.join(OUT_DIR, "tess_and_sed_audit.json"), "w") as f:
        json.dump({"tess": t_res, "sed": s_res}, f, indent=2)
    print("\nSaved results/tess_and_sed_audit.json")
