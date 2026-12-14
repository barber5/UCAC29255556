#!/usr/bin/env python3
"""
1. Exact period profile likelihoods Delta chi2(P) with and without Gaia DR4 colour_factor_al.
2. Control-star benchmark in ESA Gaia DR4 EpochAstrometryGoldenSample (region=A2022)
   to compare within-transit vs between-transit chromaticity in single K giants of G~11.9.
3. Empirical SkyMapper DR4 UV (u-g)_0 and (v-g)_0 benchmark of single K giants matching
   UCAC2 9255556's Teff, logg, [M/H], and reddening to test Ricardo Pinho's 1.15+1.15 Msun pair.
"""
import json
import os
import requests
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from orbit_core import load_reduced_data, JointOrbitModel, optimize_map, T_REF_EPOCH
from fetch_gaia_dr4 import HTTPFile, source_id_to_quat_code, find_matching_files, CDN_BASE, SOURCE_ID

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)


def run_period_profiles():
    print("=== Computing exact period profile likelihoods P in [10, 300] yr ===", flush=True)
    data = load_reduced_data(apply_plx_bias=True, include_rave=True, include_archival=True)
    ESA_DNU = 1.4249586953096929 - 1.4224480390548706
    data_esa = load_reduced_data(apply_plx_bias=True, include_rave=True, include_archival=True)
    data_esa["tr"]["w_al"] = data_esa["tr"]["w_al"] + ESA_DNU * data_esa["tr"]["c_al"]

    P_grid = [10, 12, 15, 18, 20, 23, 26, 29, 32, 36, 40, 45, 50, 56, 65, 80, 100, 130, 180, 240, 300]
    models = {
        "baseline_nocolor": JointOrbitModel(data, use_colour_term=False, use_ccd_level=False, use_refocus_step=True),
        "transit_color_free": JointOrbitModel(data, use_colour_term=True, use_ccd_level=False, use_refocus_step=True),
        "transit_color_esa_fixed": JointOrbitModel(data_esa, use_colour_term=False, use_ccd_level=False, use_refocus_step=True),
        "ccd_color_free": JointOrbitModel(data, use_colour_term=True, use_ccd_level=True, use_refocus_step=True),
    }

    profiles = {}
    for mname, m in models.items():
        rows = []
        for P in P_grid:
            p, det = optimize_map(m, fixed_P=float(P), n_starts=3)
            rows.append({
                "P": float(P),
                "ll_prof": float(det["ll_profile"]),
                "e": float(p[1]),
                "M2": float(det["M2"]),
                "M1": float(det["M1"]),
                "sAL": float(det["sAL"]),
                "d_nu_eff": float(det["beta_ast"].get("d_nu_eff", np.nan)),
            })
        max_ll = max(r["ll_prof"] for r in rows)
        for r in rows:
            r["dchi2"] = 2.0 * (max_ll - r["ll_prof"])
        profiles[mname] = rows
        best_r = min(rows, key=lambda r: r["dchi2"])
        print(f"  [{mname}] grid min at P={best_r['P']:.0f} yr (M2={best_r['M2']:.3f}, e={best_r['e']:.3f}, max_ll={max_ll:.2f})", flush=True)
        d20 = [r["dchi2"] for r in rows if r["P"] == 20][0]
        d300 = [r["dchi2"] for r in rows if r["P"] == 300][0]
        print(f"      Delta chi2(20 yr)={d20:.2f}, Delta chi2(300 yr)={d300:.2f}", flush=True)

    with open(os.path.join(OUT_DIR, "period_profiles.json"), "w") as f:
        json.dump(profiles, f, indent=2)
    return profiles


def run_control_stars_chromaticity():
    print("\n=== Control-star chromaticity benchmark in ESA Gaia DR4 EpochAstrometryGoldenSample ===", flush=True)
    sess = requests.Session()
    qcode = source_id_to_quat_code(SOURCE_ID)
    # Grab GaiaSource shard to find single K giants (G=11.4-12.4, bp_rp=1.3-1.7, ruwe<1.25)
    gs_files = find_matching_files("GaiaSource", qcode, sess)
    pf_gs = pq.ParquetFile(HTTPFile(f"{CDN_BASE}/GaiaSource/{gs_files[0][0]}", sess))
    t_gs = pf_gs.read_row_group(0, columns=[
        "source_id", "ra", "dec", "phot_g_mean_mag", "bp_rp", "ruwe",
        "nu_eff_used_in_astrometry", "pseudocolour", "pseudocolour_error",
        "teff", "logg", "mh", "ag", "ipd_gof_harmonic_amplitude"
    ]).to_pandas()

    # Single K giants near same brightness & colour
    ctrl_cand = t_gs[
        (t_gs["phot_g_mean_mag"].between(11.5, 12.3))
        & (t_gs["bp_rp"].between(1.30, 1.70))
        & (t_gs["ruwe"] < 1.20)
        & (t_gs["source_id"] != SOURCE_ID)
    ].copy()
    print(f"  Found {len(ctrl_cand)} candidate single K giants in GaiaSource shard 0")

    # Find which ones are in the SAME EpochAstrometryGoldenSample parquet shard as UCAC2 9255556!
    ea_files = find_matching_files("Golden_sample/EpochAstrometryGoldenSample", qcode, sess)
    ctrl_results = []
    # Check first 2 shards that overlap ctrl_cand source_ids
    cand_ids = set(ctrl_cand["source_id"].values.tolist())
    for rel, _ in ea_files:
        if len(ctrl_results) >= 12:
            break
        pf = pq.ParquetFile(HTTPFile(f"{CDN_BASE}/Golden_sample/EpochAstrometryGoldenSample/{rel}", sess))
        idx = pf.schema_arrow.get_field_index("source_id")
        for rg in range(pf.num_row_groups):
            if len(ctrl_results) >= 12:
                break
            st = pf.metadata.row_group(rg).column(idx).statistics
            matching = [s for s in cand_ids if st.min <= s <= st.max]
            if not matching:
                continue
            t_id = pf.read_row_group(rg, columns=["source_id"]).to_pandas()
            present = sorted(set(t_id["source_id"]).intersection(matching))
            if not present:
                continue
            cols = ["source_id", "transit_id", "obs_time_tcb", "obs_time_bary_corr", "scan_pos_angle",
                    "parallax_factor_al", "colour_factor_al", "centroid_pos_al", "centroid_pos_error_al",
                    "used_by_agis_al", "blended", "multipeak", "nu_eff_used_in_astrometry"]
            df_rg = pf.read_row_group(rg, columns=cols).to_pandas()
            for sid in present[:12 - len(ctrl_results)]:
                sub = df_rg[df_rg["source_id"] == sid]
                # Reduce exactly like UCAC2 9255556
                tr_list, dw_list, dc_list, ec_list = [], [], [], []
                for _, r in sub.iterrows():
                    if r["blended"] or r["multipeak"]:
                        continue
                    used = np.asarray(r["used_by_agis_al"], dtype=bool)
                    w = np.asarray(r["centroid_pos_al"], dtype=float)
                    e = np.asarray(r["centroid_pos_error_al"], dtype=float)
                    t_ns = np.asarray(r["obs_time_tcb"], dtype=np.int64)
                    psi = np.deg2rad(np.asarray(r["scan_pos_angle"], dtype=float))
                    cf = np.asarray(r["colour_factor_al"], dtype=float)
                    idx_k = np.where(used & np.isfinite(w) & np.isfinite(e) & (e > 0))[0]
                    if len(idx_k) < 3:
                        continue
                    med = np.median(w[idx_k])
                    keep = idx_k[np.abs(w[idx_k] - med) <= 5.0 * e[idx_k]]
                    if len(keep) < 3:
                        continue
                    wt = 1.0 / (e[keep] ** 2)
                    wsum = wt.sum()
                    wbar = np.sum(wt * w[keep]) / wsum
                    cbar = np.sum(wt * cf[keep]) / wsum
                    dw_list.append(w[keep] - wbar)
                    dc_list.append(cf[keep] - cbar)
                    ec_list.append(e[keep])
                    t_yr = 2010.0 + (t_ns[keep] + float(r["obs_time_bary_corr"])) / (1e9 * 86400.0 * 365.25)
                    tr_list.append((
                        np.sum(wt * t_yr) / wsum, wbar, 1.0 / np.sqrt(wsum),
                        np.arctan2(np.sum(wt * np.sin(psi[keep])), np.sum(wt * np.cos(psi[keep]))),
                        float(r["parallax_factor_al"]), cbar
                    ))
                if len(tr_list) < 50:
                    continue
                # Within-transit chromaticity slope
                dw, dc, ec = np.concatenate(dw_list), np.concatenate(dc_list), np.concatenate(ec_list)
                wt = 1.0 / (ec ** 2)
                dnu_w = -np.sum(wt * dc * dw) / np.sum(wt * dc * dc)
                rchi2_w = np.sum(wt * (dw + dnu_w * dc) ** 2) / (len(dw) - len(tr_list) - 1)
                ednu_w = np.sqrt(rchi2_w / np.sum(wt * dc * dc))

                # Between-transit 5p + refocus + colour fit
                arr = np.array(tr_list)
                dt = arr[:, 0] - T_REF_EPOCH
                w_tr, e_tr, psi_tr, f_tr, c_tr = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
                s, c = np.sin(psi_tr), np.cos(psi_tr)
                X = np.column_stack([s, c, f_tr, s * dt, c * dt, -c_tr])
                W = 1.0 / (e_tr ** 2)
                cov = np.linalg.inv((X.T * W) @ X)
                beta = cov @ ((X.T * W) @ w_tr)
                res = w_tr - X @ beta
                sAL = float(np.sqrt(np.sum(W * res ** 2) / (len(w_tr) - 6)))
                dnu_tr = float(beta[5])
                ednu_tr = float(np.sqrt(cov[5, 5]) * sAL)
                gs_row = ctrl_cand[ctrl_cand["source_id"] == sid].iloc[0]
                ctrl_results.append({
                    "source_id": int(sid),
                    "g_mag": float(gs_row["phot_g_mean_mag"]),
                    "bp_rp": float(gs_row["bp_rp"]),
                    "ruwe": float(gs_row["ruwe"]),
                    "n_tr": len(tr_list),
                    "sAL": sAL,
                    "dnu_within": float(dnu_w),
                    "ednu_within": float(ednu_w),
                    "dnu_transit": dnu_tr,
                    "ednu_transit": ednu_tr,
                    "diff_sigma": float((dnu_tr - dnu_w) / np.hypot(ednu_tr, ednu_w)),
                })
                print(
                    f"  Ctrl {sid}: G={gs_row['phot_g_mean_mag']:.2f}, sAL={sAL:.2f}, "
                    f"dnu_within={dnu_w:+.5f}±{ednu_w:.5f}, dnu_transit={dnu_tr:+.5f}±{ednu_tr:.5f} "
                    f"(diff={ctrl_results[-1]['diff_sigma']:+.2f}σ)",
                    flush=True,
                )

    with open(os.path.join(OUT_DIR, "control_stars_chromaticity.json"), "w") as f:
        json.dump(ctrl_results, f, indent=2)
    return ctrl_results, t_gs


def run_skymapper_uv_benchmark(t_gs):
    print("\n=== Empirical SkyMapper DR4 UV benchmark of single metal-rich K giants ===", flush=True)
    # Select single K giants in same sky patch matching UCAC2 9255556: Teff 4400-4700 K, logg 2.0-2.6, mh 0.0-0.35
    kg = t_gs[
        (t_gs["ruwe"] < 1.25)
        & (t_gs["teff"].between(4400, 4700))
        & (t_gs["logg"].between(2.0, 2.6))
        & (t_gs["mh"].between(0.0, 0.35))
        & (t_gs["phot_g_mean_mag"].between(10.5, 13.5))
        & (t_gs["source_id"] != SOURCE_ID)
    ].head(35)
    print(f"  Querying SkyMapper DR4 for {len(kg)} matching single K giants...")
    sess = requests.Session()
    matches = []
    for _, row in kg.iterrows():
        ra, dec = float(row["ra"]), float(row["dec"])
        try:
            r = sess.get("https://api.skymapper.nci.org.au/public/tap/sync", params={
                "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv",
                "QUERY": f"SELECT TOP 1 u_psf, e_u_psf, v_psf, e_v_psf, g_psf, e_g_psf, i_psf, e_i_psf, flags FROM dr4.master WHERE 1=CONTAINS(POINT('ICRS', raj2000, dej2000), CIRCLE('ICRS', {ra}, {dec}, 0.001)) AND flags = 0"
            }, timeout=10)
            lines = [l for l in r.text.strip().splitlines() if l]
            if len(lines) >= 2:
                vals = lines[1].split(",")
                if vals[0] and vals[2] and vals[4] and vals[6]:
                    u, v, g, i = float(vals[0]), float(vals[2]), float(vals[4]), float(vals[6])
                    ag = float(row["ag"]) if pd.notna(row["ag"]) else 0.51
                    av = ag / 0.80  # Av ~ Ag / 0.80 (for UCAC2: 0.511/0.641 = 0.797)
                    ebv = av / 3.1
                    u0_g0 = (u - g) - (4.294 - 2.986) * ebv
                    v0_g0 = (v - g) - (4.026 - 2.986) * ebv
                    g0_i0 = (g - i) - (2.986 - 1.588) * ebv
                    matches.append({
                        "source_id": int(row["source_id"]), "teff": float(row["teff"]),
                        "logg": float(row["logg"]), "mh": float(row["mh"]), "ag": ag,
                        "u0_g0": u0_g0, "v0_g0": v0_g0, "g0_i0": g0_i0,
                    })
        except Exception:
            pass
    df_m = pd.DataFrame(matches)
    if len(df_m) > 0:
        print(f"  Matched {len(df_m)} single K giants in SkyMapper DR4:")
        for col, tgt in [("u0_g0", 2.732), ("v0_g0", 2.329), ("g0_i0", 0.896)]:
            med = df_m[col].median()
            std = df_m[col].std()
            p16, p84 = df_m[col].quantile([0.16, 0.84])
            print(f"    {col}: single-giant median={med:.3f} (16-84%: {p16:.3f}..{p84:.3f}, std={std:.3f}) | UCAC2 9255556 = {tgt:.3f} (diff = {tgt - med:+.3f} mag, {(tgt - med)/std:+.2f}σ)")
    with open(os.path.join(OUT_DIR, "skymapper_uv_benchmark.json"), "w") as f:
        json.dump(matches, f, indent=2)
    return matches


if __name__ == "__main__":
    run_period_profiles()
    ctrl, t_gs = run_control_stars_chromaticity()
    run_skymapper_uv_benchmark(t_gs)
    print("\nALL PROFILES & CONTROLS COMPLETE!", flush=True)
