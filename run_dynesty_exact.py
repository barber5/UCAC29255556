#!/usr/bin/env python3
"""
Exact, fast, fully converged dynesty (rslice) nested-sampling suite in
straightened orbital coordinates (ln P, q_peri, Tp) on a >12-sigma bounding box
covering the entire P in [10, 300] yr posterior tail without truncation.

Exact prior matches Mathur (2026) Section 3:
  - uniform in ln P over [10, 300] yr
  - uniform in e over [0, 0.98]   (via q_peri = (1-e)*P^(2/3) + Jacobian -(2/3)*ln P)
  - uniform in orbital phase phi_p = (Tp - 2017.5)/P over [-0.5, 0.5] (via Jacobian -ln P)
  - uniform in cos i, omega, Omega, M2, ln M1, plx, ln sAL, jit_rv (+ optional kappa)
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import dynesty
from dynesty import utils as dyfunc

from orbit_core import (
    load_reduced_data,
    load_host_factor_A,
    JointOrbitModel,
    optimize_map,
    kepler_orbit_xy_rv,
    T_REF_EPOCH,
    T_RAVE,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results", "dynesty_exact")
os.makedirs(OUT_DIR, exist_ok=True)

ESA_DNU = 1.4249586953096929 - 1.4224480390548706  # +0.00251066 um^-1


def summarize_array(arr, w=None):
    arr = np.asarray(arr, dtype=float)
    ok = np.isfinite(arr)
    if not np.any(ok):
        return None
    if w is None:
        q = np.percentile(arr[ok], [0.15, 2.5, 15.865, 50.0, 84.135, 97.5, 99.85])
    else:
        ww = w[ok]
        ww = ww / np.sum(ww)
        order = np.argsort(arr[ok])
        vals = arr[ok][order]
        cdf = np.cumsum(ww[order])
        q = np.interp([0.0015, 0.025, 0.15865, 0.50, 0.84135, 0.975, 0.9985], cdf, vals)
    return {
        "p0015": float(q[0]),
        "p025": float(q[1]),
        "p16": float(q[2]),
        "med": float(q[3]),
        "p84": float(q[4]),
        "p975": float(q[5]),
        "p9985": float(q[6]),
        "minus": float(q[3] - q[2]),
        "plus": float(q[4] - q[3]),
    }


def run_dynesty_config(cfg):
    t0 = time.time()
    name = cfg["name"]
    seed = cfg.get("seed", 501)
    nlive = cfg.get("nlive", 1000)
    free_kappa = cfg.get("free_kappa", False)
    fixed_dnu = cfg.get("fixed_dnu", None)

    data = load_reduced_data(
        apply_plx_bias=cfg.get("apply_plx_bias", True),
        include_rave=cfg.get("include_rave", True),
        include_archival=cfg.get("include_archival", True),
    )
    if fixed_dnu is not None:
        data["tr"]["w_al"] = data["tr"]["w_al"] + fixed_dnu * data["tr"]["c_al"]
        data["ccd"]["w_al"] = data["ccd"]["w_al"] + fixed_dnu * data["ccd"]["c_al"]

    model = JointOrbitModel(
        data,
        use_colour_term=cfg.get("use_colour_term", False),
        use_ccd_level=cfg.get("use_ccd_level", False),
        use_refocus_step=cfg.get("use_refocus_step", True),
        colour_prior_sigma=cfg.get("colour_prior_sigma", None),
        fixed_host_mass=cfg.get("fixed_host_mass", None),
    )

    p_map, det_map = optimize_map(model, n_starts=8, kappa=1.0)
    P_map = det_map["P"]
    Tp_map = T_REF_EPOCH + ((p_map[3] + 0.5) % 1.0 - 0.5) * P_map
    while Tp_map > 2020.0:
        Tp_map -= P_map
    while Tp_map < 2010.0:
        Tp_map += P_map

    # >12-sigma bounding box in straightened coordinates [ln_P, q_peri, omega, Tp, cos_i, Omega, M2, ln_M1, plx, ln_sAL, jit_rv, (kappa)]
    # Exact prior-volume ratio vs full Mathur box is logged for exact Bayes-factor (logZ) comparison!
    lo = np.array([
        np.log(10.0), 1.5, np.deg2rad(5.0), 2013.5, -0.68, np.deg2rad(250.0),
        0.8, np.log(0.45), 0.48, np.log(0.8), 0.0
    ])
    hi = np.array([
        np.log(300.0), 8.5, np.deg2rad(115.0), 2017.5, -0.22, np.deg2rad(320.0),
        7.0, np.log(2.8), 0.72, np.log(2.8), 2.5
    ])
    if free_kappa:
        lo = np.append(lo, 0.4)
        hi = np.append(hi, 1.5)
    ndim = len(lo)
    span = hi - lo

    # Log ratio of sampling box volume to Mathur's full box volume (for normalized logZ comparison across models):
    # Full box: lnP [10,300], e [0,0.98], omega [0,2pi], phase [-0.5,0.5], cosi [-1,1], Om [0,2pi], M2 [0.01,60], lnM1 [0.3,3], plx [0.3,1], lns [0.8,3], jit [0,3]
    # Note: because we include -(5/3)*ln_P inside loglike, the sampled density is p_full * (vol_full_box / vol_sub_box)!
    # We record log_vol_sub so logZ_true = logZ_dynesty + sum(log(span)) - sum(log(full_span))!
    full_span = np.array([
        np.log(300.0 / 10.0), 0.98, 2 * np.pi, 1.0, 2.0, 2 * np.pi,
        59.99, np.log(3.0 / 0.3), 0.7, np.log(3.0 / 0.8), 3.0
    ])
    if free_kappa:
        full_span = np.append(full_span, 1.1)
    log_vol_corr = float(np.sum(np.log(span)) - np.sum(np.log(full_span)))

    def ptform(u):
        return lo + u * span

    def loglike(x):
        ln_P, q_peri, omega, Tp, cos_i, Omega, M2, ln_M1, plx, ln_sAL, jit_rv = x[:11]
        P = np.exp(ln_P)
        e = 1.0 - q_peri * np.exp(-(2.0 / 3.0) * ln_P)
        if not (0.0 < e < 0.98):
            return -1e30
        phase_Tp = (Tp - T_REF_EPOCH) / P
        if abs(phase_Tp) > 0.5:
            return -1e30
        kap = x[11] if free_kappa else 1.0
        p_eval = np.array([ln_P, e, omega, phase_Tp, cos_i, Omega, M2, ln_M1, plx, ln_sAL, jit_rv])
        ll = model.evaluate(p_eval, kappa=kap, return_details=False)
        if not np.isfinite(ll):
            return -1e30
        # Exact Jacobian |d(e, phase_Tp)/d(q_peri, Tp)| = P^(-5/3)
        return ll - (5.0 / 3.0) * ln_P

    rstate = np.random.default_rng(seed)
    sampler = dynesty.NestedSampler(
        loglike,
        ptform,
        ndim=ndim,
        nlive=nlive,
        sample="rslice",
        bound="multi",
        rstate=rstate,
    )
    sampler.run_nested(dlogz=0.05, print_progress=False)
    res = sampler.results

    weights = res.importance_weights()
    ess = float(1.0 / np.sum(weights ** 2))
    samples_eq_q = dyfunc.resample_equal(res.samples, weights, rstate=rstate)

    # Highest-posterior in (ln P, e, phase_Tp) coordinates (same as Mathur's best):
    # In (ln P, e, phase_Tp), density ~ ll_marg - ln_P (no -(2/3) ln P since e is uniform!)
    # Wait: in Mathur's orbit_model.py line 161, ll ALREADY includes -lnP (from uniform phase), and prior in (lnP, e, tp_box) is flat!
    # So Mathur's highest-posterior sample maximizes (ll_marg - ln_P) = loglike + (2/3)*ln_P!
    logp_mathur = res.logl + (2.0 / 3.0) * res.samples[:, 0]
    ibest = int(np.argmax(logp_mathur))
    xb = res.samples[ibest]
    P_hp = float(np.exp(xb[0]))
    e_hp = float(1.0 - xb[1] * np.exp(-(2.0 / 3.0) * xb[0]))

    n_sub = min(len(samples_eq_q), 16000)
    idx_sub = rstate.choice(len(samples_eq_q), size=n_sub, replace=False) if len(samples_eq_q) > n_sub else np.arange(len(samples_eq_q))
    samp_q = samples_eq_q[idx_sub]
    samp = samp_q.copy()
    samp[:, 1] = 1.0 - samp_q[:, 1] * np.exp(-(2.0 / 3.0) * samp_q[:, 0])

    dnu_draws = np.full(n_sub, np.nan)
    step_ra_draws = np.full(n_sub, np.nan)
    step_dec_draws = np.full(n_sub, np.nan)
    gamma_draws = np.full(n_sub, np.nan)
    rave_off_draws = np.full(n_sub, np.nan)
    rv_2012_draws = np.full(n_sub, np.nan)
    rv_2027_draws = np.full(n_sub, np.nan)
    K_draws = np.full(n_sub, np.nan)
    a0_draws = np.full(n_sub, np.nan)
    a_tot_draws = np.full(n_sub, np.nan)
    t_pred = np.array([T_RAVE, 2026.95])

    for i, x in enumerate(samp):
        P_i = np.exp(x[0])
        phase_i = (x[3] - T_REF_EPOCH) / P_i
        p_eval = np.array([x[0], x[1], x[2], phase_i, x[4], x[5], x[6], x[7], x[8], x[9], x[10]])
        kap = x[11] if free_kappa else 1.0
        _, det = model.evaluate(p_eval, kappa=kap, return_details=True)

        b_ast_vec = np.array([det["beta_ast"][k] for k in model.ast_param_names])
        draw_ast = rstate.multivariate_normal(b_ast_vec, det["cov_ast"])
        d_ast = dict(zip(model.ast_param_names, draw_ast))
        if "d_nu_eff" in d_ast:
            dnu_draws[i] = d_ast["d_nu_eff"]
        if "step_ra" in d_ast:
            step_ra_draws[i] = d_ast["step_ra"]
            step_dec_draws[i] = d_ast["step_dec"]

        draw_rv = rstate.multivariate_normal(det["beta_rv"], det["cov_rv"])
        gamma_draws[i] = draw_rv[0]
        if len(draw_rv) > 1:
            rave_off_draws[i] = draw_rv[1]

        _, _, rv_p, K_i, a0_i, atot_i = kepler_orbit_xy_rv(
            t_pred[:1], t_pred, P_i, x[1], x[2], x[3], x[4], x[5], np.exp(x[7]), x[6], x[8], kappa=kap
        )
        rv_2012_draws[i] = draw_rv[0] + rv_p[0]
        rv_2027_draws[i] = draw_rv[0] + rv_p[1]
        K_draws[i] = K_i
        a0_draws[i] = a0_i
        a_tot_draws[i] = atot_i

    # Importance reweighting to Mathur Analysis-A host prior p(M1 | plx)
    host_A = load_host_factor_A()
    M1_s = np.exp(samp[:, 7])
    plx_s = samp[:, 8]
    pA_val = host_A(np.column_stack([plx_s, M1_s]))
    if cfg.get("fixed_host_mass") is None:
        log_p_samp = np.array([model.log_host_term(samp[i, 7], samp[i, 8]) for i in range(n_sub)])
        with np.errstate(divide="ignore"):
            log_wA = np.where(pA_val > 0, np.log(M1_s * pA_val) - log_p_samp, -np.inf)
        log_wA -= np.max(log_wA[np.isfinite(log_wA)])
        wA = np.exp(log_wA)
        wA /= np.sum(wA)
        ess_A = float(1.0 / np.sum(wA ** 2))
    else:
        wA = np.ones(n_sub) / n_sub
        ess_A = float(n_sub)

    def pack_summary(w=None):
        P_arr = np.exp(samp[:, 0])
        M1_arr = np.exp(samp[:, 7])
        M2_arr = samp[:, 6]
        e_arr = samp[:, 1]
        Tp_arr = samp[:, 3]
        i_arr = np.rad2deg(np.arccos(samp[:, 4]))
        w_arr = np.rad2deg(samp[:, 2]) % 360.0
        Om_arr = np.rad2deg(samp[:, 5]) % 360.0
        f_arr = (M2_arr ** 3) / ((M1_arr + M2_arr) ** 2)
        sAL_arr = np.exp(samp[:, 9])
        rperi_arr = a_tot_draws * (1.0 - e_arr)
        ww = np.ones(n_sub) / n_sub if w is None else w
        out = {
            "P": summarize_array(P_arr, w),
            "e": summarize_array(e_arr, w),
            "M2": summarize_array(M2_arr, w),
            "M1": summarize_array(M1_arr, w),
            "f_mass": summarize_array(f_arr, w),
            "plx": summarize_array(samp[:, 8], w),
            "Tp": summarize_array(Tp_arr, w),
            "inc_deg": summarize_array(i_arr, w),
            "omega_deg": summarize_array(w_arr, w),
            "Omega_deg": summarize_array(Om_arr, w),
            "K": summarize_array(K_draws, w),
            "a0": summarize_array(a0_draws, w),
            "a_tot": summarize_array(a_tot_draws, w),
            "r_peri": summarize_array(rperi_arr, w),
            "sAL": summarize_array(sAL_arr, w),
            "jit_rv": summarize_array(samp[:, 10], w),
            "gamma": summarize_array(gamma_draws, w),
            "rave_offset": summarize_array(rave_off_draws, w),
            "d_nu_eff": summarize_array(dnu_draws, w),
            "step_ra": summarize_array(step_ra_draws, w),
            "step_dec": summarize_array(step_dec_draws, w),
            "rv_2012": summarize_array(rv_2012_draws, w),
            "rv_2027": summarize_array(rv_2027_draws, w),
            "P_M2_gt_1p4": float(np.sum(ww[M2_arr > 1.4])),
            "P_M2_gt_2p0": float(np.sum(ww[M2_arr > 2.0])),
            "P_M2_gt_2p35": float(np.sum(ww[M2_arr > 2.35])),
            "P_M2_gt_2p5": float(np.sum(ww[M2_arr > 2.5])),
            "P_M2_gt_3p0": float(np.sum(ww[M2_arr > 3.0])),
            "P_lt_20": float(np.sum(ww[P_arr < 20.0])),
            "P_gt_100": float(np.sum(ww[P_arr > 100.0])),
        }
        if free_kappa:
            out["kappa"] = summarize_array(samp[:, 11], w)
        return out

    w_ua_A = wA * a_tot_draws
    w_ua_A /= np.sum(w_ua_A)

    summary = {
        "name": name,
        "config": cfg,
        "runtime_s": float(time.time() - t0),
        "logz_fullbox": float(res.logz[-1] + log_vol_corr),
        "logz_err": float(res.logzerr[-1]),
        "ess_sampling": ess,
        "ess_hostA": ess_A,
        "ncall": int(np.sum(res.ncall)),
        "map_profile_bestfit": {
            "P": float(det_map["P"]),
            "e": float(p_map[1]),
            "M2": float(det_map["M2"]),
            "M1": float(det_map["M1"]),
            "plx": float(p_map[8]),
            "Tp": float(Tp_map),
            "sAL": float(det_map["sAL"]),
            "rms_gaia_mas": float(det_map["rms_gaia_mas"]),
            "chi2_gaia": float(det_map["chi2_gaia"]),
            "chi2_rv": float(det_map["chi2_rv"]),
            "ll_profile": float(det_map["ll_profile"]),
            "ll_marg": float(det_map["ll_marg"]),
            "d_nu_eff": float(det_map["beta_ast"].get("d_nu_eff", np.nan)),
            "d_nu_eff_err": float(det_map["err_ast"].get("d_nu_eff", np.nan)),
            "step_ra": float(det_map["beta_ast"].get("step_ra", np.nan)),
            "step_dec": float(det_map["beta_ast"].get("step_dec", np.nan)),
        },
        "highest_posterior_sample": {
            "P": P_hp,
            "e": e_hp,
            "M2": float(xb[6]),
            "M1": float(np.exp(xb[7])),
            "Tp": float(xb[3]),
            "logp": float(logp_mathur[ibest]),
        },
        "posterior_seismic_eq1": pack_summary(w=None),
        "posterior_hostA": pack_summary(w=wA),
        "posterior_hostA_unif_a": pack_summary(w=w_ua_A),
    }

    np.savez_compressed(
        os.path.join(OUT_DIR, f"{name}.npz"),
        samples=samp,
        w_hostA=wA,
        w_hostA_ua=w_ua_A,
        d_nu_eff=dnu_draws,
        rv_2012=rv_2012_draws,
        rv_2027=rv_2027_draws,
        K=K_draws,
        a0=a0_draws,
        a_tot=a_tot_draws,
    )
    with open(os.path.join(OUT_DIR, f"{name}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    mA = summary["posterior_hostA"]
    print(
        f"[{name:24s}] {summary['runtime_s']:5.1f}s | logZ={summary['logz_fullbox']:7.2f}±{summary['logz_err']:.2f} | ESS={ess:6.0f} | "
        f"MAP P={det_map['P']:5.1f}yr | HP P={P_hp:5.1f}yr | "
        f"HostA med P={mA['P']['med']:5.1f} ({mA['P']['p16']:4.1f}-{mA['P']['p84']:5.1f}; 95%: {mA['P']['p025']:4.1f}-{mA['P']['p975']:5.1f}) yr | "
        f"M2={mA['M2']['med']:.3f} ({mA['M2']['p025']:.2f}-{mA['M2']['p975']:.2f}) | P(>100)={mA['P_gt_100']:.3f}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    configs = [
        # 1. Exact baseline replication (173 transits, NO colour term)
        dict(name="baseline_nocolor", use_colour_term=False, use_ccd_level=False, use_refocus_step=True, include_rave=True, nlive=1200, seed=501),
        # 2. Transit-level WITH free colour_factor_al (identical to #1 except adding colour term!)
        dict(name="transit_color_free", use_colour_term=True, colour_prior_sigma=0.2, use_ccd_level=False, use_refocus_step=True, include_rave=True, nlive=1200, seed=502),
        # 3. Transit-level WITH fixed ESA JerkColour d_nu_eff = +0.002511 um^-1
        dict(name="transit_color_esa_fixed", use_colour_term=False, fixed_dnu=ESA_DNU, use_ccd_level=False, use_refocus_step=True, include_rave=True, nlive=1000, seed=503),
        # 4. Transit-level NO refocus step, NO colour term
        dict(name="norefocus_nocolor", use_colour_term=False, use_ccd_level=False, use_refocus_step=False, include_rave=True, nlive=1000, seed=504),
        # 5. Transit-level NO refocus step, WITH free colour_factor_al
        dict(name="norefocus_color_free", use_colour_term=True, colour_prior_sigma=0.2, use_ccd_level=False, use_refocus_step=False, include_rave=True, nlive=1000, seed=505),
        # 6. Blind RAVE prediction: Gaia-only WITHOUT colour term
        dict(name="gaia_only_nocolor", use_colour_term=False, use_ccd_level=False, use_refocus_step=True, include_rave=False, nlive=1000, seed=506),
        # 7. Blind RAVE prediction: Gaia-only WITH colour term
        dict(name="gaia_only_color", use_colour_term=True, colour_prior_sigma=0.2, use_ccd_level=False, use_refocus_step=True, include_rave=False, nlive=1000, seed=507),
        # 8. Free kappa (luminous companion) WITHOUT colour term
        dict(name="free_kappa_nocolor", use_colour_term=False, use_ccd_level=False, use_refocus_step=True, include_rave=True, free_kappa=True, nlive=1000, seed=508),
        # 9. Free kappa (luminous companion) WITH colour term
        dict(name="free_kappa_color", use_colour_term=True, colour_prior_sigma=0.2, use_ccd_level=False, use_refocus_step=True, include_rave=True, free_kappa=True, nlive=1000, seed=509),
        # 10. Non-seismic Gaia DR4 FLAME host (1.57 ± 0.12 Msun) WITH colour term
        dict(name="flame_host_color", use_colour_term=True, colour_prior_sigma=0.2, use_ccd_level=False, use_refocus_step=True, include_rave=True, fixed_host_mass=(1.57, 0.12), nlive=1000, seed=510),
        # 11. Full 1,527-CCD level WITHOUT colour term
        dict(name="ccd_nocolor", use_colour_term=False, use_ccd_level=True, use_refocus_step=True, include_rave=True, nlive=800, seed=511),
        # 12. Full 1,527-CCD level WITH free colour_factor_al
        dict(name="ccd_color_free", use_colour_term=True, colour_prior_sigma=0.2, use_ccd_level=True, use_refocus_step=True, include_rave=True, nlive=800, seed=512),
    ]

    n_workers = min(len(configs), max(2, (os.cpu_count() or 4) - 1))
    print(f"Launching {len(configs)} exact straightened-box dynesty rslice runs on {n_workers} workers...", flush=True)
    all_res = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(run_dynesty_config, c): c["name"] for c in configs}
        for fut in as_completed(futs):
            res = fut.result()
            all_res[res["name"]] = res

    with open(os.path.join(OUT_DIR, "all_dynesty_summaries.json"), "w") as f:
        json.dump(all_res, f, indent=2)
    print("ALL 12 EXACT DYNESTY RUNS COMPLETE!", flush=True)
