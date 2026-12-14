#!/usr/bin/env python3
"""
Independent joint astrometric + radial-velocity Keplerian orbit model
for UCAC2 9255556 (Gaia DR4 6077537779376095104), directly ingesting
official ESA Gaia DR4 EpochAstrometryGoldenSample (including colour_factor_al)
and RvsEpochParametersSingle tables.

Written from scratch without executing any supplied external scripts.
"""
import io
import json
import os
import zipfile
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize

AU_YR_TO_KMS = 4.740470463533348  # 1 au / Julian year in km/s
T_REF_EPOCH = 2017.5
T_REFOCUS = 2018.9199178644764  # 2018-12-03T00:00:00 TCB in Julian year
T_RAVE = 2012.1930184804928     # 2012-03-12T00:00:00 TCB in Julian year
RV_RAVE = -70.65
ERV_RAVE = 1.75

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DR4_DIR = os.path.join(BASE_DIR, "data", "gaia_dr4_official")
V5_ZIP = os.path.join(BASE_DIR, "zenodo_v5", "UCAC2_9255556_code.zip")


def load_reduced_data(apply_plx_bias=True, include_rave=True, include_archival=True):
    """Independently reduce official ESA Gaia DR4 epoch astrometry & RVs."""
    ea = pd.read_parquet(os.path.join(DR4_DIR, "EpochAstrometryGoldenSample.parquet"))
    gs = pd.read_parquet(os.path.join(DR4_DIR, "GaiaSource.parquet")).iloc[0]
    rv_df = pd.read_parquet(os.path.join(DR4_DIR, "RvsEpochParametersSingle.parquet"))

    plx_bias = float(gs["tentative_parallax_bias"]) if apply_plx_bias else 0.0
    nu_eff_used = float(gs["nu_eff_used_in_astrometry"])

    # CCD-level reduction matching standard cuts:
    # drop blended/multipeak transits, keep used_by_agis_al, >=3 CCDs, 5-sigma clip from transit median
    ccd_rows = []
    tr_rows = []
    for _, r in ea.iterrows():
        if bool(r["blended"]) or bool(r["multipeak"]):
            continue
        used = np.asarray(r["used_by_agis_al"], dtype=bool)
        w = np.asarray(r["centroid_pos_al"], dtype=float)
        e = np.asarray(r["centroid_pos_error_al"], dtype=float)
        t_ns = np.asarray(r["obs_time_tcb"], dtype=np.int64)
        psi = np.asarray(r["scan_pos_angle"], dtype=float)
        cf = np.asarray(r["colour_factor_al"], dtype=float)
        bary = float(r["obs_time_bary_corr"])
        f_plx = float(r["parallax_factor_al"])
        tid = int(r["transit_id"])

        idx = np.where(used & np.isfinite(w) & np.isfinite(e) & (e > 0))[0]
        if len(idx) < 3:
            continue
        med_w = np.median(w[idx])
        keep = idx[np.abs(w[idx] - med_w) <= 5.0 * e[idx]]
        if len(keep) < 3:
            continue

        t_yr = 2010.0 + (t_ns[keep] + bary) / (1e9 * 86400.0 * 365.25)
        w_corr = w[keep] - plx_bias * f_plx
        e_k = e[keep]
        psi_k = np.deg2rad(psi[keep])
        cf_k = cf[keep]

        for j in range(len(keep)):
            ccd_rows.append({
                "transit_id": tid, "ccd": int(keep[j]), "t_yr": t_yr[j],
                "w_al": w_corr[j], "e_al": e_k[j], "psi": psi_k[j],
                "f_plx": f_plx, "c_al": cf_k[j],
            })

        wt = 1.0 / (e_k ** 2)
        wsum = wt.sum()
        psi_bar = np.arctan2(np.sum(wt * np.sin(psi_k)), np.sum(wt * np.cos(psi_k)))
        tr_rows.append({
            "transit_id": tid, "n_ccd": len(keep),
            "t_yr": np.sum(wt * t_yr) / wsum,
            "w_al": np.sum(wt * w_corr) / wsum,
            "e_al": 1.0 / np.sqrt(wsum),
            "psi": psi_bar,
            "f_plx": f_plx,
            "c_al": np.sum(wt * cf_k) / wsum,
        })

    ccd_df = pd.DataFrame(ccd_rows).sort_values(["t_yr", "ccd"]).reset_index(drop=True)
    tr_df = pd.DataFrame(tr_rows).sort_values("t_yr").reset_index(drop=True)

    # Radial velocities: valid, no invalid reason, no outlier
    good_rv = rv_df[
        (rv_df["rv_validity_flag"] == True)
        & (rv_df["rv_invalid_reason"] == 0)
        & (rv_df["outlier_status"] == 0)
    ].copy()
    good_rv["t_yr"] = 2010.0 + good_rv["obs_time_rv"].values / 365.25
    good_rv = good_rv.sort_values("t_yr").reset_index(drop=True)

    t_rv = good_rv["t_yr"].values.copy()
    v_rv = good_rv["radial_velocity"].values.astype(float)
    ev_rv = good_rv["radial_velocity_error"].values.astype(float)
    is_rave = np.zeros(len(t_rv), dtype=float)
    if include_rave:
        t_rv = np.concatenate([[T_RAVE], t_rv])
        v_rv = np.concatenate([[RV_RAVE], v_rv])
        ev_rv = np.concatenate([[ERV_RAVE], ev_rv])
        is_rave = np.concatenate([[1.0], is_rave])

    # Archival positions from Zenodo v5 inputs.json (only archival positions; Gaia data is from ESA CDN)
    arch = []
    if include_archival:
        with zipfile.ZipFile(V5_ZIP) as zf:
            inp = json.loads(zf.read("code/data/inputs.json"))
        for p in inp["pos"]:
            arch.append(p)

    return {
        "tr": tr_df,
        "ccd": ccd_df,
        "t_rv": t_rv,
        "v_rv": v_rv,
        "ev_rv": ev_rv,
        "is_rave": is_rave,
        "arch": arch,
        "plx_bias": plx_bias,
        "nu_eff_used": nu_eff_used,
    }


def load_host_factor_A():
    """Load Mathur v5 Analysis-A conditional host density p(M1 | plx) for apples-to-apples reweighting."""
    with zipfile.ZipFile(V5_ZIP) as zf:
        df = pd.read_csv(io.BytesIO(zf.read("code/data/host_factor_A.csv")))
    plx_grid = np.sort(df["true_parallax_mas"].unique())
    m1_grid = np.sort(df["M1_Msun"].unique())
    piv = df.pivot(index="true_parallax_mas", columns="M1_Msun", values="host_factor").loc[plx_grid, m1_grid].values
    interp = RegularGridInterpolator((plx_grid, m1_grid), piv, bounds_error=False, fill_value=0.0)
    return interp


def solve_kepler(M, e):
    """Vectorized Newton-Raphson solver for Kepler's equation E - e*sin(E) = M."""
    M = np.mod(M, 2.0 * np.pi)
    E = M + e * np.sin(M) + 0.5 * (e ** 2) * np.sin(2.0 * M)
    for _ in range(10):
        f = E - e * np.sin(E) - M
        fp = 1.0 - e * np.cos(E)
        dE = f / fp
        E -= dE
        if np.max(np.abs(dE)) < 1e-13:
            break
    return E


def kepler_orbit_xy_rv(t_astro, t_rv, P, e, omega, Tp, cos_i, Omega, M1, M2, plx, kappa=1.0):
    """Compute primary (photocentre) orbit offsets (dra*, ddec) in mas and RV (minus gamma) in km/s."""
    Mtot = M1 + M2
    a_tot = (Mtot * (P ** 2)) ** (1.0 / 3.0)
    a1 = a_tot * (M2 / Mtot)  # au
    a0 = kappa * plx * a1     # mas

    sin_i = np.sqrt(max(0.0, 1.0 - cos_i * cos_i))
    cw, sw = np.cos(omega), np.sin(omega)
    cO, sO = np.cos(Omega), np.sin(Omega)

    # Thiele-Innes constants (mas)
    A = a0 * (cw * cO - sw * sO * cos_i)
    B = a0 * (cw * sO + sw * cO * cos_i)
    F = -a0 * (sw * cO + cw * sO * cos_i)
    G = a0 * (-sw * sO + cw * cO * cos_i)

    sq1me2 = np.sqrt(1.0 - e * e)

    # Astrometry epochs
    M_a = (2.0 * np.pi / P) * (t_astro - Tp)
    E_a = solve_kepler(M_a, e)
    X_a = np.cos(E_a) - e
    Y_a = sq1me2 * np.sin(E_a)
    ddec = A * X_a + F * Y_a
    dra = B * X_a + G * Y_a

    # RV epochs
    K = (2.0 * np.pi * a1 * sin_i / (P * sq1me2)) * AU_YR_TO_KMS
    M_v = (2.0 * np.pi / P) * (t_rv - Tp)
    E_v = solve_kepler(M_v, e)
    cE, sE = np.cos(E_v), np.sin(E_v)
    denom = 1.0 - e * cE
    cos_nu = (cE - e) / denom
    sin_nu = (sq1me2 * sE) / denom
    cos_nu_w = cos_nu * cw - sin_nu * sw
    rv_orb = K * (cos_nu_w + e * cw)

    return dra, ddec, rv_orb, K, a0, a_tot


class JointOrbitModel:
    """
    Joint astrometric + RV + archival-position model with analytic marginalization
    of linear astrometric parameters (position, PM, optional refocus step, optional
    Gaia AL colour term) and linear RV parameters (gamma, optional RAVE offset).
    """

    def __init__(
        self,
        data,
        use_colour_term=False,
        use_ccd_level=False,
        use_refocus_step=True,
        colour_prior_sigma=None,  # None => improper flat (same as pos/pm) or huge Gaussian 10.0 um^-1
        refocus_sigma=0.5,        # mas
        rave_offset_sigma=1.0,    # km/s
        seismic_host_term=True,
        nu_max=22.2,
        teff=4562.0,
        ks_mag=9.244,
        a_ks=0.05,
        bc_ks=2.20,               # gives L=59.5 Lsun at plx=0.606 mas -> M1=0.98 Msun matching paper Eq.1
        sigma_ln_m1=0.15,
        fixed_host_mass=None,     # (mean, sigma) Gaussian in M1 if overriding seismic term
    ):
        self.data = data
        self.use_colour_term = use_colour_term
        self.use_ccd_level = use_ccd_level
        self.use_refocus_step = use_refocus_step
        self.colour_prior_sigma = colour_prior_sigma
        self.refocus_sigma = refocus_sigma
        self.rave_offset_sigma = rave_offset_sigma
        self.seismic_host_term = seismic_host_term
        self.nu_max = nu_max
        self.teff = teff
        self.ks_mag = ks_mag
        self.a_ks = a_ks
        self.bc_ks = bc_ks
        self.sigma_ln_m1 = sigma_ln_m1
        self.fixed_host_mass = fixed_host_mass

        df = data["ccd"] if use_ccd_level else data["tr"]
        self.t_gaia = df["t_yr"].values.astype(float)
        self.w_gaia = df["w_al"].values.astype(float)
        self.e_gaia = df["e_al"].values.astype(float)
        self.psi_gaia = df["psi"].values.astype(float)
        self.f_gaia = df["f_plx"].values.astype(float)
        self.c_gaia = df["c_al"].values.astype(float)
        self.n_gaia = len(self.t_gaia)

        # Build combined astrometry arrays (Gaia 1D AL + archival 2D RA/Dec)
        t_list = [self.t_gaia]
        w_list = [self.w_gaia]
        e_list = [self.e_gaia]
        s_list = [np.sin(self.psi_gaia)]
        c_list = [np.cos(self.psi_gaia)]
        f_list = [self.f_gaia]
        col_list = [self.c_gaia]
        is_gaia_list = [np.ones(self.n_gaia, dtype=bool)]
        after_ref_list = [(self.t_gaia >= T_REFOCUS).astype(float)]

        for p in data["arch"]:
            # RA* component: psi = pi/2 => sin=1, cos=0, parallax~0, colour_factor=0, not after refocus
            t_list.append(np.array([p["t_ra"], p["t_de"]], dtype=float))
            w_list.append(np.array([p["dra"], p["dde"]], dtype=float))
            e_list.append(np.array([p["era"], p["ede"]], dtype=float))
            s_list.append(np.array([1.0, 0.0]))
            c_list.append(np.array([0.0, 1.0]))
            f_list.append(np.array([0.0, 0.0]))
            col_list.append(np.array([0.0, 0.0]))
            is_gaia_list.append(np.array([False, False]))
            after_ref_list.append(np.array([0.0, 0.0]))

        self.t_ast = np.concatenate(t_list)
        self.w_ast = np.concatenate(w_list)
        self.e_ast = np.concatenate(e_list)
        self.sin_p = np.concatenate(s_list)
        self.cos_p = np.concatenate(c_list)
        self.f_ast = np.concatenate(f_list)
        self.c_ast = np.concatenate(col_list)
        self.is_gaia = np.concatenate(is_gaia_list)
        self.after_ref = np.concatenate(after_ref_list)
        self.dt_ast = self.t_ast - T_REF_EPOCH

        # Linear design matrix X_ast for astrometry:
        # [dra0, ddec0, pmra, pmdec, (step_ra, step_dec), (-c_al for d_nu_eff)]
        cols = [self.sin_p, self.cos_p, self.sin_p * self.dt_ast, self.cos_p * self.dt_ast]
        prior_prec = [0.0, 0.0, 0.0, 0.0]
        self.ast_param_names = ["dra0", "ddec0", "pmra", "pmdec"]

        if use_refocus_step:
            cols.extend([self.sin_p * self.after_ref, self.cos_p * self.after_ref])
            p_step = 1.0 / (refocus_sigma ** 2)
            prior_prec.extend([p_step, p_step])
            self.ast_param_names.extend(["step_ra", "step_dec"])

        if use_colour_term:
            # Proven exact ESA DR4 convention: w_AL = ... - (nu_eff_hat - nu_eff_used) * colour_factor_al
            cols.append(-self.c_ast)
            p_col = 0.0 if colour_prior_sigma is None else 1.0 / (colour_prior_sigma ** 2)
            prior_prec.append(p_col)
            self.ast_param_names.append("d_nu_eff")

        self.X_ast = np.column_stack(cols)
        self.X_ast_T = np.ascontiguousarray(self.X_ast.T)
        self.P0_ast = np.diag(prior_prec)
        # Constant log-det term for Gaussian priors (excluding improper flat ones with prec=0)
        pos_prec = [p for p in prior_prec if p > 0]
        self.logdet_P0_ast = float(np.sum(np.log(pos_prec))) if pos_prec else 0.0
        self.n_flat_ast = sum(1 for p in prior_prec if p == 0.0)
        self.inv_var_ast_base = 1.0 / (self.e_ast ** 2)
        self.log_2pi_e2_ast = np.sum(np.log(2.0 * np.pi * (self.e_ast ** 2)))
        self.n_gaia_float = float(self.n_gaia)
        # Precompute fixed archival part of X^T W X
        arch_mask = ~self.is_gaia
        self.has_arch = bool(np.any(arch_mask))
        if self.has_arch:
            self.X_arch_T = np.ascontiguousarray(self.X_ast[arch_mask].T)
            self.inv_var_arch = self.inv_var_ast_base[arch_mask]
            self.H_arch_plus_P0 = (self.X_arch_T * self.inv_var_arch) @ self.X_ast[arch_mask] + self.P0_ast
            self.X_gaia_T = np.ascontiguousarray(self.X_ast[self.is_gaia].T)
            self.X_gaia = np.ascontiguousarray(self.X_ast[self.is_gaia])
            self.inv_var_gaia_base = self.inv_var_ast_base[self.is_gaia]
            self.H_gaia_base = (self.X_gaia_T * self.inv_var_gaia_base) @ self.X_gaia
            self.XtW_gaia_base = self.X_gaia_T * self.inv_var_gaia_base
            self.XtW_arch = self.X_arch_T * self.inv_var_arch
        else:
            self.H_arch_plus_P0 = self.P0_ast
            self.X_gaia_T = self.X_ast_T
            self.X_gaia = self.X_ast
            self.inv_var_gaia_base = self.inv_var_ast_base
            self.H_gaia_base = (self.X_gaia_T * self.inv_var_gaia_base) @ self.X_gaia
            self.XtW_gaia_base = self.X_gaia_T * self.inv_var_gaia_base

        # RV linear design matrix: [gamma, (rave_offset)]
        self.t_rv = data["t_rv"]
        self.v_rv = data["v_rv"]
        self.ev_rv = data["ev_rv"]
        self.ev_rv_sq = self.ev_rv ** 2
        self.has_rave = bool(np.any(data["is_rave"] > 0.5))
        if self.has_rave:
            self.X_rv = np.column_stack([np.ones(len(self.t_rv)), data["is_rave"]])
            self.X_rv_T = np.ascontiguousarray(self.X_rv.T)
            p_rave = 1.0 / (rave_offset_sigma ** 2)
            self.P0_rv = np.diag([0.0, p_rave])
            self.logdet_P0_rv = float(np.log(p_rave))
        else:
            self.X_rv = np.ones((len(self.t_rv), 1))
            self.X_rv_T = np.ascontiguousarray(self.X_rv.T)
            self.P0_rv = np.zeros((1, 1))
            self.logdet_P0_rv = 0.0

    def seismic_m1_mean(self, plx):
        """M1 from Eq. (1) scaling relation at parallax plx (mas)."""
        M_ks = self.ks_mag - self.a_ks + 5.0 * np.log10(plx) - 10.0
        M_bol = M_ks + self.bc_ks
        L_sun = 10.0 ** (-0.4 * (M_bol - 4.74))
        return (self.nu_max / 3090.0) * L_sun * ((self.teff / 5772.0) ** (-3.5))

    def log_host_term(self, ln_M1, plx):
        if self.fixed_host_mass is not None:
            m_mu, m_sig = self.fixed_host_mass
            M1 = np.exp(ln_M1)
            return -0.5 * ((M1 - m_mu) / m_sig) ** 2 - np.log(m_sig * np.sqrt(2.0 * np.pi)) + ln_M1
        if not self.seismic_host_term:
            return 0.0
        ln_m1_pred = np.log(self.seismic_m1_mean(plx))
        return -0.5 * ((ln_M1 - ln_m1_pred) / self.sigma_ln_m1) ** 2 - np.log(self.sigma_ln_m1 * np.sqrt(2.0 * np.pi))

    def evaluate(self, params, kappa=1.0, return_details=False):
        """
        params = [ln_P, e, omega, phase_Tp, cos_i, Omega, M2, ln_M1, plx, ln_sAL, jit_rv]
        where phase_Tp in [-0.5, 0.5] => Tp = 2017.5 + phase_Tp * P.
        """
        ln_P, e, omega, phase_Tp, cos_i, Omega, M2, ln_M1, plx, ln_sAL, jit_rv = params
        P = np.exp(ln_P)
        M1 = np.exp(ln_M1)
        sAL = np.exp(ln_sAL)
        Tp = T_REF_EPOCH + phase_Tp * P

        dra, ddec, rv_orb, K, a0, a_tot = kepler_orbit_xy_rv(
            self.t_ast, self.t_rv, P, e, omega, Tp, cos_i, Omega, M1, M2, plx, kappa=kappa
        )

        # Astrometry residual after subtracting orbit + parallax
        r_ast = self.w_ast - (dra * self.sin_p + ddec * self.cos_p + plx * self.f_ast)
        inv_s2 = 1.0 / (sAL * sAL)
        r_g = r_ast[: self.n_gaia]
        H_ast = self.H_gaia_base * inv_s2 + self.H_arch_plus_P0
        b_ast = (self.XtW_gaia_base @ r_g) * inv_s2
        rWr_ast = float(np.dot(self.inv_var_gaia_base * r_g, r_g)) * inv_s2
        if self.has_arch:
            r_a = r_ast[self.n_gaia :]
            b_ast = b_ast + self.XtW_arch @ r_a
            rWr_ast += float(np.dot(self.inv_var_arch * r_a, r_a))
        try:
            L_ast = np.linalg.cholesky(H_ast)
        except np.linalg.LinAlgError:
            return (-1e30, None) if return_details else -1e30

        y_ast = np.linalg.solve(L_ast, b_ast)
        logdet_H_ast = 2.0 * float(np.sum(np.log(np.diag(L_ast))))
        quad_ast = rWr_ast - float(np.dot(y_ast, y_ast))

        # Exact marginalized log-likelihood for astrometry
        sum_log_2pi_sig2 = self.log_2pi_e2_ast + 2.0 * self.n_gaia_float * ln_sAL
        ll_ast = -0.5 * (
            quad_ast
            + sum_log_2pi_sig2
            + logdet_H_ast
            - self.logdet_P0_ast
        )

        # RV residual after subtracting orbit
        r_rv = self.v_rv - rv_orb
        var_rv = self.ev_rv_sq + jit_rv * jit_rv
        inv_var_rv = 1.0 / var_rv
        XtW_rv = self.X_rv_T * inv_var_rv
        H_rv = XtW_rv @ self.X_rv + self.P0_rv
        b_rv = XtW_rv @ r_rv
        L_rv = np.linalg.cholesky(H_rv)
        y_rv = np.linalg.solve(L_rv, b_rv)
        logdet_H_rv = 2.0 * float(np.sum(np.log(np.diag(L_rv))))
        quad_rv = float(np.dot(inv_var_rv * r_rv, r_rv) - np.dot(y_rv, y_rv))

        ll_rv = -0.5 * (
            quad_rv
            + float(np.sum(np.log(2.0 * np.pi * var_rv)))
            + logdet_H_rv
            - self.logdet_P0_rv
        )

        ll_host = self.log_host_term(ln_M1, plx)
        ll_total = ll_ast + ll_rv + ll_host

        if not return_details:
            return ll_total

        beta_ast = np.linalg.solve(L_ast.T, y_ast)
        beta_rv = np.linalg.solve(L_rv.T, y_rv)
        sig_ast = np.where(self.is_gaia, self.e_ast * sAL, self.e_ast)
        # Profile (non-marginalized) chi2 & logL at conditional MAP beta
        res_ast = r_ast - self.X_ast @ beta_ast
        res_rv = r_rv - self.X_rv @ beta_rv
        chi2_gaia = float(np.sum((res_ast[: self.n_gaia] / sig_ast[: self.n_gaia]) ** 2))
        chi2_arch = float(np.sum((res_ast[self.n_gaia :] / sig_ast[self.n_gaia :]) ** 2)) if self.has_arch else 0.0
        chi2_rv = float(np.sum((res_rv ** 2) / var_rv))
        cov_ast = np.linalg.inv(H_ast)
        cov_rv = np.linalg.inv(H_rv)
        # Profile log-likelihood (without Occam logdet_H terms; includes Gaussian prior penalties)
        ll_profile = -0.5 * (
            quad_ast + sum_log_2pi_sig2
            + quad_rv + float(np.sum(np.log(2.0 * np.pi * var_rv)))
        ) + ll_host

        details = {
            "ll_marg": ll_total,
            "ll_profile": ll_profile,
            "chi2_gaia": chi2_gaia,
            "chi2_arch": chi2_arch,
            "chi2_rv": chi2_rv,
            "rms_gaia_mas": float(np.sqrt(np.mean(res_ast[self.is_gaia] ** 2))),
            "beta_ast": dict(zip(self.ast_param_names, beta_ast)),
            "err_ast": dict(zip(self.ast_param_names, np.sqrt(np.diag(cov_ast)))),
            "cov_ast": cov_ast,
            "beta_rv": beta_rv,
            "cov_rv": cov_rv,
            "res_gaia": res_ast[self.is_gaia],
            "sig_gaia": sig_ast[self.is_gaia],
            "res_rv": res_rv,
            "K": K,
            "a0": a0,
            "a_tot": a_tot,
            "Tp": Tp,
            "P": P,
            "M1": M1,
            "M2": M2,
            "sAL": sAL,
        }
        return ll_total, details


def optimize_map(model, P_init=34.0, fixed_P=None, kappa=1.0, n_starts=6):
    """Multi-start optimization of profile log-likelihood (best fit)."""
    rng = np.random.default_rng(42)
    best_val = -1e30
    best_p = None

    # Starting point near the 2015.4 periastron geometry
    base = np.array([
        np.log(P_init if fixed_P is None else fixed_P),
        0.60,
        np.deg2rad(49.0),
        (2015.40 - T_REF_EPOCH) / (P_init if fixed_P is None else fixed_P),
        np.cos(np.deg2rad(116.9)),
        np.deg2rad(283.9),
        2.30,
        np.log(1.00),
        0.606,
        np.log(1.48),
        0.01,
    ])

    for k in range(n_starts):
        x0 = base.copy()
        if k > 0:
            if fixed_P is None:
                x0[0] = np.log(rng.uniform(20.0, 90.0))
            P0 = np.exp(x0[0])
            x0[1] = rng.uniform(0.45, 0.80)
            x0[2] = np.deg2rad(rng.uniform(25.0, 70.0))
            x0[3] = (2015.40 + rng.uniform(-0.3, 0.3) - T_REF_EPOCH) / P0
            x0[4] = np.cos(np.deg2rad(116.9 + rng.uniform(-3, 3)))
            x0[5] = np.deg2rad(283.9 + rng.uniform(-6, 6))
            x0[6] = rng.uniform(1.8, 3.0)
            x0[7] = np.log(rng.uniform(0.90, 1.15))
            x0[8] = rng.uniform(0.58, 0.63)
            x0[9] = np.log(rng.uniform(1.1, 1.8))
            x0[10] = 0.001

        if fixed_P is not None:
            free_idx = [1, 2, 3, 4, 5, 6, 7, 8, 9]  # fix ln_P and jit_rv=0 for clean profile
            def obj(u):
                p = x0.copy()
                p[0] = np.log(fixed_P)
                p[10] = 0.0
                p[free_idx] = u
                if not (0.01 < p[1] < 0.99 and -0.999 < p[4] < 0.999 and 0.1 < p[6] < 30 and -1.2 < p[7] < 1.2 and 0.3 < p[8] < 1.0 and -0.3 < p[9] < 1.5):
                    return 1e12
                _, det = model.evaluate(p, kappa=kappa, return_details=True)
                return -det["ll_profile"] if det is not None else 1e12
            res = minimize(obj, x0[free_idx], method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-6, "fatol": 1e-6})
            res = minimize(obj, res.x, method="Powell", options={"maxiter": 6000, "xtol": 1e-6, "ftol": 1e-6})
            p_opt = x0.copy()
            p_opt[0] = np.log(fixed_P)
            p_opt[10] = 0.0
            p_opt[free_idx] = res.x
        else:
            free_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
            def obj(u):
                p = x0.copy()
                p[10] = 0.0
                p[free_idx] = u
                if not (np.log(8.0) < p[0] < np.log(500.0) and 0.01 < p[1] < 0.99 and -0.999 < p[4] < 0.999 and 0.1 < p[6] < 30 and -1.2 < p[7] < 1.2 and 0.3 < p[8] < 1.0 and -0.3 < p[9] < 1.5):
                    return 1e12
                _, det = model.evaluate(p, kappa=kappa, return_details=True)
                return -det["ll_profile"] if det is not None else 1e12
            res = minimize(obj, x0[free_idx], method="Nelder-Mead", options={"maxiter": 8000, "xatol": 1e-6, "fatol": 1e-6})
            res = minimize(obj, res.x, method="Powell", options={"maxiter": 8000, "xtol": 1e-6, "ftol": 1e-6})
            p_opt = x0.copy()
            p_opt[10] = 0.0
            p_opt[free_idx] = res.x

        val = -res.fun
        if val > best_val:
            best_val = val
            best_p = p_opt

    _, det = model.evaluate(best_p, kappa=kappa, return_details=True)
    return best_p, det


if __name__ == "__main__":
    data = load_reduced_data(apply_plx_bias=True, include_rave=True, include_archival=True)
    print(f"Loaded: {len(data['tr'])} transits, {len(data['ccd'])} CCDs, {len(data['t_rv'])} RVs, {len(data['arch'])} archival pos")

    configs = [
        ("A. Baseline (173 transits, NO colour term)", dict(use_colour_term=False, use_ccd_level=False, use_refocus_step=True)),
        ("B. Transit-level + colour_factor_al (173 transits)", dict(use_colour_term=True, use_ccd_level=False, use_refocus_step=True)),
        ("C. Transit-level, NO refocus, NO colour", dict(use_colour_term=False, use_ccd_level=False, use_refocus_step=False)),
        ("D. Transit-level, NO refocus + colour_factor_al", dict(use_colour_term=True, use_ccd_level=False, use_refocus_step=False)),
        ("E. CCD-level (1527 CCDs), NO colour term", dict(use_colour_term=False, use_ccd_level=True, use_refocus_step=True)),
        ("F. CCD-level (1527 CCDs) + colour_factor_al", dict(use_colour_term=True, use_ccd_level=True, use_refocus_step=True)),
    ]

    for label, kw in configs:
        m = JointOrbitModel(data, **kw)
        p, det = optimize_map(m, n_starts=6)
        dnu = det["beta_ast"].get("d_nu_eff", 0.0)
        ednu = det["err_ast"].get("d_nu_eff", 0.0)
        print(f"\n=== {label} ===")
        print(f"  Best fit: P = {det['P']:.2f} yr, e = {p[1]:.4f}, M2 = {det['M2']:.3f} Msun, M1 = {det['M1']:.3f} Msun, plx = {p[8]:.4f} mas")
        print(f"  Tp = {det['Tp']:.3f}, i = {np.rad2deg(np.arccos(p[4])):.2f} deg, w = {np.rad2deg(p[2])%360:.2f} deg, Om = {np.rad2deg(p[5])%360:.2f} deg, K = {det['K']:.2f} km/s")
        print(f"  sAL = {det['sAL']:.3f}, rms = {det['rms_gaia_mas']:.4f} mas, chi2_gaia = {det['chi2_gaia']:.2f}, chi2_rv = {det['chi2_rv']:.2f}, ll_prof = {det['ll_profile']:.3f}")
        if kw["use_colour_term"]:
            print(f"  d_nu_eff = {dnu:+.6f} ± {ednu:.6f} um^-1 (SNR = {dnu/ednu:+.2f} sigma; nu_eff_hat = {data['nu_eff_used']+dnu:.6f})")
        if kw["use_refocus_step"]:
            print(f"  refocus step: dra = {det['beta_ast']['step_ra']:+.4f} ± {det['err_ast']['step_ra']:.4f}, ddec = {det['beta_ast']['step_dec']:+.4f} ± {det['err_ast']['step_dec']:.4f} mas")
