# UCAC2 9255556 (Gaia DR4 `6077537779376095104`): Chromaticity Calibration & Multi-Archive Orbit Replication

Independent replication and critical multi-archive analysis of the massive unseen companion to the red giant **UCAC2 9255556** (Gaia DR4 `6077537779376095104`; TIC `15530449`), addressing whether ESA Gaia DR4's along-scan chromaticity calibration (`colour_factor_al`) shifts the preferred orbital period and testing stellar-multiple alternatives across public archives.

> **Companion Hence contribution:** Finding `70c18f7d-11a6-4c14-abae-206022218755` (`claim: "orbit"`, `question: "color"`).
> **Prior work evaluated (no supplied code executed):** Mathur (2026), Zenodo v1 (`10.5281/zenodo.25165249`) & v5 (`10.5281/zenodo.25174910`).

---

## Key Results

1. **Recovered missing ESA Gaia DR4 `colour_factor_al`:** Mathur's v5 `raw_epoch_astrometry.csv` omits `colour_factor_al`. Direct HTTP range queries against ESA's official Gaia DR4 CDN (`Golden_sample/EpochAstrometryGoldenSample`, HEALPix region `A2022`) recover all 196 transits (1,533 AGIS-used CCDs; 1,527 after $5\sigma$ clipping in 173 transits) and 82 RVs with bit-for-bit parity ($\max|\Delta| = 0.0$). Reproducing ESA's 10-parameter `JerkColour` solution proves the exact sign convention:
   $$w_{\mathrm{AL},j} = \Delta\alpha_j^*\sin\psi_j + \Delta\delta_j\cos\psi_j + \varpi f_j - \Delta\nu_{\mathrm{eff}}\,C_{\mathrm{AL},j}.$$

2. **Period & mass shift (best fits and posterior medians kept separate; `dynesty` `rslice`, Analysis-A host prior):**

| Model | Profile Best-Fit $P$ (yr) | HP Sample $P$ (yr) | Posterior Median $P$ (68%; 95%) (yr) | Posterior Median $M_2$ (95%; $3\sigma$ floor) ($M_\odot$) | $\Delta\ln Z$ |
|---|---:|---:|---|---|---:|
| Baseline (173 transits, no colour) | 32.5 | 31.8 | **34.1** (25.5–53.9; 21.1–108.5) | **2.338** (1.94–2.91; 1.79) | ref ($\ln Z=94.42$) |
| + Transit-level free $C_{\mathrm{AL}}$ | **55.1** | 41.0 | **45.0** (30.4–78.6; 24.5–166.8) | **2.445** (2.01–3.01; 1.82) | **$+6.63 \pm 0.20$** |
| + Fixed ESA `JerkColour` ($+0.00251$) | **42.5** | 33.1 | **37.8** (27.2–62.3; 22.0–127.6) | **2.376** (1.96–2.97; 1.78) | **$+7.56 \pm 0.21$** |
| No refocus: no colour $\to$ + free $C_{\mathrm{AL}}$ | 31.7 $\to$ **44.1** | 29.7 $\to$ 30.4 | 32.5 $\to$ **38.9** (22.5–134.9) | 2.338 $\to$ **2.418** (1.99–3.00; 1.84) | **$+4.98 \pm 0.23$** |
| Full 1,527-CCD: no colour $\to$ + free $C_{\mathrm{AL}}$ | 37.8 $\to$ **45.4** | 26.3 $\to$ 35.0 | 35.1 $\to$ **41.1** (23.3–141.6) | 2.348 $\to$ **2.408** (1.99–2.92; 1.82) | **$+4.27 \pm 0.25$** |
| Gaia-only (no RAVE): no col $\to$ + free $C_{\mathrm{AL}}$ | 30.1 $\to$ **72.2** | 29.2 $\to$ 41.9 | 30.8 $\to$ **44.7** (20.9–186.7) | 2.284 $\to$ **2.441** (1.91–3.16; 1.73) | **$+6.33 \pm 0.21$** |
| Free $\kappa$: no col $\to$ + free $C_{\mathrm{AL}}$ | 32.5 $\to$ **55.1** | 26.2 $\to$ 34.4 | 29.9 $\to$ **37.8** (19.6–170.5) | 2.284 $\to$ **2.379** (1.93–3.09; 1.75) | **$+6.58 \pm 0.23$** |
| Gaia DR4 FLAME host ($1.57\pm0.12$) + $C_{\mathrm{AL}}$ | 55.1 | 41.3 | 44.8 (30.7–77.7; 24.5–175.8) | **2.879** (2.42–3.52; 2.24) | $\ln Z=101.14$ |

3. **$4.0\sigma$ within-transit vs. between-transit chromaticity anomaly:** Orbit-free within-transit CCD regression yields $\Delta\nu_{\mathrm{eff,within}} = +0.00031 \pm 0.00093\,\mu\mathrm{m}^{-1}$ ($+0.33\sigma$), in $4.0\sigma$ tension with the transit-level slope ($+0.00611 \pm 0.00110\,\mu\mathrm{m}^{-1}$, consistent across Preceding and Following FOVs). Twelve single K-giant control stars in the same DR4 region (`A2022`) show normal 1:1 agreement (mean diff $+0.26\sigma$, max $+2.25\sigma$).

4. **Multi-archive audit of alternate explanations:**
   - **SkyMapper DR4 near-UV (`u, v`):** $u-g = 3.003$, $v-g = 2.544$ (53rd/47th percentiles of 15 matching field K giants; zero UV excess). A pair of $1.15\,M_\odot$ F8V/turn-off stars shifts $u-g$ bluer by $-0.28$ to $-0.40\text{ mag}$ ($>2.5\text{–}3.6\sigma$ tension), while cooler K-dwarf triples or cool white dwarfs remain hidden.
   - **TESS 200-s Sectors 99–101 BLS eclipse search:** 0 diluted eclipses $>1{,}566\text{ ppm}$ ($10\sigma$) for $P_{\mathrm{in}} \in [0.4, 25]\text{ d}$.
   - **External negative checks:** 0 Vera Rubin / LSST alerts in Fink within $30'$; 0 Nancy Grace Roman WFI observations in MAST CAOM at this position; 0 X-ray counterparts within $6'$ in ROSAT 2RXS, XMM-Newton, or Chandra (HEASARC).

---

## Repository Layout

- `fetch_gaia_dr4.py` — Direct ESA Gaia DR4 public CDN Parquet fetcher (HEALPix quaternary partitioning + HTTP range requests).
- `orbit_core.py` — Independent joint astrometry + RV Keplerian model, exact analytic linear marginalization (including `colour_factor_al` and 2018.92 refocus step), and MAP optimizer.
- `run_dynesty_exact.py` — Parallel `dynesty` (`rslice`) nested-sampling suite in straightened $(\ln P, q_{\text{peri}}, T_p)$ coordinates for all 12 models.
- `profile_and_controls.py` — Prior-free period profile likelihoods ($\Delta\chi^2(P)$), 12-star ESA DR4 control K-giant chromaticity benchmark, and SkyMapper DR4 UV benchmark.
- `tess_and_sed_audit.py` — TESS QLP 6-sector asteroseismology audit (power-law vs. Harvey granulation background), 200-s BLS eclipse search, and SkyMapper/2MASS/WISE SED checks.
- `make_figures_and_tables.py` — Generates all 4 figures and 5 summary CSVs.
- `data/` — Derived summary tables (`model_comparison_summary.csv`, `period_profiles.csv`, `transit_residuals_with_color.csv`, `control_stars_chromaticity.csv`, `skymapper_uv_giants.csv`).
- `figures/` — Diagnostic figures (`fig1_residuals_vs_color.png` through `fig4_multimessenger_alternatives.png`).

---

## Quick Reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Fetch official ESA Gaia DR4 tables directly from ESA's public CDN
python3 fetch_gaia_dr4.py

# 2. Download Mathur (2026) v5 archive ONLY for archival positions (inputs.json) & Analysis-A host grid (host_factor_A.csv):
mkdir -p zenodo_v5
curl -L "https://zenodo.org/records/25174910/files/UCAC2_9255556_code.zip?download=1" -o zenodo_v5/UCAC2_9255556_code.zip

# 3. Run MAP comparison, exact period profiles + control stars, and 12-model dynesty suite
python3 orbit_core.py
python3 profile_and_controls.py
python3 run_dynesty_exact.py
python3 make_figures_and_tables.py
```

## License & Provenance

Code is released under the MIT License (`LICENSE`); derived figures and tables are CC BY 4.0. Public astronomical data credits: ESA/Gaia/DPAC (Gaia DR4), ANU/SkyMapper (DR4), NASA/MIT/STScI (TESS QLP / MAST), NASA/IPAC IRSA (2MASS, AllWISE), RAVE DR6, Fink LSST broker, and NASA/HEASARC.

*AI assistance disclosure:* Computational pipelines, archive queries, figures, and documentation were written and executed with Antigravity (Google DeepMind) powered by Gemini under human direction and review.
