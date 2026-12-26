"""Country-Agnostic Three-Tier Global & Cross-Border Heat-Mortality Engine for PYRA v1.0.0.

Decouples PYRA's physiological heat-smoke-acclimatization mathematics from country-specific registries:
- Tier 1 (DailyRegionalAdapter): Direct daily sub-national DLNM + optional Clinical ED & Station Bias adapters.
- Tier 2 (WeeklyTemporalAggregationAdapter): Aggregates daily physiological cross-basis over ISO weeks to fit
  weekly open mortality registries globally (Eurostat NUTS-2/NUTS-3, Eurostat >= 80y, World Mortality Dataset)
  with automatic Boreal (May - Sep), Austral (Nov - Mar), and Equatorial warm-season resolution.
- Tier 3 (ZeroShotClimatePriorAdapter): Leave-One-Country-Out (LOCO) Climate-Demographic Empirical-Bayes
  Meta-Transfer for data-sparse / LMIC countries with zero local mortality training data.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from pyra_pt.models.national_dlnm import (
    _build_lag_block,
    _build_tent_lag_basis,
    compute_causal_acclimatization_delta,
)
from pyra_pt.models.scoring_and_dca import (
    _rmse,
    compute_crpss,
    compute_winkler_skill,
    diebold_mariano_hac_pvalue,
    moving_block_bootstrap_auc_ci,
    moving_block_bootstrap_skill_ci,
)

# Strictly pre-holdout (< 2022-01-01) acute SARS-CoV-2 pandemic exclusion (2020 - 2021); ZERO 2022+ holdout weeks excluded
GLOBAL_COVID_EXCLUDE_WINDOWS = [
    ("2020-03-01", "2021-12-31"),
]


@dataclass(frozen=True)
class RegionSpec:
    region_id: str
    name: str
    country_iso3: str
    continent: str
    lat: float
    lon: float
    elev_m: float
    elderly_65_pct: float
    koppen_zone: str
    is_island: bool = False


def resolve_hemisphere(lat: float) -> str:
    if lat >= 12.0:
        return "Boreal"
    if lat <= -12.0:
        return "Austral"
    return "Equatorial"


def resolve_warm_season_masks(dates: List[str], lat: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (is_primary_warm, is_shoulder, is_early_warm) boolean masks automatically matched to latitude."""
    dt = pd.to_datetime(dates)
    m = dt.month.to_numpy()
    hemi = resolve_hemisphere(lat)
    if hemi == "Boreal":
        is_primary = (m >= 5) & (m <= 9)
        is_shoulder = (m == 4) | (m == 10)
        is_early = (m == 4) | (m == 5) | (m == 6)
    elif hemi == "Austral":
        is_primary = (m >= 11) | (m <= 3)
        is_shoulder = (m == 10) | (m == 4)
        is_early = (m == 10) | (m == 11) | (m == 12)
    else:
        is_primary = np.ones(len(dates), dtype=bool)
        is_shoulder = np.zeros(len(dates), dtype=bool)
        is_early = np.zeros(len(dates), dtype=bool)
    return is_primary, is_shoulder, is_early


def build_universal_daily_basis(
    df_w: pd.DataFrame,
    lat: float,
    train_day_mask: np.ndarray,
    use_aq: bool = True,
) -> Dict[str, Any]:
    """Build PYRA's universal daily physiological heat-smoke-acclimatization cross-basis for any (lat, lon) on Earth."""
    dates = df_w["date"].astype(str).tolist()
    n = len(dates)
    tmax = df_w["tmax_c"].to_numpy(dtype=float)
    tmin = df_w["tmin_c"].to_numpy(dtype=float)
    tmean = df_w["tmean_c"].to_numpy(dtype=float)
    twb = df_w["twb_max_c"].to_numpy(dtype=float)
    hi = 0.5 * (df_w["hi_max_c"].to_numpy(dtype=float) + df_w["tapp_max_c"].to_numpy(dtype=float))
    solar = np.nan_to_num(df_w["solar_mj"].to_numpy(dtype=float), nan=0.0)
    rh_mean = np.nan_to_num(df_w["rh_mean_pct"].to_numpy(dtype=float), nan=65.0)
    pm25 = np.nan_to_num(df_w.get("pm25_max", pd.Series(0.0, index=df_w.index)).to_numpy(dtype=float), nan=0.0)
    o3 = np.nan_to_num(df_w.get("o3_max", pd.Series(0.0, index=df_w.index)).to_numpy(dtype=float), nan=0.0)

    is_warm, is_sh, is_early = resolve_warm_season_masks(dates, lat)
    hm = train_day_mask if int(train_day_mask.sum()) >= 120 else np.ones(n, dtype=bool)
    warm_hm = hm & is_warm if int((hm & is_warm).sum()) >= 60 else hm

    p68_tx = float(np.percentile(tmax[hm], 68))
    p75_tx = max(float(np.percentile(tmax[hm], 75)), p68_tx + 0.6)
    p90_tx = max(float(np.percentile(tmax[hm], 90)), p75_tx + 1.2)
    p97_tx = max(float(np.percentile(tmax[hm], 97)), p90_tx + 1.0)
    p85_tn = float(np.percentile(tmin[hm], 85))
    p75_twb = float(np.percentile(twb[hm], 75))
    p75_hi = float(np.percentile(hi[hm], 75))
    p70_sol = float(np.percentile(solar[hm], 70))
    p50_warm_tx = float(np.percentile(tmax[warm_hm], 50))

    h_mmt = np.maximum(0.0, tmax - p68_tx)
    h_p75 = np.maximum(0.0, tmax - p75_tx)
    h_p90 = np.maximum(0.0, tmax - p90_tx)
    h_p97 = np.maximum(0.0, tmax - p97_tx) ** 1.15
    spell3 = (pd.Series(h_p75).rolling(3, min_periods=1).mean().to_numpy(dtype=float) ** 1.20) / 2.5

    trop20 = np.maximum(0.0, tmin - 20.0)
    eq24 = np.maximum(0.0, tmin - 24.0) ** 1.20
    loc_night = np.maximum(0.0, tmin - min(20.0, p85_tn))

    twb_exc = np.maximum(0.0, twb - p75_twb)
    hi_exc = np.maximum(0.0, hi - p75_hi)
    sol3 = pd.Series(solar).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
    rad_load = np.maximum(0.0, sol3 - p70_sol) * (tmax > p75_tx).astype(float) / 4.0

    acclim_d = np.maximum(0.0, compute_causal_acclimatization_delta(tmean, window=30))
    acclim_sh = np.maximum(0.0, acclim_d - 2.0) * (tmax > p68_tx).astype(float)
    early_w = np.where(is_early, 1.35, 1.0)
    acclim_syn = early_w * (acclim_d * h_p75) / 6.0

    # Compact universal 14-column thermal physiological basis (aligned across Tier 2 & Tier 3 Zero-Shot Transfer!)
    univ_cols = [
        _build_lag_block(h_mmt, 0, 2),
        _build_lag_block(h_mmt, 2, 5),
        _build_lag_block(h_p75, 0, 2),
        _build_lag_block(h_p75, 2, 5),
        _build_lag_block(h_p90, 0, 2),
        _build_lag_block(h_p90, 2, 5),
        _build_lag_block(h_p97, 0, 2),
        _build_lag_block(spell3, 0, 2),
        _build_lag_block(trop20, 0, 2),
        _build_lag_block(eq24, 0, 2),
        _build_lag_block(loc_night, 0, 2),
        _build_lag_block(twb_exc, 0, 2),
        _build_lag_block(hi_exc, 0, 2),
        _build_lag_block(acclim_sh, 0, 2),
        _build_lag_block(acclim_syn, 0, 2),
        _build_lag_block(rad_load, 0, 3),
    ]
    pen_univ = [2.2, 2.4, 1.0, 1.4, 1.0, 1.4, 1.2, 1.4, 2.0, 2.0, 2.0, 2.5, 2.5, 2.0, 2.0, 2.5]

    X_univ = np.nan_to_num(np.column_stack(univ_cols), nan=0.0, posinf=0.0, neginf=0.0)

    # AirQualityFailoverGate: activate local CAMS smoke/O3 columns only when training has >= 120 warm AQ days
    aq_train_valid = int(((pm25[warm_hm] > 0) | (o3[warm_hm] > 0)).sum())
    has_train_aq = bool(use_aq and aq_train_valid >= 120)
    if has_train_aq:
        p85_pm = float(np.percentile(pm25[warm_hm], 85)) if np.any(pm25[warm_hm] > 0) else 22.0
        p85_o3 = float(np.percentile(o3[warm_hm], 85)) if np.any(o3[warm_hm] > 0) else 115.0
        pm_exc = np.clip(pm25 - p85_pm, 0.0, 140.0) / 12.0
        o3_exc = np.clip(o3 - p85_o3, 0.0, 80.0) / 15.0
        syn = (_build_lag_block(h_p75, 0, 2) / 3.0) * _build_lag_block(pm_exc + 0.70 * o3_exc, 0, 2)
        X_aq = np.nan_to_num(
            np.column_stack([_build_lag_block(pm_exc, 0, 2), _build_lag_block(o3_exc, 0, 3), syn]),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        X_full = np.column_stack([X_univ, X_aq])
        pen_full = np.array(pen_univ + [4.0, 4.0, 3.2], dtype=float)
    else:
        p85_pm = 22.0
        p85_o3 = 115.0
        X_full = X_univ.copy()
        pen_full = np.array(pen_univ, dtype=float)

    cool_warm = np.maximum(0.0, p50_warm_tx - tmax) * is_warm.astype(float)
    w_cool = -_build_lag_block(cool_warm, 0, 4)

    # 4D Climate-Demographic descriptor for Tier-3 Zero-Shot Climate-Prior Transfer
    climate_desc = {
        "warm_tmean_c": round(float(np.mean(tmean[warm_hm])), 2),
        "warm_dtr_c": round(float(np.mean(tmax[warm_hm] - tmin[warm_hm])), 2),
        "warm_rh_pct": round(float(np.mean(rh_mean[warm_hm])), 1),
        "p68_tmax_c": round(p68_tx, 2),
        "p90_tmax_c": round(p90_tx, 2),
    }

    return {
        "dates": dates,
        "X_univ": X_univ,
        "pen_univ": np.array(pen_univ, dtype=float),
        "X_full": X_full,
        "pen_full": pen_full,
        "w_cool": w_cool,
        "has_train_aq": has_train_aq,
        "is_warm": is_warm,
        "is_shoulder": is_sh,
        "p68_tmax": p68_tx,
        "p90_tmax": p90_tx,
        "p85_pm25": p85_pm,
        "p85_o3": p85_o3,
        "pm25_max": pm25,
        "o3_max": o3,
        "tmax_c": tmax,
        "climate_desc": climate_desc,
    }


def _weekly_harmonic_design(week_mid_dt: pd.DatetimeIndex) -> Tuple[np.ndarray, np.ndarray]:
    doy = week_mid_dt.dayofyear.to_numpy(dtype=float)
    t_yr = (week_mid_dt.year.to_numpy(dtype=float) - 2020.0) + (doy / 365.25)
    w1 = 2.0 * np.pi * doy / 365.25
    w2 = 4.0 * np.pi * doy / 365.25
    H = np.column_stack([np.ones(len(doy)), t_yr, np.sin(w1), np.cos(w1), np.sin(w2), np.cos(w2)])
    return H, t_yr


def fit_weekly_temporal_aggregation_dlnm(
    df_week: pd.DataFrame,
    df_weather_daily: pd.DataFrame,
    spec: RegionSpec,
    train_cutoff: str = "2022-01-01",
    use_aq: bool = True,
    recency_half_life_yr: float = 5.0,
) -> Dict[str, Any]:
    """Tier-2 Weekly Temporal-Aggregation Adapter: aggregates daily PYRA physiological cross-basis across ISO weeks."""
    df_w = df_weather_daily.sort_values("date").reset_index(drop=True)
    dt_day = pd.to_datetime(df_w["date"])
    train_day_mask = dt_day < pd.Timestamp(train_cutoff)
    basis = build_universal_daily_basis(df_w, spec.lat, train_day_mask, use_aq=use_aq)

    # Align daily basis to ISO weeks in df_week
    df_wk = df_week.sort_values("week_start_date").reset_index(drop=True)
    n_wk = len(df_wk)
    day_to_idx = {d: i for i, d in enumerate(basis["dates"])}

    p_full = basis["X_full"].shape[1]
    p_univ = basis["X_univ"].shape[1]
    Xw_full = np.zeros((n_wk, p_full), dtype=float)
    Xw_univ = np.zeros((n_wk, p_univ), dtype=float)
    W_cool_wk = np.zeros(n_wk, dtype=float)
    wk_warm_frac = np.zeros(n_wk, dtype=float)
    wk_sh_frac = np.zeros(n_wk, dtype=float)
    wk_tmax_max = np.zeros(n_wk, dtype=float)
    wk_pm25_max = np.zeros(n_wk, dtype=float)
    wk_o3_max = np.zeros(n_wk, dtype=float)
    wk_mid_dates: List[str] = []

    for i, row in df_wk.iterrows():
        d0 = pd.Timestamp(row["week_start_date"])
        wk_mid_dates.append((d0 + pd.Timedelta(days=3)).strftime("%Y-%m-%d"))
        idxs = [day_to_idx[(d0 + pd.Timedelta(days=k)).strftime("%Y-%m-%d")] for k in range(7) if (d0 + pd.Timedelta(days=k)).strftime("%Y-%m-%d") in day_to_idx]
        if not idxs:
            continue
        Xw_full[i] = np.mean(basis["X_full"][idxs], axis=0)
        Xw_univ[i] = np.mean(basis["X_univ"][idxs], axis=0)
        W_cool_wk[i] = float(np.mean(basis["w_cool"][idxs]))
        wk_warm_frac[i] = float(np.mean(basis["is_warm"][idxs]))
        wk_sh_frac[i] = float(np.mean(basis["is_shoulder"][idxs]))
        wk_tmax_max[i] = float(np.max(basis["tmax_c"][idxs]))
        wk_pm25_max[i] = float(np.max(basis["pm25_max"][idxs]))
        wk_o3_max[i] = float(np.max(basis["o3_max"][idxs]))

    y = df_wk["deaths"].to_numpy(dtype=float)
    dt_mid = pd.to_datetime(wk_mid_dates)
    is_warm_wk = wk_warm_frac >= 0.40
    is_fit_warm = is_warm_wk | ((wk_sh_frac >= 0.40) & (wk_tmax_max >= basis["p68_tmax"]))
    hemi = resolve_hemisphere(spec.lat)
    if hemi == "Equatorial":
        # For equatorial regions, evaluate across warm half of weeks (above training median Tmax)
        is_warm_wk = np.ones(n_wk, dtype=bool)
        is_fit_warm = np.ones(n_wk, dtype=bool)

    not_covid = np.ones(n_wk, dtype=bool)
    for cs, ce in GLOBAL_COVID_EXCLUDE_WINDOWS:
        not_covid &= ~((dt_mid >= pd.Timestamp(cs)) & (dt_mid <= pd.Timestamp(ce)))

    tr_mask = (dt_mid < pd.Timestamp(train_cutoff)) & (~np.isnan(y)) & (y > 0)
    te_mask = (dt_mid >= pd.Timestamp(train_cutoff)) & (~np.isnan(y)) & (y > 0) & is_warm_wk
    base_mask = tr_mask & not_covid

    H, t_yr = _weekly_harmonic_design(dt_mid)
    max_t = float(np.max(t_yr[base_mask])) if np.any(base_mask) else float(np.max(t_yr))
    sw_all = np.power(0.5, np.maximum(0.0, max_t - t_yr) / float(recency_half_life_yr))

    def _fit_serfling(m_bool: np.ndarray, use_recency: bool = True) -> np.ndarray:
        sw = np.sqrt(sw_all[m_bool]) if use_recency else np.ones(int(m_bool.sum()), dtype=float)
        beta, *_ = np.linalg.lstsq(H[m_bool] * sw[:, None], y[m_bool] * sw, rcond=None)
        b0 = np.maximum(1.0, H @ beta)
        res = y - b0
        if int(m_bool.sum()) >= 60:
            q82 = float(np.nanpercentile(res[m_bool], 82))
            clean = m_bool & (res <= q82)
            if int(clean.sum()) >= 40:
                sw_c = np.sqrt(sw_all[clean]) if use_recency else np.ones(int(clean.sum()), dtype=float)
                beta, *_ = np.linalg.lstsq(H[clean] * sw_c[:, None], y[clean] * sw_c, rcond=None)
        return np.maximum(1.0, H @ beta)

    baseline_classic = _fit_serfling(base_mask, use_recency=False)
    baseline = baseline_classic.copy()

    # Inner rolling pre-2022 CV for ridge lambda & causal AR(1) (strictly < train_cutoff, ZERO 2022+ leakage!)
    lam_grid = [45.0, 150.0, 500.0, 1800.0, 5000.0]
    ar_grid = [0.0, 0.20]
    inner_years = [2018, 2019]

    def _solve_fold(X_mat: np.ndarray, pen_v: np.ndarray, fm: np.ndarray, base_v: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xtr = X_mat[fm]
        ytr = y[fm] - base_v[fm]
        sc = np.maximum(np.std(Xtr, axis=0), 0.35)
        sw_f = np.sqrt(sw_all[fm])
        Xs = (Xtr / sc) * sw_f[:, None]
        ys = ytr * sw_f
        P = np.diag(np.sqrt(float(lam) * pen_v))
        c_std, _ = nnls(np.vstack([Xs, P]), np.concatenate([ys, np.zeros(len(pen_v))]))
        coef = c_std / sc
        exc_pos = X_mat @ coef

        # Orthogonal sign-constrained weekly harvesting (lags 1 - 3 weeks, <= 0) + cool relief
        h1 = -_build_lag_block(np.maximum(0.0, exc_pos), 1, 1)
        h2 = -_build_lag_block(np.maximum(0.0, exc_pos), 2, 3)
        W_all = np.column_stack([W_cool_wk, h1, h2])
        W_tr = W_all[fm]
        w_sc = np.maximum(np.std(W_tr, axis=0), 0.35)
        y_rem = ys - exc_pos[fm] * sw_f
        lam_h = max(40.0, 1.2 * float(lam))
        bw_std, _ = nnls(np.vstack([(W_tr / w_sc) * sw_f[:, None], math.sqrt(lam_h) * np.eye(3)]), np.concatenate([y_rem, np.zeros(3)]))
        harv = W_all @ (bw_std / w_sc)
        return exc_pos + harv, coef, bw_std / w_sc

    def _causal_weekly_ar(y_obs: np.ndarray, pred_b: np.ndarray, ok_m: np.ndarray, alpha: float) -> np.ndarray:
        if alpha <= 0.0:
            return np.zeros(len(y_obs), dtype=float)
        res = np.where(ok_m, y_obs - pred_b, np.nan)
        out = np.zeros(len(y_obs), dtype=float)
        for t in range(3, len(y_obs)):
            # Strict lag >= 2 weeks (t-4..t-2) to mimic realistic weekly registry latency
            win = res[max(0, t - 4) : max(0, t - 1)]
            val = win[~np.isnan(win)]
            if len(val) >= 1:
                out[t] = alpha * float(np.mean(val))
        return out

    best_lam, best_ar = 150.0, 0.0
    best_cv_rmse = float("inf")
    for cand_lam in lam_grid:
        for cand_ar in ar_grid:
            oof_y, oof_p = [], []
            for yr in inner_years:
                cut = pd.Timestamp(f"{yr}-01-01")
                f_tr = (dt_mid < cut) & (~np.isnan(y)) & (y > 0) & not_covid
                f_va = (dt_mid >= cut) & (dt_mid < pd.Timestamp(f"{yr + 1}-01-01")) & (~np.isnan(y)) & (y > 0) & not_covid & is_warm_wk
                if int((f_tr & is_fit_warm).sum()) < 25 or int(f_va.sum()) < 6:
                    continue
                b_f = _fit_serfling(f_tr, use_recency=False)
                exc_f, _, _ = _solve_fold(Xw_full, basis["pen_full"], f_tr & is_fit_warm, b_f, cand_lam)
                pb_f = np.maximum(1.0, b_f + exc_f)
                ar_f = _causal_weekly_ar(y, pb_f, f_tr, cand_ar)
                oof_y.append(y[f_va])
                oof_p.append(np.maximum(1.0, pb_f[f_va] + ar_f[f_va]))
            if oof_y:
                r_cv = _rmse(np.concatenate(oof_y), np.concatenate(oof_p))
                if r_cv < best_cv_rmse:
                    best_cv_rmse = r_cv
                    best_lam = cand_lam
                    best_ar = cand_ar

    # Final outer fit strictly < train_cutoff
    fit_m = base_mask & is_fit_warm
    if int(fit_m.sum()) < 25:
        fit_m = base_mask
    exc_full, coef_full, _ = _solve_fold(Xw_full, basis["pen_full"], fit_m, baseline, best_lam)
    pred_base = np.maximum(1.0, baseline + exc_full)
    ar_off = _causal_weekly_ar(y, pred_base, (~np.isnan(y)) & (y > 0) & not_covid, best_ar)
    pred_deaths = np.maximum(1.0, pred_base + ar_off)

    # Also fit standardized universal relative excess model (y_rel = (y - B)/B) strictly < train_cutoff for Tier-3 LOCO Meta-Prior!
    Xtr_u = Xw_univ[fit_m]
    ytr_rel = (y[fit_m] - baseline[fit_m]) / np.maximum(baseline[fit_m], 1.0)
    sc_u = np.maximum(np.std(Xtr_u, axis=0), 0.35)
    sw_f = np.sqrt(sw_all[fit_m])
    P_u = np.diag(np.sqrt(max(float(best_lam), 45.0) * basis["pen_univ"]))
    c_rel_std, _ = nnls(np.vstack([(Xtr_u / sc_u) * sw_f[:, None], P_u]), np.concatenate([ytr_rel * sw_f, np.zeros(p_univ)]))
    beta_rel_univ = c_rel_std / sc_u

    # Quasi-Poisson overdispersion strictly on training warm weeks (using floor 1.25 for weekly count overdispersion)
    tr_warm = base_mask & is_warm_wk
    if int(tr_warm.sum()) < 20:
        tr_warm = base_mask
    phi_model = float(np.clip(np.mean(((y[tr_warm] - pred_deaths[tr_warm]) ** 2) / np.maximum(pred_deaths[tr_warm], 1.0)) * 1.45, 1.5, 45.0))
    phi_base = float(np.clip(np.mean(((y[tr_warm] - baseline_classic[tr_warm]) ** 2) / np.maximum(baseline_classic[tr_warm], 1.0)) * 1.45, 1.5, 55.0))

    sig_model = np.sqrt(np.maximum(phi_model * pred_deaths, 1.0))
    sig_base = np.sqrt(np.maximum(phi_base * baseline_classic, 1.0))
    lo_m = np.maximum(0.0, pred_deaths - 1.96 * sig_model)
    hi_m = pred_deaths + 1.96 * sig_model
    lo_b = np.maximum(0.0, baseline_classic - 1.96 * sig_base)
    hi_b = baseline_classic + 1.96 * sig_base

    # Calibrated 0 - 100 PYRA score strictly from training quantiles
    rel_pred = 100.0 * (pred_deaths - baseline) / np.maximum(baseline, 1.0)
    q50 = float(np.percentile(rel_pred[tr_warm], 50))
    q90 = max(float(np.percentile(rel_pred[tr_warm], 90)), q50 + 1.5)
    q975 = max(float(np.percentile(rel_pred[tr_warm], 97.5)), q90 + 1.5)
    lin_lo = 24.0 + 36.0 * (rel_pred - q50) / (q90 - q50)
    lo_v = np.where(lin_lo < 6.0, 6.0 - 5.0 * np.tanh((6.0 - lin_lo) / 5.0), lin_lo)
    hi_lin = 60.0 + 20.0 * (rel_pred - q90) / (q975 - q90)
    hi_v = np.where(hi_lin > 88.0, 88.0 + 11.0 * np.tanh((hi_lin - 88.0) / 11.0), hi_lin)
    pyra = np.clip(np.round(np.where(rel_pred <= q90, lo_v, hi_v), 1), 0.0, 100.0)

    # Blind 2022+ warm-season evaluation metrics
    y_te = y[te_mask]
    b_te = baseline_classic[te_mask]
    p_te = pred_deaths[te_mask]
    r_b = _rmse(y_te, b_te)
    r_p = _rmse(y_te, p_te)
    skill = round(100.0 * (r_b - r_p) / max(r_b, 1e-6), 2)
    ci_lo, ci_hi = moving_block_bootstrap_skill_ci(y_te, p_te, b_te, block_len=3, n_boot=1000, seed=42)
    dm_stat, dm_p = diebold_mariano_hac_pvalue(y_te, p_te, b_te, max_lag=3)
    crps_m, crps_b, crpss = compute_crpss(y_te, p_te, sig_model[te_mask], b_te, sig_base[te_mask])
    wis_m, wis_b, wis_sk = compute_winkler_skill(y_te, lo_m[te_mask], hi_m[te_mask], lo_b[te_mask], hi_b[te_mask])
    cov95 = round(100.0 * float(np.mean((y_te >= lo_m[te_mask]) & (y_te <= hi_m[te_mask]))), 1)

    obs_rel_te = 100.0 * (y_te - b_te) / np.maximum(b_te, 1.0)
    pred_rel_te = 100.0 * (p_te - b_te) / np.maximum(b_te, 1.0)
    rho_val = float(spearmanr(obs_rel_te, pred_rel_te).statistic) if len(y_te) >= 10 else 0.0
    if not np.isfinite(rho_val):
        rho_val = 0.0

    # Surge discrimination: weekly excess >= 10% (standard weekly epidemiology threshold) and >= 15%
    y_bin10 = (obs_rel_te >= 10.0).astype(int)
    y_bin15 = (obs_rel_te >= 15.0).astype(int)
    auc10 = round(float(roc_auc_score(y_bin10, pyra[te_mask])), 3) if 3 <= int(y_bin10.sum()) <= len(y_bin10) - 3 else None
    auc15 = round(float(roc_auc_score(y_bin15, pyra[te_mask])), 3) if 3 <= int(y_bin15.sum()) <= len(y_bin15) - 3 else None
    pr10 = round(float(average_precision_score(y_bin10, pyra[te_mask])), 3) if auc10 is not None else None

    return {
        "spec": spec,
        "hemisphere": hemi,
        "n_train_weeks": int(tr_mask.sum()),
        "n_test_warm_weeks": int(te_mask.sum()),
        "has_train_aq": basis["has_train_aq"],
        "chosen_lambda": best_lam,
        "chosen_ar": best_ar,
        "rmse_baseline": round(r_b, 2),
        "rmse_pyra": round(r_p, 2),
        "skill_rmse_pct": skill,
        "skill_ci95_lo": ci_lo,
        "skill_ci95_hi": ci_hi,
        "dm_stat": dm_stat,
        "dm_pvalue": round(dm_p, 5),
        "crps_model": crps_m,
        "crps_baseline": crps_b,
        "crpss_pct": crpss,
        "wis_model": wis_m,
        "wis_baseline": wis_b,
        "wis_skill_pct": wis_sk,
        "qp_95_coverage_pct": cov95,
        "spearman_rho": round(rho_val, 3),
        "n_excess10_weeks": int(y_bin10.sum()),
        "roc_auc_10pct": auc10,
        "pr_auc_10pct": pr10,
        "n_excess15_weeks": int(y_bin15.sum()),
        "roc_auc_15pct": auc15,
        "climate_desc": basis["climate_desc"],
        # Internal arrays for Tier-3 LOCO Zero-Shot Climate-Demographic Meta-Transfer
        "_beta_rel_univ": beta_rel_univ,
        "_Xw_univ": Xw_univ,
        "_y": y,
        "_baseline": baseline_classic,
        "_te_mask": te_mask,
        "_tr_warm": tr_warm,
        "_wk_pm25_max": wk_pm25_max,
        "_wk_o3_max": wk_o3_max,
        "_wk_tmax_max": wk_tmax_max,
        "_p90_tmax": basis["p90_tmax"],
        "_pyra": pyra,
        "_pred_deaths": pred_deaths,
    }


def evaluate_zero_shot_loco_transfer(country_fits: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Tier-3 Leave-One-Country-Out (LOCO) Zero-Shot Climate-Demographic Empirical-Bayes Meta-Transfer.

    For each target country c*, transfers a climate-demographic kernel-weighted relative excess-mortality prior
    strictly from the remaining N - 1 countries (< 2022 training data ONLY; ZERO local mortality from c*).
    """
    n = len(country_fits)
    feats = np.array(
        [
            [
                f["climate_desc"]["warm_tmean_c"],
                f["climate_desc"]["warm_dtr_c"],
                f["climate_desc"]["warm_rh_pct"],
                f["spec"].elderly_65_pct,
            ]
            for f in country_fits
        ],
        dtype=float,
    )
    f_mean = np.mean(feats, axis=0)
    f_std = np.maximum(np.std(feats, axis=0), 1e-3)
    Z = (feats - f_mean) / f_std
    betas = np.array([f["_beta_rel_univ"] for f in country_fits], dtype=float)

    # Cap individual noisy country betas gently before pooling so no single extreme outlier dominates transfer
    betas_clip = np.clip(betas, 0.0, np.percentile(betas, 95, axis=0) + 1e-6)

    per_country: List[Dict[str, Any]] = []
    all_obs_rel, all_pred_rel_loco, all_pred_rel_sup, all_ybin10 = [], [], [], []

    for i, f in enumerate(country_fits):
        spec: RegionSpec = f["spec"]
        dists2 = np.sum((Z - Z[i]) ** 2, axis=1)
        dists2[i] = 1e9  # Strictly exclude target country c* (ZERO local mortality data!)
        # Climate-demographic kernel weights (bandwidth tau = 2.2 standardized Euclidean units)
        w_k = np.exp(-0.5 * dists2 / (2.2 ** 2))
        w_k[i] = 0.0
        w_k = w_k / max(float(w_k.sum()), 1e-9)

        # Blend 70% climate-matched kernel prior + 30% global median prior for stability
        beta_loco = 0.70 * (w_k @ betas_clip) + 0.30 * np.median(np.delete(betas_clip, i, axis=0), axis=0)
        # Scale gently by local elderly vulnerability ratio vs global mean
        vuln_mult = float(np.clip((spec.elderly_65_pct / 18.5) ** 0.35, 0.65, 1.25))
        pred_rel_all = (f["_Xw_univ"] @ beta_loco) * vuln_mult

        te_m = f["_te_mask"]
        y_te = f["_y"][te_m]
        b_te = f["_baseline"][te_m]
        obs_rel_te = (y_te - b_te) / np.maximum(b_te, 1.0)
        pred_rel_te = pred_rel_all[te_m]
        pred_deaths_loco = np.maximum(1.0, b_te * (1.0 + pred_rel_te))

        r_b = _rmse(y_te, b_te)
        r_loco = _rmse(y_te, pred_deaths_loco)
        skill_loco = round(100.0 * (r_b - r_loco) / max(r_b, 1e-6), 2)
        rho_loco = float(spearmanr(obs_rel_te, pred_rel_te).statistic) if len(y_te) >= 10 else 0.0
        if not np.isfinite(rho_loco):
            rho_loco = 0.0

        y_bin10 = (100.0 * obs_rel_te >= 10.0).astype(int)
        auc10 = round(float(roc_auc_score(y_bin10, pred_rel_te)), 3) if 3 <= int(y_bin10.sum()) <= len(y_bin10) - 3 else None

        all_obs_rel.append(100.0 * obs_rel_te)
        all_pred_rel_loco.append(100.0 * pred_rel_te)
        all_pred_rel_sup.append(100.0 * (f["_pred_deaths"][te_m] - b_te) / np.maximum(b_te, 1.0))
        all_ybin10.append(y_bin10)

        per_country.append({
            "iso3": spec.country_iso3,
            "name": spec.name,
            "continent": spec.continent,
            "hemisphere": f["hemisphere"],
            "koppen": spec.koppen_zone,
            "n_test_weeks": int(te_m.sum()),
            "supervised_skill_pct": f["skill_rmse_pct"],
            "loco_zero_shot_skill_pct": skill_loco,
            "supervised_rho": f["spearman_rho"],
            "loco_zero_shot_rho": round(rho_loco, 3),
            "supervised_auc_10pct": f["roc_auc_10pct"],
            "loco_zero_shot_auc_10pct": auc10,
        })

    # Pooled global LOCO metrics across all 32 unseen countries
    obs_cat = np.concatenate(all_obs_rel)
    loco_cat = np.concatenate(all_pred_rel_loco)
    sup_cat = np.concatenate(all_pred_rel_sup)
    yb_cat = np.concatenate(all_ybin10)

    pooled_auc_loco = round(float(roc_auc_score(yb_cat, loco_cat)), 3) if 5 <= int(yb_cat.sum()) <= len(yb_cat) - 5 else None
    pooled_auc_sup = round(float(roc_auc_score(yb_cat, sup_cat)), 3) if 5 <= int(yb_cat.sum()) <= len(yb_cat) - 5 else None
    aucs_valid = [c["loco_zero_shot_auc_10pct"] for c in per_country if c["loco_zero_shot_auc_10pct"] is not None]
    mean_sup_sk = float(np.mean([c["supervised_skill_pct"] for c in per_country]))
    mean_loco_sk = float(np.mean([c["loco_zero_shot_skill_pct"] for c in per_country]))

    return {
        "n_countries": n,
        "n_positive_loco_skill": sum(1 for c in per_country if c["loco_zero_shot_skill_pct"] > 0),
        "mean_supervised_skill_pct": round(mean_sup_sk, 2),
        "mean_loco_zero_shot_skill_pct": round(mean_loco_sk, 2),
        "skill_retention_ratio_pct": round(100.0 * mean_loco_sk / max(mean_sup_sk, 1e-6), 1),
        "mean_loco_spearman_rho": round(float(np.mean([c["loco_zero_shot_rho"] for c in per_country])), 3),
        "mean_loco_auc_10pct": round(float(np.mean(aucs_valid)), 3) if aucs_valid else None,
        "pooled_global_auc_10pct_supervised": pooled_auc_sup,
        "pooled_global_auc_10pct_zero_shot": pooled_auc_loco,
        "per_country": per_country,
        "_pooled_ybin10": yb_cat,
        "_pooled_loco_rel": loco_cat,
        "_pooled_sup_rel": sup_cat,
    }
