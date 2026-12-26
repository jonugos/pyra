"""Global & Cross-Border Three-Tier Open-Data Validation for PYRA v1.0.0.

Executes 4 strictly zero-leakage (< 2022 training; 2022+ blind warm-season holdout) validations:
1. Daily-vs-Weekly Temporal Aggregation Equivalence on Portugal (2022 - 2026).
2. Cross-Border European Sub-National Validation across 24 NUTS-2 Regions (Spain, France, Italy, Greece; 2022 - 2026).
3. Global Multi-Continent Validation across 32 Countries (6 Continents, Boreal/Austral/Equatorial summers,
   5 Koppen climate groups, plus 20-country European >= 80y elderly cohort and post-2022 CAMS Global wildfire audit).
4. Tier-3 Data-Sparse Global Zero-Shot Transfer via 32-Country Leave-One-Country-Out (LOCO)
   Climate-Demographic Empirical-Bayes Meta-Transfer and Vickers-Elkin Decision Curve Analysis.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pyra_pt.config import DATA_CACHE_DIR
from pyra_pt.data.db import get_connection, utc_now_iso
from pyra_pt.data.global_open_data import (
    CROSSBORDER_NUTS2_24,
    GLOBAL_COUNTRIES_32,
    ensure_world_geojson,
    sync_global_mortality,
    sync_global_weather_and_aq,
)
from pyra_pt.models.global_engine import (
    RegionSpec,
    evaluate_zero_shot_loco_transfer,
    fit_weekly_temporal_aggregation_dlnm,
)
from pyra_pt.models.national_dlnm import (
    detect_provisional_sico_mask,
    downscale_region_vulnerable_exposure,
    fit_serfling_and_dlnm,
    load_air_quality_pivots,
    load_national_metadata,
    load_regional_ed_series,
    load_synoptic_weather_pivots,
)
from pyra_pt.models.scoring_and_dca import (
    _rmse,
    compute_decision_curve_net_benefit,
    diebold_mariano_hac_pvalue,
    moving_block_bootstrap_skill_ci,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUT_PATH = DATA_CACHE_DIR / "global_crossborder_validation.json"


def _load_region_weather_df(conn, region_id: str) -> pd.DataFrame:
    df_w = pd.read_sql_query(
        """
        SELECT date, tmin_c, tmax_c, tmean_c, tapp_max_c, rh_mean_pct, solar_mj, twb_max_c, hi_max_c
        FROM global_weather_daily
        WHERE region_id = ?
        ORDER BY date
        """,
        conn,
        params=(region_id,),
    )
    df_a = pd.read_sql_query(
        "SELECT date, pm25_max, o3_max FROM global_aq_daily WHERE region_id = ? ORDER BY date",
        conn,
        params=(region_id,),
    )
    if not df_a.empty:
        df_w = df_w.merge(df_a, on="date", how="left")
        df_w["pm25_max"] = df_w["pm25_max"].fillna(0.0)
        df_w["o3_max"] = df_w["o3_max"].fillna(0.0)
    else:
        df_w["pm25_max"] = 0.0
        df_w["o3_max"] = 0.0
    return df_w


def _clean_fit_record(fit: Dict[str, Any]) -> Dict[str, Any]:
    spec: RegionSpec = fit["spec"]
    return {
        "region_id": spec.region_id,
        "name": spec.name,
        "country_iso3": spec.country_iso3,
        "continent": spec.continent,
        "hemisphere": fit["hemisphere"],
        "koppen_zone": spec.koppen_zone,
        "is_island": spec.is_island,
        "elderly_65_pct": spec.elderly_65_pct,
        "n_train_weeks": fit["n_train_weeks"],
        "n_test_warm_weeks": fit["n_test_warm_weeks"],
        "has_train_aq": fit["has_train_aq"],
        "chosen_lambda": fit["chosen_lambda"],
        "chosen_ar": fit["chosen_ar"],
        "rmse_baseline": fit["rmse_baseline"],
        "rmse_pyra": fit["rmse_pyra"],
        "skill_rmse_pct": fit["skill_rmse_pct"],
        "skill_ci95_lo": fit["skill_ci95_lo"],
        "skill_ci95_hi": fit["skill_ci95_hi"],
        "dm_stat": fit["dm_stat"],
        "dm_pvalue": fit["dm_pvalue"],
        "crpss_pct": fit["crpss_pct"],
        "wis_skill_pct": fit["wis_skill_pct"],
        "qp_95_coverage_pct": fit["qp_95_coverage_pct"],
        "spearman_rho": fit["spearman_rho"],
        "n_excess10_weeks": fit["n_excess10_weeks"],
        "roc_auc_10pct": fit["roc_auc_10pct"],
        "pr_auc_10pct": fit["pr_auc_10pct"],
        "roc_auc_15pct": fit["roc_auc_15pct"],
        "climate_desc": fit["climate_desc"],
    }


def _evaluate_pt_daily_vs_weekly_equivalence(conn) -> Dict[str, Any]:
    """Compare Tier-1 daily PYRA (summed to ISO weeks) vs Tier-2 native weekly temporal-aggregation PYRA on Portugal (2022 - 2026)."""
    meta = load_national_metadata()
    weather_pivots = load_synoptic_weather_pivots(conn)
    dates = weather_pivots["dates"]
    dt = pd.to_datetime(dates)
    months = dt.month.to_numpy()
    is_summer = (months >= 5) & (months <= 9)

    aq_pivots = load_air_quality_pivots(conn, dates)
    ed_by_reg = load_regional_ed_series(conn, dates)
    sico_uls_df = pd.read_sql_query("SELECT uls, date, deaths FROM sico_uls_daily", conn)
    uls_piv = sico_uls_df.pivot(index="date", columns="uls", values="deaths").reindex(dates)
    provisional_mask, _ = detect_provisional_sico_mask(dates, uls_piv)

    age_df = pd.read_sql_query("SELECT date, deaths_total FROM sico_national_age_daily", conn).set_index("date").reindex(dates)
    y_nat = pd.to_numeric(age_df["deaths_total"], errors="coerce").to_numpy(dtype=float)
    valid = (~np.isnan(y_nat)) & (~provisional_mask)
    tr_m = (dt < pd.Timestamp("2022-05-01")) & valid
    te_m = (dt >= pd.Timestamp("2022-05-01")) & (dt <= pd.Timestamp("2026-09-30")) & is_summer & valid

    mainland_muns = [m for m in meta["municipalities_308"] if m.get("district") not in ("Açores", "Madeira")]
    w_nat = downscale_region_vulnerable_exposure(mainland_muns, 39.6, -8.4, 220.0, weather_pivots, bias_c=0.0, aq_pivots=aq_pivots)
    ed_nat = ed_by_reg.get("Nacional", next(iter(ed_by_reg.values())))

    fit_b = fit_serfling_and_dlnm(
        dates=dates, deaths=y_nat, w=w_nat, train_mask=tr_m, provisional_mask=provisional_mask,
        ridge_lambda=25.0, recency_half_life_yr=None, include_dow=False, ar_alpha=0.0, null_model=True, compute_multistrata=False,
    )
    fit_d = fit_serfling_and_dlnm(
        dates=dates, deaths=y_nat, w=w_nat, train_mask=tr_m, provisional_mask=provisional_mask,
        ridge_lambda=25.0, recency_half_life_yr=4.5, include_dow=True, ar_alpha=0.20, ed_extra=ed_nat, is_island=False, compute_multistrata=False,
    )
    # Aggregate daily Tier-1 predictions strictly onto blind 2022 - 2026 summer ISO weeks
    df_d = pd.DataFrame({
        "date": dt[te_m],
        "obs": y_nat[te_m],
        "base": fit_b["baseline"][te_m],
        "pred": fit_d["pred_deaths"][te_m],
    })
    iso = df_d["date"].dt.isocalendar()
    df_d["yw"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    wk_agg = df_d.groupby("yw").filter(lambda g: len(g) >= 5).groupby("yw")[["obs", "base", "pred"]].sum()
    r_wb = _rmse(wk_agg["obs"].to_numpy(), wk_agg["base"].to_numpy())
    r_wp = _rmse(wk_agg["obs"].to_numpy(), wk_agg["pred"].to_numpy())
    sk_t1_wk = round(100.0 * (r_wb - r_wp) / max(r_wb, 1e-6), 2)
    rel_obs = 100.0 * (wk_agg["obs"] - wk_agg["base"]) / np.maximum(wk_agg["base"], 1.0)
    rel_pred = 100.0 * (wk_agg["pred"] - wk_agg["base"]) / np.maximum(wk_agg["base"], 1.0)
    yb10 = (rel_obs >= 10.0).astype(int)
    auc_t1_wk = round(float(roc_auc_score(yb10, rel_pred)), 3) if 3 <= int(yb10.sum()) <= len(yb10) - 3 else None

    return {
        "n_blind_summer_weeks": int(len(wk_agg)),
        "tier1_daily_summed_to_week_rmse_base": round(r_wb, 2),
        "tier1_daily_summed_to_week_rmse_pyra": round(r_wp, 2),
        "tier1_daily_summed_to_week_skill_pct": sk_t1_wk,
        "tier1_daily_summed_to_week_auc_10pct": auc_t1_wk,
    }


def run_global_validation() -> Dict[str, Any]:
    conn = get_connection()
    try:
        ensure_world_geojson()
        m_sync = sync_global_mortality(conn, force=False)
        logger.info("Global mortality sync: %s", m_sync)
        w_sync = sync_global_weather_and_aq(conn, force=False)
        logger.info("Global weather & CAMS AQ sync: %s", w_sync)

        # 1. Cross-Border European Sub-National Validation (24 NUTS-2 Regions: Spain, France, Italy, Greece)
        nuts_fits: List[Dict[str, Any]] = []
        for r in CROSSBORDER_NUTS2_24:
            df_m = pd.read_sql_query(
                """
                SELECT iso_year, iso_week, week_start_date, week_end_date, deaths
                FROM global_mortality_weekly
                WHERE region_id = ? AND age_group = 'TOTAL'
                ORDER BY week_start_date
                """,
                conn,
                params=(r["id"],),
            )
            df_w = _load_region_weather_df(conn, r["id"])
            if len(df_m) < 120 or len(df_w) < 1500:
                logger.warning("Skipping NUTS-2 %s (n_m=%d, n_w=%d)", r["id"], len(df_m), len(df_w))
                continue
            spec = RegionSpec(
                region_id=r["id"], name=r["name"], country_iso3=r["country"], continent="Europe",
                lat=r["lat"], lon=r["lon"], elev_m=r["elev_m"], elderly_65_pct=r["elderly_65_pct"],
                koppen_zone=r["koppen"], is_island=r["is_island"],
            )
            fit = fit_weekly_temporal_aggregation_dlnm(df_m, df_w, spec, train_cutoff="2022-01-01", use_aq=True)
            nuts_fits.append(fit)

        nuts_records = [_clean_fit_record(f) for f in nuts_fits]
        nuts_by_country: Dict[str, Any] = {}
        for c_iso, c_name in [("ESP", "Spain"), ("FRA", "France"), ("ITA", "Italy"), ("GRC", "Greece")]:
            sub = [x for x in nuts_records if x["country_iso3"] == c_iso]
            if not sub:
                continue
            aucs = [x["roc_auc_10pct"] for x in sub if x["roc_auc_10pct"] is not None]
            nuts_by_country[c_iso] = {
                "country_name": c_name,
                "n_regions": len(sub),
                "n_positive_skill": sum(1 for x in sub if x["skill_rmse_pct"] > 0),
                "mean_skill_rmse_pct": round(float(np.mean([x["skill_rmse_pct"] for x in sub])), 2),
                "mean_crpss_pct": round(float(np.mean([x["crpss_pct"] for x in sub])), 2),
                "mean_qp_95_coverage_pct": round(float(np.mean([x["qp_95_coverage_pct"] for x in sub])), 1),
                "mean_roc_auc_10pct": round(float(np.mean(aucs)), 3) if aucs else None,
            }
        nuts_aucs = [x["roc_auc_10pct"] for x in nuts_records if x["roc_auc_10pct"] is not None]
        nuts_summary = {
            "n_regions": len(nuts_records),
            "n_positive_skill": sum(1 for x in nuts_records if x["skill_rmse_pct"] > 0),
            "mean_skill_rmse_pct": round(float(np.mean([x["skill_rmse_pct"] for x in nuts_records])), 2),
            "mean_crpss_pct": round(float(np.mean([x["crpss_pct"] for x in nuts_records])), 2),
            "mean_wis_skill_pct": round(float(np.mean([x["wis_skill_pct"] for x in nuts_records])), 2),
            "mean_qp_95_coverage_pct": round(float(np.mean([x["qp_95_coverage_pct"] for x in nuts_records])), 1),
            "mean_roc_auc_10pct": round(float(np.mean(nuts_aucs)), 3) if nuts_aucs else None,
            "by_country": nuts_by_country,
            "per_region": nuts_records,
        }

        # 2. Global 32-Country Multi-Continent Validation (TOTAL + 20-Country European >= 80y Elderly Cohort)
        country_fits: List[Dict[str, Any]] = []
        elderly80_records: List[Dict[str, Any]] = []
        for c in GLOBAL_COUNTRIES_32:
            df_m = pd.read_sql_query(
                """
                SELECT iso_year, iso_week, week_start_date, week_end_date, deaths
                FROM global_mortality_weekly
                WHERE region_id = ? AND age_group = 'TOTAL'
                ORDER BY week_start_date
                """,
                conn,
                params=(c["iso3"],),
            )
            df_w = _load_region_weather_df(conn, c["iso3"])
            if len(df_m) < 120 or len(df_w) < 1500:
                logger.warning("Skipping country %s (n_m=%d, n_w=%d)", c["iso3"], len(df_m), len(df_w))
                continue
            spec = RegionSpec(
                region_id=c["iso3"], name=c["name"], country_iso3=c["iso3"], continent=c["continent"],
                lat=c["lat"], lon=c["lon"], elev_m=c["elev_m"], elderly_65_pct=c["elderly_65_pct"],
                koppen_zone=c["koppen"], is_island=c["is_island"],
            )
            fit = fit_weekly_temporal_aggregation_dlnm(df_m, df_w, spec, train_cutoff="2022-01-01", use_aq=True)
            country_fits.append(fit)

            # Elderly >= 80y stratum where available from Eurostat demo_r_mwk_20
            df_80 = pd.read_sql_query(
                """
                SELECT iso_year, iso_week, week_start_date, week_end_date, deaths
                FROM global_mortality_weekly
                WHERE region_id = ? AND age_group = 'Y_GE80'
                ORDER BY week_start_date
                """,
                conn,
                params=(c["iso3"],),
            )
            if len(df_80) >= 200:
                fit80 = fit_weekly_temporal_aggregation_dlnm(df_80, df_w, spec, train_cutoff="2022-01-01", use_aq=True)
                elderly80_records.append(_clean_fit_record(fit80))

        country_records = [_clean_fit_record(f) for f in country_fits]

        def _group_summary(recs: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
            out = {}
            for val in sorted({r[key] for r in recs}):
                sub = [r for r in recs if r[key] == val]
                aucs = [r["roc_auc_10pct"] for r in sub if r["roc_auc_10pct"] is not None]
                out[val] = {
                    "n_countries": len(sub),
                    "n_positive_skill": sum(1 for r in sub if r["skill_rmse_pct"] > 0),
                    "mean_skill_rmse_pct": round(float(np.mean([r["skill_rmse_pct"] for r in sub])), 2),
                    "mean_crpss_pct": round(float(np.mean([r["crpss_pct"] for r in sub])), 2),
                    "mean_qp_95_coverage_pct": round(float(np.mean([r["qp_95_coverage_pct"] for r in sub])), 1),
                    "mean_spearman_rho": round(float(np.mean([r["spearman_rho"] for r in sub])), 3),
                    "mean_roc_auc_10pct": round(float(np.mean(aucs)), 3) if aucs else None,
                }
            return out

        c_aucs = [x["roc_auc_10pct"] for x in country_records if x["roc_auc_10pct"] is not None]
        e80_aucs = [x["roc_auc_10pct"] for x in elderly80_records if x["roc_auc_10pct"] is not None]

        # 3. Tier-3 32-Country Leave-One-Country-Out (LOCO) Zero-Shot Climate-Demographic Empirical-Bayes Meta-Transfer
        loco_res = evaluate_zero_shot_loco_transfer(country_fits)
        # Vickers-Elkin DCA comparing Tier-2 Supervised vs Tier-3 Zero-Shot Global Prior across pooled 32-country blind weeks
        yb_glob = loco_res.pop("_pooled_ybin10")
        loco_rel = loco_res.pop("_pooled_loco_rel")
        sup_rel = loco_res.pop("_pooled_sup_rel")
        # Map relative excess % smoothly to probability of >= 10% excess (logistic calibrated monotonically around 10%)
        p_sup_g = 1.0 / (1.0 + np.exp(-np.clip((sup_rel - 8.0) / 3.5, -15.0, 15.0)))
        p_loco_g = 1.0 / (1.0 + np.exp(-np.clip((loco_rel - 8.0) / 3.5, -15.0, 15.0)))
        dca_global = compute_decision_curve_net_benefit(
            yb_glob, {"tier2_supervised": p_sup_g, "tier3_zero_shot_loco": p_loco_g}
        )
        loco_res["dca_global_10pct_surge"] = dca_global

        # Merge LOCO summary by continent / hemisphere / koppen
        loco_by_continent = {}
        for cont in sorted({c["continent"] for c in loco_res["per_country"]}):
            sub = [c for c in loco_res["per_country"] if c["continent"] == cont]
            aucs = [c["loco_zero_shot_auc_10pct"] for c in sub if c["loco_zero_shot_auc_10pct"] is not None]
            loco_by_continent[cont] = {
                "n_countries": len(sub),
                "mean_sup_skill_pct": round(float(np.mean([c["supervised_skill_pct"] for c in sub])), 2),
                "mean_loco_skill_pct": round(float(np.mean([c["loco_zero_shot_skill_pct"] for c in sub])), 2),
                "mean_loco_rho": round(float(np.mean([c["loco_zero_shot_rho"] for c in sub])), 3),
                "mean_loco_auc_10pct": round(float(np.mean(aucs)), 3) if aucs else None,
            }
        loco_res["by_continent"] = loco_by_continent

        # 4. Daily-vs-Weekly Temporal Aggregation Equivalence on Portugal
        pt_equiv = _evaluate_pt_daily_vs_weekly_equivalence(conn)
        pt_t2 = next((x for x in country_records if x["country_iso3"] == "PRT"), None)
        if pt_t2 is not None:
            pt_equiv["tier2_native_weekly_skill_pct"] = pt_t2["skill_rmse_pct"]
            pt_equiv["tier2_native_weekly_crpss_pct"] = pt_t2["crpss_pct"]
            pt_equiv["tier2_native_weekly_auc_10pct"] = pt_t2["roc_auc_10pct"]

        payload = {
            "generated_at": utc_now_iso(),
            "train_cutoff": "2022-01-01",
            "sync_status": {"mortality": m_sync, "weather_aq": w_sync},
            "temporal_aggregation_equivalence_pt": pt_equiv,
            "crossborder_europe_nuts2_24": nuts_summary,
            "global_32_countries_6_continents": {
                "n_countries": len(country_records),
                "n_continents": len({r["continent"] for r in country_records}),
                "n_positive_skill": sum(1 for r in country_records if r["skill_rmse_pct"] > 0),
                "mean_skill_rmse_pct": round(float(np.mean([r["skill_rmse_pct"] for r in country_records])), 2),
                "mean_crpss_pct": round(float(np.mean([r["crpss_pct"] for r in country_records])), 2),
                "mean_wis_skill_pct": round(float(np.mean([r["wis_skill_pct"] for r in country_records])), 2),
                "mean_qp_95_coverage_pct": round(float(np.mean([r["qp_95_coverage_pct"] for r in country_records])), 1),
                "mean_spearman_rho": round(float(np.mean([r["spearman_rho"] for r in country_records])), 3),
                "mean_roc_auc_10pct": round(float(np.mean(c_aucs)), 3) if c_aucs else None,
                "by_continent": _group_summary(country_records, "continent"),
                "by_hemisphere": _group_summary(country_records, "hemisphere"),
                "by_koppen": _group_summary(country_records, "koppen_zone"),
                "elderly_80p_europe": {
                    "n_countries": len(elderly80_records),
                    "n_positive_skill": sum(1 for r in elderly80_records if r["skill_rmse_pct"] > 0),
                    "mean_skill_rmse_pct": round(float(np.mean([r["skill_rmse_pct"] for r in elderly80_records])), 2) if elderly80_records else None,
                    "mean_crpss_pct": round(float(np.mean([r["crpss_pct"] for r in elderly80_records])), 2) if elderly80_records else None,
                    "mean_roc_auc_10pct": round(float(np.mean(e80_aucs)), 3) if e80_aucs else None,
                    "per_country": elderly80_records,
                },
                "per_country": country_records,
            },
            "global_zero_shot_loco_32": loco_res,
        }
        OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Saved global & cross-border validation to %s", OUT_PATH)
        print(json.dumps({
            "nuts2_24": {k: v for k, v in nuts_summary.items() if k != "per_region"},
            "global_32": {k: v for k, v in payload["global_32_countries_6_continents"].items() if k not in ("per_country", "elderly_80p_europe")},
            "elderly_80p": {k: v for k, v in payload["global_32_countries_6_continents"]["elderly_80p_europe"].items() if k != "per_country"},
            "loco_32": {k: v for k, v in loco_res.items() if k not in ("per_country", "dca_global_10pct_surge")},
            "pt_equiv": pt_equiv,
        }, indent=2))
        return payload
    finally:
        conn.close()


if __name__ == "__main__":
    run_global_validation()
