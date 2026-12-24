"""End-to-end automated integration tests for PYRA v1.0.0 national pipeline, calibration, failover, and A-Z ordering."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pyra_pt.config import DATA_CACHE_DIR, DATA_GEO_DIR, pt_sort_key
from pyra_pt.data.db import get_connection, get_db_summary
from pyra_pt.models.national_dlnm import (
    MODEL_STATE_PATH,
    downscale_point_weather,
    fit_serfling_and_dlnm,
    load_regional_ed_series,
    load_synoptic_weather_pivots,
)
from pyra_pt.server import app


def test_sqlite_real_data_spine():
    conn = get_connection()
    try:
        s = get_db_summary(conn)
        assert s["sico_uls"]["n_units"] == 41
        assert s["sico_uls"]["n"] > 100000
        assert s["sico_districts"]["n_units"] == 20
        assert s["sico_age"]["n"] > 4000
        age_chk = conn.execute(
            "SELECT COUNT(*) AS n FROM sico_national_age_daily WHERE deaths_75p IS NOT NULL AND ABS(deaths_75p - (deaths_75_84 + deaths_85p)) < 1e-6"
        ).fetchone()
        assert age_chk["n"] == s["sico_age"]["n"], "Exact deaths_75p = deaths_75_84 + deaths_85p must hold for every row"
        assert s["ipma_stations"]["n"] >= 100
        assert s["synoptic_weather"]["n_units"] == 22
        assert s["synoptic_weather"]["dmin"] <= "2012-01-05"
        assert s["air_quality"]["n_units"] == 9
        assert s["air_quality"]["dmin"] <= "2014-04-01"
        assert s["sns_ed"]["n_units"] == 6
        assert s["nwp_hindcast"]["n"] >= 70000
        assert s["improvement_runs"]["n"] >= 5
    finally:
        conn.close()


def test_self_improvement_5_cycles_non_degrading():
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT mean_rmse_baseline, mean_rmse_dlnm, mean_rmse_champion FROM self_improvement_runs ORDER BY run_id"
        ).fetchall()
        assert len(rows) >= 5
        latest = rows[-1]
        assert latest["mean_rmse_champion"] < latest["mean_rmse_baseline"]
    finally:
        conn.close()


def test_pyra_calibration_api_and_alphabetical_ordering():
    assert MODEL_STATE_PATH.exists()
    state = json.loads(MODEL_STATE_PATH.read_text(encoding="utf-8"))
    sum_idx = [i for i, d in enumerate(state["dates"]) if d[5:7] in ("05", "06", "07", "08", "09") and d >= "2014-05-01"]
    sum_p95 = [float(np.percentile([r["full_history"]["pyra"][i] for i in sum_idx], 95)) for r in state["uls"].values()]
    floor_le5 = [100.0 * float(np.mean([r["full_history"]["pyra"][i] <= 5.0 for i in sum_idx])) for r in state["uls"].values()]
    assert float(np.median(sum_p95)) >= 52.0
    assert float(np.median(floor_le5)) < 25.0, "Off-peak summer floor censoring (<=5) must remain below 25%"

    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "PYRA" in r_root.text
    assert "João Rocha Gomes" in r_root.text

    r_ov = client.get("/api/national/overview")
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["national_kpis"]["total_uls"] == 41
    assert ov["national_kpis"]["total_districts"] == 20
    assert ov["national_kpis"]["total_municipalities"] == 308
    assert "2022" in ov["seasons"] and "2026" in ov["seasons"]

    uls_keys = list(ov["uls"].keys())
    assert uls_keys == sorted(uls_keys, key=pt_sort_key)

    r_al = client.get("/api/region/uls/ULS Alentejo Central")
    assert r_al.status_code == 200
    al = r_al.json()
    mnames = [m["name"] for m in al["municipalities"]]
    assert mnames == sorted(mnames, key=pt_sort_key)
    assert mnames.index("Estremoz") < mnames.index("Évora") < mnames.index("Montemor-o-Novo")
    for k in ("today_pyra", "today_pyra_75p", "today_pyra_65p", "today_pyra_calor", "today_prob_exc15_pct"):
        assert k in al["summary"] and np.isfinite(al["summary"][k])

    r_hist = client.get("/api/history/uls/ULS Alentejo Central?season=2025")
    assert r_hist.status_code == 200
    hist = r_hist.json()
    assert hist["dates"][0] == "2025-05-01"
    assert hist["dates"][-1] == "2025-09-30"

    r_aud = client.get("/api/audit/report")
    assert r_aud.status_code == 200
    aud = r_aud.json()
    assert aud["champion_summary"]["n_regions"] == 41
    assert aud["audit_report"]["pre2017_untreated_holdout"]["n_regions"] == 41


def test_clinical_failover_gate_resilience_real_db():
    conn = get_connection()
    try:
        wp = load_synoptic_weather_pivots(conn)
        dates = wp["dates"]
        ed = load_regional_ed_series(conn, dates)
        ca = ed["LVT"]["clinical_avail"]
        idx_pre = [i for i, d in enumerate(dates) if "2014-05-01" <= d <= "2016-09-30"]
        idx_post = [i for i, d in enumerate(dates) if "2017-05-01" <= d <= "2026-09-30"]
        assert idx_pre and not any(ca[i] for i in idx_pre), "Pre-2016-11 clinical_avail must be False"
        assert idx_post and all(ca[i] for i in idx_post), "Post-2017 summer clinical_avail must be True"

        sico = pd.read_sql_query("SELECT date, deaths FROM sico_uls_daily WHERE uls = 'ULS Santa Maria'", conn)
        y = sico.set_index("date")["deaths"].reindex(dates).to_numpy(dtype=float)
        w = downscale_point_weather(38.75, -9.16, 95.0, wp)
        dt = pd.to_datetime(dates)
        tr = dt < pd.Timestamp("2022-05-01")
        out_m = dt >= pd.Timestamp("2022-05-01")
        ed_fail = {
            **ed["LVT"],
            "ed_vol_z": np.where(out_m, 0.0, ed["LVT"]["ed_vol_z"]),
            "ed_acuity_z": np.where(out_m, 0.0, ed["LVT"]["ed_acuity_z"]),
            "clinical_avail": np.where(out_m, False, ca),
        }
        fit_fail = fit_serfling_and_dlnm(
            dates=dates, deaths=y, w=w, train_mask=tr & (~np.isnan(y)),
            ed_extra=ed_fail, compute_multistrata=False,
        )
        assert np.all(np.isfinite(fit_fail["pred_deaths"]))
        assert np.all(fit_fail["excess_ed"][out_m] == 0.0)
    finally:
        conn.close()


def test_nwp_hindcast_validation_artifact():
    p = DATA_CACHE_DIR / "nwp_hindcast_validation.json"
    assert p.exists(), "nwp_hindcast_validation.json must be generated by scripts/08_validate_nwp_hindcasts.py"
    data = json.loads(p.read_text(encoding="utf-8"))
    for k in ("0", "1", "3", "5", "7"):
        assert k in data["by_lead_days"]
        assert data["by_lead_days"][k]["n_uls"] == 41
        assert data["by_lead_days"][k]["national_roc_auc_15pct"] > 0.75
    res = data["clinical_outage_resilience_2022_2026"]
    assert res["mean_rmse_failover_v10"] < res["mean_rmse_baseline"]
