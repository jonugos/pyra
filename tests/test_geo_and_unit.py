"""CI-safe unit tests for CAOP 2025 geometries, A-Z sorting, humid-heat physics, causal acclimatization, and failover gate."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pyra_pt.config import DATA_GEO_DIR, pt_sort_key
from pyra_pt.data.weather_nwp import compute_noaa_heat_index_c, compute_stull_wet_bulb_c
from pyra_pt.models.national_dlnm import compute_causal_acclimatization_delta, fit_serfling_and_dlnm


def test_national_geometries_and_75plus_metadata():
    meta = json.loads((DATA_GEO_DIR / "national_metadata.json").read_text(encoding="utf-8"))
    assert len(meta["uls_41"]) == 41
    assert len(meta["districts_20"]) == 20
    assert len(meta["municipalities_308"]) == 308
    for fname in ["pt_uls_41.topojson", "pt_districts_20.topojson", "pt_municipalities_308.topojson"]:
        assert (DATA_GEO_DIR / fname).exists()
    for m in meta["municipalities_308"]:
        assert "elderly_75_pct" in m and m["elderly_75_pct"] > 0.0
        assert m["elderly_75_pct"] < m["elderly_pct"]
    for u in meta["uls_41"]:
        assert "elderly_75_pct" in u and "pop_75_plus" in u


def test_portuguese_alphabetical_sorting():
    names = ["Montemor-o-Novo", "Évora", "Estremoz", "Águeda", "Abrantes"]
    assert sorted(names, key=pt_sort_key) == ["Abrantes", "Águeda", "Estremoz", "Évora", "Montemor-o-Novo"]


def test_humid_heat_physics_and_causal_acclimatization():
    twb_dry = compute_stull_wet_bulb_c(38.0, 20.0)
    twb_hum = compute_stull_wet_bulb_c(38.0, 75.0)
    assert 18.0 < twb_dry < 25.0
    assert twb_hum > twb_dry + 8.0

    hi_dry = compute_noaa_heat_index_c(38.0, 20.0)
    hi_hum = compute_noaa_heat_index_c(38.0, 60.0)
    assert hi_hum > 48.0 and hi_hum > hi_dry

    # Verify strict zero-lookahead on causal 30-day acclimatization
    t1 = np.full(100, 20.0)
    t2 = t1.copy()
    t2[80:] = 35.0
    a1 = compute_causal_acclimatization_delta(t1, window=30)
    a2 = compute_causal_acclimatization_delta(t2, window=30)
    assert np.allclose(a1[:80], a2[:80]), "Causal 30-day acclimatization must have zero future lookahead"
    assert a2[80] > 14.0


def test_synthetic_clinical_failover_gate():
    rng = np.random.default_rng(42)
    n = 900
    dates = [f"2020-01-01" for _ in range(n)]
    import pandas as pd
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range("2019-01-01", periods=n, freq="D")]
    doy = np.arange(n) % 365
    tmax = 22.0 + 10.0 * np.sin(2.0 * np.pi * (doy - 105) / 365.0) + rng.normal(0, 2.0, n)
    tmin = tmax - 10.0
    tmean = 0.5 * (tmax + tmin)
    w = {
        "tmax_c": tmax,
        "tmin_c": tmin,
        "tmean_c": tmean,
        "tapp_max_c": tmax + 0.5,
        "twb_max_c": compute_stull_wet_bulb_c(tmax, np.full(n, 45.0)),
        "hi_max_c": compute_noaa_heat_index_c(tmax, np.full(n, 45.0)),
        "solar_mj": np.full(n, 22.0),
        "pm25_max": np.full(n, 15.0),
        "o3_max": np.full(n, 90.0),
        "phenom_code": np.zeros(n, dtype=int),
    }
    deaths = np.maximum(1.0, 10.0 + 0.35 * np.maximum(0.0, tmax - 28.0) + rng.normal(0, 1.5, n))
    avail = np.ones(n, dtype=bool)
    avail[700:] = False
    ed_extra = {
        "ed_vol_z": np.where(avail, rng.uniform(0, 1.5, n), 0.0),
        "ed_acuity_z": np.where(avail, rng.uniform(0, 1.5, n), 0.0),
        "clinical_avail": avail,
    }
    fit = fit_serfling_and_dlnm(
        dates=dates, deaths=deaths, w=w, train_mask=np.arange(n) < 700,
        ed_extra=ed_extra, compute_multistrata=True,
    )
    assert np.all(np.isfinite(fit["pred_deaths"]))
    assert np.all(fit["excess_ed"][700:] == 0.0)
    assert np.all((fit["pyra"] >= 0.0) & (fit["pyra"] <= 100.0))
