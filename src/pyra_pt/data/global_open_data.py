"""Global & Cross-Border Open-Data Connectors (Zero API Keys) for PYRA v1.0.0.

Fetches and caches in SQLite:
1. 24 Cross-Border European Sub-National NUTS-2 Health Regions (Spain 8, France 6, Italy 7, Greece 3)
   via Eurostat `demo_r_mweek3` (2015 - 2026 weekly all-cause mortality).
2. 32 Global Multi-Continent Countries across all 6 populated continents (Europe, North/Central America,
   South America, Asia/Middle East, Oceania, Africa; Boreal, Austral & Equatorial warm seasons)
   via Karlinsky & Kobak's World Mortality Dataset (2015 - 2024) + live Eurostat `demo_r_mwk_20`
   (extending European countries through 2026 and adding the >= 80y elderly cohort across 20 nations).
3. Global Open-Meteo ERA5 daily biometeorology (Magnus-Tetens RH_peak, Stull Twb, Rothfusz HI) and
   Copernicus CAMS wildfire smoke (PM2.5_max) & photochemical ozone (O3_max).
"""

import datetime
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from pyra_pt.config import DATA_GEO_DIR
from pyra_pt.data.weather_nwp import compute_noaa_heat_index_c, compute_stull_wet_bulb_c

logger = logging.getLogger(__name__)

WORLD_MORTALITY_URL = "https://raw.githubusercontent.com/akarlinsky/world_mortality/main/world_mortality.csv"
EUROSTAT_MWK20_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/demo_r_mwk_20"
EUROSTAT_MWEEK3_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/demo_r_mweek3"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WORLD_GEOJSON_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson"

# 24 Cross-Border European Sub-National NUTS-2 Health Regions (Spain 8, France 6, Italy 7, Greece 3)
CROSSBORDER_NUTS2_24: List[Dict[str, Any]] = [
    {"id": "ES30", "name": "Comunidad de Madrid", "country": "ESP", "country_name": "Spain", "lat": 40.42, "lon": -3.70, "elev_m": 650.0, "pop": 6859000, "elderly_65_pct": 18.6, "koppen": "Mediterranean", "is_island": False},
    {"id": "ES51", "name": "Cataluna", "country": "ESP", "country_name": "Spain", "lat": 41.39, "lon": 2.17, "elev_m": 60.0, "pop": 7901000, "elderly_65_pct": 19.4, "koppen": "Mediterranean", "is_island": False},
    {"id": "ES61", "name": "Andalucia", "country": "ESP", "country_name": "Spain", "lat": 37.39, "lon": -5.98, "elev_m": 45.0, "pop": 8584000, "elderly_65_pct": 18.3, "koppen": "Mediterranean", "is_island": False},
    {"id": "ES52", "name": "Comunitat Valenciana", "country": "ESP", "country_name": "Spain", "lat": 39.47, "lon": -0.38, "elev_m": 25.0, "pop": 5216000, "elderly_65_pct": 20.1, "koppen": "Mediterranean", "is_island": False},
    {"id": "ES11", "name": "Galicia", "country": "ESP", "country_name": "Spain", "lat": 42.88, "lon": -8.54, "elev_m": 250.0, "pop": 2699000, "elderly_65_pct": 26.4, "koppen": "Temperate", "is_island": False},
    {"id": "ES41", "name": "Castilla y Leon", "country": "ESP", "country_name": "Spain", "lat": 41.65, "lon": -4.72, "elev_m": 710.0, "pop": 2383000, "elderly_65_pct": 26.7, "koppen": "Mediterranean", "is_island": False},
    {"id": "ES21", "name": "Pais Vasco", "country": "ESP", "country_name": "Spain", "lat": 43.26, "lon": -2.93, "elev_m": 40.0, "pop": 2216000, "elderly_65_pct": 23.6, "koppen": "Temperate", "is_island": False},
    {"id": "ES70", "name": "Canarias", "country": "ESP", "country_name": "Spain", "lat": 28.12, "lon": -15.43, "elev_m": 80.0, "pop": 2213000, "elderly_65_pct": 17.5, "koppen": "Subtropical", "is_island": True},
    {"id": "FR10", "name": "Ile-de-France", "country": "FRA", "country_name": "France", "lat": 48.86, "lon": 2.35, "elev_m": 55.0, "pop": 12419000, "elderly_65_pct": 15.6, "koppen": "Temperate", "is_island": False},
    {"id": "FRL0", "name": "Provence-Alpes-Cote d'Azur", "country": "FRA", "country_name": "France", "lat": 43.30, "lon": 5.37, "elev_m": 45.0, "pop": 5198000, "elderly_65_pct": 23.6, "koppen": "Mediterranean", "is_island": False},
    {"id": "FRK2", "name": "Rhone-Alpes", "country": "FRA", "country_name": "France", "lat": 45.76, "lon": 4.83, "elev_m": 180.0, "pop": 6818000, "elderly_65_pct": 19.6, "koppen": "Temperate", "is_island": False},
    {"id": "FRI1", "name": "Aquitaine", "country": "FRA", "country_name": "France", "lat": 44.84, "lon": -0.58, "elev_m": 30.0, "pop": 3565000, "elderly_65_pct": 24.4, "koppen": "Temperate", "is_island": False},
    {"id": "FRJ1", "name": "Languedoc-Roussillon", "country": "FRA", "country_name": "France", "lat": 43.61, "lon": 3.88, "elev_m": 50.0, "pop": 2925000, "elderly_65_pct": 24.3, "koppen": "Mediterranean", "is_island": False},
    {"id": "FRE1", "name": "Nord-Pas-de-Calais", "country": "FRA", "country_name": "France", "lat": 50.63, "lon": 3.06, "elev_m": 30.0, "pop": 4062000, "elderly_65_pct": 18.8, "koppen": "Temperate", "is_island": False},
    {"id": "ITC4", "name": "Lombardia", "country": "ITA", "country_name": "Italy", "lat": 45.46, "lon": 9.19, "elev_m": 122.0, "pop": 9976000, "elderly_65_pct": 23.3, "koppen": "Subtropical", "is_island": False},
    {"id": "ITI4", "name": "Lazio", "country": "ITA", "country_name": "Italy", "lat": 41.90, "lon": 12.50, "elev_m": 45.0, "pop": 5715000, "elderly_65_pct": 23.1, "koppen": "Mediterranean", "is_island": False},
    {"id": "ITF3", "name": "Campania", "country": "ITA", "country_name": "Italy", "lat": 40.85, "lon": 14.27, "elev_m": 40.0, "pop": 5592000, "elderly_65_pct": 20.6, "koppen": "Mediterranean", "is_island": False},
    {"id": "ITH5", "name": "Emilia-Romagna", "country": "ITA", "country_name": "Italy", "lat": 44.49, "lon": 11.34, "elev_m": 55.0, "pop": 4437000, "elderly_65_pct": 24.4, "koppen": "Subtropical", "is_island": False},
    {"id": "ITC1", "name": "Piemonte", "country": "ITA", "country_name": "Italy", "lat": 45.07, "lon": 7.69, "elev_m": 240.0, "pop": 4251000, "elderly_65_pct": 26.3, "koppen": "Subtropical", "is_island": False},
    {"id": "ITH3", "name": "Veneto", "country": "ITA", "country_name": "Italy", "lat": 45.41, "lon": 11.88, "elev_m": 20.0, "pop": 4850000, "elderly_65_pct": 24.0, "koppen": "Subtropical", "is_island": False},
    {"id": "ITG1", "name": "Sicilia", "country": "ITA", "country_name": "Italy", "lat": 38.12, "lon": 13.36, "elev_m": 30.0, "pop": 4802000, "elderly_65_pct": 23.2, "koppen": "Mediterranean", "is_island": True},
    {"id": "EL30", "name": "Attiki", "country": "GRC", "country_name": "Greece", "lat": 37.98, "lon": 23.73, "elev_m": 90.0, "pop": 3792000, "elderly_65_pct": 22.4, "koppen": "Mediterranean", "is_island": False},
    {"id": "EL52", "name": "Kentriki Makedonia", "country": "GRC", "country_name": "Greece", "lat": 40.64, "lon": 22.94, "elev_m": 35.0, "pop": 1792000, "elderly_65_pct": 23.2, "koppen": "Mediterranean", "is_island": False},
    {"id": "EL43", "name": "Kriti", "country": "GRC", "country_name": "Greece", "lat": 35.34, "lon": 25.14, "elev_m": 40.0, "pop": 624000, "elderly_65_pct": 21.1, "koppen": "Mediterranean", "is_island": True},
]

# 32 Global Multi-Continent Countries (6 Populated Continents, Boreal/Austral/Equatorial, 5 Koppen Climate Groups)
GLOBAL_COUNTRIES_32: List[Dict[str, Any]] = [
    # Southern / Mediterranean Europe (6)
    {"iso3": "PRT", "eurostat": "PT", "name": "Portugal", "continent": "Europe", "koppen": "Mediterranean", "lat": 39.60, "lon": -8.40, "elev_m": 160.0, "elderly_65_pct": 23.5, "is_island": False},
    {"iso3": "ESP", "eurostat": "ES", "name": "Spain", "continent": "Europe", "koppen": "Mediterranean", "lat": 40.42, "lon": -3.70, "elev_m": 600.0, "elderly_65_pct": 20.4, "is_island": False},
    {"iso3": "ITA", "eurostat": "IT", "name": "Italy", "continent": "Europe", "koppen": "Mediterranean", "lat": 43.77, "lon": 11.25, "elev_m": 120.0, "elderly_65_pct": 24.3, "is_island": False},
    {"iso3": "GRC", "eurostat": "EL", "name": "Greece", "continent": "Europe", "koppen": "Mediterranean", "lat": 37.98, "lon": 23.73, "elev_m": 90.0, "elderly_65_pct": 23.0, "is_island": False},
    {"iso3": "HRV", "eurostat": "HR", "name": "Croatia", "continent": "Europe", "koppen": "Mediterranean", "lat": 45.81, "lon": 15.98, "elev_m": 135.0, "elderly_65_pct": 22.8, "is_island": False},
    {"iso3": "CYP", "eurostat": "CY", "name": "Cyprus", "continent": "Europe", "koppen": "Mediterranean", "lat": 35.19, "lon": 33.38, "elev_m": 150.0, "elderly_65_pct": 16.9, "is_island": True},
    # Western & Central Temperate Europe (12)
    {"iso3": "FRA", "eurostat": "FR", "name": "France", "continent": "Europe", "koppen": "Temperate", "lat": 47.20, "lon": 2.40, "elev_m": 140.0, "elderly_65_pct": 21.5, "is_island": False},
    {"iso3": "DEU", "eurostat": "DE", "name": "Germany", "continent": "Europe", "koppen": "Temperate", "lat": 51.16, "lon": 10.45, "elev_m": 210.0, "elderly_65_pct": 22.4, "is_island": False},
    {"iso3": "GBR", "eurostat": None, "name": "United Kingdom", "continent": "Europe", "koppen": "Temperate", "lat": 52.48, "lon": -1.89, "elev_m": 110.0, "elderly_65_pct": 19.3, "is_island": True},
    {"iso3": "NLD", "eurostat": "NL", "name": "Netherlands", "continent": "Europe", "koppen": "Temperate", "lat": 52.10, "lon": 5.18, "elev_m": 5.0, "elderly_65_pct": 20.5, "is_island": False},
    {"iso3": "BEL", "eurostat": "BE", "name": "Belgium", "continent": "Europe", "koppen": "Temperate", "lat": 50.85, "lon": 4.35, "elev_m": 60.0, "elderly_65_pct": 20.1, "is_island": False},
    {"iso3": "AUT", "eurostat": "AT", "name": "Austria", "continent": "Europe", "koppen": "Temperate", "lat": 48.21, "lon": 16.37, "elev_m": 210.0, "elderly_65_pct": 19.9, "is_island": False},
    {"iso3": "CHE", "eurostat": "CH", "name": "Switzerland", "continent": "Europe", "koppen": "Temperate", "lat": 47.37, "lon": 8.54, "elev_m": 440.0, "elderly_65_pct": 19.5, "is_island": False},
    {"iso3": "POL", "eurostat": "PL", "name": "Poland", "continent": "Europe", "koppen": "Continental", "lat": 52.23, "lon": 21.01, "elev_m": 110.0, "elderly_65_pct": 20.1, "is_island": False},
    {"iso3": "CZE", "eurostat": "CZ", "name": "Czechia", "continent": "Europe", "koppen": "Continental", "lat": 50.08, "lon": 14.44, "elev_m": 260.0, "elderly_65_pct": 20.8, "is_island": False},
    {"iso3": "HUN", "eurostat": "HU", "name": "Hungary", "continent": "Europe", "koppen": "Continental", "lat": 47.50, "lon": 19.04, "elev_m": 120.0, "elderly_65_pct": 20.8, "is_island": False},
    {"iso3": "ROU", "eurostat": "RO", "name": "Romania", "continent": "Europe", "koppen": "Continental", "lat": 44.43, "lon": 26.10, "elev_m": 90.0, "elderly_65_pct": 20.0, "is_island": False},
    {"iso3": "BGR", "eurostat": "BG", "name": "Bulgaria", "continent": "Europe", "koppen": "Continental", "lat": 42.70, "lon": 23.32, "elev_m": 550.0, "elderly_65_pct": 23.8, "is_island": False},
    # Northern / Boreal Europe (3)
    {"iso3": "SWE", "eurostat": "SE", "name": "Sweden", "continent": "Europe", "koppen": "Boreal", "lat": 59.33, "lon": 18.07, "elev_m": 30.0, "elderly_65_pct": 20.6, "is_island": False},
    {"iso3": "NOR", "eurostat": "NO", "name": "Norway", "continent": "Europe", "koppen": "Boreal", "lat": 59.91, "lon": 10.75, "elev_m": 40.0, "elderly_65_pct": 18.8, "is_island": False},
    {"iso3": "FIN", "eurostat": "FI", "name": "Finland", "continent": "Europe", "koppen": "Boreal", "lat": 60.17, "lon": 24.94, "elev_m": 20.0, "elderly_65_pct": 23.6, "is_island": False},
    # North & Central America (3)
    {"iso3": "USA", "eurostat": None, "name": "United States", "continent": "North America", "koppen": "Subtropical", "lat": 38.90, "lon": -77.04, "elev_m": 60.0, "elderly_65_pct": 17.7, "is_island": False},
    {"iso3": "CAN", "eurostat": None, "name": "Canada", "continent": "North America", "koppen": "Continental", "lat": 43.65, "lon": -79.38, "elev_m": 100.0, "elderly_65_pct": 19.5, "is_island": False},
    {"iso3": "MEX", "eurostat": None, "name": "Mexico", "continent": "North America", "koppen": "Subtropical", "lat": 19.43, "lon": -99.13, "elev_m": 2240.0, "elderly_65_pct": 8.6, "is_island": False},
    # South America (3 - Austral & Equatorial)
    {"iso3": "CHL", "eurostat": None, "name": "Chile", "continent": "South America", "koppen": "Mediterranean", "lat": -33.45, "lon": -70.67, "elev_m": 570.0, "elderly_65_pct": 13.7, "is_island": False},
    {"iso3": "COL", "eurostat": None, "name": "Colombia", "continent": "South America", "koppen": "Equatorial", "lat": 4.71, "lon": -74.07, "elev_m": 2640.0, "elderly_65_pct": 9.4, "is_island": False},
    {"iso3": "ECU", "eurostat": None, "name": "Ecuador", "continent": "South America", "koppen": "Equatorial", "lat": -2.19, "lon": -79.89, "elev_m": 10.0, "elderly_65_pct": 8.2, "is_island": False},
    # Asia & Middle East (2)
    {"iso3": "KOR", "eurostat": None, "name": "South Korea", "continent": "Asia", "koppen": "Continental", "lat": 37.57, "lon": 126.98, "elev_m": 40.0, "elderly_65_pct": 19.2, "is_island": False},
    {"iso3": "ISR", "eurostat": None, "name": "Israel", "continent": "Asia", "koppen": "Mediterranean", "lat": 32.09, "lon": 34.78, "elev_m": 25.0, "elderly_65_pct": 12.6, "is_island": False},
    # Oceania & Africa (3 - Austral Summer)
    {"iso3": "AUS", "eurostat": None, "name": "Australia", "continent": "Oceania", "koppen": "Subtropical", "lat": -33.87, "lon": 151.21, "elev_m": 35.0, "elderly_65_pct": 17.3, "is_island": True},
    {"iso3": "NZL", "eurostat": None, "name": "New Zealand", "continent": "Oceania", "koppen": "Temperate", "lat": -36.85, "lon": 174.76, "elev_m": 30.0, "elderly_65_pct": 16.8, "is_island": True},
    {"iso3": "ZAF", "eurostat": None, "name": "South Africa", "continent": "Africa", "koppen": "Subtropical", "lat": -26.20, "lon": 28.05, "elev_m": 1750.0, "elderly_65_pct": 6.1, "is_island": False},
]


def _iso_week_dates(iso_year: int, iso_week: int) -> Tuple[str, str]:
    try:
        d0 = datetime.date.fromisocalendar(int(iso_year), int(iso_week), 1)
    except ValueError:
        d0 = datetime.date.fromisocalendar(int(iso_year), 52, 1)
    d1 = d0 + datetime.timedelta(days=6)
    return d0.isoformat(), d1.isoformat()


def _parse_eurostat_json_stat(js: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Decode Eurostat JSON-stat 2.0 multi-dimensional value cube into flat records."""
    ids = js["id"]
    sizes = js["size"]
    dims = js["dimension"]
    idx_to_key: List[Dict[int, str]] = []
    for d in ids:
        cat_idx = dims[d]["category"]["index"]
        idx_to_key.append({int(v): str(k) for k, v in cat_idx.items()})

    strides = [1] * len(sizes)
    for i in range(len(sizes) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]

    rows: List[Dict[str, Any]] = []
    vals = js.get("value", {})
    for flat_str, val in vals.items():
        if val is None:
            continue
        rem = int(flat_str)
        rec: Dict[str, Any] = {"value": float(val)}
        for i, d in enumerate(ids):
            pos = rem // strides[i]
            rem = rem % strides[i]
            rec[d] = idx_to_key[i].get(pos, "")
        rows.append(rec)
    return rows


def ensure_world_geojson() -> Path:
    """Download and cache Natural Earth 110m countries GeoJSON for global mapping."""
    out = DATA_GEO_DIR / "world_countries_110m.geojson"
    if out.exists() and out.stat().st_size > 100000:
        return out
    r = requests.get(WORLD_GEOJSON_URL, timeout=30)
    r.raise_for_status()
    out.write_bytes(r.content)
    logger.info("Cached world_countries_110m.geojson (%d KB)", out.stat().st_size // 1024)
    return out


def sync_global_mortality(conn, force: bool = False) -> Dict[str, Any]:
    """Sync World Mortality Dataset (32 countries) + Eurostat demo_r_mwk_20 (TOTAL + Y_GE80) + Eurostat NUTS-2 (24 regions)."""
    existing = conn.execute("SELECT COUNT(*) FROM global_mortality_weekly").fetchone()[0]
    if existing > 25000 and not force:
        return {"status": "cached", "rows": int(existing)}

    rows_to_insert: List[Tuple[Any, ...]] = []

    # 1. World Mortality Dataset (Karlinsky & Kobak, 2015 - 2024 weekly across 32 countries)
    iso_set = {c["iso3"] for c in GLOBAL_COUNTRIES_32}
    wm = pd.read_csv(WORLD_MORTALITY_URL)
    wm = wm[(wm["time_unit"] == "weekly") & (wm["iso3c"].isin(iso_set)) & (wm["year"] >= 2015)].copy()
    for _, r in wm.iterrows():
        y, w = int(r["year"]), int(r["time"])
        if w < 1 or w > 53 or pd.isna(r["deaths"]):
            continue
        ds, de = _iso_week_dates(y, w)
        rows_to_insert.append((
            str(r["iso3c"]), "country", str(r["iso3c"]), "TOTAL", y, w, ds, de, float(r["deaths"]), "world_mortality"
        ))
    logger.info("Parsed %d weekly rows from World Mortality Dataset (32 countries).", len(rows_to_insert))

    # 2. Eurostat demo_r_mwk_20 (extends European countries through 2026 + adds Y_GE80 elderly stratum)
    eu_map = {c["eurostat"]: c["iso3"] for c in GLOBAL_COUNTRIES_32 if c.get("eurostat")}
    params_eu: List[Tuple[str, str]] = [
        ("format", "JSON"),
        ("sex", "T"),
        ("age", "TOTAL"),
        ("age", "Y_GE80"),
        ("sinceTimePeriod", "2015-W01"),
    ]
    for ecode in sorted(eu_map.keys()):
        params_eu.append(("geo", ecode))
    r_eu = requests.get(EUROSTAT_MWK20_URL, params=params_eu, timeout=45)
    r_eu.raise_for_status()
    eu_recs = _parse_eurostat_json_stat(r_eu.json())
    n_eu = 0
    for rec in eu_recs:
        geo = rec.get("geo", "")
        iso3 = eu_map.get(geo)
        t_str = rec.get("time", "")
        age = rec.get("age", "TOTAL")
        if (not iso3) or ("-W" not in t_str):
            continue
        y_s, w_s = t_str.split("-W")
        if not (y_s.isdigit() and w_s.isdigit()):
            continue
        y, w = int(y_s), int(w_s)
        if w < 1 or w > 53:
            continue
        ds, de = _iso_week_dates(y, w)
        rows_to_insert.append((iso3, "country", iso3, age, y, w, ds, de, float(rec["value"]), "eurostat_mwk20"))
        n_eu += 1
    logger.info("Parsed %d weekly rows from Eurostat demo_r_mwk_20 (TOTAL + Y_GE80 through 2026).", n_eu)

    # 3. Eurostat demo_r_mweek3 (24 Cross-Border European Sub-National NUTS-2 Health Regions, 2015 - 2026)
    nuts_by_id = {r["id"]: r for r in CROSSBORDER_NUTS2_24}
    # Batch by country to keep Eurostat payload compact and fast
    n_nuts = 0
    for c_iso in ["ESP", "FRA", "ITA", "GRC"]:
        geos = [r["id"] for r in CROSSBORDER_NUTS2_24 if r["country"] == c_iso]
        params_n: List[Tuple[str, str]] = [
            ("format", "JSON"),
            ("sex", "T"),
            ("sinceTimePeriod", "2015-W01"),
        ]
        for g in geos:
            params_n.append(("geo", g))
        r_n = requests.get(EUROSTAT_MWEEK3_URL, params=params_n, timeout=45)
        r_n.raise_for_status()
        n_recs = _parse_eurostat_json_stat(r_n.json())
        # demo_r_mweek3 includes age dimension; keep TOTAL only
        for rec in n_recs:
            if rec.get("age", "TOTAL") != "TOTAL":
                continue
            geo = rec.get("geo", "")
            if geo not in nuts_by_id:
                continue
            t_str = rec.get("time", "")
            if "-W" not in t_str:
                continue
            y_s, w_s = t_str.split("-W")
            if not (y_s.isdigit() and w_s.isdigit()):
                continue
            y, w = int(y_s), int(w_s)
            if w < 1 or w > 53:
                continue
            ds, de = _iso_week_dates(y, w)
            rows_to_insert.append((geo, "nuts2", nuts_by_id[geo]["country"], "TOTAL", y, w, ds, de, float(rec["value"]), "eurostat_mweek3"))
            n_nuts += 1
    logger.info("Parsed %d weekly rows from Eurostat demo_r_mweek3 (24 NUTS-2 regions).", n_nuts)

    conn.executemany(
        """
        INSERT OR REPLACE INTO global_mortality_weekly
        (region_id, tier, country_iso3, age_group, iso_year, iso_week, week_start_date, week_end_date, deaths, source)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows_to_insert,
    )
    conn.commit()
    total = conn.execute("SELECT COUNT(*) FROM global_mortality_weekly").fetchone()[0]
    return {"status": "ok", "inserted_ops": len(rows_to_insert), "total_rows": int(total), "n_nuts2_rows": n_nuts, "n_eurostat_rows": n_eu}


def _all_global_targets() -> List[Dict[str, Any]]:
    targets: List[Dict[str, Any]] = []
    for c in GLOBAL_COUNTRIES_32:
        targets.append({"id": c["iso3"], "tier": "country", "lat": c["lat"], "lon": c["lon"], "is_europe": c["continent"] == "Europe"})
    for n in CROSSBORDER_NUTS2_24:
        targets.append({"id": n["id"], "tier": "nuts2", "lat": n["lat"], "lon": n["lon"], "is_europe": True})
    return targets


def _request_with_retry(url: str, params: Dict[str, Any], timeout: int = 60, max_retries: int = 4) -> Any:
    for attempt in range(max_retries):
        r = requests.get(url, params=params, timeout=timeout)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            body = r.text[:200]
            if "Hourly" in body or "Daily" in body:
                raise RuntimeError(f"Open-Meteo quota limit hit ({r.status_code}): {body}")
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
    raise RuntimeError(f"Failed request to {url} after {max_retries} attempts.")


def sync_global_weather_and_aq(conn, force: bool = False) -> Dict[str, Any]:
    """Batch-sync Open-Meteo ERA5 daily biometeorology and CAMS AQ for all 32 countries + 24 NUTS-2 regions."""
    targets = _all_global_targets()
    n_targets = len(targets)

    # 1. ERA5 Daily Weather (2015-01-01 to 2026-12-20 in two 6-year slices, 6 compact variables)
    w_slices = [("2015-01-01", "2020-12-31"), ("2021-01-01", "2026-12-20")]
    w_inserted = 0
    for s_start, s_end in w_slices:
        # Check which targets already have >= 1800 days in this slice
        done_ids = {
            row[0]
            for row in conn.execute(
                "SELECT region_id FROM global_weather_daily WHERE date >= ? AND date <= ? GROUP BY region_id HAVING COUNT(*) >= 1800",
                (s_start, s_end),
            ).fetchall()
        }
        todo = targets if force else [t for t in targets if t["id"] not in done_ids]
        if not todo:
            continue
        chunk_size = 10
        for i in range(0, len(todo), chunk_size):
            batch = todo[i : i + chunk_size]
            params = {
                "latitude": ",".join(f"{t['lat']:.3f}" for t in batch),
                "longitude": ",".join(f"{t['lon']:.3f}" for t in batch),
                "start_date": s_start,
                "end_date": s_end,
                "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean,apparent_temperature_max,relative_humidity_2m_mean,shortwave_radiation_sum",
                "timezone": "UTC",
            }
            js = _request_with_retry(OPEN_METEO_ARCHIVE_URL, params=params, timeout=60)
            items = js if isinstance(js, list) else [js]
            w_rows: List[Tuple[Any, ...]] = []
            for t, item in zip(batch, items):
                dly = item.get("daily", {})
                dates = dly.get("time", [])
                tx = np.array([np.nan if v is None else float(v) for v in dly.get("temperature_2m_max", [])], dtype=float)
                tn = np.array([np.nan if v is None else float(v) for v in dly.get("temperature_2m_min", [])], dtype=float)
                tm = np.array([np.nan if v is None else float(v) for v in dly.get("temperature_2m_mean", [])], dtype=float)
                ta = np.array([np.nan if v is None else float(v) for v in dly.get("apparent_temperature_max", [])], dtype=float)
                rh = np.array([65.0 if v is None else float(v) for v in dly.get("relative_humidity_2m_mean", [])], dtype=float)
                sol = np.array([0.0 if v is None else float(v) for v in dly.get("shortwave_radiation_sum", [])], dtype=float)

                # Fill tiny edge gaps cleanly
                tm = np.where(np.isnan(tm), 0.5 * (tx + tn), tm)
                ta = np.where(np.isnan(ta), tx, ta)
                es_m = 6.112 * np.exp((17.67 * np.nan_to_num(tm, nan=15.0)) / (np.nan_to_num(tm, nan=15.0) + 243.5))
                es_x = 6.112 * np.exp((17.67 * np.nan_to_num(tx, nan=20.0)) / (np.nan_to_num(tx, nan=20.0) + 243.5))
                rh_pk = np.clip(100.0 * (rh / 100.0) * (es_m / np.maximum(es_x, 0.1)), 5.0, rh)
                twb = compute_stull_wet_bulb_c(np.nan_to_num(tx, nan=20.0), rh_pk)
                hi = compute_noaa_heat_index_c(np.nan_to_num(tx, nan=20.0), rh_pk)

                for j, dstr in enumerate(dates):
                    if np.isnan(tx[j]) or np.isnan(tn[j]):
                        continue
                    w_rows.append((
                        t["id"], t["tier"], dstr,
                        round(float(tn[j]), 2), round(float(tx[j]), 2), round(float(tm[j]), 2),
                        round(float(ta[j]), 2), round(float(rh[j]), 1), round(float(sol[j]), 2),
                        round(float(twb[j]), 2), round(float(hi[j]), 2),
                    ))
            conn.executemany(
                """
                INSERT OR REPLACE INTO global_weather_daily
                (region_id, tier, date, tmin_c, tmax_c, tmean_c, tapp_max_c, rh_mean_pct, solar_mj, twb_max_c, hi_max_c)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                w_rows,
            )
            conn.commit()
            w_inserted += len(w_rows)
            time.sleep(0.4)
        logger.info("Synced global ERA5 weather slice %s..%s (new rows=%d).", s_start, s_end, w_inserted)

    # 2. CAMS Daily Wildfire Smoke (PM2.5_max) & Photochemical Ozone (O3_max)
    aq_inserted = 0
    eu_targets = [t for t in targets if t["is_europe"]]
    non_eu_targets = [t for t in targets if not t["is_europe"]]
    aq_jobs = [
        (eu_targets, "2015-01-01", "2020-12-31", 1500),
        (eu_targets, "2021-01-01", "2026-12-20", 1500),
        (non_eu_targets, "2022-08-01", "2026-12-20", 1000),
    ]
    for grp, s_start, s_end, min_cnt in aq_jobs:
        done_ids = {
            row[0]
            for row in conn.execute(
                "SELECT region_id FROM global_aq_daily WHERE date >= ? AND date <= ? GROUP BY region_id HAVING COUNT(*) >= ?",
                (s_start, s_end, min_cnt),
            ).fetchall()
        }
        todo = grp if force else [t for t in grp if t["id"] not in done_ids]
        if not todo:
            continue
        chunk_size = 6
        for i in range(0, len(todo), chunk_size):
            batch = todo[i : i + chunk_size]
            params = {
                "latitude": ",".join(f"{t['lat']:.3f}" for t in batch),
                "longitude": ",".join(f"{t['lon']:.3f}" for t in batch),
                "start_date": s_start,
                "end_date": s_end,
                "hourly": "pm2_5,ozone",
                "timezone": "UTC",
            }
            js = _request_with_retry(OPEN_METEO_AQ_URL, params=params, timeout=75)
            items = js if isinstance(js, list) else [js]
            aq_rows: List[Tuple[Any, ...]] = []
            for t, item in zip(batch, items):
                hr = item.get("hourly", {})
                times = hr.get("time", [])
                pm = hr.get("pm2_5", [])
                o3 = hr.get("ozone", [])
                if not times:
                    continue
                df_h = pd.DataFrame({"date": [ts[:10] for ts in times], "pm25": pm, "o3": o3})
                df_h["pm25"] = pd.to_numeric(df_h["pm25"], errors="coerce")
                df_h["o3"] = pd.to_numeric(df_h["o3"], errors="coerce")
                agg = df_h.groupby("date", sort=True)[["pm25", "o3"]].max().dropna(how="all")
                for dstr, row in agg.iterrows():
                    p_val = None if pd.isna(row["pm25"]) else round(float(row["pm25"]), 2)
                    o_val = None if pd.isna(row["o3"]) else round(float(row["o3"]), 2)
                    aq_rows.append((t["id"], str(dstr), p_val, o_val))
            conn.executemany(
                "INSERT OR REPLACE INTO global_aq_daily (region_id, date, pm25_max, o3_max) VALUES (?, ?, ?, ?)",
                aq_rows,
            )
            conn.commit()
            aq_inserted += len(aq_rows)
            time.sleep(0.5)
        logger.info("Synced global CAMS AQ slice %s..%s (total new=%d).", s_start, s_end, aq_inserted)

    w_tot = conn.execute("SELECT COUNT(*) FROM global_weather_daily").fetchone()[0]
    a_tot = conn.execute("SELECT COUNT(*) FROM global_aq_daily").fetchone()[0]
    return {"n_targets": n_targets, "weather_rows": int(w_tot), "aq_rows": int(a_tot), "weather_new": w_inserted, "aq_new": aq_inserted}
