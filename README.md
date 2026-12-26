# PYRA: Predictive Yield & Risk Assessment for Heat (v1.0.0)

Open, country-agnostic, physiologically grounded, self-calibrating **three-tier global and sub-national heat-mortality early-warning platform** built on 100% free, zero-API-key public data.

## Three-Tier Country-Agnostic Architecture

PYRA decouples thermal-smoke-acclimatization physiology from local mortality registries so the exact same engine operates seamlessly across any country or sub-national health jurisdiction worldwide:

- **Tier 1 - High-Resolution Daily Sub-National + Clinical/Station Fusion:** Validated across all **41 Portuguese Health Regions (`39` Mainland ULS + `SRS Açores` + `SESARAM Madeira`)**, **20 Districts/Autonomous Regions**, **308 CAOP 2025 Municipalities**, and **7 National SICO Strata** (`All-Age`, `>= 65y`, exact `>= 75y = deaths_75_84 + deaths_85p`, `>= 85y`, `Natural Causes`, `Home + ERPI`, `Hospital`), incorporating live IPMA microclimate bias and SNS 24/7 Hospital ED (`CSH`) volume/acuity surges protected by an automatic **Clinical-Feed Availability & Meteo-DLNM Failover Gate**.
- **Tier 2 - Global & Cross-Border Weekly Temporal-Aggregation Adapter:** Aggregates daily physiological cross-basis features (`ERA5` + `CAMS Global`, automatically resolving **Boreal `May - Sep`**, **Austral `Nov - Mar`**, and **Equatorial** warm seasons) across ISO weeks. Validated across **24 Cross-Border European Sub-National NUTS-2 Health Regions** (`Spain`, `France`, `Italy`, `Greece`, including isolated `Canarias`, `Sicilia`, and `Kriti`) and **32 Global Countries across all 6 Populated Continents** (including **`>= 80y` elderly validation across 20 European nations**).
- **Tier 3 - Global Data-Sparse Zero-Shot Climate-Demographic Meta-Transfer:** For countries lacking timely open civil-registration mortality feeds, transfers a **Climate-Demographic Empirical-Bayes Hyper-Prior** (parameterized by local warm-season mean temperature, diurnal range, humidity, and `% >= 65y` vulnerability) requiring **zero local mortality training**, audited via **32-Country Leave-One-Country-Out (`LOCO`)** validation.

## Calibrated Risk Index: `PYRA` (`0 - 100`)

**PYRA** outputs four de-censored, `C1`-smooth calibrated `0 - 100` operational risk indices alongside calibrated `P(3-day Excess >= 15%)`, heteroscedastic `95%` Quasi-Poisson prediction intervals, proper probabilistic scoring (`CRPSS`, Winkler `95%` Interval Score, Brier Skill Score), and Vickers-Elkin Decision Curve Analysis:
- **`PYRA Global`**: All-age compound heat, nocturnal retention, humid heat, acclimatization, wildfire smoke (`PM2.5_max`), photochemical ozone (`O3_max`), and 24/7 Hospital ED (`CSH`) risk index.
- **`PYRA 75+`**: High-vulnerability `>= 75`-year cohort index (validated against observed national `deaths_75_84 + deaths_85p`).
- **`PYRA 65+`**: Elderly `>= 65`-year cohort index.
- **`PYRA-Calor`**: Stage-1 pure meteorological heat index (zero ED, zero AR state) isolating thermal mortality risk.

| `PYRA` Level | Scale | Color | Operational Guidance |
| :--- | :---: | :---: | :--- |
| **Level 0 - Low** | `0 - 34` | Green | Routine warm-season surveillance |
| **Level 1 - Moderate** | `35 - 59` | Yellow | Heightened monitoring for `>= 75y` and vulnerable populations |
| **Level 2 - Elevated** | `60 - 79` | Orange | `95%` UCL threshold - Regional preventive heat-health alert |
| **Level 3 - Critical** | `80 - 100` | Red | `99%` UCL threshold - Extreme heatwave / wildfire contingency activation |

## Open Multi-Source Data Spine (`2012 - 2026`, 100% Free, Zero API Keys)

1. **DGS eVM / SICO (`evm.min-saude.pt`)**: Official daily Portuguese mortality (`2014 - present`) across `41` ULS/SRS, `20` Districts/RA, `7` national strata, and `308` municipalities.
2. **Eurostat (`demo_r_mweek3` & `demo_r_mwk_20`) & World Mortality Dataset**: Open weekly mortality (`2015 - 2026`) across `24` Cross-Border European NUTS-2 health regions and `32` countries spanning all `6` populated continents (including `>= 80y` elderly counts across `20` European nations).
3. **Open-Meteo ERA5 Global Archive (`2012 - present`) & 14-Day Forecast**: Global daily biometeorology computing Magnus-Tetens peak relative humidity, Stull (2011) Wet-Bulb Temperature (`Twb`), Rothfusz/NOAA Steadman Heat Index (`HI`), Apparent Temperature, and multi-day solar load.
4. **Archived `ECMWF IFS 0.25 deg` Previous Runs (`2024 - 2026` summers)**: True prospective operational NWP forecasts (`temperature_2m_previous_day1..7`) for Strict `As-Of (t_now)` `D+0` to `D+7` hindcast and 2D severity-horizon validation.
5. **IPMA Open Data (`api.ipma.pt/open-data/`)**: Live hourly physical surface stations (~195 stations) and official district warnings for live operational microclimate bias correction.
6. **CAMS / Open-Meteo Air Quality (`2013-08 - +5d` Europe; `2022-08 - +5d` Global)**: Daily `PM2.5_max` (wildfire smoke plumes) and `O3_max` (photochemical ozone), protected by an automatic `AirQualityFailoverGate`.
7. **Portal da Transparencia SNS (`2016 - present`)**: Full 24/7 Hospital Emergency Department (`CSH`) daily volume, urgent Manchester triage acuity, and triage wait time, protected by an automatic **Clinical-Feed Availability & Meteo-DLNM Failover Gate** (verified under True National Clinical-Portal Blackout and `2014 - 2016` pre-portal backtest).

## Quickstart

```bash
# 1. Install package in editable mode
pip install -e .

# 2. Sync all open data feeds and train national Tier-1 models
python scripts/02_sync_and_train_national.py

# 3. Run 5-cycle zero-leakage Champion-Challenger tournament
python scripts/03_run_self_improvement_cycles.py

# 4. Run Strict As-Of archived ECMWF IFS NWP hindcasts, CRPS/Winkler/DCA & True Blackout audit
python scripts/08_validate_nwp_hindcasts.py

# 5. Run Global & Cross-Border 3-Tier Validation (24 NUTS-2, 32 Countries, 6 Continents, Zero-Shot LOCO)
python scripts/09_validate_global_crossborder.py

# 6. Launch interactive WebGL MapLibre dashboard at http://127.0.0.1:8771/
python scripts/05_serve.py --port 8771

# 7. Run automated test suite (hygiene, unit, national pipeline, and global 3-tier engine)
pytest -v
```

## License and Authorship

Distributed under the MIT License (`LICENSE`).

**Author:** João Rocha Gomes
