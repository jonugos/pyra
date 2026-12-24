# PYRA: Predictive Yield & Risk Assessment for Heat (v1.0.0)

Open, physiologically grounded, self-calibrating national heat-mortality early-warning platform covering **all of Portugal**: **41 Health Regions (`39` Mainland ULS + `SRS Açores` + `SESARAM Madeira`)**, **20 Districts/Autonomous Regions**, and **308 CAOP 2025 Municipalities** (`May 1 - Sep 30` primary warm-season surveillance plus `April` & `October` shoulder heatwaves).

## Calibrated Risk Index: `PYRA` (`0 - 100`)

**PYRA** outputs four de-censored, C1-smooth calibrated `0 - 100` operational risk indices alongside calibrated `P(3-day Excess >= 15%)` and heteroscedastic `95%` Quasi-Poisson death-count prediction intervals:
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

1. **DGS eVM / SICO (`evm.min-saude.pt`)**: Official daily mortality (`2014 - present`) across `41` ULS/SRS, `20` Districts/RA, national age strata (`All-Age`, `>= 65y`, exact `>= 75y` = `deaths_75_84 + deaths_85p`, `>= 85y`), natural vs external causes, place of death (`Home + ERPI`, `Hospital`), and weekly municipal counts (`308` municipalities).
2. **Open-Meteo ERA5 Archive (`2012 - present`) & 14-Day Forecast**: 13 biometeorological variables across `22` national synoptic anchors, computing Stull (2011) psychrometric Wet-Bulb Temperature (`Twb`), NOAA/Rothfusz Steadman Heat Index (`HI`), Apparent Temperature, and multi-day radiative solar load.
3. **Archived `ECMWF IFS 0.25 deg` Previous Runs (`2024 - 2026` summers)**: True prospective operational NWP forecasts (`temperature_2m_previous_day1..7`) for lag-stitched `D+0` to `D+7` hindcast validation.
4. **IPMA Open Data (`api.ipma.pt/open-data/`)**: Live hourly physical surface stations (~195 stations) and official district warnings for local microclimate bias correction.
5. **CAMS / Open-Meteo Air Quality (`2013-08 - +5d`)**: Daily `PM2.5_max` (wildfire smoke plumes) and `O3_max` (photochemical ozone) across `9` national airshed anchors.
6. **Portal da Transparencia SNS (`2016 - present`)**: Full 24/7 Hospital Emergency Department (`CSH`) daily episode volume, high/urgent Manchester triage acuity (`100 - green/blue %`), and triage wait time, protected by an automatic **Clinical-Feed Availability & Meteo-DLNM Failover Gate**.

## Two-Stage Hierarchical Heat-Smoke-Acclimatization Architecture

- **Population-Weighted Municipal Exposure Integral:** Aggregates downscaled meteorology and CAMS smoke/ozone across all `308` municipalities weighted by `>= 75y` (`65%`) and `>= 65y` (`35%`) demographic vulnerability.
- **Stage 1 Pure-Heat MMT Cross-Basis (`PYRA-Calor`):** Anchored above local empirical `MMT` (`P68`), coupling daytime `Tmax` exceedance (`P75 / P90 / P97`, fast acute tent lags `0 - 5d`), Tropical & Equatorial Nights (`Tmin >= 20 C` and `>= 24 C`), Humid Heat (`Twb / HI / Apparent Temp`) + solar load, and **continuous causal 30-day physiological acclimatization (`Tmean - Tmean_roll30`)**.
- **Stage 2 Compound Multi-Hazard, Harvesting & Empirical Bayes:** Integrates `PM2.5_max > P85`, `O3_max > P85`, `Heat x Smoke/O3` synergy, 24/7 Hospital ED (`CSH`) volume/acuity surge, **orthogonal sign-constrained post-heatwave frailty harvesting depletion (`lags 6 - 21d`, `<= 0`)**, and **James-Stein Empirical-Bayes spatial shrinkage** toward a Mainland National Prior (`39` Mainland ULS; `SRS Açores` & `SESARAM Madeira` isolated).
- **Zero-Leakage Chronological Validation:** All hyperparameters tuned strictly inside pre-2022 rolling 4-summer expanding inner CV (`< 2022-05-01`); evaluated strictly blind on **5 untouched holdout summers (`2022-05-01` to `2026-09-30`)**.

## Quickstart

```bash
# 1. Install package in editable mode
pip install -e .

# 2. Sync all 6 open data feeds and train initial national models
python scripts/02_sync_and_train_national.py

# 3. Run 5-cycle zero-leakage Champion-Challenger tournament
python scripts/03_run_self_improvement_cycles.py

# 4. Run archived ECMWF IFS 0.25 deg NWP hindcast & clinical outage validation
python scripts/08_validate_nwp_hindcasts.py

# 5. Launch interactive WebGL MapLibre dashboard at http://127.0.0.1:8771/
python scripts/05_serve.py --port 8771

# 6. Run automated test suite (hygiene, unit, and national pipeline)
pytest -v
```

## License and Authorship

Distributed under the MIT License (`LICENSE`).

**Author:** João Rocha Gomes
